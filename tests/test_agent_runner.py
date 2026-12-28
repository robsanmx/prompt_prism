"""Unit tests for ``prompt_prism.agent.runner`` (Mode-A replay, WAL cache, cost gate, tail retry)."""

from __future__ import annotations

import copy
import sys
import types
from typing import Any, Mapping

import pytest

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode, ExitCode
from prompt_prism.agent.models import CampaignSpecV1, CheckpointRecordV1, SurfaceType
from prompt_prism.agent.runner import (
    DEFAULT_MODEL_PRICING_PER_1M,
    FALLBACK_PRICING_PER_1M,
    ReplayArm,
    SpendTracker,
    _resolve_pricing,
    build_cache_params,
    env_id_holdout,
    env_id_incumbent_triage,
    env_id_screen_control,
    estimate_run_cost,
    filter_eligible_checkpoints,
    open_replay_cache,
    run_replay_matrix,
)
from prompt_prism.core.llm import LLMClient, LLMResponse
from prompt_prism.core.retry import RateLimitCoordinator

TOOL_READ = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}
TOOL_GREP = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": "Search repo.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}},
    },
}
TOOL_BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run shell command.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
    },
}


def _make_campaign(**overrides: Any) -> CampaignSpecV1:
    base: dict[str, Any] = {
        "campaign_id": "camp_test",
        "artifact_paths": ["SKILL.md"],
        "surface_type": SurfaceType.SKILL_MD,
        "model_id": "gemini/gemini-2.5-flash",
        "decoding_config": {"temperature": 0.0, "max_tokens": 512},
        "max_spend_usd": 10.0,
        "max_workers": 1,
    }
    base.update(overrides)
    return CampaignSpecV1(**base)


def _make_checkpoint(
    idx: int,
    *,
    tools: list[dict[str, Any]] | None = None,
    messages: list[dict[str, Any]] | None = None,
    expected_tools: list[str] | None = None,
    tool_choice: str | None = "auto",
) -> CheckpointRecordV1:
    return CheckpointRecordV1(
        checkpoint_id=f"cp_{idx}",
        session_id=f"sess_{idx}",
        slice_id="slice_a",
        messages=messages or [{"role": "user", "content": f"Perform task {idx}."}],
        tools=copy.deepcopy(tools) if tools is not None else [TOOL_READ, TOOL_GREP],
        tool_choice=tool_choice,
        expected_tools=list(expected_tools or ["read_file"]),
    )


def _simple_builder(
    cp: CheckpointRecordV1, levels: Mapping[str, int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    tag = ",".join(f"{k}={v}" for k, v in sorted(levels.items()))
    msgs = [{"role": "system", "content": f"ARM[{tag}]"}] + copy.deepcopy(cp.messages)
    tools = copy.deepcopy(cp.tools) if cp.tools is not None else None
    return msgs, tools


class _RecordingClient(LLMClient):
    def __init__(self, handler=None, model_id: str = "gemini/gemini-2.5-flash"):
        self.model_id = model_id
        self.handler = handler
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def generate(self, prompt, **kwargs) -> LLMResponse:
        self.calls.append((prompt, dict(kwargs)))
        if self.handler is not None:
            return self.handler(prompt, kwargs, len(self.calls))
        return LLMResponse(
            content="ok",
            tool_calls=[
                {"id": "c1", "name": "read_file", "arguments": {"path": "SKILL.md"}}
            ],
            token_usage={
                "prompt_tokens": 200,
                "completion_tokens": 40,
                "total_tokens": 240,
            },
            returned_model_version="gemini-2.5-flash-001",
        )


def test_mid_matrix_crash_resumes_from_wal_cache_without_duplicate_calls(tmp_path):
    campaign = _make_campaign()
    arms = [
        ReplayArm(arm_id=f"arm_{a}", levels={"F1": a // 2, "F2": a % 2})
        for a in range(4)
    ]
    checkpoints = [_make_checkpoint(i) for i in range(4)]  # 4 arms * 4 cps = 16 cells
    cache_db = tmp_path / "replay_wal.db"

    client_run1 = _RecordingClient()
    completed_before_crash = 0

    def _crash_at_cell_5(cell):
        nonlocal completed_before_crash
        completed_before_crash += 1
        if completed_before_crash == 5:
            raise RuntimeError("Simulated mid-matrix crash at cell 5/16")

    with pytest.raises(RuntimeError, match="cell 5/16"):
        run_replay_matrix(
            campaign,
            arms,
            checkpoints,
            env_id=env_id_screen_control("camp_test", "r1"),
            client=client_run1,
            cache_path=cache_db,
            arm_payload_builder=_simple_builder,
            max_workers=1,
            on_cell_complete=_crash_at_cell_5,
        )
    assert len(client_run1.calls) == 5

    # Pre-flight estimate before resume must see 5 cached and 11 uncached cells
    est_before_resume = estimate_run_cost(
        campaign,
        arms,
        checkpoints,
        env_id=env_id_screen_control("camp_test", "r1"),
        cache_path=cache_db,
        arm_payload_builder=_simple_builder,
    )
    assert est_before_resume.total_cells == 16
    assert est_before_resume.cached_cells == 5
    assert est_before_resume.uncached_cells == 11

    # Re-run: mock client must be invoked ONLY for the remaining 11 cells
    client_run2 = _RecordingClient()
    res2 = run_replay_matrix(
        campaign,
        arms,
        checkpoints,
        env_id=env_id_screen_control("camp_test", "r1"),
        client=client_run2,
        cache_path=cache_db,
        arm_payload_builder=_simple_builder,
        max_workers=1,
    )
    assert len(client_run2.calls) == 11
    assert len(res2.cells) == 16
    assert res2.cached_count == 5
    assert res2.live_count == 11
    assert res2.cache_hit_ratio == pytest.approx(5 / 16)
    assert res2.returned_model_versions == ["gemini-2.5-flash-001"]
    assert all(
        c.error is None and c.response.tool_calls[0]["name"] == "read_file"
        for c in res2.cells
    )

    # Third run: 100% cached -> works with client=None and $0 cost
    res3 = run_replay_matrix(
        campaign,
        arms,
        checkpoints,
        env_id=env_id_screen_control("camp_test", "r1"),
        client=None,
        cache_path=cache_db,
        arm_payload_builder=_simple_builder,
        max_spend_usd=0.00001,
    )
    assert res3.cached_count == 16
    assert res3.live_count == 0
    assert res3.actual_cost_usd == 0.0
    assert res3.cost_estimate.est_usd == 0.0


def test_provider_errors_are_never_cached(tmp_path):
    campaign = _make_campaign()
    arms = {"incumbent": {"F1": 1}}
    checkpoints = [_make_checkpoint(0), _make_checkpoint(1)]
    cache_db = tmp_path / "no_err_cache.db"

    def _fail_second(prompt, kwargs, call_num):
        if "task 1" in str(prompt):
            return LLMResponse(content="", error="503 transient outage")
        return LLMResponse(
            content="ok", token_usage={"prompt_tokens": 100, "completion_tokens": 20}
        )

    c_fail = _RecordingClient(handler=_fail_second)
    with pytest.raises(AgentHarnessError) as exc_info:
        run_replay_matrix(
            campaign,
            arms,
            checkpoints,
            env_id=env_id_incumbent_triage(),
            client=c_fail,
            cache_path=cache_db,
            arm_payload_builder=_simple_builder,
            retry_limit=0,
        )
    assert exc_info.value.code == ErrorCode.PROVIDER_ERROR

    # Cell 0 succeeded & cached; cell 1 failed and MUST NOT be in cache
    est = estimate_run_cost(
        campaign,
        arms,
        checkpoints,
        env_id=env_id_incumbent_triage(),
        cache_path=cache_db,
        arm_payload_builder=_simple_builder,
    )
    assert est.cached_cells == 1
    assert est.uncached_cells == 1

    # Re-run with healthy client invokes LLM ONLY for previously failed cell 1
    c_ok = _RecordingClient()
    res = run_replay_matrix(
        campaign,
        arms,
        checkpoints,
        env_id=env_id_incumbent_triage(),
        client=c_ok,
        cache_path=cache_db,
        arm_payload_builder=_simple_builder,
    )
    assert len(c_ok.calls) == 1
    assert res.cached_count == 1
    assert res.live_count == 1


def test_semantic_env_id_namespace_and_repeat_isolation(tmp_path):
    campaign = _make_campaign()
    arms = [ReplayArm(arm_id="inc", levels={"F1": 1})]
    checkpoints = [_make_checkpoint(0)]
    cache_db = tmp_path / "namespaces.db"

    namespaces = [
        env_id_incumbent_triage(),
        env_id_screen_control("camp_test", "round_1"),
        env_id_screen_control("camp_test", "round_2"),
        env_id_holdout("lease_abc"),
    ]
    client = _RecordingClient()
    for ns in namespaces:
        res = run_replay_matrix(
            campaign,
            arms,
            checkpoints,
            repeats=2,
            env_id=ns,
            client=client,
            cache_path=cache_db,
            arm_payload_builder=_simple_builder,
        )
        assert res.live_count == 2
        assert res.cached_count == 0
    # 4 distinct namespaces * 2 distinct repeats = 8 isolated live calls
    assert len(client.calls) == 8

    # Confirm cache params helper carries exact env_id and repeat_idx
    p0 = build_cache_params(
        model_id=campaign.model_id,
        decoding_config=campaign.decoding_config,
        env_id=env_id_holdout("lease_abc"),
        repeat_idx=1,
    )
    assert p0["env_id"] == "holdout:lease_abc"
    assert p0["repeat_idx"] == 1


def test_preflight_cost_gate_pricing_and_cost_limit_exceeded(tmp_path):
    claude_camp = _make_campaign(
        model_id="anthropic/claude-sonnet-4-6", max_spend_usd=0.0001
    )
    arms = [ReplayArm(arm_id=f"a{i}", levels={"F1": i}) for i in range(2)]
    checkpoints = [_make_checkpoint(i) for i in range(5)]

    est = estimate_run_cost(
        claude_camp,
        arms,
        checkpoints,
        arm_payload_builder=_simple_builder,
    )
    assert est.total_cells == 10
    assert est.cached_cells == 0
    assert est.uncached_cells == 10
    assert est.est_input_tokens > 0
    assert est.est_output_tokens > 0
    assert 0.0 < est.est_usd_low <= est.est_usd <= est.est_usd_high
    assert est.within_budget is False

    # Direct enforce_budget=True raises COST_LIMIT_EXCEEDED
    with pytest.raises(AgentHarnessError) as exc_info:
        estimate_run_cost(
            claude_camp,
            arms,
            checkpoints,
            arm_payload_builder=_simple_builder,
            enforce_budget=True,
        )
    assert exc_info.value.code == ErrorCode.COST_LIMIT_EXCEEDED
    assert exc_info.value.exit_code == ExitCode.BUDGET_OR_POWER_BLOCKED

    # run_replay_matrix blocks launch BEFORE calling LLM
    client = _RecordingClient(model_id="anthropic/claude-sonnet-4-6")
    with pytest.raises(AgentHarnessError) as run_exc:
        run_replay_matrix(
            claude_camp,
            arms,
            checkpoints,
            client=client,
            cache_path=tmp_path / "blocked.db",
            arm_payload_builder=_simple_builder,
        )
    assert run_exc.value.code == ErrorCode.COST_LIMIT_EXCEEDED
    assert len(client.calls) == 0

    # Custom pricing override is respected
    est_custom = estimate_run_cost(
        claude_camp,
        arms,
        checkpoints,
        arm_payload_builder=_simple_builder,
        pricing_override=(0.0, 0.0),
        max_spend_usd=0.0001,
        enforce_budget=True,
    )
    assert est_custom.est_usd == 0.0
    assert est_custom.within_budget is True


def test_symmetric_preflight_eligibility_drops_tool_conflicts_identically():
    cp_clean = _make_checkpoint(
        0, tools=[TOOL_READ, TOOL_BASH], expected_tools=["read_file"]
    )
    cp_in_tools = _make_checkpoint(
        1, tools=[TOOL_READ, TOOL_GREP], expected_tools=["read_file"]
    )
    cp_in_expected = _make_checkpoint(2, tools=[TOOL_READ], expected_tools=["grep"])
    cp_in_msg_call = _make_checkpoint(
        3,
        tools=[TOOL_READ],
        expected_tools=["read_file"],
        messages=[
            {"role": "user", "content": "Find x"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "grep", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "grep", "content": "hit"},
        ],
    )
    cp_in_tool_role = _make_checkpoint(
        4,
        tools=[TOOL_READ],
        expected_tools=["read_file"],
        messages=[
            {"role": "user", "content": "Continue"},
            {"role": "tool", "tool_call_id": "c2", "name": "grep", "content": "res"},
        ],
    )

    # 1. Explicit disabled_tools drops matches from tools[], messages[], and expected_tools[]
    eligible, dropped = filter_eligible_checkpoints(
        [cp_clean, cp_in_tools, cp_in_expected, cp_in_msg_call, cp_in_tool_role],
        disabled_tools={"grep"},
    )
    assert [c.checkpoint_id for c in eligible] == ["cp_0"]
    assert dropped == ["cp_1", "cp_2", "cp_3", "cp_4"]

    # 2. Cross-arm removal: arm_0 removes grep, arm_1 keeps grep -> drops cp_2, cp_3, cp_4
    #    symmetrically across BOTH arms while keeping cp_0 and cp_1 (which don't use/expect grep)
    def _arm_drops_grep(cp: CheckpointRecordV1, levels: Mapping[str, int]):
        tools = (
            [TOOL_READ, TOOL_BASH]
            if levels.get("keep_grep") == 0
            else [TOOL_READ, TOOL_GREP, TOOL_BASH]
        )
        return copy.deepcopy(cp.messages), tools

    arms = [
        ReplayArm(arm_id="no_grep", levels={"keep_grep": 0}),
        ReplayArm(arm_id="with_grep", levels={"keep_grep": 1}),
    ]
    elig_cross, drop_cross = filter_eligible_checkpoints(
        [cp_clean, cp_in_tools, cp_in_expected, cp_in_msg_call, cp_in_tool_role],
        arms=arms,
        arm_payload_builder=_arm_drops_grep,
    )
    assert [c.checkpoint_id for c in elig_cross] == ["cp_0", "cp_1"]
    assert drop_cross == ["cp_2", "cp_3", "cp_4"]

    # Verify inside run_replay_matrix: both arms evaluate the EXACT same eligible subset
    client = _RecordingClient()
    res = run_replay_matrix(
        _make_campaign(),
        arms,
        [cp_clean, cp_in_expected, cp_in_msg_call],
        client=client,
        arm_payload_builder=_arm_drops_grep,
    )
    assert res.dropped_checkpoint_ids == ["cp_2", "cp_3"]
    assert [(c.arm_id, c.checkpoint_id) for c in res.cells] == [
        ("no_grep", "cp_0"),
        ("with_grep", "cp_0"),
    ]


def test_bounded_tail_retry_recovers_under_5pct_and_aborts_at_or_above_5pct(tmp_path):
    campaign = _make_campaign(max_workers=2)
    arms = [ReplayArm(arm_id="arm_0", levels={"F1": 1})]
    # 25 cells -> 1 failure = 4.0% (< 5%) -> triggers 1 bounded tail-retry sweep
    cps_25 = [_make_checkpoint(i) for i in range(25)]

    flaky_attempts = {"cp_12": 0}

    def _transient_once(prompt, kwargs, call_num):
        if "task 12." in str(prompt):
            flaky_attempts["cp_12"] += 1
            if flaky_attempts["cp_12"] == 1:
                raise ConnectionError("Transient 502 blip")
        return LLMResponse(
            content="recovered",
            token_usage={"prompt_tokens": 50, "completion_tokens": 10},
        )

    res_ok = run_replay_matrix(
        campaign,
        arms,
        cps_25,
        client=_RecordingClient(handler=_transient_once),
        cache_path=tmp_path / "tail_ok.db",
        arm_payload_builder=_simple_builder,
        retry_limit=0,
    )
    assert len(res_ok.cells) == 25
    assert res_ok.tail_retried_count == 1
    assert all(c.error is None for c in res_ok.cells)
    assert flaky_attempts["cp_12"] == 2

    # Persistent failure on 1/25 (4%) still fails after tail retry -> fail-closed PROVIDER_ERROR
    def _persistent_one(prompt, kwargs, call_num):
        if "task 12." in str(prompt):
            return LLMResponse(content="", error="Still failing on tail retry")
        return LLMResponse(content="ok")

    c_persist = _RecordingClient(handler=_persistent_one)
    with pytest.raises(AgentHarnessError) as exc_persist:
        run_replay_matrix(
            campaign,
            arms,
            cps_25,
            client=c_persist,
            cache_path=tmp_path / "tail_still_fail.db",
            arm_payload_builder=_simple_builder,
            retry_limit=0,
        )
    assert exc_persist.value.code == ErrorCode.PROVIDER_ERROR
    assert len(c_persist.calls) == 26  # 25 initial + 1 tail retry

    # >= 5% failure rate (1/20 = 5.0%) aborts immediately WITHOUT tail retry
    cps_20 = [_make_checkpoint(i) for i in range(20)]
    c_high_fail = _RecordingClient(handler=_persistent_one)
    with pytest.raises(AgentHarnessError) as exc_high:
        run_replay_matrix(
            campaign,
            arms,
            cps_20,
            client=c_high_fail,
            cache_path=tmp_path / "high_fail.db",
            arm_payload_builder=_simple_builder,
            retry_limit=0,
        )
    assert exc_high.value.code == ErrorCode.PROVIDER_ERROR
    assert len(c_high_fail.calls) == 20  # Zero tail retries attempted


def test_corrupt_and_readonly_cache_raises_agent_cache_error(tmp_path):
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"corrupt-not-sqlite-header")

    with pytest.raises(AgentHarnessError) as exc_open:
        open_replay_cache(corrupt_db)
    assert exc_open.value.code == ErrorCode.CACHE_ERROR
    assert exc_open.value.exit_code == ExitCode.PROVIDER_OR_CACHE_ERROR

    campaign = _make_campaign()
    arms = {"inc": {"F1": 1}}
    cps = [_make_checkpoint(0)]
    with pytest.raises(AgentHarnessError) as exc_run:
        run_replay_matrix(
            campaign,
            arms,
            cps,
            client=_RecordingClient(),
            cache_path=corrupt_db,
            arm_payload_builder=_simple_builder,
        )
    assert exc_run.value.code == ErrorCode.CACHE_ERROR

    # Read-only open SQLite connection triggers CACHE_ERROR on write
    ro_cache = open_replay_cache(tmp_path / "ro.db")
    try:
        assert ro_cache._store is not None and ro_cache._store._conn is not None
        ro_cache._store._conn.execute("PRAGMA query_only = ON;")
        with pytest.raises(AgentHarnessError) as exc_ro:
            run_replay_matrix(
                campaign,
                arms,
                cps,
                client=_RecordingClient(),
                cache=ro_cache,
                arm_payload_builder=_simple_builder,
            )
        assert exc_ro.value.code == ErrorCode.CACHE_ERROR
    finally:
        ro_cache.close()


def test_default_litellm_client_lazy_wiring_when_client_omitted(monkeypatch, tmp_path):
    captured = {}

    def _fake_completion(**kwargs):
        captured.update(kwargs)
        return {
            "model": "anthropic/claude-sonnet-4-6",
            "model_version": "claude-sonnet-4-6-20260219",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "toolu_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "SKILL.md"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
            },
        }

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = _fake_completion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    campaign = _make_campaign(model_id="anthropic/claude-sonnet-4-6")
    res = run_replay_matrix(
        campaign,
        {"inc": {"F1": 1}},
        [_make_checkpoint(0)],
        cache_path=tmp_path / "litellm_auto.db",
        arm_payload_builder=_simple_builder,
    )
    assert len(res.cells) == 1
    assert captured["model"] == "anthropic/claude-sonnet-4-6"
    assert captured["tools"] == [TOOL_READ, TOOL_GREP]
    assert res.cells[0].response.tool_calls[0]["name"] == "read_file"
    assert res.returned_model_versions == ["claude-sonnet-4-6-20260219"]
    assert res.actual_cost_usd > 0.0

    # Explicit temperature=None in decoding_config omits temperature cleanly on default LiteLLMClient
    captured.clear()
    camp_no_temp = _make_campaign(
        model_id="gemini/gemini-3.5-flash-lite",
        decoding_config={"temperature": None, "max_tokens": 256},
    )
    res_no_temp = run_replay_matrix(
        camp_no_temp,
        {"inc": {"F1": 1}},
        [_make_checkpoint(0)],
        cache_path=tmp_path / "litellm_no_temp.db",
        arm_payload_builder=_simple_builder,
    )
    assert len(res_no_temp.cells) == 1
    assert "temperature" not in captured
    assert captured["max_tokens"] == 256


def test_edge_cases_empty_grid_invalid_repeats_lazy_workspace_and_multithreaded_cancel(
    monkeypatch, tmp_path
):
    campaign = _make_campaign()

    # 1. Invalid repeats raises INVALID_SCHEMA
    with pytest.raises(AgentHarnessError) as exc_rep:
        run_replay_matrix(
            campaign,
            {"inc": {"F1": 1}},
            [_make_checkpoint(0)],
            repeats=0,
            client=_RecordingClient(),
            arm_payload_builder=_simple_builder,
        )
    assert exc_rep.value.code == ErrorCode.INVALID_SCHEMA

    # 2. All checkpoints dropped -> empty ReplayRunResult without dividing by zero or calling client
    c_zero = _RecordingClient()
    empty_res = run_replay_matrix(
        campaign,
        {"inc": {"F1": 1}},
        [_make_checkpoint(0, tools=[TOOL_GREP], expected_tools=["grep"])],
        disabled_tools={"grep"},
        client=c_zero,
        arm_payload_builder=_simple_builder,
    )
    assert empty_res.cells == []
    assert empty_res.dropped_checkpoint_ids == ["cp_0"]
    assert empty_res.cache_hit_ratio == 0.0
    assert len(c_zero.calls) == 0

    # 3. Missing repo_root when arm_payload_builder is omitted fails closed with INVALID_SCHEMA
    with pytest.raises(AgentHarnessError) as exc_root:
        estimate_run_cost(campaign, {"inc": {"F1": 1}}, [_make_checkpoint(0)])
    assert exc_root.value.code == ErrorCode.INVALID_SCHEMA

    # 4. Lazy `.workspace` decoupling wires splice_campaign + build_arm_payload cleanly
    (tmp_path / "SKILL.md").write_text("# Skill\nRule body\n", encoding="utf-8")
    fake_ws = types.ModuleType("prompt_prism.agent.workspace")
    splice_calls = []

    def _fake_splice(camp, root, levels):
        splice_calls.append(dict(levels))
        return {"SKILL.md": f"# Skill {levels}"}

    def _fake_build_arm_payload(camp, cp, modified_files, base_files=None):
        return [{"role": "system", "content": modified_files["SKILL.md"]}] + list(
            cp.messages
        ), cp.tools

    fake_ws.splice_campaign = _fake_splice  # type: ignore[attr-defined]
    fake_ws.build_arm_payload = _fake_build_arm_payload  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "prompt_prism.agent.workspace", fake_ws)

    c_ws = _RecordingClient()
    ws_res = run_replay_matrix(
        campaign,
        {"arm_off": {"F1": 0}, "arm_on": {"F1": 1}},
        [_make_checkpoint(0), _make_checkpoint(1)],
        client=c_ws,
        repo_root=tmp_path,
        cache_path=tmp_path / "ws_cache.db",
    )
    assert len(ws_res.cells) == 4
    # splice_campaign cached once per arm (2 arms, not 4 cells)
    assert len(splice_calls) == 2

    # 5. Arm with tools=None vs arm with tools=[...] drops expected_tools symmetrically
    def _one_arm_no_tools(cp, levels):
        return list(cp.messages), (None if levels.get("F1") == 0 else [TOOL_READ])

    elig_none, drop_none = filter_eligible_checkpoints(
        [_make_checkpoint(0, expected_tools=["read_file"])],
        arms={"off": {"F1": 0}, "on": {"F1": 1}},
        arm_payload_builder=_one_arm_no_tools,
    )
    assert elig_none == []
    assert drop_none == ["cp_0"]

    # 6. Multi-worker exception propagation cancels cleanly
    def _boom_callback(cell):
        raise RuntimeError("worker callback abort")

    with pytest.raises(RuntimeError, match="worker callback abort"):
        run_replay_matrix(
            _make_campaign(max_workers=2),
            {"inc": {"F1": 1}},
            [_make_checkpoint(i) for i in range(4)],
            client=_RecordingClient(),
            arm_payload_builder=_simple_builder,
            on_cell_complete=_boom_callback,
        )

    # 7. Gemini 3.x models resolve exact per-1M pricing instead of expensive fallback
    assert _resolve_pricing("gemini/gemini-3.5-flash-lite", None) == (0.30, 2.50)
    assert _resolve_pricing("gemini/gemini-3.1-flash-lite", None) == (0.25, 1.50)
    assert _resolve_pricing("gemini/gemini-3.8-flash", None) == (0.75, 3.75)


def test_spend_tracker_multi_phase_and_live_overrun_aborts_with_cost_limit_exceeded(
    tmp_path,
):
    # Invalid budget_usd rejected
    for bad_budget in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ValueError):
            SpendTracker(bad_budget)  # type: ignore[arg-type]

    # 1. Multi-phase cumulative SpendTracker across two run_replay_matrix phases
    #    Default budget_bound is fail-closed "high"; use "mid" here to exercise live mid-grid cancellation.
    assert _make_campaign().budget_bound == "high"
    camp = _make_campaign(max_spend_usd=10.0, max_workers=1, budget_bound="mid")
    arms = [ReplayArm(arm_id="inc", levels={"F1": 1})]
    cps = [_make_checkpoint(i) for i in range(4)]

    def _expensive_handler(prompt, kwargs, call_num):
        return LLMResponse(
            content="ok",
            token_usage={"prompt_tokens": 500, "completion_tokens": 500},
        )

    # Each cell costs $0.001 at ($1.00, $1.00)/1M; 4 cells = $0.004; budget = $0.006 -> phase 1 OK, phase 2 aborts!
    tracker = SpendTracker(budget_usd=0.006)
    res_p1 = run_replay_matrix(
        camp,
        arms,
        cps,
        env_id="phase_1",
        client=_RecordingClient(handler=_expensive_handler),
        cache_path=tmp_path / "multi_phase.db",
        arm_payload_builder=_simple_builder,
        pricing_override=(1.0, 1.0),
        spend_tracker=tracker,
    )
    assert len(res_p1.cells) == 4
    assert tracker.spent_usd == pytest.approx(0.004, abs=1e-6)
    assert tracker.charged_cells == 4
    assert tracker.exceeded is False

    # Under fail-closed default budget_bound="high", Phase 2 fails at pre-flight before any live call!
    camp_high = _make_campaign(max_spend_usd=10.0, max_workers=1)
    c_p2_high = _RecordingClient(handler=_expensive_handler)
    with pytest.raises(AgentHarnessError) as exc_p2_high:
        run_replay_matrix(
            camp_high,
            arms,
            cps,
            env_id="phase_2_high",
            client=c_p2_high,
            cache_path=tmp_path / "multi_phase.db",
            arm_payload_builder=_simple_builder,
            pricing_override=(1.0, 1.0),
            spend_tracker=tracker,
        )
    assert exc_p2_high.value.code == ErrorCode.COST_LIMIT_EXCEEDED
    assert len(c_p2_high.calls) == 0

    # Phase 2 with budget_bound="mid": budget remaining is $0.002; live execution hits >= $0.006 after 2 cells and aborts!
    c_p2 = _RecordingClient(handler=_expensive_handler)
    with pytest.raises(AgentHarnessError) as exc_p2:
        run_replay_matrix(
            camp,
            arms,
            cps,
            env_id="phase_2",
            client=c_p2,
            cache_path=tmp_path / "multi_phase.db",
            arm_payload_builder=_simple_builder,
            pricing_override=(1.0, 1.0),
            spend_tracker=tracker,
        )
    assert exc_p2.value.code == ErrorCode.COST_LIMIT_EXCEEDED
    assert exc_p2.value.exit_code == ExitCode.BUDGET_OR_POWER_BLOCKED
    assert tracker.cancel_event.is_set() is True
    assert len(c_p2.calls) == 2  # Aborted mid-grid before cells 2 and 3!

    # Phase 3 against an already-exhausted tracker aborts immediately with 0 calls
    c_p3 = _RecordingClient(handler=_expensive_handler)
    with pytest.raises(AgentHarnessError) as exc_p3:
        run_replay_matrix(
            camp,
            arms,
            cps,
            env_id="phase_3",
            client=c_p3,
            cache_path=tmp_path / "multi_phase.db",
            arm_payload_builder=_simple_builder,
            pricing_override=(1.0, 1.0),
            spend_tracker=tracker,
        )
    assert exc_p3.value.code == ErrorCode.COST_LIMIT_EXCEEDED
    assert len(c_p3.calls) == 0


def test_runner_rate_limit_coordinator_litellm_pricing_budget_bound_and_locked_callback(
    monkeypatch, tmp_path
):
    import inspect
    import re
    import threading
    import time

    import prompt_prism.agent.runner as runner_mod

    # 1. Zero duplicate _is_retryable* definitions inside prompt_prism/agent/runner.py
    src = inspect.getsource(runner_mod)
    assert not re.search(r"\bdef\s+_?(?:is_)?retryable", src)

    # 2. RateLimitCoordinator wiring: 429 + Retry-After triggers coordinator backoff, permanent 422 fast-fails
    limiter = RateLimitCoordinator(max_cooldown=30.0)
    recorded_backoffs: list[float] = []
    acquired_calls: list[float] = []
    orig_record_backoff = limiter.record_backoff
    orig_acquire = limiter.acquire

    def _spy_backoff(delay_s: float) -> float:
        recorded_backoffs.append(delay_s)
        return orig_record_backoff(delay_s)

    def _spy_acquire(*, sleep_fn=None) -> float:
        slept = orig_acquire(sleep_fn=sleep_fn)
        acquired_calls.append(slept)
        return slept

    monkeypatch.setattr(limiter, "record_backoff", _spy_backoff)
    monkeypatch.setattr(limiter, "acquire", _spy_acquire)
    attempts = {"n": 0}

    def _rate_limited(prompt, kwargs, call_num):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return LLMResponse(
                content="",
                error="429 Too Many Requests",
                metadata={"status_code": 429, "retry_after": 0.02},
            )
        return LLMResponse(
            content="ok",
            token_usage={"prompt_tokens": 20, "completion_tokens": 10},
        )

    camp = _make_campaign(max_workers=1)
    res_rl = run_replay_matrix(
        camp,
        {"inc": {"F1": 1}},
        [_make_checkpoint(0)],
        client=_RecordingClient(handler=_rate_limited),
        arm_payload_builder=_simple_builder,
        retry_limit=2,
        retry_base_delay=0.01,
        retry_jitter=False,
        rate_limiter=limiter,
    )
    assert len(res_rl.cells) == 1
    assert attempts["n"] == 2
    assert recorded_backoffs == [0.02]
    assert len(acquired_calls) == 2
    assert acquired_calls[1] > 0.0

    # Permanent 422 fails fast on attempt 1 via core.retry.is_retryable_response
    c_422 = _RecordingClient(
        handler=lambda _p, _kw, _n: LLMResponse(
            content="", error="422 Unprocessable", metadata={"status_code": 422}
        )
    )
    with pytest.raises(AgentHarnessError) as exc_422:
        run_replay_matrix(
            camp,
            {"inc": {"F1": 1}},
            [_make_checkpoint(0)],
            client=c_422,
            arm_payload_builder=_simple_builder,
            retry_limit=3,
            retry_base_delay=0.001,
        )
    assert exc_422.value.code == ErrorCode.PROVIDER_ERROR
    assert len(c_422.calls) == 1

    # 3. Dynamic litellm.model_cost lookup, updated DEFAULT_MODEL_PRICING_PER_1M, and fallback UserWarning
    for expected_key in (
        "gpt-4.1-mini",
        "gpt-4.1",
        "gpt-4o-mini",
        "o4-mini",
        "claude-3-5-haiku",
        "claude-haiku-4-5",
        "claude-sonnet-4",
        "claude-sonnet-4-5",
    ):
        assert expected_key in DEFAULT_MODEL_PRICING_PER_1M
    assert FALLBACK_PRICING_PER_1M == (10.0, 40.0)

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.model_cost = {  # type: ignore[attr-defined]
        "custom-provider/dynamic-model-2026": {
            "input_cost_per_token": 1.25e-6,
            "output_cost_per_token": 5.0e-6,
        }
    }
    fake_litellm.completion_cost = lambda completion_response, model: 0.0077  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    assert _resolve_pricing("custom-provider/dynamic-model-2026") == (1.25, 5.0)
    with pytest.warns(UserWarning, match="FALLBACK_PRICING_PER_1M"):
        assert _resolve_pricing("totally-unknown/model-999") == FALLBACK_PRICING_PER_1M

    # litellm.completion_cost is used when resp.raw is present and pricing_override is None
    raw_client = _RecordingClient(
        handler=lambda _p, _kw, _n: LLMResponse(
            content="ok",
            raw={"id": "cmpl_1"},
            token_usage={"prompt_tokens": 10, "completion_tokens": 5},
        )
    )
    res_cc = run_replay_matrix(
        camp,
        {"inc": {"F1": 1}},
        [_make_checkpoint(0)],
        client=raw_client,
        arm_payload_builder=_simple_builder,
    )
    assert res_cc.actual_cost_usd == pytest.approx(0.0077, abs=1e-6)

    # 4. budget_bound="mid" vs "high" preflight gating
    est_probe = estimate_run_cost(
        _make_campaign(
            model_id="anthropic/claude-sonnet-4",
            decoding_config={"temperature": 0.0, "max_tokens": 1024},
        ),
        {"inc": {"F1": 1}},
        [_make_checkpoint(i) for i in range(10)],
        arm_payload_builder=_simple_builder,
    )
    assert est_probe.est_usd < est_probe.est_usd_high
    mid_between = (est_probe.est_usd + est_probe.est_usd_high) / 2.0

    camp_mid = _make_campaign(
        model_id="anthropic/claude-sonnet-4",
        decoding_config={"temperature": 0.0, "max_tokens": 1024},
        max_spend_usd=mid_between,
        budget_bound="mid",
    )
    est_mid = estimate_run_cost(
        camp_mid,
        {"inc": {"F1": 1}},
        [_make_checkpoint(i) for i in range(10)],
        arm_payload_builder=_simple_builder,
        enforce_budget=True,
    )
    assert est_mid.within_budget is True

    camp_high = camp_mid.model_copy(update={"budget_bound": "high"})
    with pytest.raises(AgentHarnessError) as exc_high_bound:
        estimate_run_cost(
            camp_high,
            {"inc": {"F1": 1}},
            [_make_checkpoint(i) for i in range(10)],
            arm_payload_builder=_simple_builder,
            enforce_budget=True,
        )
    assert exc_high_bound.value.code == ErrorCode.COST_LIMIT_EXCEEDED

    # 5. Serialized on_cell_complete under multi-worker pool (max concurrent invocations == 1)
    active_count = 0
    max_concurrent = 0
    seen_cells = 0
    probe_lock = threading.Lock()

    def _serialized_cb(_res):
        nonlocal active_count, max_concurrent, seen_cells
        with probe_lock:
            active_count += 1
            if active_count > max_concurrent:
                max_concurrent = active_count
        time.sleep(0.01)
        with probe_lock:
            active_count -= 1
            seen_cells += 1

    run_replay_matrix(
        _make_campaign(max_workers=4),
        {"inc": {"F1": 1}},
        [_make_checkpoint(i) for i in range(8)],
        client=_RecordingClient(),
        arm_payload_builder=_simple_builder,
        on_cell_complete=_serialized_cb,
    )
    assert seen_cells == 8
    assert max_concurrent == 1


def test_omitted_temperature_not_reinjected_in_litellm_client(monkeypatch) -> None:
    import prompt_prism.agent.runner as runner_mod
    from prompt_prism.agent.runner import build_default_litellm_client

    captured: list[dict[str, Any]] = []

    class _FakeLiteLLMClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(dict(kwargs))

    monkeypatch.setattr(runner_mod, "LiteLLMClient", _FakeLiteLLMClient)

    camp_no_temp = _make_campaign().model_copy(
        update={"decoding_config": {"max_tokens": 512}}
    )
    build_default_litellm_client(camp_no_temp)
    assert captured[-1]["temperature"] is None
    assert captured[-1]["max_tokens"] == 512

    camp_with_temp = _make_campaign().model_copy(
        update={"decoding_config": {"temperature": 0.0, "max_tokens": 256}}
    )
    build_default_litellm_client(camp_with_temp)
    assert captured[-1]["temperature"] == 0.0
    assert captured[-1]["max_tokens"] == 256


def test_replay_run_reports_and_optionally_fails_on_finish_reason_length_truncation() -> None:
    trunc_client = _RecordingClient(
        handler=lambda _p, _kw, _n: LLMResponse(
            content="partial answer...",
            token_usage={"prompt_tokens": 20, "completion_tokens": 1024},
            metadata={"finish_reason": "length"},
        )
    )
    camp = _make_campaign(max_workers=1)
    res = run_replay_matrix(
        camp,
        {"inc": {"F1": 1}},
        [_make_checkpoint(0)],
        client=trunc_client,
        arm_payload_builder=_simple_builder,
    )
    assert res.truncated_count == 1

    with pytest.raises(AgentHarnessError) as exc_trunc:
        run_replay_matrix(
            camp,
            {"inc": {"F1": 1}},
            [_make_checkpoint(0)],
            client=trunc_client,
            arm_payload_builder=_simple_builder,
            fail_on_truncation=True,
        )
    assert exc_trunc.value.code == ErrorCode.PROVIDER_ERROR


def test_incumbent_triage_env_id_scoped_by_campaign_and_round() -> None:
    from prompt_prism.agent.runner import env_id_incumbent_triage

    assert env_id_incumbent_triage() == "incumbent_triage"
    id_a1 = env_id_incumbent_triage("camp_a", "round_1")
    id_b1 = env_id_incumbent_triage("camp_b", "round_1")
    id_a2 = env_id_incumbent_triage("camp_a", "round_2")
    assert len({id_a1, id_b1, id_a2, "incumbent_triage"}) == 4


def test_litellm_client_anthropic_prompt_cache_injection_and_non_mutation(
    monkeypatch,
) -> None:
    from prompt_prism.runner.client import LiteLLMClient

    captured_calls: list[dict[str, Any]] = []

    def _fake_completion(**kwargs: Any) -> dict[str, Any]:
        captured_calls.append(copy.deepcopy(kwargs))
        return {
            "model": kwargs["model"],
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = _fake_completion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    # 1. Invalid prompt_cache value fails cleanly
    with pytest.raises(ValueError, match="prompt_cache"):
        LiteLLMClient("anthropic/claude-haiku-4-5", prompt_cache="invalid")  # type: ignore[arg-type]

    base_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "First system block."},
        {"role": "system", "content": "Last static system block."},
        {"role": "user", "content": "Run task 1."},
    ]
    base_tools = [copy.deepcopy(TOOL_READ), copy.deepcopy(TOOL_GREP)]
    orig_msgs_snapshot = copy.deepcopy(base_msgs)
    orig_tools_snapshot = copy.deepcopy(base_tools)

    # 2. Default prompt_cache="off" preserves exact legacy payload
    c_off = LiteLLMClient("anthropic/claude-haiku-4-5")
    assert c_off.prompt_cache == "off"
    c_off.generate(base_msgs, tools=base_tools)
    assert captured_calls[-1]["messages"] == orig_msgs_snapshot
    assert captured_calls[-1]["tools"] == orig_tools_snapshot

    # 3. prompt_cache="auto" skips non-Anthropic models cleanly
    c_gemini = LiteLLMClient("gemini/gemini-2.5-flash", prompt_cache="auto")
    c_gemini.generate(base_msgs, tools=base_tools)
    assert captured_calls[-1]["messages"] == orig_msgs_snapshot
    assert captured_calls[-1]["tools"] == orig_tools_snapshot

    c_openai = LiteLLMClient("openai/gpt-4o-mini", prompt_cache="auto")
    c_openai.generate(base_msgs, tools=base_tools)
    assert captured_calls[-1]["messages"] == orig_msgs_snapshot
    assert captured_calls[-1]["tools"] == orig_tools_snapshot

    # 4. prompt_cache="auto" on anthropic/* injects ephemeral cache_control on last system + last tool
    c_auto = LiteLLMClient("anthropic/claude-haiku-4-5", prompt_cache="auto")
    c_auto.generate(base_msgs, tools=base_tools)
    sent_msgs = captured_calls[-1]["messages"]
    sent_tools = captured_calls[-1]["tools"]
    assert sent_msgs[0] == {"role": "system", "content": "First system block."}
    assert sent_msgs[1] == {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "Last static system block.",
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }
    assert sent_msgs[2] == {"role": "user", "content": "Run task 1."}
    assert "cache_control" not in sent_tools[0]
    assert sent_tools[1]["cache_control"] == {"type": "ephemeral"}
    # Caller inputs must NEVER be mutated
    assert base_msgs == orig_msgs_snapshot
    assert base_tools == orig_tools_snapshot

    # 5. prompt_cache="anthropic" also supports list-based system content blocks without overwriting existing cache_control
    list_msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "Part A"},
                {"type": "text", "text": "Part B"},
            ],
        },
        {"role": "user", "content": "Hello"},
    ]
    list_snapshot = copy.deepcopy(list_msgs)
    c_anth = LiteLLMClient("custom/proxy-claude", prompt_cache="anthropic")
    c_anth.generate(list_msgs)
    sent_list = captured_calls[-1]["messages"]
    assert "cache_control" not in sent_list[0]["content"][0]
    assert sent_list[0]["content"][1]["cache_control"] == {"type": "ephemeral"}
    assert list_msgs == list_snapshot


def test_cache_aware_estimate_run_cost_and_spend_tracker_actual_usage(
    monkeypatch, tmp_path
) -> None:
    import prompt_prism.agent.runner as runner_mod
    from prompt_prism.agent.runner import prompt_cache_scope

    camp = _make_campaign(
        model_id="anthropic/claude-haiku-4-5",
        decoding_config={"temperature": 0.0, "max_tokens": 256},
        max_spend_usd=5.0,
    )
    spec_sha_before = camp.spec_sha256()
    arms = [
        ReplayArm(arm_id="arm_0", levels={"F1": 0}),
        ReplayArm(arm_id="arm_1", levels={"F1": 1}),
    ]
    # Fixed-length prompts across all 10 checkpoints so analytical math is exact
    checkpoints = [
        _make_checkpoint(i, messages=[{"role": "user", "content": f"Perform task {i:02d}."}])
        for i in range(10)
    ]

    # 1. Parameter validation
    for bad_hit in (-0.01, 0.96, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="expected_prefix_cache_hit_rate"):
            estimate_run_cost(
                camp,
                arms,
                checkpoints,
                arm_payload_builder=_simple_builder,
                expected_prefix_cache_hit_rate=bad_hit,  # type: ignore[arg-type]
            )
    for bad_disc in (-0.05, 1.05, float("nan"), True):
        with pytest.raises(ValueError, match="prefix_cache_read_discount"):
            estimate_run_cost(
                camp,
                arms,
                checkpoints,
                arm_payload_builder=_simple_builder,
                prefix_cache_read_discount=bad_disc,  # type: ignore[arg-type]
            )

    # 2. Default expected_prefix_cache_hit_rate=0.0 is bit-identical to explicit 0.0
    est_default = estimate_run_cost(
        camp,
        arms,
        checkpoints,
        arm_payload_builder=_simple_builder,
        pricing_override=(1.0, 5.0),
    )
    est_zero = estimate_run_cost(
        camp,
        arms,
        checkpoints,
        arm_payload_builder=_simple_builder,
        pricing_override=(1.0, 5.0),
        expected_prefix_cache_hit_rate=0.0,
    )
    assert est_default == est_zero

    # 3. Exact cache-aware math: 1st call per arm = 1.25x create, remaining 9 calls per arm = (1 - 0.90)x read
    est_cached = estimate_run_cost(
        camp,
        arms,
        checkpoints,
        arm_payload_builder=_simple_builder,
        pricing_override=(1.0, 5.0),
        expected_prefix_cache_hit_rate=0.80,
        prefix_cache_read_discount=0.90,
    )
    assert est_cached.est_input_tokens == est_default.est_input_tokens
    assert est_cached.est_output_tokens == est_default.est_output_tokens
    per_cell_in = est_default.est_input_tokens / 20.0
    # Each of the 2 arms: 1 * (0.20 + 1.25*0.80) + 9 * (0.20 + 0.10*0.80) = 1.20 + 2.52 = 3.72
    expected_billable_in = 2 * per_cell_in * (1.20 + 9 * 0.28)
    expected_high = round((expected_billable_in * 1.0 + 20 * 256 * 5.0) / 1_000_000.0, 6)
    expected_mid = round((expected_billable_in * 1.0 + 20 * 256 * 5.0) / 1_000_000.0, 6)
    expected_low = round((expected_billable_in * 1.0 + 20 * 64 * 5.0) / 1_000_000.0, 6)
    assert est_cached.est_usd_low == pytest.approx(expected_low, abs=1e-6)
    assert est_cached.est_usd == pytest.approx(expected_mid, abs=1e-6)
    assert est_cached.est_usd_high == pytest.approx(expected_high, abs=1e-6)
    assert est_cached.est_usd_high < est_default.est_usd_high

    # 4. Single-checkpoint arm pays 1.25x creation surcharge with 0 reads (> uncached baseline)
    est_single_uncached = estimate_run_cost(
        camp,
        [arms[0]],
        [checkpoints[0]],
        arm_payload_builder=_simple_builder,
        pricing_override=(1.0, 0.0),
    )
    est_single_cached = estimate_run_cost(
        camp,
        [arms[0]],
        [checkpoints[0]],
        arm_payload_builder=_simple_builder,
        pricing_override=(1.0, 0.0),
        expected_prefix_cache_hit_rate=0.80,
    )
    assert est_single_cached.est_usd > est_single_uncached.est_usd

    # 5. prompt_cache_scope("auto") activates cache-aware estimates for Anthropic and skips Gemini
    with prompt_cache_scope("auto"):
        est_scope_anth = estimate_run_cost(
            camp,
            arms,
            checkpoints,
            arm_payload_builder=_simple_builder,
            pricing_override=(1.0, 5.0),
        )
    assert est_scope_anth == est_cached

    gem_camp = _make_campaign(
        model_id="gemini/gemini-2.5-flash",
        decoding_config={"temperature": 0.0, "max_tokens": 256},
    )
    est_gem_off = estimate_run_cost(
        gem_camp, arms, checkpoints, arm_payload_builder=_simple_builder
    )
    with prompt_cache_scope("auto"):
        est_gem_auto = estimate_run_cost(
            gem_camp, arms, checkpoints, arm_payload_builder=_simple_builder
        )
    assert est_gem_auto == est_gem_off

    # 6. run_replay_matrix forwards prompt_cache to default LiteLLMClient and SpendTracker charges actual cache usage
    constructed: list[dict[str, Any]] = []

    class _StubCachedLiteLLM(LLMClient):
        def __init__(self, **kwargs: Any) -> None:
            constructed.append(dict(kwargs))
            self.prompt_cache = kwargs.get("prompt_cache", "off")

        def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
            # 1000 prompt_tokens = 200 uncached + 800 cache_read -> effective 280 input tokens at $1/1M = $0.00028
            return LLMResponse(
                content="ok",
                token_usage={
                    "prompt_tokens": 1000,
                    "cache_read_tokens": 800,
                    "cache_creation_tokens": 0,
                    "completion_tokens": 0,
                },
            )

    monkeypatch.setattr(runner_mod, "LiteLLMClient", _StubCachedLiteLLM)
    tracker = SpendTracker(budget_usd=0.0005)
    with pytest.raises(AgentHarnessError) as exc_budget:
        run_replay_matrix(
            camp,
            [arms[0]],
            checkpoints[:3],
            cache_path=tmp_path / "cached_budget.db",
            arm_payload_builder=_simple_builder,
            pricing_override=(1.0, 0.0),
            spend_tracker=tracker,
            prompt_cache="anthropic",
            enforce_cost_gate=True,
        )
    # 2 cells * $0.00028 = $0.00056 >= $0.0005 -> SpendTracker aborts before cell 3!
    assert exc_budget.value.code == ErrorCode.COST_LIMIT_EXCEEDED
    assert constructed[-1]["prompt_cache"] == "anthropic"
    assert tracker.charged_cells == 2
    assert tracker.spent_usd == pytest.approx(0.00056, abs=1e-6)
    assert camp.spec_sha256() == spec_sha_before
