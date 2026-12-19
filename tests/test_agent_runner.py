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
    ReplayArm,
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
    from prompt_prism.agent.runner import _resolve_pricing

    assert _resolve_pricing("gemini/gemini-3.5-flash-lite", None) == (0.30, 2.50)
    assert _resolve_pricing("gemini/gemini-3.1-flash-lite", None) == (0.25, 1.50)
    assert _resolve_pricing("gemini/gemini-3.8-flash", None) == (0.75, 3.75)
