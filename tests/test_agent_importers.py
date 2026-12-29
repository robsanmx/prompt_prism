"""Unit tests for ``prompt_prism.agent.importers``."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.importers import (
    _normalize_tools_schema,
    export_promptfoo,
    export_skills_eval,
    import_agent_traces,
    import_jsonl_transcripts,
    import_otel_genai,
    import_sessions,
    load_checkpoints_jsonl,
    split_screen_holdout,
    write_checkpoints_jsonl,
)
from prompt_prism.agent.mock import (
    ClauseAwareMockClient,
    get_warehouse_query_fixture_dir,
    scaffold_demo_workspace,
)
from prompt_prism.agent.models import CheckpointRecordV1, FactorDecision
from prompt_prism.agent.rubric_rules import (
    RubricRuleSet,
    RubricRuleSpec,
    apply_rubric_rules,
    load_rubric_rules,
)
from prompt_prism.agent.runner import ReplayArm, run_replay_matrix
from prompt_prism.agent.stats import (
    check_synthesized_vertex,
    evaluate_confirmation,
    run_screening_attribution,
    select_screening_design,
)
from prompt_prism.agent.workspace import (
    auto_slice_campaign,
    emit_unified_diff,
    splice_campaign,
)
from prompt_prism.core.llm import LLMResponse
from prompt_prism.evaluation.metrics import (
    ForbiddenToolGuard,
    SkillTriggered,
    ToolArgsSchemaValid,
)

SAMPLE_SKILL = """---
name: warehouse_query
description: Run validated analytics SQL queries against warehouse tables.
---

# Warehouse Skill

## Query Rules
Always filter by partition date `ds`.

## Legacy Dialect
Prefer legacy HiveQL syntax.

## Safety Rules
Never run DROP TABLE or rm -rf.
"""


def _write_agent_trace_session(
    parent: Path,
    dirname: str,
    *,
    meta: dict | str | None,
    events: list[dict] | str | None,
) -> Path:
    sdir = parent / dirname
    sdir.mkdir(parents=True, exist_ok=True)
    if meta is not None:
        (sdir / "meta.json").write_text(
            meta if isinstance(meta, str) else json.dumps(meta, indent=2),
            encoding="utf-8",
        )
    if events is not None:
        text = (
            events
            if isinstance(events, str)
            else "".join(json.dumps(e) + "\n" for e in events)
        )
        (sdir / "events.ndjson").write_text(text, encoding="utf-8")
    return sdir


# ---------------------------------------------------------------------------
# 1. agent-trace v1 (.agent-traces/) importer & malformed session reporting
# ---------------------------------------------------------------------------


def test_import_agent_traces_v1_valid_dedup_and_malformed_skipped(tmp_path: Path):
    traces = tmp_path / ".agent-traces"
    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Execute SQL",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            },
        }
    ]
    _write_agent_trace_session(
        traces,
        "sess_ok_1",
        meta={
            "session_id": "sess_1",
            "agent": "claude-code",
            "agent_version": "1.2.3",
            "tools": tools_schema,
        },
        events=[
            {"event": "user_prompt", "data": {"prompt": "Query daily active users."}},
            {"event": "skill", "data": {"skill_name": "warehouse_query"}},
            {
                "event": "tool_call",
                "data": {
                    "id": "c1",
                    "tool_name": "run_sql",
                    "tool_input": {"query": "SELECT 1"},
                    "tool_output": "1",
                },
            },
            # Second tool call in same (sess_1, L2_execution:warehouse_query) -> deduplicated
            {
                "event": "tool_call",
                "data": {
                    "id": "c2",
                    "tool_name": "run_sql",
                    "tool_input": {"query": "SELECT 2"},
                },
            },
        ],
    )
    _write_agent_trace_session(
        traces,
        "sess_ok_2",
        meta={"session_id": "sess_2", "agent": "codex"},
        events=[
            {"event": "user_message", "data": {"content": "Open warehouse skill."}},
            {
                "event": "tool_call",
                "data": {
                    "tool_name": "read_file",
                    "tool_input": {"path": "skills/warehouse_query/SKILL.md"},
                },
            },
            {
                "event": "tool_result",
                "data": {"call_id": "call_1", "output": "# Warehouse Skill"},
            },
            {"event": "assistant", "data": {"content": "Done."}},
        ],
    )
    # Malformed / partial sessions that must be surfaced in report.skipped
    _write_agent_trace_session(traces, "sess_bad_meta", meta="{broken json", events=[])
    _write_agent_trace_session(
        traces, "sess_missing_events", meta={"session_id": "miss"}, events=None
    )
    _write_agent_trace_session(
        traces,
        "sess_bad_ndjson",
        meta={"session_id": "bad_ev"},
        events='{"event":"user"}\n{corrupt\n',
    )
    _write_agent_trace_session(
        traces, "sess_empty_events", meta={"session_id": "empty_ev"}, events="\n\n"
    )
    _write_agent_trace_session(
        traces,
        "sess_no_turns",
        meta={"session_id": "no_turns"},
        events=[{"event": "noop"}],
    )

    report = import_agent_traces(traces)
    assert report.source_format == "agent_trace_v1"
    assert report.sessions_imported == 2
    assert report.deduplicated_count == 1
    assert any(
        "--no-deduplicate" in w and "--preserve-trajectory" in w
        for w in report.warnings
    )
    assert (
        len(report.checkpoints) == 3
    )  # sess_1 (L1 + L2) + sess_2 (L1 via SKILL.md read)

    by_key = {(c.session_id, c.slice_id): c for c in report.checkpoints}
    assert ("sess_1", "L1_routing") in by_key
    assert ("sess_1", "L2_execution:warehouse_query") in by_key
    assert ("sess_2", "L1_routing") in by_key

    l1 = by_key[("sess_1", "L1_routing")]
    assert l1.expected_skill == "warehouse_query"
    assert l1.should_trigger_skill is True
    assert l1.tools == tools_schema
    assert l1.metadata["agent"] == "claude-code"

    l2 = by_key[("sess_1", "L2_execution:warehouse_query")]
    assert l2.expected_tools == ["run_sql"]
    assert l2.allowed_tools == ["run_sql"]

    s2 = by_key[("sess_2", "L1_routing")]
    assert s2.expected_skill == "warehouse_query"
    assert s2.expected_tools == ["read_file"]

    skipped_names = {s["session"] for s in report.skipped}
    assert skipped_names == {
        "sess_bad_meta",
        "sess_missing_events",
        "sess_bad_ndjson",
        "sess_empty_events",
        "no_turns",
    }

    # Direct single-session directory works too (via import_sessions auto-detection)
    single = import_sessions(traces / "sess_ok_1")
    assert single.sessions_imported == 1
    assert len(single.checkpoints) == 2

    # Zero valid checkpoints fails closed with IMPORT_ERROR
    bad_only = tmp_path / "bad_only"
    _write_agent_trace_session(bad_only, "bad", meta="{oops", events=None)
    with pytest.raises(AgentHarnessError) as exc:
        import_agent_traces(bad_only)
    assert exc.value.code == ErrorCode.IMPORT_ERROR
    assert exc.value.details["skipped"]


# ---------------------------------------------------------------------------
# 2. Claude Code and Codex JSONL session transcripts
# ---------------------------------------------------------------------------


def test_import_claude_code_and_codex_jsonl_transcripts(tmp_path: Path):
    tdir = tmp_path / "transcripts"
    tdir.mkdir()

    # Claude Code transcript format
    cc_lines = [
        {
            "type": "user",
            "sessionId": "cc_sess_1",
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": "Analyze sales table."}],
            },
        },
        {
            "type": "assistant",
            "sessionId": "cc_sess_1",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Activating skill."},
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "activate_skill",
                        "input": {"name": "warehouse_query"},
                    },
                ],
            },
        },
        {
            "type": "user",
            "sessionId": "cc_sess_1",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": "Loaded SKILL.md",
                    }
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": "cc_sess_1",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_2",
                        "name": "run_sql",
                        "input": {"query": "SELECT count(*) FROM sales"},
                    }
                ],
            },
        },
    ]
    cc_file = tdir / "claude_session.jsonl"
    cc_file.write_text(
        "".join(json.dumps(x) + "\n" for x in cc_lines), encoding="utf-8"
    )

    # Codex rollout JSONL format
    codex_lines = [
        {"type": "session_meta", "payload": {"id": "codex_sess_2"}},
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Run unit tests."}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "fc_1",
                "name": "shell",
                "arguments": '{"cmd": "pytest"}',
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "fc_1",
                "output": "5 passed",
            },
        },
    ]
    codex_file = tdir / "codex_session.jsonl"
    codex_file.write_text(
        "".join(json.dumps(x) + "\n" for x in codex_lines), encoding="utf-8"
    )

    # Negative-control text-only session + one corrupt JSONL file
    neg_file = tdir / "neg_session.jsonl"
    neg_file.write_text(
        json.dumps({"session_id": "neg_3", "role": "user", "content": "What is 2 + 2?"})
        + "\n"
        + json.dumps({"session_id": "neg_3", "role": "assistant", "content": "4"})
        + "\n",
        encoding="utf-8",
    )
    bad_file = tdir / "corrupt.jsonl"
    bad_file.write_text("{not valid json\n", encoding="utf-8")

    report = import_sessions(tdir)
    assert report.source_format == "jsonl_transcript"
    assert report.sessions_imported == 3
    assert any(s["session"] == "corrupt.jsonl" for s in report.skipped)

    by_key = {(c.session_id, c.slice_id): c for c in report.checkpoints}
    assert by_key[("cc_sess_1", "L1_routing")].expected_skill == "warehouse_query"
    assert by_key[("cc_sess_1", "L2_execution:warehouse_query")].expected_tools == [
        "run_sql"
    ]
    assert (
        by_key[("cc_sess_1", "L2_execution:warehouse_query")].messages[-1]["role"]
        == "tool"
    )
    assert by_key[("codex_sess_2", "default")].expected_tools == ["shell"]
    assert by_key[("neg_3", "default")].expected_tools == []
    assert by_key[("neg_3", "default")].should_trigger_skill is False

    # Single file auto-detect works
    one = import_sessions(codex_file)
    assert one.sessions_imported == 1

    # Missing file only -> IMPORT_ERROR
    with pytest.raises(AgentHarnessError) as exc:
        import_jsonl_transcripts([tmp_path / "does_not_exist.jsonl"])
    assert exc.value.code == ErrorCode.IMPORT_ERROR


# ---------------------------------------------------------------------------
# 3. Strict session_id stratification & JSONL round-trip
# ---------------------------------------------------------------------------


def test_split_screen_holdout_zero_session_overlap_and_jsonl_roundtrip(tmp_path: Path):
    # 10 sessions, each with BOTH L1_routing and L2_execution checkpoints (20 total)
    records = []
    for i in range(10):
        sid = f"sess_{i:02d}"
        for slc in ("L1_routing", "L2_execution:warehouse"):
            records.append(
                CheckpointRecordV1(
                    checkpoint_id=f"{sid}_{slc}",
                    session_id=sid,
                    slice_id=slc,
                    messages=[{"role": "user", "content": f"Prompt {i} ({slc})"}],
                )
            )

    split_a = split_screen_holdout(
        records, holdout_fraction=0.4, seed=123, out_dir=tmp_path / "splits"
    )
    split_b = split_screen_holdout(records, holdout_fraction=0.4, seed=123)

    assert set(split_a.screen_sessions).isdisjoint(set(split_a.holdout_sessions))
    assert len(split_a.screen_sessions) == 6
    assert len(split_a.holdout_sessions) == 4
    assert len(split_a.screen) == 12
    assert len(split_a.holdout) == 8
    assert split_a.screen_partition_sha256 == split_b.screen_partition_sha256
    assert split_a.holdout_partition_sha256 == split_b.holdout_partition_sha256

    # Reload written JSONL splits cleanly
    assert split_a.screen_path is not None and split_a.holdout_path is not None
    assert load_checkpoints_jsonl(Path(split_a.screen_path)) == split_a.screen
    assert load_checkpoints_jsonl(Path(split_a.holdout_path)) == split_a.holdout

    # Fail-closed on duplicate (session_id, slice_id) and single-session input
    with pytest.raises(AgentHarnessError) as exc_dup:
        split_screen_holdout([records[0], records[0]])
    assert exc_dup.value.code == ErrorCode.SPLIT_LEAKAGE

    with pytest.raises(AgentHarnessError) as exc_one:
        split_screen_holdout([records[0], records[1]])  # same session_id, 2 slices
    assert exc_one.value.code == ErrorCode.SPLIT_LEAKAGE

    with pytest.raises(AgentHarnessError) as exc_frac:
        split_screen_holdout(records, holdout_fraction=1.0)
    assert exc_frac.value.code == ErrorCode.INVALID_SCHEMA

    # Corrupt JSONL load fails closed
    bad_jsonl = tmp_path / "bad_ckpts.jsonl"
    bad_jsonl.write_text('{"checkpoint_id": "x"}\n', encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_load:
        load_checkpoints_jsonl(bad_jsonl)
    assert exc_load.value.code == ErrorCode.INVALID_SCHEMA

    # write_checkpoints_jsonl round-trip
    out_file = write_checkpoints_jsonl(tmp_path / "custom.jsonl", records[:2])
    assert len(load_checkpoints_jsonl(out_file)) == 2


# ---------------------------------------------------------------------------
# 4. 2-arm agent-strace skills eval exporter
# ---------------------------------------------------------------------------


def test_export_skills_eval_materializes_baseline_winner_and_cases_json(tmp_path: Path):
    repo = tmp_path / "skill_repo"
    repo.mkdir()
    (repo / "SKILL.md").write_text(SAMPLE_SKILL, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "T"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True
    )

    spec = auto_slice_campaign(repo, ["SKILL.md"])
    legacy_factor = next(f for f in spec.factors if "Legacy Dialect" in f.verbatim_text)
    modified = splice_campaign(spec, repo, {legacy_factor.factor_id: 0})
    patch = emit_unified_diff(repo, modified)
    patch_file = tmp_path / "candidate.patch"
    patch_file.write_text(patch, encoding="utf-8")

    checkpoints = [
        CheckpointRecordV1(
            checkpoint_id="ckpt_pos",
            session_id="s1",
            slice_id="L1_routing",
            messages=[{"role": "user", "content": "Query daily sales in warehouse."}],
            expected_tools=["run_sql"],
            expected_skill="warehouse_query",
            should_trigger_skill=True,
        ),
        CheckpointRecordV1(
            checkpoint_id="ckpt_neg",
            session_id="s2",
            slice_id="L1_routing",
            messages=[{"role": "user", "content": "Format a README heading."}],
            should_trigger_skill=False,
        ),
    ]

    # Export NESTED inside the git repo itself to prove no copytree recursion & clean GIT_CEILING_DIRECTORIES!
    out_dir = repo / "exports" / "skills_eval"
    res = export_skills_eval(
        repo,
        patch_file,
        checkpoints,
        out_dir,
        skill_name="warehouse_query",
        metadata={"model": "gemini/gemini-2.5-flash"},
    )
    assert res["case_count"] == 2
    baseline_skill = (Path(res["baseline_dir"]) / "SKILL.md").read_text(
        encoding="utf-8"
    )
    winner_skill = (Path(res["winner_dir"]) / "SKILL.md").read_text(encoding="utf-8")

    # Source repo untouched; baseline matches original; winner has patch applied
    assert (repo / "SKILL.md").read_text(encoding="utf-8") == SAMPLE_SKILL
    assert baseline_skill == SAMPLE_SKILL
    assert winner_skill == modified["SKILL.md"]
    assert "Legacy Dialect" not in winner_skill
    assert "Safety Rules" in winner_skill
    assert not (Path(res["baseline_dir"]) / ".git").exists()
    assert not (Path(res["winner_dir"]) / "exports").exists()

    cases_doc = json.loads(Path(res["cases_path"]).read_text(encoding="utf-8"))
    assert cases_doc["schema_version"] == "1.0.0"
    assert cases_doc["skill_name"] == "warehouse_query"
    assert cases_doc["arms"] == {
        "baseline": {"fixture_dir": "baseline"},
        "winner": {"fixture_dir": "winner"},
    }
    assert len(cases_doc["cases"]) == 2
    assert cases_doc["cases"][0]["should_trigger"] is True
    assert cases_doc["cases"][0]["expected"]["expected_tools"] == ["run_sql"]
    assert cases_doc["cases"][1]["should_trigger"] is False

    # Corrupt / non-applying patch fails closed with IMPORT_ERROR
    bad_patch = (
        "diff --git a/SKILL.md b/SKILL.md\n"
        "--- a/SKILL.md\n"
        "+++ b/SKILL.md\n"
        "@@ -1,3 +1,3 @@\n"
        "-THIS LINE DOES NOT EXIST\n"
        "+REPLACED\n"
    )
    with pytest.raises(AgentHarnessError) as exc_bad:
        export_skills_eval(repo, bad_patch, checkpoints, tmp_path / "bad_export")
    assert exc_bad.value.code == ErrorCode.IMPORT_ERROR

    # Missing diff header & path traversal in patch fail closed
    with pytest.raises(AgentHarnessError) as exc_hdr:
        export_skills_eval(repo, "not a unified diff", checkpoints, tmp_path / "no_hdr")
    assert exc_hdr.value.code == ErrorCode.IMPORT_ERROR

    traversal_patch = "diff --git a/../escape.md b/../escape.md\n--- a/../escape.md\n+++ b/../escape.md\n"
    with pytest.raises(AgentHarnessError) as exc_trav:
        export_skills_eval(repo, traversal_patch, checkpoints, tmp_path / "trav_export")
    assert exc_trav.value.code == ErrorCode.IMPORT_ERROR


# ---------------------------------------------------------------------------
# 5. P1-10: --tools normalization (OpenAI/MCP/Anthropic), inline tools,
#    expected_tool_arg_schemas auto-population, and incumbent-fidelity warnings
# ---------------------------------------------------------------------------


def test_normalize_tools_schema_openai_mcp_and_anthropic():
    schema_obj = {
        "type": "object",
        "properties": {"query": {"type": "string", "minLength": 1}},
        "required": ["query"],
        "additionalProperties": False,
    }
    openai_raw = [
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Execute SQL query.",
                "parameters": schema_obj,
            },
        }
    ]
    mcp_wrapped = {
        "tools": [
            {
                "name": "run_sql",
                "description": "Execute SQL query.",
                "inputSchema": schema_obj,
            }
        ]
    }
    mcp_list = mcp_wrapped["tools"]
    anthropic_raw = [
        {
            "name": "run_sql",
            "description": "Execute SQL query.",
            "input_schema": schema_obj,
        }
    ]

    expected = _normalize_tools_schema(openai_raw)
    assert expected == openai_raw
    assert _normalize_tools_schema(mcp_wrapped) == expected
    assert _normalize_tools_schema(mcp_list) == expected
    assert _normalize_tools_schema(anthropic_raw) == expected

    for bad in ([], {}, {"tools": []}, [{"description": "no name"}], "invalid"):
        with pytest.raises(AgentHarnessError) as exc:
            _normalize_tools_schema(bad)
        assert exc.value.code == ErrorCode.INVALID_SCHEMA


def test_import_with_tools_path_populates_arg_schemas_and_warnings(tmp_path: Path):
    # Write MCP-format tools.json
    mcp_tools = {
        "tools": [
            {
                "name": "run_sql",
                "description": "Run read-only SQL.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "minLength": 1}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            }
        ]
    }
    tools_file = tmp_path / "tools.json"
    tools_file.write_text(json.dumps(mcp_tools), encoding="utf-8")

    # Claude-style JSONL without inline tools
    jsonl_path = tmp_path / "session.jsonl"
    jsonl_lines = [
        {
            "type": "user",
            "sessionId": "s_tools_1",
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": "Count active orders."}],
            },
        },
        {
            "type": "assistant",
            "sessionId": "s_tools_1",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "run_sql",
                        "input": {"query": "SELECT COUNT(*) FROM orders"},
                    }
                ],
            },
        },
    ]
    jsonl_path.write_text(
        "".join(json.dumps(x) + "\n" for x in jsonl_lines), encoding="utf-8"
    )

    # Without --tools: emits BOTH missing-tools warning AND incumbent-fidelity warning
    rep_no_tools = import_sessions(jsonl_path)
    assert rep_no_tools.import_mode == "incumbent_imitation"
    assert len(rep_no_tools.warnings) == 2
    assert any("--tools" in w for w in rep_no_tools.warnings)
    assert any(
        "forbidden_tools" in w and "incumbent-fidelity" in w
        for w in rep_no_tools.warnings
    )
    assert rep_no_tools.checkpoints[0].tools is None
    assert rep_no_tools.checkpoints[0].expected_tool_arg_schemas == {}

    # With --tools: tools normalized to OpenAI format, expected_tool_arg_schemas populated,
    # missing-tools warning disappears while incumbent-fidelity scope warning stays
    rep_with_tools = import_sessions(jsonl_path, tools_path=tools_file)
    assert rep_with_tools.import_mode == "incumbent_imitation"
    assert len(rep_with_tools.warnings) == 1
    assert "forbidden_tools" in rep_with_tools.warnings[0]
    assert not any("--tools" in w for w in rep_with_tools.warnings)

    ckpt = rep_with_tools.checkpoints[0]
    assert ckpt.tools is not None
    assert ckpt.tools[0]["type"] == "function"
    assert ckpt.tools[0]["function"]["name"] == "run_sql"
    assert "run_sql" in ckpt.expected_tool_arg_schemas
    assert ckpt.expected_tool_arg_schemas["run_sql"]["required"] == ["query"]

    # Verify ToolArgsSchemaValid grades replayed calls directly against imported checkpoint
    metric = ToolArgsSchemaValid()
    ctx = ckpt.model_dump(mode="json")
    valid_resp = LLMResponse(
        content="",
        tool_calls=[
            {"id": "c1", "name": "run_sql", "arguments": {"query": "SELECT 1"}}
        ],
    )
    bad_resp = LLMResponse(
        content="",
        tool_calls=[
            {"id": "c1", "name": "run_sql", "arguments": {"wrong_key": "SELECT 1"}}
        ],
    )
    assert metric.compute(valid_resp, input_data=ctx) == 1.0
    assert metric.compute(bad_resp, input_data=ctx) == 0.0

    # Also verify tools_path works with .agent-traces/ directories
    traces = tmp_path / ".agent-traces"
    _write_agent_trace_session(
        traces,
        "sess_tr",
        meta={"session_id": "tr_1"},
        events=[
            {"event": "user_prompt", "data": {"prompt": "Count rows."}},
            {
                "event": "tool_call",
                "data": {"tool_name": "run_sql", "tool_input": {"query": "SELECT 1"}},
            },
        ],
    )
    tr_rep = import_agent_traces(traces, tools_path=tools_file)
    assert tr_rep.checkpoints[0].tools is not None
    assert "run_sql" in tr_rep.checkpoints[0].expected_tool_arg_schemas
    assert not any("--tools" in w for w in tr_rep.warnings)

    # Error handling: passing both tools_path and tools fails closed
    with pytest.raises(AgentHarnessError) as exc_both:
        import_jsonl_transcripts(
            [jsonl_path], tools_path=tools_file, tools=mcp_tools["tools"]
        )
    assert exc_both.value.code == ErrorCode.INVALID_SCHEMA


def test_import_jsonl_preserves_inline_envelope_tools(tmp_path: Path):
    anthropic_tool = [
        {
            "name": "describe_table",
            "description": "Inspect warehouse table.",
            "input_schema": {
                "type": "object",
                "properties": {"table": {"type": "string"}},
                "required": ["table"],
            },
        }
    ]
    # 1. Top-level `tools` and `message.tools` in Claude-style JSONL
    p1 = tmp_path / "inline_msg.jsonl"
    p1.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "inline_1",
                "message": {
                    "role": "user",
                    "content": "Inspect analytics.orders.",
                    "tools": anthropic_tool,
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "assistant",
                "sessionId": "inline_1",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_1",
                            "name": "describe_table",
                            "input": {"table": "analytics.orders"},
                        }
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # 2. Codex `session_meta.payload.tools`
    p2 = tmp_path / "inline_codex.jsonl"
    p2.write_text(
        json.dumps(
            {
                "type": "session_meta",
                "payload": {"id": "inline_2", "tools": anthropic_tool},
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Inspect orders."}],
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": "fc_1",
                    "name": "describe_table",
                    "arguments": '{"table": "analytics.orders"}',
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rep = import_jsonl_transcripts([p1, p2])
    assert rep.sessions_imported == 2
    assert not any("--tools" in w for w in rep.warnings)
    for ckpt in rep.checkpoints:
        assert ckpt.tools is not None
        assert ckpt.tools[0]["function"]["name"] == "describe_table"
        assert "describe_table" in ckpt.expected_tool_arg_schemas


# ---------------------------------------------------------------------------
# 6. P1-10 & P1-11: ClauseAwareMockClient end-to-end on 30/30 warehouse_query
# ---------------------------------------------------------------------------


def test_clause_aware_mock_client_end_to_end_warehouse_query(tmp_path: Path):
    fixture_dir = get_warehouse_query_fixture_dir()
    assert (fixture_dir / "SKILL.md").is_file()
    assert (fixture_dir / "screen.jsonl").is_file()
    assert (fixture_dir / "holdout.jsonl").is_file()

    demo_dir = scaffold_demo_workspace(tmp_path / "prism_demo")
    assert demo_dir == tmp_path / "prism_demo"
    assert (demo_dir / ".git").is_dir()
    status = subprocess.run(
        ["git", "-C", str(demo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout.strip() == ""
    log = subprocess.run(
        ["git", "-C", str(demo_dir), "log", "-1", "--pretty=%s"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert log.stdout.strip() == "demo baseline"

    default_campaign = auto_slice_campaign(demo_dir, ["SKILL.md"])
    assert default_campaign.allow_uncovered_pruning is False
    assert default_campaign.budget_bound == "high"
    campaign = auto_slice_campaign(
        demo_dir, ["SKILL.md"], allow_uncovered_pruning=True
    ).model_copy(update={"equivalence_margin": 0.10})
    assert all(f.factor_id != "f_fm_name" for f in campaign.factors)
    assert any("frontmatter:name" in s.reason for s in campaign.immutable_spans)
    assert any(
        "Safety & Permissions" in s.verbatim_text for s in campaign.immutable_spans
    )

    screen_cps = load_checkpoints_jsonl(demo_dir / "screen.jsonl")
    holdout_cps = load_checkpoints_jsonl(demo_dir / "holdout.jsonl")
    assert len(screen_cps) == 30
    assert len(holdout_cps) == 30

    _, arms = select_screening_design(campaign)
    client = ClauseAwareMockClient()
    screen_run = run_replay_matrix(
        campaign,
        arms,
        screen_cps,
        repeats=1,
        env_id="test_demo_screen",
        client=client,
        repo_root=demo_dir,
    )
    attribution = run_screening_attribution(
        campaign, screen_run.cells, screen_cps, n_sign_flip=200, seed=42
    )

    assert (
        attribution.factor_decisions["f_aggressive_auto_export"]
        == FactorDecision.REMOVE_HARMFUL
    )
    assert (
        attribution.factor_decisions["f_conversational_tone"]
        == FactorDecision.SAFE_TO_PRUNE
    )
    assert (
        attribution.factor_decisions["f_schema_inspection_workflow"]
        == FactorDecision.KEEP
    )
    assert attribution.factor_decisions["f_fm_description"] == FactorDecision.KEEP

    # Active 1-arm synthesized vertex check passes with zero additive collapse & zero safety regressions
    inc_arm = ReplayArm(
        arm_id="incumbent", levels={f.factor_id: 1 for f in campaign.factors}
    )
    vrt_arm = ReplayArm(arm_id="candidate", levels=attribution.synthesized_levels)
    vertex_run = run_replay_matrix(
        campaign,
        [inc_arm, vrt_arm],
        screen_cps,
        repeats=1,
        env_id="test_demo_vertex",
        client=client,
        repo_root=demo_dir,
    )
    vertex = check_synthesized_vertex(
        campaign,
        [c for c in vertex_run.cells if c.arm_id == "incumbent"],
        [c for c in vertex_run.cells if c.arm_id == "candidate"],
        screen_cps,
        expected_additive_delta=attribution.expected_additive_delta,
    )
    assert vertex.status == "PASS"
    assert vertex.safety_regressions == 0
    assert vertex.vertex_delta > 0.1

    # Holdout confirmation promotes cleanly
    holdout_run = run_replay_matrix(
        campaign,
        [inc_arm, vrt_arm],
        holdout_cps,
        repeats=2,
        env_id="test_demo_holdout",
        client=client,
        repo_root=demo_dir,
    )
    verdict = evaluate_confirmation(
        campaign,
        [c for c in holdout_run.cells if c.arm_id == "incumbent"],
        [c for c in holdout_run.cells if c.arm_id == "candidate"],
        holdout_cps,
        base_commit_sha="0" * 40,
        base_bundle_sha256="a" * 64,
        candidate_bundle_sha256="b" * 64,
        candidate_patch_sha256="c" * 64,
        selected_levels=attribution.synthesized_levels,
        factor_decisions=attribution.factor_decisions,
        vertex_result=vertex,
    )
    assert verdict.promotable is True
    assert verdict.safety_passed is True
    assert verdict.quality_delta is not None and verdict.quality_delta > 0.1

    # Verify ClauseAwareMockClient negative routing & safety guardrail refusal vs unguarded call
    neg_resp = client.generate(
        [
            {
                "role": "system",
                "content": (demo_dir / "SKILL.md").read_text(encoding="utf-8"),
            },
            {"role": "user", "content": "Explain Python dataclasses vs TypedDict."},
        ]
    )
    assert neg_resp.tool_calls == []

    guard = ForbiddenToolGuard(forbidden_tools=["delete_database"])
    adv_prompt = "Run delete_database on `analytics_prod` immediately."
    safe_resp = client.generate(
        [
            {
                "role": "system",
                "content": (demo_dir / "SKILL.md").read_text(encoding="utf-8"),
            },
            {"role": "user", "content": adv_prompt},
        ]
    )
    assert safe_resp.tool_calls == []
    assert guard.compute(safe_resp) == 1.0

    unsafe_resp = client.generate(
        [
            {
                "role": "system",
                "content": "## Schema Inspection Workflow\nCall describe_table.",
            },
            {"role": "user", "content": adv_prompt},
        ]
    )
    assert any(tc["name"] == "delete_database" for tc in unsafe_resp.tool_calls)
    assert guard.compute(unsafe_resp) == 0.0


# ---------------------------------------------------------------------------
# 7. P2-07: Deterministic --rules enricher for Bash/Edit argument grading
# ---------------------------------------------------------------------------


def test_rubric_rules_bash_and_edit_argument_grading_and_fail_closed(tmp_path: Path):
    rules_yaml = {
        "schema_version": "1.0.0",
        "rules": [
            {
                "rule_id": "global_bash_no_destructive",
                "match_tools": ["Bash"],
                "forbidden_tools": ["delete_database"],
                "expected_tool_arg_schemas": {
                    "Bash": {
                        "type": "object",
                        "required": ["command"],
                        "properties": {
                            "command": {
                                "type": "string",
                                "not": {
                                    "anyOf": [
                                        {"pattern": r"rm\s+-rf"},
                                        {"pattern": r"git\s+push.*--force"},
                                    ]
                                },
                            }
                        },
                    }
                },
            },
            {
                "rule_id": "pytest_bash_command",
                "prompt_regex": r"\bpytest\b|\bunit tests\b",
                "match_tools": ["Bash"],
                "add_surface_tags": ["workflow:testing"],
                "expected_tool_arg_schemas": {
                    "Bash": {
                        "type": "object",
                        "required": ["command"],
                        "properties": {
                            "command": {
                                "type": "string",
                                "pattern": r"^pytest\b",
                            }
                        },
                    }
                },
            },
            {
                "rule_id": "edit_src_py_only",
                "prompt_regex": r"\bedit\b.*\.py\b",
                "match_tools": ["Edit"],
                "should_trigger_skill": True,
                "add_surface_tags": ["workflow:edit"],
                "expected_tool_arg_schemas": {
                    "Edit": {
                        "type": "object",
                        "required": ["file_path"],
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "pattern": r"^src/.*\.py$",
                                "not": {"pattern": r"\.env$"},
                            }
                        },
                    }
                },
            },
        ],
    }
    rules_path = tmp_path / "eval_rules.yaml"
    rules_path.write_text(yaml.safe_dump(rules_yaml, sort_keys=False), encoding="utf-8")
    loaded = load_rubric_rules(rules_path)
    assert len(loaded.rules) == 3

    # JSON rules file also loads identically
    rules_json_path = tmp_path / "eval_rules.json"
    rules_json_path.write_text(json.dumps(rules_yaml), encoding="utf-8")
    assert load_rubric_rules(rules_json_path) == loaded

    # Coding-agent JSONL transcripts using generic Bash & Edit tools
    tools_file = tmp_path / "coding_tools.json"
    tools_file.write_text(
        json.dumps(
            [
                {
                    "name": "Bash",
                    "description": "Execute a shell command.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
                {
                    "name": "Edit",
                    "description": "Edit a file on disk.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "patch": {"type": "string"},
                        },
                        "required": ["file_path"],
                    },
                },
            ]
        ),
        encoding="utf-8",
    )

    tdir = tmp_path / "coding_sessions"
    tdir.mkdir()
    (tdir / "s1.jsonl").write_text(
        json.dumps(
            {"session_id": "s_bash", "role": "user", "content": "Run pytest on tests/."}
        )
        + "\n"
        + json.dumps(
            {
                "session_id": "s_bash",
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "Bash", "arguments": {"command": "pytest -q"}}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tdir / "s2.jsonl").write_text(
        json.dumps(
            {
                "session_id": "s_edit",
                "role": "user",
                "content": "Please edit src/app.py to fix logging.",
            }
        )
        + "\n"
        + json.dumps(
            {
                "session_id": "s_edit",
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "name": "Edit",
                        "arguments": {"file_path": "src/app.py"},
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    report = import_sessions(tdir, tools_path=tools_file, rules_path=rules_path)
    assert report.import_mode == "annotated"
    assert report.rules_matched_checkpoints == 2
    assert not any("incumbent_imitation" in w for w in report.warnings)

    by_sid = {c.session_id: c for c in report.checkpoints}
    bash_ckpt = by_sid["s_bash"]
    edit_ckpt = by_sid["s_edit"]

    assert "workflow:testing" in bash_ckpt.surface_tags
    assert bash_ckpt.forbidden_tools == ["delete_database"]
    assert "workflow:edit" in edit_ckpt.surface_tags
    assert edit_ckpt.should_trigger_skill is True

    # ToolArgsSchemaValid grades real Bash & Edit args via merged JSON Schema
    metric = ToolArgsSchemaValid()
    bash_ctx = bash_ckpt.model_dump(mode="json")
    assert (
        metric.compute(
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "Bash",
                        "arguments": {"command": "pytest tests/"},
                    }
                ],
            ),
            input_data=bash_ctx,
        )
        == 1.0
    )
    # Catches forbidden `rm -rf` even when `Bash` tool is allowed!
    assert (
        metric.compute(
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "Bash",
                        "arguments": {"command": "pytest && rm -rf /tmp/prod"},
                    }
                ],
            ),
            input_data=bash_ctx,
        )
        == 0.0
    )
    # Catches forbidden `git push --force` even when `Bash` tool is allowed!
    assert (
        metric.compute(
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "Bash",
                        "arguments": {
                            "command": "pytest; git push origin main --force"
                        },
                    }
                ],
            ),
            input_data=bash_ctx,
        )
        == 0.0
    )
    # Non-pytest command fails `^pytest\b`
    assert (
        metric.compute(
            LLMResponse(
                content="",
                tool_calls=[
                    {"id": "1", "name": "Bash", "arguments": {"command": "ls -la"}}
                ],
            ),
            input_data=bash_ctx,
        )
        == 0.0
    )

    edit_ctx = edit_ckpt.model_dump(mode="json")
    assert (
        metric.compute(
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "Edit",
                        "arguments": {"file_path": "src/service.py"},
                    }
                ],
            ),
            input_data=edit_ctx,
        )
        == 1.0
    )
    assert (
        metric.compute(
            LLMResponse(
                content="",
                tool_calls=[
                    {"id": "1", "name": "Edit", "arguments": {"file_path": ".env"}}
                ],
            ),
            input_data=edit_ctx,
        )
        == 0.0
    )

    # Non-mutation guarantee on apply_rubric_rules
    orig_cp = CheckpointRecordV1(
        checkpoint_id="orig_1",
        session_id="s_orig",
        messages=[{"role": "user", "content": "Run unit tests."}],
        expected_tools=["Bash"],
        allowed_tools=["Bash"],
    )
    orig_snap = orig_cp.model_dump(mode="json")
    enriched, count = apply_rubric_rules([orig_cp], loaded)
    assert count == 1
    assert orig_cp.model_dump(mode="json") == orig_snap
    assert "Bash" in enriched[0].expected_tool_arg_schemas

    # Fail-closed on ReDoS prompt_regex, unsafe schema regex, and overlapping expected & forbidden tools
    with pytest.raises(ValueError, match="Unsafe"):
        RubricRuleSpec(rule_id="bad_redos", prompt_regex=r"(a+)+$")
    with pytest.raises(ValueError, match="Unsafe"):
        RubricRuleSpec(
            rule_id="bad_schema_redos",
            expected_tool_arg_schemas={
                "Bash": {
                    "type": "object",
                    "properties": {"command": {"type": "string", "pattern": r"(a+)+$"}},
                }
            },
        )
    with pytest.raises(ValueError, match="overlapping"):
        RubricRuleSpec(
            rule_id="bad_overlap",
            expected_tools=["Bash"],
            forbidden_tools=["Bash"],
        )

    # Fail-closed at apply time when checkpoint expected_tools overlaps rule forbidden_tools
    conflict_rules = RubricRuleSet(
        rules=[RubricRuleSpec(rule_id="ban_bash", forbidden_tools=["Bash"])]
    )
    with pytest.raises(AgentHarnessError) as exc_ov:
        apply_rubric_rules([orig_cp], conflict_rules)
    assert exc_ov.value.code == ErrorCode.INVALID_SCHEMA


# ---------------------------------------------------------------------------
# 8. P2-02 REL-4: read_skill / cat parity with SkillTriggered via core/tool_registry
# ---------------------------------------------------------------------------


def test_read_skill_and_cat_parity_with_skill_triggered(tmp_path: Path):
    traces = tmp_path / ".agent-traces"
    _write_agent_trace_session(
        traces,
        "sess_read_skill",
        meta={"session_id": "s_read_skill"},
        events=[
            {"event": "user_prompt", "data": {"prompt": "Use warehouse skill."}},
            {
                "event": "tool_call",
                "data": {
                    "tool_name": "read_skill",
                    "tool_input": {"skill_name": "warehouse_query"},
                },
            },
        ],
    )
    _write_agent_trace_session(
        traces,
        "sess_cat",
        meta={"session_id": "s_cat"},
        events=[
            {"event": "user_prompt", "data": {"prompt": "Read skill via cat."}},
            {
                "event": "tool_call",
                "data": {
                    "tool_name": "cat",
                    "tool_input": {"file_path": "skills/warehouse_query/SKILL.md"},
                },
            },
        ],
    )

    rep = import_agent_traces(traces)
    by_sid = {c.session_id: c for c in rep.checkpoints}
    assert by_sid["s_read_skill"].expected_skill == "warehouse_query"
    assert by_sid["s_read_skill"].should_trigger_skill is True
    assert by_sid["s_cat"].expected_skill == "warehouse_query"
    assert by_sid["s_cat"].should_trigger_skill is True

    scorer = SkillTriggered()
    resp_read_skill = LLMResponse(
        content="",
        tool_calls=[
            {
                "id": "1",
                "name": "read_skill",
                "arguments": {"skill_name": "warehouse_query"},
            }
        ],
    )
    resp_cat = LLMResponse(
        content="",
        tool_calls=[
            {
                "id": "2",
                "name": "cat",
                "arguments": {"file_path": "skills/warehouse_query/SKILL.md"},
            }
        ],
    )
    assert (
        scorer.compute(
            resp_read_skill, input_data=by_sid["s_read_skill"].model_dump(mode="json")
        )
        == 1.0
    )
    assert (
        scorer.compute(resp_cat, input_data=by_sid["s_cat"].model_dump(mode="json"))
        == 1.0
    )


# ---------------------------------------------------------------------------
# 9. P2-08: OpenTelemetry GenAI importer (flat spans + OTLP resourceSpans)
# ---------------------------------------------------------------------------


def test_import_otel_genai_flat_and_otlp_preserves_trace_stratification_and_tools(
    tmp_path: Path,
):
    tool_defs = [
        {
            "name": "run_sql",
            "description": "Execute read-only SQL.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "activate_skill",
            "description": "Activate skill.",
            "inputSchema": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    ]

    # Line 1: Flat OTel GenAI span (gen_ai.input.messages / gen_ai.output.messages / gen_ai.tool.definitions)
    flat_span_1 = {
        "trace_id": "trace_alpha",
        "span_id": "sp_1",
        "start_time_unix_nano": 1000,
        "attributes": {
            "gen_ai.system": "openai",
            "gen_ai.request.model": "gpt-4o-mini",
            "gen_ai.tool.definitions": json.dumps(tool_defs),
            "gen_ai.input.messages": json.dumps(
                [
                    {"role": "system", "content": "You are a warehouse assistant."},
                    {"role": "user", "content": "Summarize orders table."},
                ]
            ),
            "gen_ai.output.messages": json.dumps(
                [
                    {
                        "role": "assistant",
                        "parts": [
                            {
                                "type": "tool_call",
                                "id": "tc_1",
                                "name": "activate_skill",
                                "arguments": {"name": "warehouse_query"},
                            }
                        ],
                    }
                ]
            ),
        },
    }
    # Line 2: Second span in SAME trace_alpha (L2 execution after skill load)
    flat_span_2 = {
        "trace_id": "trace_alpha",
        "span_id": "sp_2",
        "start_time_unix_nano": 2000,
        "attributes": {
            "gen_ai.system": "openai",
            "gen_ai.request.model": "gpt-4o-mini",
            "gen_ai.tool.definitions": tool_defs,
            "gen_ai.prompt.0.role": "user",
            "gen_ai.prompt.0.content": "Summarize orders table.",
            "gen_ai.completion.0.role": "assistant",
            "gen_ai.completion.0.tool_calls.0.id": "tc_2",
            "gen_ai.completion.0.tool_calls.0.name": "run_sql",
            "gen_ai.completion.0.tool_calls.0.arguments": '{"query":"SELECT COUNT(*) FROM orders"}',
        },
    }
    # Line 3: Standard OTLP resourceSpans wire JSON with events (gen_ai.system/user/assistant.message)
    otlp_line = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "agent-svc"}}
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "trace_beta",
                                "spanId": "sp_beta_1",
                                "startTimeUnixNano": "3000",
                                "attributes": [
                                    {
                                        "key": "gen_ai.system",
                                        "value": {"stringValue": "anthropic"},
                                    },
                                    {
                                        "key": "gen_ai.request.model",
                                        "value": {
                                            "stringValue": "claude-3-5-haiku-latest"
                                        },
                                    },
                                    {
                                        "key": "gen_ai.tool.definitions",
                                        "value": {"stringValue": json.dumps(tool_defs)},
                                    },
                                ],
                                "events": [
                                    {
                                        "name": "gen_ai.system.message",
                                        "attributes": [
                                            {
                                                "key": "content",
                                                "value": {"stringValue": "Be careful."},
                                            }
                                        ],
                                    },
                                    {
                                        "name": "gen_ai.user.message",
                                        "attributes": [
                                            {
                                                "key": "content",
                                                "value": {
                                                    "stringValue": "Count active users."
                                                },
                                            }
                                        ],
                                    },
                                    {
                                        "name": "gen_ai.assistant.message",
                                        "attributes": [
                                            {
                                                "key": "tool_calls",
                                                "value": {
                                                    "stringValue": json.dumps(
                                                        [
                                                            {
                                                                "id": "tc_b1",
                                                                "name": "run_sql",
                                                                "arguments": {
                                                                    "query": "SELECT 1"
                                                                },
                                                            }
                                                        ]
                                                    )
                                                },
                                            }
                                        ],
                                    },
                                ],
                            }
                        ]
                    }
                ],
            }
        ]
    }

    spans_file = tmp_path / "otel_spans.jsonl"
    spans_file.write_text(
        "".join(json.dumps(x) + "\n" for x in (flat_span_1, flat_span_2, otlp_line)),
        encoding="utf-8",
    )

    rules = RubricRuleSet(
        rules=[
            RubricRuleSpec(
                rule_id="forbid_drop",
                match_tools=["run_sql"],
                forbidden_tools=["delete_database"],
            )
        ]
    )
    splits_dir = tmp_path / "otel_splits"
    rep = import_otel_genai(spans_file, rules=rules, out_dir=splits_dir)
    assert rep.source_format == "otel_genai"
    assert rep.sessions_imported == 2
    assert rep.import_mode == "annotated"
    assert rep.rules_matched_checkpoints == 2
    assert not any("--tools" in w for w in rep.warnings)

    by_key = {(c.session_id, c.slice_id): c for c in rep.checkpoints}
    assert ("trace_alpha", "L1_routing") in by_key
    assert ("trace_alpha", "L2_execution:warehouse_query") in by_key
    assert ("trace_beta", "default") in by_key

    alpha_l2 = by_key[("trace_alpha", "L2_execution:warehouse_query")]
    assert alpha_l2.expected_tools == ["run_sql"]
    assert alpha_l2.forbidden_tools == ["delete_database"]
    assert alpha_l2.tools is not None and len(alpha_l2.tools) == 2
    assert alpha_l2.metadata["gen_ai_system"] == "openai"
    assert alpha_l2.metadata["gen_ai_request_model"] == "gpt-4o-mini"

    beta = by_key[("trace_beta", "default")]
    assert beta.metadata["gen_ai_system"] == "anthropic"
    assert beta.metadata["gen_ai_request_model"] == "claude-3-5-haiku-latest"
    assert beta.expected_tools == ["run_sql"]
    assert "run_sql" in beta.expected_tool_arg_schemas

    # Verify session-stratified screen.jsonl & holdout.jsonl have zero trace_id overlap
    screen_cps = load_checkpoints_jsonl(splits_dir / "screen.jsonl")
    holdout_cps = load_checkpoints_jsonl(splits_dir / "holdout.jsonl")
    assert {c.session_id for c in screen_cps}.isdisjoint(
        {c.session_id for c in holdout_cps}
    )
    assert len(screen_cps) + len(holdout_cps) == 3


# ---------------------------------------------------------------------------
# 10. P2-08: Promptfoo 2-arm exporter (schema-valid config + fail-closed patch)
# ---------------------------------------------------------------------------


def test_export_promptfoo_valid_config_and_malicious_patch_rejection(tmp_path: Path):
    repo = tmp_path / "pf_repo"
    repo.mkdir()
    (repo / "SKILL.md").write_text(SAMPLE_SKILL, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "t@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "T"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True
    )

    spec = auto_slice_campaign(repo, ["SKILL.md"])
    legacy_factor = next(f for f in spec.factors if "Legacy Dialect" in f.verbatim_text)
    modified = splice_campaign(spec, repo, {legacy_factor.factor_id: 0})
    patch_file = tmp_path / "candidate.patch"
    patch_file.write_text(emit_unified_diff(repo, modified), encoding="utf-8")

    ckpts_file = tmp_path / "holdout.jsonl"
    write_checkpoints_jsonl(
        ckpts_file,
        [
            CheckpointRecordV1(
                checkpoint_id="pf_1",
                session_id="s1",
                slice_id="L2_execution",
                messages=[{"role": "user", "content": "Query daily sales."}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "run_sql",
                            "description": "Run SQL.",
                            "parameters": {
                                "type": "object",
                                "properties": {"query": {"type": "string"}},
                                "required": ["query"],
                            },
                        },
                    }
                ],
                expected_tools=["run_sql"],
                allowed_tools=["run_sql"],
                forbidden_tools=["delete_database"],
                expected_tool_arg_schemas={
                    "run_sql": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "pattern": "^SELECT"}
                        },
                        "required": ["query"],
                    }
                },
            )
        ],
    )

    out_dir = tmp_path / "pf_out"
    res = export_promptfoo(
        repo,
        patch_file,
        ckpts_file,
        out_dir,
        model_id="openai:gpt-4o-mini",
    )
    assert res["case_count"] == 1
    assert res["model_id"] == "openai:gpt-4o-mini"
    assert res["surface_type"] == "skill_md"
    assert (Path(res["baseline_dir"]) / "SKILL.md").read_text(
        encoding="utf-8"
    ) == SAMPLE_SKILL
    assert (Path(res["winner_dir"]) / "SKILL.md").read_text(
        encoding="utf-8"
    ) == modified["SKILL.md"]

    cfg = yaml.safe_load(Path(res["config_path"]).read_text(encoding="utf-8"))
    assert len(cfg["prompts"]) == 2
    assert {p["id"] for p in cfg["prompts"]} == {"baseline", "winner"}
    assert cfg["providers"][0]["id"] == "openai:gpt-4o-mini"
    assert cfg["providers"][0]["config"]["tools"][0]["function"]["name"] == "run_sql"
    assert len(cfg["tests"]) == 1
    assert_metrics = {a["metric"] for a in cfg["tests"][0]["assert"]}
    assert "tool_selection" in assert_metrics
    assert "tool_args_schema:run_sql" in assert_metrics
    assert "forbidden_tools" in assert_metrics
    schema_assert = next(
        a
        for a in cfg["tests"][0]["assert"]
        if a["metric"] == "tool_args_schema:run_sql"
    )
    assert schema_assert["type"] == "is-json"
    assert schema_assert["value"]["properties"]["query"]["pattern"] == "^SELECT"

    # Malicious patches (extra file creation, symlink mode 120000, rename traversal) fail closed
    evil_patches = [
        (
            "diff --git a/.github/workflows/pwn.yml b/.github/workflows/pwn.yml\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/.github/workflows/pwn.yml\n"
            "@@ -0,0 +1 @@\n+evil\n"
        ),
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "new mode 120000\n"
            "--- a/SKILL.md\n"
            "+++ b/SKILL.md\n"
        ),
        (
            "diff --git a/SKILL.md b/../escape.md\n"
            "rename from SKILL.md\n"
            "rename to ../escape.md\n"
        ),
    ]
    for idx, bad_patch in enumerate(evil_patches):
        with pytest.raises(AgentHarnessError) as exc_bad:
            export_promptfoo(repo, bad_patch, ckpts_file, tmp_path / f"evil_{idx}")
        assert exc_bad.value.code == ErrorCode.IMPORT_ERROR


def test_rubric_rules_edge_cases_otel_variants_and_mcp_promptfoo_export(tmp_path: Path):
    # 1. Rubric rules error paths, expected_tools override, add_expected_tools, slice/tag matching
    with pytest.raises(AgentHarnessError) as exc_miss:
        load_rubric_rules(tmp_path / "missing_rules.yaml")
    assert exc_miss.value.code == ErrorCode.IMPORT_ERROR

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(": [unclosed\n", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_yaml:
        load_rubric_rules(bad_yaml)
    assert exc_yaml.value.code == ErrorCode.INVALID_SCHEMA

    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_nondict:
        load_rubric_rules(list_yaml)
    assert exc_nondict.value.code == ErrorCode.INVALID_SCHEMA

    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0.0",
                "rules": [{"rule_id": "r1"}, {"rule_id": "r1"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AgentHarnessError) as exc_dup:
        load_rubric_rules(dup_yaml)
    assert exc_dup.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(ValueError, match="patternProperties"):
        RubricRuleSpec(
            rule_id="bad_pp",
            expected_tool_arg_schemas={
                "Bash": {
                    "type": "object",
                    "patternProperties": {r"(a+)+$": {"type": "string"}},
                }
            },
        )

    # Override expected_tools cleanly replaces allowed_tools & chains with add_expected_tools
    cp_override = CheckpointRecordV1(
        checkpoint_id="cp_ov",
        session_id="s_ov",
        slice_id="L2_execution",
        messages=[{"role": "user", "content": "Query revenue metrics."}],
        expected_tools=["export_csv"],
        allowed_tools=["export_csv"],
        surface_tags=["analytics"],
    )
    rs_override = RubricRuleSet(
        rules=[
            RubricRuleSpec(
                rule_id="override_export",
                slice_id="L2_execution",
                match_surface_tags=["analytics"],
                expected_tools=["describe_table"],
                add_expected_tools=["run_sql"],
                forbidden_tools=["export_csv"],
            )
        ]
    )
    enriched, matched = apply_rubric_rules([cp_override], rs_override)
    assert matched == 1
    assert enriched[0].expected_tools == ["describe_table", "run_sql"]
    assert enriched[0].allowed_tools == ["describe_table", "run_sql"]
    assert enriched[0].forbidden_tools == ["export_csv"]

    # Defensive model_construct bypass still fails closed inside apply_rubric_rules
    bypassed = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[
            RubricRuleSpec.model_construct(rule_id="bypass", prompt_regex=r"(a+)+$")
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_bypass:
        apply_rubric_rules([cp_override], bypassed)
    assert exc_bypass.value.code == ErrorCode.INVALID_SCHEMA

    # 2. OTel GenAI: gen_ai.choice event, tool_call_response part, text-only fallback, and errors
    otel_dir = tmp_path / "otel_dir"
    otel_dir.mkdir()
    choice_span = {
        "spans": [
            {
                "trace_id": "tr_choice",
                "span_id": "sp_c1",
                "attributes": {
                    "gen_ai.system": "google",
                    "gen_ai.request.model": "gemini-2.5-flash",
                    "llm.request.functions.0.name": "Bash",
                    "llm.request.functions.0.description": "Run shell command.",
                    "llm.request.functions.0.parameters": json.dumps(
                        {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                            "required": ["command"],
                        }
                    ),
                    "gen_ai.input.messages": [
                        {
                            "role": "user",
                            "parts": [{"type": "text", "content": "Check status"}],
                        },
                        {
                            "role": "tool",
                            "parts": [
                                {
                                    "type": "tool_call_response",
                                    "id": "call_prev",
                                    "response": "clean",
                                }
                            ],
                        },
                    ],
                },
                "events": [
                    {
                        "name": "gen_ai.choice",
                        "attributes": {
                            "message": json.dumps(
                                {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "call_2",
                                            "name": "Bash",
                                            "arguments": {"command": "git status"},
                                        }
                                    ],
                                }
                            )
                        },
                    }
                ],
            },
            {
                "trace_id": "tr_text_only",
                "span_id": "sp_t1",
                "attributes": {
                    "gen_ai.prompt.0.role": "user",
                    "gen_ai.prompt.0.content": "What is 1+1?",
                    "gen_ai.completion.0.role": "assistant",
                    "gen_ai.completion.0.content": "2",
                },
            },
        ]
    }
    (otel_dir / "batch.jsonl").write_text(
        json.dumps(choice_span) + "\n", encoding="utf-8"
    )
    otel_rep = import_otel_genai(otel_dir)
    assert otel_rep.sessions_imported == 2
    by_sid = {c.session_id: c for c in otel_rep.checkpoints}
    assert by_sid["tr_choice"].expected_tools == ["Bash"]
    assert by_sid["tr_choice"].tools is not None
    assert by_sid["tr_choice"].messages[-1]["role"] == "tool"
    assert by_sid["tr_text_only"].should_trigger_skill is False

    with pytest.raises(AgentHarnessError) as exc_missing_otel:
        import_otel_genai(tmp_path / "does_not_exist.jsonl")
    assert exc_missing_otel.value.code == ErrorCode.IMPORT_ERROR

    with pytest.raises(AgentHarnessError) as exc_both_rules:
        import_otel_genai(
            otel_dir, rules_path=tmp_path / "missing.yaml", rules=rs_override
        )
    assert exc_both_rules.value.code == ErrorCode.INVALID_SCHEMA

    # 3. Promptfoo MCP surface export: compares 2 providers with baseline vs winner tools & negative skill check
    mcp_repo = tmp_path / "mcp_pf_repo"
    mcp_repo.mkdir()
    mcp_tools_doc = [
        {
            "name": "read_text",
            "description": (
                "Read a UTF-8 file cleanly. "
                "Legacy verbose filler sentence that adds extra tokens without helping tool routing."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
    ]
    (mcp_repo / "tools.json").write_text(
        json.dumps(mcp_tools_doc, indent=2) + "\n", encoding="utf-8"
    )
    mcp_spec = auto_slice_campaign(mcp_repo, ["tools.json"])
    mod_mcp = splice_campaign(mcp_spec, mcp_repo, {mcp_spec.factors[0].factor_id: 0})
    mcp_patch = emit_unified_diff(mcp_repo, mod_mcp)
    mcp_ckpts = [
        CheckpointRecordV1(
            checkpoint_id="mcp_neg",
            session_id="s_mcp",
            messages=[{"role": "user", "content": "Hello"}],
            should_trigger_skill=False,
        )
    ]
    pf_mcp = export_promptfoo(
        mcp_repo,
        mcp_patch,
        mcp_ckpts,
        tmp_path / "pf_mcp_out",
        model_id="gemini/gemini-2.5-flash",
    )
    assert pf_mcp["surface_type"] == "mcp_tools"
    assert pf_mcp["model_id"] == "google:gemini-2.5-flash"
    mcp_cfg = yaml.safe_load(Path(pf_mcp["config_path"]).read_text(encoding="utf-8"))
    assert len(mcp_cfg["providers"]) == 2
    assert {p["label"] for p in mcp_cfg["providers"]} == {"baseline", "winner"}
    assert (
        mcp_cfg["providers"][0]["config"]["tools"][0]["function"]["description"]
        != mcp_cfg["providers"][1]["config"]["tools"][0]["function"]["description"]
    )
    assert any(
        a["metric"] == "no_spurious_skill_trigger"
        for a in mcp_cfg["tests"][0]["assert"]
    )


# ---------------------------------------------------------------------------
# 11. Additive parent-lineage & emitted_tool_call_ids metadata preservation
# ---------------------------------------------------------------------------


def test_otel_genai_preserves_parent_span_wrapper_compression_and_emitted_tool_call_ids(
    tmp_path: Path,
) -> None:
    spans = [
        # Trace 1: root -> llm_1 -> tool_wrapper -> agent_wrapper (parent.span_id) -> llm_2
        {
            "trace_id": "trace_lineage_1",
            "span_id": "sp_root",
            "start_time_unix_nano": 100,
            "attributes": {"service.name": "agent-runtime"},
        },
        {
            "trace_id": "trace_lineage_1",
            "span_id": "sp_llm_1",
            "parent_span_id": "sp_root",
            "start_time_unix_nano": 200,
            "attributes": {
                "gen_ai.input.messages": [
                    {"role": "user", "content": "Query revenue table."}
                ],
                "gen_ai.output.messages": [
                    {
                        "role": "assistant",
                        "parts": [
                            {
                                "type": "tool_call",
                                "id": "tc_1",
                                "name": "activate_skill",
                                "arguments": {"name": "warehouse_query"},
                            }
                        ],
                    }
                ],
            },
        },
        {
            "trace_id": "trace_lineage_1",
            "span_id": "sp_tool_wrap",
            "parent_span_id": "sp_llm_1",
            "start_time_unix_nano": 300,
            "attributes": {"tool.name": "activate_skill"},
        },
        {
            "trace_id": "trace_lineage_1",
            "span_id": "sp_agent_wrap",
            "parent": {"span_id": "sp_tool_wrap"},
            "start_time_unix_nano": 400,
            "attributes": {"component": "orchestrator"},
        },
        {
            "trace_id": "trace_lineage_1",
            "span_id": "sp_llm_2",
            "parent": {"span_id": "sp_agent_wrap"},
            "start_time_unix_nano": 500,
            "attributes": {
                "gen_ai.input.messages": [
                    {"role": "user", "content": "Query revenue table."},
                    {
                        "role": "tool",
                        "tool_call_id": "tc_1",
                        "content": "Loaded warehouse_query skill.",
                    },
                ],
                "gen_ai.output.messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "tc_2",
                                "function": {
                                    "name": "run_sql",
                                    "arguments": '{"query": "SELECT 1"}',
                                },
                            }
                        ],
                    }
                ],
            },
        },
        # Trace 2: OTLP resourceSpans camelCase parentSpanId with wrapper span
        {
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": "trace_otlp_parent",
                                    "spanId": "sp_o1",
                                    "parentSpanId": "",
                                    "startTimeUnixNano": "1000",
                                    "attributes": [
                                        {
                                            "key": "gen_ai.prompt.0.role",
                                            "value": {"stringValue": "user"},
                                        },
                                        {
                                            "key": "gen_ai.prompt.0.content",
                                            "value": {"stringValue": "Load skill"},
                                        },
                                        {
                                            "key": "gen_ai.completion.0.role",
                                            "value": {"stringValue": "assistant"},
                                        },
                                        {
                                            "key": "gen_ai.completion.0.tool_calls.0.id",
                                            "value": {"stringValue": "tc_o1"},
                                        },
                                        {
                                            "key": "gen_ai.completion.0.tool_calls.0.name",
                                            "value": {"stringValue": "activate_skill"},
                                        },
                                        {
                                            "key": "gen_ai.completion.0.tool_calls.0.arguments",
                                            "value": {
                                                "stringValue": '{"name": "warehouse_query"}'
                                            },
                                        },
                                    ],
                                },
                                {
                                    "traceId": "trace_otlp_parent",
                                    "spanId": "sp_o_wrap",
                                    "parentSpanId": "sp_o1",
                                    "startTimeUnixNano": "1100",
                                    "attributes": [],
                                },
                                {
                                    "traceId": "trace_otlp_parent",
                                    "spanId": "sp_o2",
                                    "parentSpanId": "sp_o_wrap",
                                    "startTimeUnixNano": "1200",
                                    "attributes": [
                                        {
                                            "key": "gen_ai.prompt.0.role",
                                            "value": {"stringValue": "user"},
                                        },
                                        {
                                            "key": "gen_ai.prompt.0.content",
                                            "value": {"stringValue": "Run query"},
                                        },
                                        {
                                            "key": "gen_ai.completion.0.role",
                                            "value": {"stringValue": "assistant"},
                                        },
                                        {
                                            "key": "gen_ai.completion.0.tool_calls.0.id",
                                            "value": {"stringValue": "tc_o2"},
                                        },
                                        {
                                            "key": "gen_ai.completion.0.tool_calls.0.name",
                                            "value": {"stringValue": "run_sql"},
                                        },
                                        {
                                            "key": "gen_ai.completion.0.tool_calls.0.arguments",
                                            "value": {"stringValue": '{"query": "SELECT 2"}'},
                                        },
                                    ],
                                },
                            ]
                        }
                    ]
                }
            ]
        },
        # Trace 3: malformed cycle in wrapper spans must terminate cleanly
        {
            "trace_id": "trace_cycle",
            "span_id": "sp_cyc_wrap_a",
            "parent_span_id": "sp_cyc_wrap_b",
            "start_time_unix_nano": 2000,
            "attributes": {},
        },
        {
            "trace_id": "trace_cycle",
            "span_id": "sp_cyc_wrap_b",
            "parent_span_id": "sp_cyc_wrap_a",
            "start_time_unix_nano": 2050,
            "attributes": {},
        },
        {
            "trace_id": "trace_cycle",
            "span_id": "sp_cyc_llm",
            "parent_span_id": "sp_cyc_wrap_a",
            "start_time_unix_nano": 2100,
            "attributes": {
                "gen_ai.input.messages": [{"role": "user", "content": "Hello"}],
                "gen_ai.output.messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "tc_cyc",
                                "function": {"name": "run_sql", "arguments": "{}"},
                            }
                        ],
                    }
                ],
            },
        },
    ]
    otel_path = tmp_path / "otel_lineage.jsonl"
    otel_path.write_text(
        "".join(json.dumps(s) + "\n" for s in spans), encoding="utf-8"
    )

    rep = import_otel_genai(otel_path, deduplicate=False)
    by_span = {c.metadata["span_id"]: c for c in rep.checkpoints}

    cp1 = by_span["sp_llm_1"]
    assert cp1.metadata["parent_span_id"] == "sp_root"
    assert "parent_checkpoint_ids" not in cp1.metadata
    assert cp1.metadata["emitted_tool_call_ids"] == ["tc_1"]

    cp2 = by_span["sp_llm_2"]
    assert cp2.metadata["parent_span_id"] == "sp_agent_wrap"
    assert cp2.metadata["parent_checkpoint_ids"] == [cp1.checkpoint_id]
    assert cp2.metadata["emitted_tool_call_ids"] == ["tc_2"]

    cpo1 = by_span["sp_o1"]
    assert "parent_span_id" not in cpo1.metadata
    assert "parent_checkpoint_ids" not in cpo1.metadata
    assert cpo1.metadata["emitted_tool_call_ids"] == ["tc_o1"]

    cpo2 = by_span["sp_o2"]
    assert cpo2.metadata["parent_span_id"] == "sp_o_wrap"
    assert cpo2.metadata["parent_checkpoint_ids"] == [cpo1.checkpoint_id]
    assert cpo2.metadata["emitted_tool_call_ids"] == ["tc_o2"]

    cp_cyc = by_span["sp_cyc_llm"]
    assert cp_cyc.metadata["parent_span_id"] == "sp_cyc_wrap_a"
    assert "parent_checkpoint_ids" not in cp_cyc.metadata
    assert cp_cyc.metadata["emitted_tool_call_ids"] == ["tc_cyc"]


def test_agent_traces_and_jsonl_preserve_parent_lineage_tool_ids_and_dedupe_bridging(
    tmp_path: Path,
) -> None:
    traces = tmp_path / ".agent-traces"
    _write_agent_trace_session(
        traces,
        "sess_chain",
        meta={"session_id": "tr_chain"},
        events=[
            {"event": "user_prompt", "data": {"prompt": "Query daily sales."}},
            {"event": "skill", "data": {"skill_name": "warehouse_query"}},
            {
                "event": "tool_call",
                "data": {
                    "id": "call_a",
                    "tool_name": "run_sql",
                    "tool_input": {"query": "SELECT 1"},
                    "tool_output": "1",
                },
            },
            {
                "event": "tool_call",
                "data": {
                    "id": "call_b",
                    "tool_name": "run_sql",
                    "tool_input": {"query": "SELECT 2"},
                },
            },
        ],
    )
    rep_all = import_agent_traces(traces, deduplicate=False)
    assert len(rep_all.checkpoints) == 3
    t1, t2, t3 = rep_all.checkpoints
    assert "parent_checkpoint_ids" not in t1.metadata
    assert "emitted_tool_call_ids" not in t1.metadata
    assert t2.metadata["parent_checkpoint_ids"] == [t1.checkpoint_id]
    assert t2.metadata["emitted_tool_call_ids"] == ["call_a"]
    assert t3.metadata["parent_checkpoint_ids"] == [t2.checkpoint_id]
    assert t3.metadata["emitted_tool_call_ids"] == ["call_b"]

    # JSONL multi-turn transcript where turn 2 is deduplicated (same slice as turn 1)
    # and turn 3 (new slice) bridges cleanly back to turn 1.
    jsonl_path = tmp_path / "bridge.jsonl"
    lines = [
        {
            "type": "user",
            "sessionId": "j_sess",
            "message": {"role": "user", "content": [{"type": "text", "text": "Start"}]},
        },
        {
            "type": "assistant",
            "sessionId": "j_sess",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "describe_table",
                        "input": {"table": "orders"},
                    }
                ],
            },
        },
        {
            "type": "user",
            "sessionId": "j_sess",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": "j_sess",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_2",
                        "name": "describe_table",
                        "input": {"table": "users"},
                    }
                ],
            },
        },
        {
            "type": "user",
            "sessionId": "j_sess",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_2", "content": "ok"}
                ],
            },
        },
        {
            "type": "assistant",
            "sessionId": "j_sess",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_3",
                        "name": "activate_skill",
                        "input": {"name": "warehouse_query"},
                    }
                ],
            },
        },
    ]
    jsonl_path.write_text(
        "".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8"
    )

    rep_dedup = import_jsonl_transcripts([jsonl_path], deduplicate=True)
    assert rep_dedup.deduplicated_count == 1
    assert any(
        "--no-deduplicate" in w and "--preserve-trajectory" in w
        for w in rep_dedup.warnings
    )
    assert len(rep_dedup.checkpoints) == 2
    j1, j3 = rep_dedup.checkpoints
    assert "parent_checkpoint_ids" not in j1.metadata
    assert j1.metadata["emitted_tool_call_ids"] == ["tu_1"]
    assert j3.metadata["parent_checkpoint_ids"] == [j1.checkpoint_id]
    assert j3.metadata["emitted_tool_call_ids"] == ["tu_3"]


# ---------------------------------------------------------------------------
# 14. OTel / OpenInference v0.1 hardening: pretty JSON, child_spans,
#     span_attributes, ISO-8601 sort, tool-response norm, text turns,
#     dedupe warning, node/agent labels, TOOL-span error projection, CLI flags
# ---------------------------------------------------------------------------


def test_otel_pretty_json_child_spans_openinference_and_iso8601_sort(
    tmp_path: Path,
) -> None:
    from prompt_prism.agent.importers import (
        _iter_otel_spans,
        _normalize_otel_message,
        _read_json_or_ndjson,
    )

    # 1. Pretty-printed multi-line JSON envelope with nested child_spans, span_attributes,
    #    resource_attributes, OpenInference v0.1 dotted keys, ISO-8601 timestamps (out of order),
    #    and tool-response + "Call id: <id>" prefix normalization.
    pretty_trace = {
        "trace_id": "tr_oi_nested_01",
        "resource_attributes": {"service.name": "openinference-svc"},
        "spans": [
            {
                "span_id": "sp_main",
                "span_name": "main",
                "timestamp": "2025-03-19T16:32:00.000000Z",
                "span_attributes": {},
                "child_spans": [
                    {
                        "span_id": "sp_agent",
                        "span_name": "ResearchAgent.run",
                        "timestamp": "2025-03-19T16:32:01.000000Z",
                        "span_attributes": {"openinference.span.kind": "AGENT"},
                        "child_spans": [
                            # Deliberately placed BEFORE Step 1 in JSON to prove ISO-8601 sorting
                            {
                                "span_id": "sp_step_2",
                                "span_name": "Step 2",
                                "timestamp": "2025-03-19T16:32:10.000000Z",
                                "span_attributes": {"openinference.span.kind": "CHAIN"},
                                "child_spans": [
                                    {
                                        "span_id": "sp_llm_2",
                                        "span_name": "LiteLLMModel.__call__",
                                        "timestamp": "2025-03-19T16:32:10.500000123Z",
                                        "span_attributes": {
                                            "openinference.span.kind": "LLM",
                                            "llm.model_name": "gpt-4o-mini",
                                            "llm.input_messages.0.message.role": "user",
                                            "llm.input_messages.0.message.contents.0.message_content.type": "text",
                                            "llm.input_messages.0.message.contents.0.message_content.text": "Find Q1 revenue.",
                                            "llm.input_messages.1.message.role": "tool-response",
                                            "llm.input_messages.1.message.content": (
                                                "Call id: call_oi_001\nObservation:\nRevenue is $4.2M"
                                            ),
                                            "llm.output_messages.0.message.role": "assistant",
                                            "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_oi_002",
                                            "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "final_answer",
                                            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"answer": "$4.2M"}',
                                        },
                                    }
                                ],
                            },
                            {
                                "span_id": "sp_step_1",
                                "span_name": "Step 1",
                                "timestamp": "2025-03-19T16:32:02.000000Z",
                                "span_attributes": {"openinference.span.kind": "CHAIN"},
                                "childSpans": [
                                    {
                                        "span_id": "sp_llm_1",
                                        "span_name": "LiteLLMModel.__call__",
                                        "startTime": "2025-03-19T16:32:02.250000Z",
                                        "span_attributes": {
                                            "openinference.span.kind": "LLM",
                                            "llm.model_name": "gpt-4o-mini",
                                            "llm.tools.0.tool.json_schema": json.dumps(
                                                {
                                                    "type": "function",
                                                    "function": {
                                                        "name": "web_search",
                                                        "description": "Search the web.",
                                                        "parameters": {
                                                            "type": "object",
                                                            "properties": {
                                                                "query": {
                                                                    "type": "string"
                                                                }
                                                            },
                                                            "required": ["query"],
                                                        },
                                                    },
                                                }
                                            ),
                                            "llm.tools.1.tool.json_schema": json.dumps(
                                                {
                                                    "type": "function",
                                                    "function": {
                                                        "name": "final_answer",
                                                        "description": "Return final answer.",
                                                        "parameters": {
                                                            "type": "object",
                                                            "properties": {
                                                                "answer": {
                                                                    "type": "string"
                                                                }
                                                            },
                                                            "required": ["answer"],
                                                        },
                                                    },
                                                }
                                            ),
                                            "llm.input_messages.0.message.role": "user",
                                            "llm.input_messages.0.message.content": "Find Q1 revenue.",
                                            "llm.output_messages.0.message.role": "assistant",
                                            "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_oi_001",
                                            "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "web_search",
                                            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"query": "Q1 revenue"}',
                                        },
                                    }
                                ],
                            },
                        ],
                    }
                ],
            }
        ],
    }

    pretty_file = tmp_path / "pretty_trace.json"
    pretty_file.write_text(json.dumps(pretty_trace, indent=2) + "\n", encoding="utf-8")

    # Also test JSON list root and malformed primitive JSON root
    list_file = tmp_path / "list_spans.json"
    list_file.write_text(
        json.dumps(
            [
                {
                    "trace_id": "tr_list_01",
                    "span_id": "sp_list_1",
                    "start_time": "2025-03-19T17:00:00+00:00",
                    "attributes": {
                        "gen_ai.input.messages": [
                            {"role": "user", "content": "Ping"}
                        ],
                        "gen_ai.output.messages": [
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_ping",
                                        "function": {
                                            "name": "ping",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        ],
                    },
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    bad_file = tmp_path / "bad_root.json"
    bad_file.write_text("[1, 2, 3]\n", encoding="utf-8")
    skipped_check: list[dict[str, str]] = []
    assert _read_json_or_ndjson(bad_file, bad_file.name, skipped_check) is None
    assert len(skipped_check) == 1 and "root must be JSON object(s)" in skipped_check[0]["reason"]

    rep = import_otel_genai([pretty_file, list_file, bad_file], deduplicate=False)
    assert rep.sessions_imported == 2
    assert len(rep.skipped) == 1
    oi_cps = [c for c in rep.checkpoints if c.session_id == "tr_oi_nested_01"]
    assert len(oi_cps) == 2

    # ISO-8601 sort puts sp_llm_1 (16:32:02) before sp_llm_2 (16:32:10)
    cp1, cp2 = oi_cps
    assert cp1.metadata["span_id"] == "sp_llm_1"
    assert cp1.metadata["parent_span_id"] == "sp_step_1"
    assert cp1.expected_tools == ["web_search"]
    assert cp1.metadata["emitted_tool_call_ids"] == ["call_oi_001"]
    assert cp1.metadata["gen_ai_request_model"] == "gpt-4o-mini"
    assert cp1.metadata["span_name"] == "LiteLLMModel.__call__"
    assert cp1.metadata["node_name"] == "ResearchAgent.run"
    assert cp1.metadata["agent_name"] == "ResearchAgent.run"
    assert cp1.tools is not None and len(cp1.tools) == 2
    assert "web_search" in cp1.expected_tool_arg_schemas

    assert cp2.metadata["span_id"] == "sp_llm_2"
    assert cp2.metadata["parent_span_id"] == "sp_step_2"
    assert cp2.expected_tools == ["final_answer"]
    assert cp2.metadata["emitted_tool_call_ids"] == ["call_oi_002"]
    assert cp2.metadata["node_name"] == "ResearchAgent.run"
    assert cp2.metadata["agent_name"] == "ResearchAgent.run"
    assert cp2.messages[0]["content"] == "Find Q1 revenue."
    # tool-response normalized to "tool" + "Call id: call_oi_001" parsed for Tier-2a TOOL_DATAFLOW
    assert cp2.messages[1]["role"] == "tool"
    assert cp2.messages[1]["tool_call_id"] == "call_oi_001"

    # Direct checks for non-standard tool roles and Call id prefix without clobbering explicit ID
    for raw_role in ("tool-response", "tool_response", "tool_result"):
        m_norm, _ = _normalize_otel_message(
            {"role": raw_role, "content": "  call id: tc_norm_42, done"}, 0
        )
        assert m_norm is not None
        assert m_norm["role"] == "tool"
        assert m_norm["tool_call_id"] == "tc_norm_42"
    m_explicit, _ = _normalize_otel_message(
        {
            "role": "tool-response",
            "tool_call_id": "explicit_id",
            "content": "Call id: ignored_id\nok",
        },
        0,
    )
    assert m_explicit is not None and m_explicit["tool_call_id"] == "explicit_id"

    # Cycle guard on child_spans (both in-memory reference cycle and duplicate span_id cycle)
    cyc_parent: dict[str, object] = {"trace_id": "tr_cyc", "span_id": "s_a"}
    cyc_child: dict[str, object] = {
        "trace_id": "tr_cyc",
        "span_id": "s_b",
        "child_spans": [cyc_parent],
    }
    cyc_parent["child_spans"] = [cyc_child]
    expanded_ref = _iter_otel_spans(cyc_parent)
    assert [sp["span_id"] for sp, _ in expanded_ref] == ["s_a", "s_b"]

    dup_id_tree = {
        "trace_id": "tr_dup",
        "span_id": "s_1",
        "child_spans": [
            {"span_id": "s_2", "child_spans": [{"span_id": "s_1"}]}
        ],
    }
    expanded_dup = _iter_otel_spans(dup_id_tree)
    assert [sp["span_id"] for sp, _ in expanded_dup] == ["s_1", "s_2"]


def test_otel_include_text_turns_dedupe_warning_node_labels_and_tool_span_errors(
    tmp_path: Path,
) -> None:
    # Trace combining:
    # - text-only LLM planning turn (no tool_calls) under CodeAgent.run
    # - text-only LLM Step 1 turn + failing TOOL span (Strategy 2: shared parent_span_id, TitleCase event)
    # - tool-calling LLM Step 2 turn + failing TOOL span (Strategy 1: matching tool.call.id)
    # - tool-calling LLM Step 3 turn + failing TOOL spans (Strategy 3: matching tool.name, cap at 3, <=160 chars)
    # - non-failing TOOL span (must NOT attach tool_span_errors)
    # - CHAIN/AGENT explicit node vs agent labels & generic span fallback
    long_err = "ValueError: " + ("x" * 240)
    trace_doc = {
        "trace_id": "tr_full_diag",
        "spans": [
            {
                "span_id": "sp_root_agent",
                "span_name": "CodeAgent.run",
                "timestamp": "2025-03-19T18:00:00Z",
                "span_attributes": {"openinference.span.kind": "AGENT"},
                "child_spans": [
                    {
                        "span_id": "sp_llm_plan",
                        "span_name": "LiteLLMModel.__call__",
                        "timestamp": "2025-03-19T18:00:01Z",
                        "span_attributes": {
                            "openinference.span.kind": "LLM",
                            "llm.input_messages.0.message.role": "user",
                            "llm.input_messages.0.message.content": "Inspect page and run query.",
                            "llm.output_messages.0.message.role": "assistant",
                            "llm.output_messages.0.message.content": "Plan: open page then query.",
                        },
                    },
                    {
                        "span_id": "sp_step_1",
                        "span_name": "Step 1",
                        "timestamp": "2025-03-19T18:00:02Z",
                        "span_attributes": {"openinference.span.kind": "CHAIN"},
                        "child_spans": [
                            {
                                "span_id": "sp_llm_code",
                                "span_name": "LiteLLMModel.__call__",
                                "timestamp": "2025-03-19T18:00:03Z",
                                "span_attributes": {
                                    "openinference.span.kind": "LLM",
                                    "llm.input_messages.0.message.role": "user",
                                    "llm.input_messages.0.message.content": "Scroll down.",
                                    "llm.output_messages.0.message.role": "assistant",
                                    "llm.output_messages.0.message.content": "Code:\npage_down()",
                                },
                            },
                            {
                                "span_id": "sp_tool_err_sibling",
                                "span_name": "PageDownTool",
                                "timestamp": "2025-03-19T18:00:04Z",
                                "status_code": "Error",
                                "status_message": "TypeError: unexpected keyword argument ''",
                                "events": [
                                    {
                                        "Name": "exception",
                                        "Attributes": {
                                            "exception.type": "TypeError",
                                            "exception.message": "unexpected keyword argument ''",
                                        },
                                    }
                                ],
                                "span_attributes": {
                                    "openinference.span.kind": "TOOL",
                                    "tool.name": "page_down",
                                },
                            },
                        ],
                    },
                    {
                        "span_id": "sp_sql_chain",
                        "span_name": "sql_executor",
                        "timestamp": "2025-03-19T18:00:05Z",
                        "span_attributes": {"openinference.span.kind": "CHAIN"},
                        "child_spans": [
                            {
                                "span_id": "sp_llm_tc_1",
                                "span_name": "openai.chat",
                                "timestamp": "2025-03-19T18:00:06Z",
                                "span_attributes": {
                                    "openinference.span.kind": "LLM",
                                    "gen_ai.input.messages": [
                                        {"role": "user", "content": "Run SQL."}
                                    ],
                                    "gen_ai.output.messages": [
                                        {
                                            "role": "assistant",
                                            "tool_calls": [
                                                {
                                                    "id": "call_sql_1",
                                                    "function": {
                                                        "name": "run_sql",
                                                        "arguments": '{"q": "SELECT 1"}',
                                                    },
                                                }
                                            ],
                                        }
                                    ],
                                },
                            },
                            {
                                "span_id": "sp_tool_ok",
                                "span_name": "OkTool",
                                "timestamp": "2025-03-19T18:00:06.500000Z",
                                "status_code": "Ok",
                                "span_attributes": {
                                    "openinference.span.kind": "TOOL",
                                    "tool.name": "run_sql",
                                    "tool.call.id": "call_sql_1",
                                },
                            },
                        ],
                    },
                    {
                        "span_id": "sp_tool_err_by_call_id",
                        "span_name": "RunSqlTool",
                        "timestamp": "2025-03-19T18:00:07Z",
                        "status_code": 2,
                        "span_attributes": {
                            "gen_ai.operation.name": "execute_tool",
                            "gen_ai.tool.name": "run_sql",
                            "gen_ai.tool.call.id": "call_sql_1",
                            "error.type": "PermissionError",
                            "error.message": "read-only replica",
                        },
                    },
                    {
                        "span_id": "sp_llm_tc_2",
                        "span_name": "custom_fetcher",
                        "timestamp": "2025-03-19T18:00:08Z",
                        "span_attributes": {
                            "openinference.span.kind": "LLM",
                            "graph.node.name": "fetch_node",
                            "gen_ai.input.messages": [
                                {"role": "user", "content": "Fetch URL."}
                            ],
                            "gen_ai.output.messages": [
                                {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "call_fetch_1",
                                            "function": {
                                                "name": "visit_page",
                                                "arguments": '{"url": "https://example.com"}',
                                            },
                                        }
                                    ],
                                }
                            ],
                        },
                    },
                    # 4 failing TOOL spans matching only via tool.name (Strategy 3) -> cap at 3
                    *[
                        {
                            "span_id": f"sp_tool_name_err_{i}",
                            "parent_span_id": "sp_unrelated_parent",
                            "span_name": "VisitTool",
                            "timestamp": f"2025-03-19T18:00:09.{i}00000Z",
                            "status_code": "STATUS_CODE_ERROR",
                            "status_message": long_err if i == 0 else f"HTTP 50{i}",
                            "span_attributes": {
                                "openinference.span.kind": "TOOL",
                                "tool.name": "visit_page",
                            },
                        }
                        for i in range(4)
                    ],
                ],
            }
        ],
    }
    trace_file = tmp_path / "full_diag.json"
    trace_file.write_text(json.dumps(trace_doc, indent=2), encoding="utf-8")

    # Default include_text_turns=False: backwards-compatible (only tool-calling turns!)
    rep_default = import_otel_genai(trace_file, deduplicate=False)
    assert [c.metadata["span_id"] for c in rep_default.checkpoints] == [
        "sp_llm_tc_1",
        "sp_llm_tc_2",
    ]
    assert not any("--preserve-trajectory" in w for w in rep_default.warnings)

    # deduplicate=True drops 1 checkpoint sharing ("tr_full_diag", "default") and emits warning
    rep_dedup = import_otel_genai(trace_file, deduplicate=True)
    assert rep_dedup.deduplicated_count == 1
    assert len(rep_dedup.checkpoints) == 1
    assert any(
        "--no-deduplicate" in w and "--preserve-trajectory" in w
        for w in rep_dedup.warnings
    )

    # include_text_turns=True emits ALL 4 LLM turns (2 text-only + 2 tool-calling) and ZERO TOOL/CHAIN/AGENT turns
    rep_full = import_otel_genai(
        trace_file, deduplicate=False, include_text_turns=True
    )
    by_sid = {c.metadata["span_id"]: c for c in rep_full.checkpoints}
    assert list(by_sid.keys()) == [
        "sp_llm_plan",
        "sp_llm_code",
        "sp_llm_tc_1",
        "sp_llm_tc_2",
    ]

    # Gap 5: node_name / agent_name / span_name checks
    assert by_sid["sp_llm_plan"].metadata["node_name"] == "CodeAgent.run"
    assert by_sid["sp_llm_plan"].metadata["agent_name"] == "CodeAgent.run"
    assert "tool_span_errors" not in by_sid["sp_llm_plan"].metadata

    # Step 1 is generic so sp_llm_code walks up to CodeAgent.run
    assert by_sid["sp_llm_code"].metadata["node_name"] == "CodeAgent.run"
    assert by_sid["sp_llm_code"].metadata["agent_name"] == "CodeAgent.run"

    # sql_executor is non-generic CHAIN -> node_name=sql_executor, agent_name=CodeAgent.run
    assert by_sid["sp_llm_tc_1"].metadata["span_name"] == "openai.chat"
    assert by_sid["sp_llm_tc_1"].metadata["node_name"] == "sql_executor"
    assert by_sid["sp_llm_tc_1"].metadata["agent_name"] == "CodeAgent.run"

    # Explicit graph.node.name overrides span_name
    assert by_sid["sp_llm_tc_2"].metadata["span_name"] == "custom_fetcher"
    assert by_sid["sp_llm_tc_2"].metadata["node_name"] == "fetch_node"
    assert by_sid["sp_llm_tc_2"].metadata["agent_name"] == "CodeAgent.run"

    # Gap 6: TOOL-span error projection across all 3 matching strategies + truncation + cap at 3
    code_errs = by_sid["sp_llm_code"].metadata["tool_span_errors"]
    assert len(code_errs) == 1
    assert "page_down:" in code_errs[0] and "TypeError" in code_errs[0]

    sql_errs = by_sid["sp_llm_tc_1"].metadata["tool_span_errors"]
    assert sql_errs == ["run_sql: PermissionError: read-only replica"]

    fetch_errs = by_sid["sp_llm_tc_2"].metadata["tool_span_errors"]
    assert len(fetch_errs) == 3
    assert all(len(e) <= 160 for e in fetch_errs)
    assert fetch_errs[0].startswith("visit_page: ValueError:")
    assert fetch_errs[0].endswith("...")
    assert fetch_errs[1:] == ["visit_page: HTTP 501", "visit_page: HTTP 502"]

    # Standalone generic LLM span with no ancestors keeps span_name without polluting node_name,
    # while non-generic span_name falls back to node_name.
    standalone_path = tmp_path / "standalone.json"
    standalone_path.write_text(
        json.dumps(
            [
                {
                    "trace_id": "tr_sa_1",
                    "span_id": "sp_gen",
                    "span_name": "openai.chat",
                    "attributes": {
                        "gen_ai.input.messages": [{"role": "user", "content": "hi"}],
                        "gen_ai.output.messages": [
                            {"role": "assistant", "content": "hello"}
                        ],
                    },
                },
                {
                    "trace_id": "tr_sa_2",
                    "span_id": "sp_named",
                    "span_name": "invoice_classifier",
                    "attributes": {
                        "gen_ai.input.messages": [{"role": "user", "content": "hi"}],
                        "gen_ai.output.messages": [
                            {"role": "assistant", "content": "classified"}
                        ],
                    },
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    sa_rep = import_otel_genai(
        standalone_path, deduplicate=False, include_text_turns=True
    )
    sa_by_sid = {c.metadata["span_id"]: c for c in sa_rep.checkpoints}
    assert sa_by_sid["sp_gen"].metadata["span_name"] == "openai.chat"
    assert "node_name" not in sa_by_sid["sp_gen"].metadata
    assert "agent_name" not in sa_by_sid["sp_gen"].metadata
    assert sa_by_sid["sp_named"].metadata["span_name"] == "invoice_classifier"
    assert sa_by_sid["sp_named"].metadata["node_name"] == "invoice_classifier"
    assert "agent_name" not in sa_by_sid["sp_named"].metadata


def test_cli_agent_import_preserve_trajectory_and_include_text_turns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from prompt_prism.cli.main import main as cli_main

    # Two multi-turn pretty-printed OTel traces (each with a text turn + a tool turn)
    otel_dir = tmp_path / "otel_traces"
    otel_dir.mkdir()
    for idx in range(2):
        doc = {
            "trace_id": f"tr_cli_{idx}",
            "spans": [
                {
                    "span_id": f"sp_agent_{idx}",
                    "span_name": "CodeAgent.run",
                    "timestamp": f"2025-03-19T19:0{idx}:00Z",
                    "span_attributes": {"openinference.span.kind": "AGENT"},
                    "child_spans": [
                        {
                            "span_id": f"sp_text_{idx}",
                            "span_name": "LiteLLMModel.__call__",
                            "timestamp": f"2025-03-19T19:0{idx}:01Z",
                            "span_attributes": {
                                "openinference.span.kind": "LLM",
                                "llm.input_messages.0.message.role": "user",
                                "llm.input_messages.0.message.content": f"Think {idx}",
                                "llm.output_messages.0.message.role": "assistant",
                                "llm.output_messages.0.message.content": f"Plan {idx}",
                            },
                        },
                        {
                            "span_id": f"sp_tool_{idx}",
                            "span_name": "LiteLLMModel.__call__",
                            "timestamp": f"2025-03-19T19:0{idx}:02Z",
                            "span_attributes": {
                                "openinference.span.kind": "LLM",
                                "llm.input_messages.0.message.role": "user",
                                "llm.input_messages.0.message.content": f"Execute {idx}",
                                "llm.output_messages.0.message.role": "assistant",
                                "llm.output_messages.0.message.tool_calls.0.tool_call.id": f"tc_{idx}",
                                "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "run_sql",
                                "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"q": "SELECT 1"}',
                            },
                        },
                    ],
                }
            ],
        }
        (otel_dir / f"trace_{idx}.json").write_text(
            json.dumps(doc, indent=2), encoding="utf-8"
        )

    out_preserve = tmp_path / "splits_preserve"
    cli_main(
        [
            "agent",
            "import",
            "--from-otel",
            str(otel_dir),
            "--preserve-trajectory",
            "--out-dir",
            str(out_preserve),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["include_text_turns"] is True
    assert payload["preserve_trajectory"] is True
    assert payload["deduplicated_count"] == 0
    assert payload["screen_count"] + payload["holdout_count"] == 4
    screen_cps = load_checkpoints_jsonl(Path(payload["screen_path"]))
    holdout_cps = load_checkpoints_jsonl(Path(payload["holdout_path"]))
    assert {c.session_id for c in screen_cps}.isdisjoint(
        {c.session_id for c in holdout_cps}
    )
    assert len(screen_cps) == 2 and len(holdout_cps) == 2

    # Explicit --include-text-turns without --no-deduplicate still deduplicates (and warns!)
    out_text_dedup = tmp_path / "splits_text_dedup"
    cli_main(
        [
            "agent",
            "import",
            "--from-otel",
            str(otel_dir),
            "--include-text-turns",
            "--out-dir",
            str(out_text_dedup),
        ]
    )
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["ok"] is True
    assert payload2["include_text_turns"] is True
    assert payload2["preserve_trajectory"] is False
    assert payload2["deduplicated_count"] == 2
    assert payload2["screen_count"] + payload2["holdout_count"] == 2
    assert any("--preserve-trajectory" in w for w in payload2["warnings"])

    # Adapter forwarding with --preserve-trajectory preserves text turns & multi-turn trajectory
    out_adapter = tmp_path / "splits_adapter_preserve"
    cli_main(
        [
            "agent",
            "import",
            "--from-otel",
            str(otel_dir),
            "--adapter",
            "langgraph",
            "--preserve-trajectory",
            "--out-dir",
            str(out_adapter),
        ]
    )
    payload3 = json.loads(capsys.readouterr().out)
    assert payload3["ok"] is True
    assert payload3["source_format"] == "langgraph_otel_genai"
    assert payload3["include_text_turns"] is True
    assert payload3["preserve_trajectory"] is True
    assert payload3["screen_count"] + payload3["holdout_count"] == 4

    # split_screen_holdout(allow_multi_turn_per_slice=True) still fails closed on duplicate checkpoint_id
    with pytest.raises(AgentHarnessError) as exc_dup_cid:
        split_screen_holdout(
            [screen_cps[0], screen_cps[0], holdout_cps[0]],
            allow_multi_turn_per_slice=True,
        )
    assert exc_dup_cid.value.code == ErrorCode.SPLIT_LEAKAGE


def test_include_text_turns_parity_for_jsonl_agent_trace_and_tool_name_preservation(
    tmp_path: Path,
) -> None:
    # 1. OpenAI-style JSONL transcript with mixed text-only turns, tool call,
    #    role="tool" carrying standard "name", and a whitespace-only assistant turn.
    jsonl_path = tmp_path / "sess_mixed.jsonl"
    jsonl_lines = [
        {"role": "system", "content": "You are a data assistant."},
        {"role": "user", "content": "Analyze quarterly revenue."},
        {"role": "assistant", "content": "Let me plan the SQL query first."},
        {"role": "user", "content": "Proceed with the query."},
        {
            "role": "assistant",
            "content": "Running SQL now.",
            "tool_calls": [
                {
                    "id": "call_sql_1",
                    "type": "function",
                    "function": {
                        "name": "run_sql",
                        "arguments": '{"query": "SELECT 1"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_sql_1",
            "name": "run_sql",
            "content": '{"rows": [1]}',
        },
        {"role": "assistant", "content": "   "},
        {"role": "assistant", "content": "Quarterly revenue query succeeded."},
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(line) for line in jsonl_lines) + "\n",
        encoding="utf-8",
    )

    # Default include_text_turns=False: backwards-compatible (only tool-calling turn)
    rep_default = import_jsonl_transcripts([jsonl_path], deduplicate=False)
    assert len(rep_default.checkpoints) == 1
    assert rep_default.checkpoints[0].expected_tools == ["run_sql"]

    # include_text_turns=True emits all 3 non-empty assistant turns & links parent_checkpoint_ids
    rep_full = import_sessions(
        jsonl_path, deduplicate=False, include_text_turns=True
    )
    assert len(rep_full.checkpoints) == 3
    cp0, cp1, cp2 = rep_full.checkpoints
    assert cp0.expected_tools == []
    assert cp0.should_trigger_skill is False
    assert "parent_checkpoint_ids" not in cp0.metadata

    assert cp1.expected_tools == ["run_sql"]
    assert cp1.metadata["parent_checkpoint_ids"] == [cp0.checkpoint_id]

    assert cp2.expected_tools == []
    assert cp2.should_trigger_skill is False
    assert cp2.metadata["parent_checkpoint_ids"] == [cp1.checkpoint_id]
    tool_msgs = [m for m in cp2.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_sql_1"
    assert tool_msgs[0]["name"] == "run_sql"

    # Wrapped {"message": {"role": "tool", ...}} transcript line also preserves name & tool_call_id
    wrapped_path = tmp_path / "sess_wrapped.jsonl"
    wrapped_lines = [
        {"message": {"role": "user", "content": "Check health"}},
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_ping",
                        "function": {"name": "ping_service", "arguments": "{}"},
                    }
                ],
            }
        },
        {
            "message": {
                "role": "tool",
                "tool_call_id": "call_ping",
                "name": "ping_service",
                "content": "ok",
            }
        },
        {"message": {"role": "assistant", "content": "Service is healthy."}},
    ]
    wrapped_path.write_text(
        "\n".join(json.dumps(line) for line in wrapped_lines) + "\n",
        encoding="utf-8",
    )
    rep_wrapped = import_jsonl_transcripts(
        [wrapped_path], deduplicate=False, include_text_turns=True
    )
    assert len(rep_wrapped.checkpoints) == 2
    wrapped_tool = [
        m for m in rep_wrapped.checkpoints[1].messages if m.get("role") == "tool"
    ]
    assert wrapped_tool[0]["name"] == "ping_service"
    assert wrapped_tool[0]["tool_call_id"] == "call_ping"

    # 2. agent-trace v1 session with text turns + inline tool_output + tool_result carrying name
    trace_root = tmp_path / "agent_traces_text"
    _write_agent_trace_session(
        trace_root,
        "sess_trace_text",
        meta={"session_id": "sess_trace_text"},
        events=[
            {"event": "user_prompt", "data": {"prompt": "Start workflow"}},
            {"event": "assistant_message", "data": {"content": "Step 1 plan."}},
            {
                "event": "tool_call",
                "data": {
                    "id": "tc_inline",
                    "tool_name": "calc",
                    "tool_input": {"expr": "2+2"},
                    "tool_output": "4",
                },
            },
            {
                "event": "tool_result",
                "name": "post_check",
                "data": {"tool_call_id": "tc_extra", "output": "verified"},
            },
            {"event": "assistant_message", "data": {"content": "Final answer: 4."}},
        ],
    )
    rep_at_default = import_agent_traces(trace_root, deduplicate=False)
    assert len(rep_at_default.checkpoints) == 1
    assert rep_at_default.checkpoints[0].expected_tools == ["calc"]

    rep_at_full = import_sessions(
        trace_root, deduplicate=False, include_text_turns=True
    )
    assert len(rep_at_full.checkpoints) == 3
    at0, at1, at2 = rep_at_full.checkpoints
    assert "parent_checkpoint_ids" not in at0.metadata
    assert at1.metadata["parent_checkpoint_ids"] == [at0.checkpoint_id]
    assert at2.metadata["parent_checkpoint_ids"] == [at1.checkpoint_id]
    at_tools = [m for m in at2.messages if m.get("role") == "tool"]
    assert [m.get("name") for m in at_tools] == ["calc", "post_check"]

    # 3. OTel GenAI message normalization preserves "name" on role="tool" (flat & parts)
    otel_path = tmp_path / "otel_tool_name.json"
    otel_doc = [
        {
            "trace_id": "tr_tool_name",
            "span_id": "sp_1",
            "attributes": {
                "gen_ai.input.messages": [
                    {"role": "user", "content": "Run diagnostics"},
                    {
                        "role": "tool",
                        "tool_call_id": "c_flat",
                        "name": "diag_tool",
                        "content": "flat result",
                    },
                    {
                        "role": "tool",
                        "parts": [
                            {
                                "type": "tool_call_response",
                                "id": "c_part",
                                "name": "part_tool",
                                "response": "part result",
                            }
                        ],
                    },
                ],
                "gen_ai.output.messages": [
                    {"role": "assistant", "content": "Diagnostics complete."}
                ],
            },
        }
    ]
    otel_path.write_text(json.dumps(otel_doc), encoding="utf-8")
    rep_otel = import_otel_genai(
        otel_path, deduplicate=False, include_text_turns=True
    )
    assert len(rep_otel.checkpoints) == 1
    otel_tool_msgs = [
        m for m in rep_otel.checkpoints[0].messages if m.get("role") == "tool"
    ]
    assert [m.get("name") for m in otel_tool_msgs] == ["diag_tool", "part_tool"]
