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
