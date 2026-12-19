"""Unit tests for ``prompt_prism.agent.importers``."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.importers import (
    export_skills_eval,
    import_agent_traces,
    import_jsonl_transcripts,
    import_sessions,
    load_checkpoints_jsonl,
    split_screen_holdout,
    write_checkpoints_jsonl,
)
from prompt_prism.agent.models import CheckpointRecordV1
from prompt_prism.agent.workspace import (
    auto_slice_campaign,
    emit_unified_diff,
    splice_campaign,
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
