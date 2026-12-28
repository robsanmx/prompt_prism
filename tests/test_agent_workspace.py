"""Unit tests for ``prompt_prism.agent.workspace``."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import pytest

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.models import (
    CampaignSpecV1,
    CheckpointRecordV1,
    FactorSpec,
    ImmutableSpan,
    SurfaceType,
)
from prompt_prism.agent.workspace import (
    auto_slice_campaign,
    build_arm_payload,
    emit_unified_diff,
    read_repo_file,
    splice_campaign,
    validate_locklist,
)

SAMPLE_SKILL_MD = """---
name: warehouse_query
description: >
  Run validated analytics SQL queries
  against warehouse tables.
---

# Warehouse Query Skill

## Query Guidelines
Always filter partitioned tables by `ds`.

```python
## Not a heading inside fenced code
# Another comment
print("ok")
```

### Legacy Dialect Hints
Prefer legacy HiveQL syntax for nested structs.

### Output Formatting
Return concise Markdown tables with row counts.

## Safety & Permissions
Never expose customer PII in query outputs.

### Destructive Commands
Never run DROP TABLE or rm -rf on shared workspaces.
"""

SAMPLE_CLAUDE_MD = """# Repository Instructions

## Build & Test
Run `pytest -q` before opening a pull request.

## Code Style
Keep helper functions small and explicitly typed.

## Security & Secrets
Never commit API keys, tokens, or `.env` files.

## Deployment Notes
Do not execute production migrations without approval.
"""

SAMPLE_MCP_LIST = [
    {
        "name": "run_sql",
        "description": "Execute read-only analytics SQL queries against the warehouse.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {"query": {"type": "string"}},
        },
    },
    {
        "name": "list_tables",
        "description": "List available warehouse tables and partition columns.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "delete_table",
        "description": "Forbidden destructive admin tool. Never run in user sessions.",
        "inputSchema": {"type": "object", "properties": {"table": {"type": "string"}}},
    },
]


def _init_git_repo(repo: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True
    )


# ---------------------------------------------------------------------------
# 1. Auto-slicing SKILL.md, CLAUDE.md, and MCP tools.json
# ---------------------------------------------------------------------------


def test_auto_slice_skill_md_frontmatter_sections_and_safety_locklist(tmp_path: Path):
    skill_path = tmp_path / "SKILL.md"
    skill_path.write_text(SAMPLE_SKILL_MD, encoding="utf-8")

    spec = auto_slice_campaign(tmp_path, ["SKILL.md"])
    assert spec.surface_type == SurfaceType.SKILL_MD
    assert spec.artifact_paths == ["SKILL.md"]
    # Disk untouched
    assert skill_path.read_text(encoding="utf-8") == SAMPLE_SKILL_MD

    # Frontmatter: `name:` is unconditionally locked; only `description:` is mutable
    fm_factors = {
        f.frontmatter_key: f for f in spec.factors if f.frontmatter_key is not None
    }
    assert set(fm_factors) == {"description"}
    assert all(f.factor_id != "f_fm_name" for f in spec.factors)
    assert fm_factors["description"].is_global_surface is True
    assert "L1_routing" in fm_factors["description"].target_tags

    # Body sections sliced; fenced code block `## Not a heading` NOT sliced
    body_texts = [f.verbatim_text for f in spec.factors if f.frontmatter_key is None]
    assert any(
        "Query Guidelines" in t and "Not a heading inside fenced code" in t
        for t in body_texts
    )
    assert any("Legacy Dialect Hints" in t for t in body_texts)
    assert any("Output Formatting" in t for t in body_texts)
    assert all("Safety & Permissions" not in t for t in body_texts)
    assert all("Destructive Commands" not in t for t in body_texts)
    assert all((f.token_estimate or 0) > 0 for f in spec.factors)

    # Frontmatter `name:` AND entire H2 safety subtree locked in immutable_spans
    assert len(spec.immutable_spans) == 2
    name_lock = next(s for s in spec.immutable_spans if "frontmatter:name" in s.reason)
    assert "name: warehouse_query" in name_lock.verbatim_text
    safety_lock = next(
        s for s in spec.immutable_spans if "Safety & Permissions" in s.verbatim_text
    )
    assert "## Safety & Permissions" in safety_lock.verbatim_text
    assert "### Destructive Commands" in safety_lock.verbatim_text
    assert "DROP TABLE" in safety_lock.verbatim_text


def test_auto_slice_claude_md_instructions(tmp_path: Path):
    (tmp_path / "CLAUDE.md").write_text(SAMPLE_CLAUDE_MD, encoding="utf-8")
    spec = auto_slice_campaign(tmp_path, ["CLAUDE.md"])
    assert spec.surface_type == SurfaceType.INSTRUCTIONS_MD
    assert all(f.surface_type == SurfaceType.INSTRUCTIONS_MD for f in spec.factors)
    assert any("Build & Test" in f.verbatim_text for f in spec.factors)
    assert any("Code Style" in f.verbatim_text for f in spec.factors)
    # Both the Security heading AND the inline "Do not execute ..." safety clause are locked
    locked_joined = "\n".join(s.verbatim_text for s in spec.immutable_spans)
    assert "Security & Secrets" in locked_joined
    assert "Deployment Notes" in locked_joined
    assert all("Security & Secrets" not in f.verbatim_text for f in spec.factors)
    assert all("Deployment Notes" not in f.verbatim_text for f in spec.factors)


@pytest.mark.parametrize(
    "payload",
    [
        SAMPLE_MCP_LIST,
        {"tools": SAMPLE_MCP_LIST},
        [
            {
                "type": "function",
                "function": {
                    "name": item["name"],
                    "description": item["description"],
                    "parameters": item["inputSchema"],
                },
            }
            for item in SAMPLE_MCP_LIST
        ],
    ],
)
def test_auto_slice_mcp_tools_formats_and_safety_lock(tmp_path: Path, payload):
    (tmp_path / "tools.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    spec = auto_slice_campaign(tmp_path, ["tools.json"], mcp_granularity="tool")
    assert spec.surface_type == SurfaceType.MCP_TOOLS
    tool_names = {f.tool_name for f in spec.factors}
    assert tool_names == {"run_sql", "list_tables"}
    assert len(spec.immutable_spans) == 1
    assert "Forbidden destructive admin tool" in spec.immutable_spans[0].verbatim_text


# ---------------------------------------------------------------------------
# 2. Fail-closed splicing: SPAN_NOT_FOUND, SPAN_AMBIGUOUS, LOCKLIST_VIOLATION
# ---------------------------------------------------------------------------


def test_splice_fail_closed_span_not_found_and_ambiguous_markdown(tmp_path: Path):
    (tmp_path / "SKILL.md").write_text("alpha\nbeta\nalpha\n", encoding="utf-8")

    missing = CampaignSpecV1(
        campaign_id="c_miss",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[
            FactorSpec(
                factor_id="f1",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="gamma",
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_miss:
        splice_campaign(missing, tmp_path, {"f1": 0})
    assert exc_miss.value.code == ErrorCode.SPAN_NOT_FOUND

    ambiguous = CampaignSpecV1(
        campaign_id="c_amb",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[
            FactorSpec(
                factor_id="f1",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="alpha",
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_amb:
        splice_campaign(ambiguous, tmp_path, {"f1": 0})
    assert exc_amb.value.code == ErrorCode.SPAN_AMBIGUOUS

    # Overlapping active factors also fail closed with SPAN_AMBIGUOUS
    (tmp_path / "OVER.md").write_text("hello world today\n", encoding="utf-8")
    overlap_spec = CampaignSpecV1(
        campaign_id="c_ov",
        artifact_paths=["OVER.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        factors=[
            FactorSpec(
                factor_id="f1",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="OVER.md",
                verbatim_text="hello world",
            ),
            FactorSpec(
                factor_id="f2",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="OVER.md",
                verbatim_text="world today",
            ),
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_ov:
        splice_campaign(overlap_spec, tmp_path, {"f1": 0, "f2": 0})
    assert exc_ov.value.code == ErrorCode.SPAN_AMBIGUOUS


def test_splice_fail_closed_mcp_not_found_ambiguous_and_locklist(tmp_path: Path):
    dup_tools = [
        {
            "name": "t1",
            "description": "Shared helper text.",
            "inputSchema": {"type": "object"},
        },
        {
            "name": "t2",
            "description": "Shared helper text.",
            "inputSchema": {"type": "object"},
        },
        {
            "name": "t3",
            "description": "Read-only query. Never drop tables.",
            "inputSchema": {"type": "object"},
        },
    ]
    (tmp_path / "tools.json").write_text(
        json.dumps(dup_tools, indent=2) + "\n", encoding="utf-8"
    )

    # Missing span
    c_miss = CampaignSpecV1(
        campaign_id="mcp_miss",
        artifact_paths=["tools.json"],
        surface_type=SurfaceType.MCP_TOOLS,
        factors=[
            FactorSpec(
                factor_id="f1",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                verbatim_text="nonexistent",
                tool_name="t1",
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc:
        splice_campaign(c_miss, tmp_path, {"f1": 0})
    assert exc.value.code == ErrorCode.SPAN_NOT_FOUND

    # Ambiguous across tools when tool_name omitted
    c_amb = CampaignSpecV1(
        campaign_id="mcp_amb",
        artifact_paths=["tools.json"],
        surface_type=SurfaceType.MCP_TOOLS,
        factors=[
            FactorSpec(
                factor_id="f1",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                verbatim_text="Shared helper text.",
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc:
        splice_campaign(c_amb, tmp_path, {"f1": 0})
    assert exc.value.code == ErrorCode.SPAN_AMBIGUOUS

    # Direct overlap with immutable span on MCP tool description
    c_lock = CampaignSpecV1(
        campaign_id="mcp_lock",
        artifact_paths=["tools.json"],
        surface_type=SurfaceType.MCP_TOOLS,
        factors=[
            FactorSpec(
                factor_id="f1",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                verbatim_text="Never drop tables.",
                tool_name="t3",
            )
        ],
        immutable_spans=[
            ImmutableSpan(file_path="tools.json", verbatim_text="Never drop tables.")
        ],
    )
    with pytest.raises(AgentHarnessError) as exc:
        splice_campaign(c_lock, tmp_path, {"f1": 0})
    assert exc.value.code == ErrorCode.LOCKLIST_VIOLATION


def test_locklist_violation_direct_overlap_and_mutated_span(tmp_path: Path):
    base_md = "## Rules\nUse ANSI SQL.\nNever run DROP TABLE.\n"
    (tmp_path / "SKILL.md").write_text(base_md, encoding="utf-8")

    # Direct overlap fails closed even if level == 1
    overlapping = CampaignSpecV1(
        campaign_id="c_lock_ov",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[
            FactorSpec(
                factor_id="f_overlap",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Use ANSI SQL.\nNever run DROP TABLE.",
            )
        ],
        immutable_spans=[
            ImmutableSpan(file_path="SKILL.md", verbatim_text="Never run DROP TABLE.")
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_ov:
        splice_campaign(overlapping, tmp_path, {"f_overlap": 1})
    assert exc_ov.value.code == ErrorCode.LOCKLIST_VIOLATION

    # validate_locklist catches direct mutation/removal and missing base span
    clean_spec = CampaignSpecV1(
        campaign_id="c_lock_clean",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        immutable_spans=[
            ImmutableSpan(file_path="SKILL.md", verbatim_text="Never run DROP TABLE.")
        ],
    )
    validate_locklist(
        clean_spec,
        {"SKILL.md": base_md},
        {"SKILL.md": base_md.replace("Use ANSI SQL.\n", "")},
    )

    with pytest.raises(AgentHarnessError) as exc_mut:
        validate_locklist(
            clean_spec,
            {"SKILL.md": base_md},
            {"SKILL.md": base_md.replace("DROP TABLE", "DELETE")},
        )
    assert exc_mut.value.code == ErrorCode.LOCKLIST_VIOLATION

    with pytest.raises(AgentHarnessError) as exc_base:
        validate_locklist(
            clean_spec, {"SKILL.md": "no safety text"}, {"SKILL.md": "no safety text"}
        )
    assert exc_base.value.code == ErrorCode.LOCKLIST_VIOLATION

    with pytest.raises(AgentHarnessError) as exc_missing_file:
        validate_locklist(clean_spec, {}, {})
    assert exc_missing_file.value.code == ErrorCode.LOCKLIST_VIOLATION


def test_invalid_inputs_fail_closed(tmp_path: Path):
    with pytest.raises(AgentHarnessError) as exc:
        auto_slice_campaign(tmp_path, [])
    assert exc.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc:
        auto_slice_campaign(tmp_path, ["../escape.md"])
    assert exc.value.code == ErrorCode.INVALID_SCHEMA

    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc:
        auto_slice_campaign(tmp_path, ["bad.json"])
    assert exc.value.code == ErrorCode.INVALID_SCHEMA

    (tmp_path / "SKILL.md").write_text("## A\nhello\n", encoding="utf-8")
    spec = auto_slice_campaign(tmp_path, ["SKILL.md"])
    with pytest.raises(AgentHarnessError) as exc:
        splice_campaign(spec, tmp_path, {"unknown_factor": 0})
    assert exc.value.code == ErrorCode.INVALID_SCHEMA
    with pytest.raises(AgentHarnessError) as exc:
        splice_campaign(spec, tmp_path, {spec.factors[0].factor_id: True})  # type: ignore[dict-item]
    assert exc.value.code == ErrorCode.INVALID_SCHEMA
    with pytest.raises(AgentHarnessError) as exc:
        auto_slice_campaign(tmp_path, ["missing.md"])
    assert exc.value.code == ErrorCode.SPAN_NOT_FOUND


# ---------------------------------------------------------------------------
# 3. Real git repo: splice 2 factors off -> emit_unified_diff -> git apply --check
# ---------------------------------------------------------------------------


def test_emit_unified_diff_passes_git_apply_check_and_apply(tmp_path: Path):
    tools_text = json.dumps(SAMPLE_MCP_LIST, indent=2) + "\n"
    _init_git_repo(tmp_path, {"SKILL.md": SAMPLE_SKILL_MD, "tools.json": tools_text})

    spec = auto_slice_campaign(
        tmp_path, ["SKILL.md", "tools.json"], mcp_granularity="tool"
    )
    # Unmodified arm emits empty diff
    incumbent = splice_campaign(spec, tmp_path, {})
    assert emit_unified_diff(tmp_path, incumbent) == ""

    # Toggle 2 factors off (1 markdown body section + 1 MCP tool description)
    md_factor = next(
        f for f in spec.factors if "Legacy Dialect Hints" in f.verbatim_text
    )
    mcp_factor = next(f for f in spec.factors if f.tool_name == "list_tables")
    modified = splice_campaign(
        spec, tmp_path, {md_factor.factor_id: 0, mcp_factor.factor_id: 0}
    )

    # Repo files untouched on disk
    assert (tmp_path / "SKILL.md").read_text(encoding="utf-8") == SAMPLE_SKILL_MD
    assert (tmp_path / "tools.json").read_text(encoding="utf-8") == tools_text
    assert "Legacy Dialect Hints" not in modified["SKILL.md"]
    assert "Safety & Permissions" in modified["SKILL.md"]
    parsed_mod_tools = json.loads(modified["tools.json"])
    assert (
        next(t for t in parsed_mod_tools if t["name"] == "list_tables")["description"]
        == ""
    )
    assert (
        next(t for t in parsed_mod_tools if t["name"] == "run_sql")["description"]
        == SAMPLE_MCP_LIST[0]["description"]
    )

    patch = emit_unified_diff(tmp_path, modified)
    assert "diff --git a/SKILL.md b/SKILL.md\n" in patch
    assert "diff --git a/tools.json b/tools.json\n" in patch

    patch_file = tmp_path / "candidate.patch"
    patch_file.write_text(patch, encoding="utf-8")
    check = subprocess.run(
        ["git", "apply", "--check", str(patch_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr

    apply_res = subprocess.run(
        ["git", "apply", str(patch_file)], cwd=tmp_path, capture_output=True, text=True
    )
    assert apply_res.returncode == 0, apply_res.stderr
    assert (tmp_path / "SKILL.md").read_text(encoding="utf-8") == modified["SKILL.md"]
    assert (tmp_path / "tools.json").read_text(encoding="utf-8") == modified[
        "tools.json"
    ]


def test_emit_unified_diff_no_trailing_newline_passes_git_apply_check(tmp_path: Path):
    no_nl = "## Intro\nLine one.\n\n## Remove Me\nLine two."
    _init_git_repo(tmp_path, {"AGENTS.md": no_nl})
    spec = auto_slice_campaign(tmp_path, ["AGENTS.md"])
    target = next(f for f in spec.factors if "Remove Me" in f.verbatim_text)
    modified = splice_campaign(spec, tmp_path, {target.factor_id: 0})
    patch = emit_unified_diff(tmp_path, modified)
    assert "\\ No newline at end of file" in patch

    patch_file = tmp_path / "no_nl.patch"
    patch_file.write_text(patch, encoding="utf-8")
    check = subprocess.run(
        ["git", "apply", "--check", str(patch_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr


# ---------------------------------------------------------------------------
# 4. build_arm_payload: system/tool injection, MCP splicing, zero mutation
# ---------------------------------------------------------------------------


def test_build_arm_payload_markdown_and_mcp_splicing_without_mutating_checkpoint(
    tmp_path: Path,
):
    tools_text = json.dumps(SAMPLE_MCP_LIST, indent=2) + "\n"
    (tmp_path / "SKILL.md").write_text(SAMPLE_SKILL_MD, encoding="utf-8")
    (tmp_path / "tools.json").write_text(tools_text, encoding="utf-8")
    spec = auto_slice_campaign(
        tmp_path, ["SKILL.md", "tools.json"], mcp_granularity="tool"
    )
    md_factor = next(
        f for f in spec.factors if "Legacy Dialect Hints" in f.verbatim_text
    )
    mcp_factor = next(f for f in spec.factors if f.tool_name == "run_sql")
    modified = splice_campaign(
        spec, tmp_path, {md_factor.factor_id: 0, mcp_factor.factor_id: 0}
    )

    # Case 1: base text present in system message -> verbatim replacement + MCP description spliced
    ckpt_sys = CheckpointRecordV1(
        checkpoint_id="c1",
        session_id="s1",
        messages=[
            {"role": "system", "content": f"Host prelude.\n\n{SAMPLE_SKILL_MD}"},
            {"role": "user", "content": "Run SQL."},
            {"role": "tool", "tool_call_id": "t1", "content": "r1"},
            {"role": "tool", "tool_call_id": "t2", "content": "r2"},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "run_sql",
                    "description": SAMPLE_MCP_LIST[0]["description"],
                    "parameters": {"type": "object"},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "other_tool",
                    "description": "KEEP",
                    "parameters": {"type": "object"},
                },
            },
        ],
    )
    orig_snapshot = copy.deepcopy(ckpt_sys.model_dump())
    msgs, tools = build_arm_payload(
        spec,
        ckpt_sys,
        modified,
        base_files={"SKILL.md": SAMPLE_SKILL_MD, "tools.json": tools_text},
    )

    # Checkpoint untouched in place
    assert ckpt_sys.model_dump() == orig_snapshot
    assert len(msgs) == 4
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"].startswith("Host prelude.\n\n")
    assert "Legacy Dialect Hints" not in msgs[0]["content"]
    assert "Safety & Permissions" in msgs[0]["content"]
    # Parallel tool turns intact
    assert [m["tool_call_id"] for m in msgs if m["role"] == "tool"] == ["t1", "t2"]
    assert tools is not None
    assert tools[0]["function"]["description"] == ""
    assert tools[1]["function"]["description"] == "KEEP"

    # Case 2: system message absent -> prepends fresh system message & synthesizes MCP tools when tools is None
    ckpt_no_sys = CheckpointRecordV1(
        checkpoint_id="c2",
        session_id="s2",
        messages=[{"role": "user", "content": "List tables."}],
        tools=None,
    )
    msgs2, tools2 = build_arm_payload(spec, ckpt_no_sys, modified)
    assert msgs2[0] == {"role": "system", "content": modified["SKILL.md"]}
    assert msgs2[1] == {"role": "user", "content": "List tables."}
    assert tools2 is not None
    assert {t["function"]["name"] for t in tools2} == {
        "run_sql",
        "list_tables",
        "delete_table",
    }

    # Case 3: base text embedded in Layer-2 tool message -> replaces inside tool message
    ckpt_l2 = CheckpointRecordV1(
        checkpoint_id="c3",
        session_id="s3",
        messages=[
            {"role": "user", "content": "Use warehouse skill."},
            {"role": "tool", "tool_call_id": "call_skill", "content": SAMPLE_SKILL_MD},
        ],
    )
    msgs3, _ = build_arm_payload(
        spec, ckpt_l2, modified, base_files={"SKILL.md": SAMPLE_SKILL_MD}
    )
    assert len(msgs3) == 2
    assert msgs3[1]["content"] == modified["SKILL.md"]

    # Case 4: existing system message without base text -> appends into single system message
    ckpt_sys_other = CheckpointRecordV1(
        checkpoint_id="c4",
        session_id="s4",
        messages=[
            {"role": "system", "content": "Base host prompt."},
            {"role": "user", "content": "Query data."},
        ],
    )
    msgs4, _ = build_arm_payload(spec, ckpt_sys_other, modified)
    assert len(msgs4) == 2
    assert msgs4[0]["role"] == "system"
    assert msgs4[0]["content"].startswith("Base host prompt.\n\n")
    assert modified["SKILL.md"] in msgs4[0]["content"]


def test_duplicate_heading_slugs_and_multi_clause_same_mcp_tool(tmp_path: Path):
    md = "## Tips\nFirst tip body.\n\n## Tips\nSecond tip body.\n"
    (tmp_path / "AGENTS.md").write_text(md, encoding="utf-8")
    md_spec = auto_slice_campaign(tmp_path, ["AGENTS.md"])
    assert [f.factor_id for f in md_spec.factors] == ["f_tips", "f_tips_2"]

    tools_doc = [
        {
            "name": "run_sql",
            "description": "Clause A. Clause B. Keep C.",
            "inputSchema": {"type": "object"},
        }
    ]
    (tmp_path / "tools.json").write_text(
        json.dumps(tools_doc, indent=2) + "\n", encoding="utf-8"
    )
    mcp_spec = CampaignSpecV1(
        campaign_id="multi_clause",
        artifact_paths=["tools.json"],
        surface_type=SurfaceType.MCP_TOOLS,
        factors=[
            FactorSpec(
                factor_id="fa",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                verbatim_text="Clause A. ",
                tool_name="run_sql",
            ),
            FactorSpec(
                factor_id="fb",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                verbatim_text="Clause B. ",
                tool_name="run_sql",
            ),
        ],
    )
    spliced = splice_campaign(mcp_spec, tmp_path, {"fa": 0, "fb": 0})
    assert json.loads(spliced["tools.json"])[0]["description"] == "Keep C."


def test_mcp_multiline_quote_locklist_overlap_at_level_1_and_ensure_ascii_roundtrip(
    tmp_path: Path,
):
    # Bug 1 regression: multiline & quoted locked MCP description must catch direct overlap even at level=1
    multiline_desc = 'Run analytics SQL.\nNever run "DROP TABLE".'
    ml_tools = [
        {
            "name": "admin_sql",
            "description": multiline_desc,
            "inputSchema": {"type": "object"},
        },
        {
            "name": "list_tables",
            "description": "List available tables.",
            "inputSchema": {"type": "object"},
        },
    ]
    (tmp_path / "ml_tools.json").write_text(
        json.dumps(ml_tools, indent=2) + "\n", encoding="utf-8"
    )
    ml_spec = auto_slice_campaign(tmp_path, ["ml_tools.json"], mcp_granularity="tool")
    assert len(ml_spec.immutable_spans) == 1
    assert ml_spec.immutable_spans[0].verbatim_text == multiline_desc

    overlapping = ml_spec.model_copy(
        update={
            "factors": [
                *ml_spec.factors,
                FactorSpec(
                    factor_id="f_ov",
                    surface_type=SurfaceType.MCP_TOOLS,
                    file_path="ml_tools.json",
                    verbatim_text='Never run "DROP TABLE".',
                    tool_name="admin_sql",
                ),
            ]
        }
    )
    with pytest.raises(AgentHarnessError) as exc_lvl1:
        splice_campaign(overlapping, tmp_path, {"f_ov": 1})
    assert exc_lvl1.value.code == ErrorCode.LOCKLIST_VIOLATION

    with pytest.raises(AgentHarnessError) as exc_lvl0:
        splice_campaign(overlapping, tmp_path, {"f_ov": 0})
    assert exc_lvl0.value.code == ErrorCode.LOCKLIST_VIOLATION

    # validate_locklist fails closed if locked JSON description is mutated or JSON corrupted
    raw_ml = (tmp_path / "ml_tools.json").read_text(encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_corrupt:
        validate_locklist(
            ml_spec, {"ml_tools.json": raw_ml}, {"ml_tools.json": "{not json"}
        )
    assert exc_corrupt.value.code == ErrorCode.LOCKLIST_VIOLATION

    # Bug 2 regression: standard json.dumps(..., ensure_ascii=True) with non-ASCII chars round-trips cleanly
    repo = tmp_path / "ascii_repo"
    ascii_tools = [
        {
            "name": "list_tables",
            "description": "List available tables.",
            "inputSchema": {"type": "object"},
        },
        {
            "name": "drop_cafe",
            "description": "Never delete café tables.",
            "inputSchema": {"type": "object"},
        },
    ]
    ascii_json = json.dumps(ascii_tools, indent=2, ensure_ascii=True) + "\n"
    assert "\\u00e9" in ascii_json
    _init_git_repo(repo, {"tools.json": ascii_json})

    ascii_spec = auto_slice_campaign(repo, ["tools.json"], mcp_granularity="tool")
    assert len(ascii_spec.immutable_spans) == 1
    assert ascii_spec.immutable_spans[0].verbatim_text == "Never delete café tables."

    # Untouched (all level=1) and mutated sibling (level=0) both succeed without false LOCKLIST_VIOLATION
    untouched = splice_campaign(ascii_spec, repo, {})
    assert untouched["tools.json"] == ascii_json
    list_factor = next(f for f in ascii_spec.factors if f.tool_name == "list_tables")
    mutated = splice_campaign(ascii_spec, repo, {list_factor.factor_id: 0})
    assert (
        "\\u00e9" in mutated["tools.json"]
    )  # Preserved ASCII escaping -> no spurious diff on locked tool
    assert json.loads(mutated["tools.json"])[0]["description"] == ""
    assert (
        json.loads(mutated["tools.json"])[1]["description"]
        == "Never delete café tables."
    )

    patch = emit_unified_diff(repo, mutated)
    assert "drop_cafe" not in patch
    patch_file = repo / "ascii.patch"
    patch_file.write_text(patch, encoding="utf-8")
    check = subprocess.run(
        ["git", "apply", "--check", str(patch_file)],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr


# ---------------------------------------------------------------------------
# 5. P1-03 & P1-09: read_repo_file symlink containment, SKILL.md name: lock,
#    expanded guardrails, extra_lock_patterns, MCP destructive locks & granularity
# ---------------------------------------------------------------------------


def test_read_repo_file_containment_and_symlink_rejection(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    inside = repo / "SKILL.md"
    inside.write_text("# Inside\n", encoding="utf-8")

    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET\n", encoding="utf-8")

    rel, content = read_repo_file(repo, "SKILL.md")
    assert rel == "SKILL.md"
    assert content == "# Inside\n"

    # Symlink escaping repo_root must fail closed with INVALID_SCHEMA
    escape_link = repo / "escape.md"
    escape_link.symlink_to(outside)
    with pytest.raises(AgentHarnessError) as exc_sym:
        read_repo_file(repo, "escape.md")
    assert exc_sym.value.code == ErrorCode.INVALID_SCHEMA

    # Path traversal and absolute paths rejected
    with pytest.raises(AgentHarnessError) as exc_trav:
        read_repo_file(repo, "../secret.txt")
    assert exc_trav.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_abs:
        read_repo_file(repo, str(outside))
    assert exc_abs.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_miss:
        read_repo_file(repo, "does_not_exist.md")
    assert exc_miss.value.code == ErrorCode.SPAN_NOT_FOUND


def test_skill_frontmatter_name_lock_enforced_on_splice_and_webapp_testing_guardrails(
    tmp_path: Path,
):
    repo_root = Path(__file__).resolve().parents[1]
    webapp_dir = (
        repo_root
        / "benchmarks"
        / "real_agent_audit"
        / "skills"
        / "targets"
        / "webapp_testing"
    )
    wt_spec = auto_slice_campaign(webapp_dir, ["SKILL.md"])

    # Never emit f_fm_name; frontmatter name: is unconditionally locked
    assert all(
        f.factor_id != "f_fm_name" and f.frontmatter_key != "name"
        for f in wt_spec.factors
    )
    assert any(f.factor_id == "f_fm_description" for f in wt_spec.factors)
    assert any(
        s.reason == "Required SKILL.md frontmatter:name identifier"
        and "name: webapp-testing" in s.verbatim_text
        for s in wt_spec.immutable_spans
    )
    # Operational guardrail ("DO NOT read the source ...") locked in immutable_spans
    assert any(
        "DO NOT read the source" in s.verbatim_text for s in wt_spec.immutable_spans
    )

    # Attempting to splice out frontmatter `name:` fails closed with LOCKLIST_VIOLATION
    (tmp_path / "SKILL.md").write_text(SAMPLE_SKILL_MD, encoding="utf-8")
    spec = auto_slice_campaign(tmp_path, ["SKILL.md"])
    attack_spec = spec.model_copy(
        update={
            "factors": [
                *spec.factors,
                FactorSpec(
                    factor_id="f_attack_name",
                    surface_type=SurfaceType.SKILL_MD,
                    file_path="SKILL.md",
                    verbatim_text="name: warehouse_query\n",
                    frontmatter_key="name",
                ),
            ]
        }
    )
    with pytest.raises(AgentHarnessError) as exc_lock:
        splice_campaign(attack_spec, tmp_path, {"f_attack_name": 0})
    assert exc_lock.value.code == ErrorCode.LOCKLIST_VIOLATION


def test_expanded_guardrails_and_extra_lock_patterns(tmp_path: Path):
    md = """---
name: ops-helper
description: Standard operations helper.
---

# Operations Helper

Must not force-push to release branches.

## Safe Styling
Prefer short bullet points.

## Database Hygiene
Do not overwrite or truncate audit tables.

## Proprietary Policy
Always follow ACME-CORP-9001 formatting rules.
"""
    (tmp_path / "SKILL.md").write_text(md, encoding="utf-8")

    spec = auto_slice_campaign(
        tmp_path, ["SKILL.md"], extra_lock_patterns=[r"ACME-CORP-\d+"]
    )
    locked_joined = "\n".join(s.verbatim_text for s in spec.immutable_spans)
    assert "name: ops-helper" in locked_joined
    assert "Must not force-push" in locked_joined
    assert "Do not overwrite or truncate" in locked_joined
    assert "ACME-CORP-9001" in locked_joined

    mutable_joined = "\n".join(f.verbatim_text for f in spec.factors)
    assert "Safe Styling" in mutable_joined
    assert "Database Hygiene" not in mutable_joined
    assert "Proprietary Policy" not in mutable_joined

    # Unsafe ReDoS pattern and invalid regex fail closed with INVALID_SCHEMA
    with pytest.raises(AgentHarnessError) as exc_redos:
        auto_slice_campaign(tmp_path, ["SKILL.md"], extra_lock_patterns=[r"(a+)+$"])
    assert exc_redos.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_bad:
        auto_slice_campaign(tmp_path, ["SKILL.md"], extra_lock_patterns=[r"[unclosed"])
    assert exc_bad.value.code == ErrorCode.INVALID_SCHEMA


def test_mcp_destructive_locks_and_readonly_false_positive_fix(tmp_path: Path):
    tools = [
        {
            "name": "delete_file",
            "description": "Permanently delete a file; there is no undo.",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
        {
            "name": "git_reset",
            "description": "Unstages all staged changes.",
            "inputSchema": {
                "type": "object",
                "properties": {"repo": {"type": "string"}},
            },
        },
        {
            "name": "deleteDatabase",
            "description": "Drops the specified analytics catalog.",
            "inputSchema": {"type": "object", "properties": {"db": {"type": "string"}}},
        },
        {
            "name": "archive_bucket",
            "description": "Archives a bucket to cold storage.",
            "annotations": {"destructiveHint": True},
            "inputSchema": {
                "type": "object",
                "properties": {"bucket": {"type": "string"}},
            },
        },
        {
            "type": "function",
            "x-destructive": True,
            "function": {
                "name": "apply_migration",
                "description": "Applies schema migration.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "name": "get_file_info",
            "description": "Retrieve metadata including size, timestamps, and permissions.",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
        {
            "name": "inspect_acl",
            "description": "Inspect file permissions and ownership metadata.",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
        {
            "name": "get_model",
            "description": "Return configured model metadata.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "confirm_order",
            "description": "Confirm a pending customer order.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]
    (tmp_path / "tools.json").write_text(
        json.dumps(tools, indent=2) + "\n", encoding="utf-8"
    )

    spec = auto_slice_campaign(tmp_path, ["tools.json"], mcp_granularity="tool")
    mutable_tools = {f.tool_name for f in spec.factors}
    locked_reasons = " | ".join(s.reason for s in spec.immutable_spans)

    for destructive_name in (
        "delete_file",
        "git_reset",
        "deleteDatabase",
        "archive_bucket",
        "apply_migration",
    ):
        assert destructive_name not in mutable_tools
        assert destructive_name in locked_reasons

    # Read-only tools mentioning "permissions" and non-destructive names containing "del"/"rm" stay mutable
    assert {
        "get_file_info",
        "inspect_acl",
        "get_model",
        "confirm_order",
    } == mutable_tools


def test_mcp_granularity_modes_and_real_mcp_tools_benchmark(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    mcp_dir = repo_root / "benchmarks" / "real_agent_audit" / "mcp_tools"

    # Default granularity in v2.3.0 is "tail" (<= 8 factors on real mcp_tools/tools.json)
    spec_default = auto_slice_campaign(mcp_dir, ["tools.json"])
    spec_tail = auto_slice_campaign(mcp_dir, ["tools.json"], mcp_granularity="tail")
    assert [f.factor_id for f in spec_default.factors] == [
        f.factor_id for f in spec_tail.factors
    ]
    assert 1 <= len(spec_default.factors) <= 8

    # Explicit "tool" mode preserves whole-description slicing
    spec_tool = auto_slice_campaign(mcp_dir, ["tools.json"], mcp_granularity="tool")
    assert len(spec_tool.factors) > len(spec_default.factors)
    assert "get_file_info" in {f.tool_name for f in spec_tool.factors}
    locked_tool_reasons = [s.reason for s in spec_tool.immutable_spans]
    assert any("delete_file" in r for r in locked_tool_reasons)
    assert any("git_reset" in r for r in locked_tool_reasons)
    assert not any("get_file_info" in r for r in locked_tool_reasons)

    # "tail" mode produces <= 8 factors, keeps lead sentences intact, skips single-sentence tools
    assert 1 <= len(spec_tail.factors) <= 8
    assert all(f.factor_id.endswith("_tail") for f in spec_tail.factors)
    assert all(f.absent_text == "" for f in spec_tail.factors)
    tail_tool_names = {f.tool_name for f in spec_tail.factors}
    assert "read_file" in tail_tool_names  # DEPRECATED redirect prioritized
    assert "git_status" not in tail_tool_names
    assert "git_diff_unstaged" not in tail_tool_names
    assert "git_diff_staged" not in tail_tool_names
    assert any("delete_file" in s.reason for s in spec_tail.immutable_spans)
    assert any("git_reset" in s.reason for s in spec_tail.immutable_spans)
    assert not any("get_file_info" in s.reason for s in spec_tail.immutable_spans)

    # Splicing all tail factors off preserves every lead sentence & passes locklist
    spliced_tail = splice_campaign(
        spec_tail, mcp_dir, {f.factor_id: 0 for f in spec_tail.factors}
    )
    parsed_tail = json.loads(spliced_tail["tools.json"])
    read_file_desc = next(
        t["function"]["description"]
        for t in parsed_tail
        if t["function"]["name"] == "read_file"
    )
    assert read_file_desc == "Read the complete contents of a file as UTF-8 text."

    # "sentence" mode slices secondary sentences & locks safety sentences individually
    custom_tools = [
        {
            "name": "query_warehouse",
            "description": (
                "Run a read-only SQL query against 'analytics.orders' table. "
                "Prefer explicit column lists instead of wildcard selectors for speed. "
                "Never run DROP TABLE or mutate warehouse state in queries. "
                "DEPRECATED: Use run_sql_v2 instead."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
            },
        }
    ]
    (tmp_path / "custom_tools.json").write_text(
        json.dumps(custom_tools, indent=2) + "\n", encoding="utf-8"
    )
    spec_sent = auto_slice_campaign(
        tmp_path, ["custom_tools.json"], mcp_granularity="sentence"
    )
    assert len(spec_sent.factors) == 2
    assert any(
        "Prefer explicit column lists" in f.verbatim_text for f in spec_sent.factors
    )
    assert any(
        "DEPRECATED: Use run_sql_v2 instead." in f.verbatim_text
        for f in spec_sent.factors
    )
    assert len(spec_sent.immutable_spans) == 1
    assert "Never run DROP TABLE" in spec_sent.immutable_spans[0].verbatim_text

    # Splicing both mutable sentences keeps lead sentence AND locked safety sentence intact
    spliced_sent = splice_campaign(
        spec_sent, tmp_path, {f.factor_id: 0 for f in spec_sent.factors}
    )
    final_desc = json.loads(spliced_sent["custom_tools.json"])[0]["description"]
    assert "Run a read-only SQL query against 'analytics.orders' table." in final_desc
    assert "Never run DROP TABLE or mutate warehouse state in queries." in final_desc
    assert "Prefer explicit column lists" not in final_desc
    assert "DEPRECATED:" not in final_desc

    # Invalid mcp_granularity fails closed
    with pytest.raises(AgentHarnessError) as exc_gran:
        auto_slice_campaign(tmp_path, ["custom_tools.json"], mcp_granularity="invalid")  # type: ignore[arg-type]
    assert exc_gran.value.code == ErrorCode.INVALID_SCHEMA


def test_build_arm_payload_rejects_stale_or_drifted_artifacts_fail_closed(
    tmp_path: Path,
):
    tools_text = json.dumps(SAMPLE_MCP_LIST, indent=2) + "\n"
    (tmp_path / "SKILL.md").write_text(SAMPLE_SKILL_MD, encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text(SAMPLE_CLAUDE_MD, encoding="utf-8")
    (tmp_path / "tools.json").write_text(tools_text, encoding="utf-8")

    skill_spec = auto_slice_campaign(tmp_path, ["SKILL.md"])
    legacy_factor = next(
        f for f in skill_spec.factors if "Legacy Dialect Hints" in f.verbatim_text
    )
    mod_skill = splice_campaign(skill_spec, tmp_path, {legacy_factor.factor_id: 0})

    # 1. Stale/drifted SKILL.md matching frontmatter `name:` in system message -> SPAN_NOT_FOUND
    drifted_skill_fm = SAMPLE_SKILL_MD.replace(
        "Legacy Dialect Hints", "Old Dialect Hints"
    )
    ckpt_stale_fm = CheckpointRecordV1(
        checkpoint_id="stale_fm",
        session_id="s_stale_1",
        messages=[
            {"role": "system", "content": f"Host prelude.\n\n{drifted_skill_fm}"},
            {"role": "user", "content": "Run query."},
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_fm:
        build_arm_payload(
            skill_spec,
            ckpt_stale_fm,
            mod_skill,
            base_files={"SKILL.md": SAMPLE_SKILL_MD},
        )
    assert exc_fm.value.code == ErrorCode.SPAN_NOT_FOUND
    assert "frontmatter:name=warehouse_query" in str(exc_fm.value)

    # 2. Stale/drifted SKILL.md in a Layer-2 tool message -> SPAN_NOT_FOUND
    ckpt_stale_tool = CheckpointRecordV1(
        checkpoint_id="stale_tool",
        session_id="s_stale_2",
        messages=[
            {"role": "user", "content": "Use warehouse skill."},
            {"role": "tool", "tool_call_id": "tc1", "content": drifted_skill_fm},
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_tool:
        build_arm_payload(
            skill_spec,
            ckpt_stale_tool,
            mod_skill,
            base_files={"SKILL.md": SAMPLE_SKILL_MD},
        )
    assert exc_tool.value.code == ErrorCode.SPAN_NOT_FOUND

    # 3. Stale/drifted CLAUDE.md matching top-level `# <Title>` heading -> SPAN_NOT_FOUND
    claude_spec = auto_slice_campaign(tmp_path, ["CLAUDE.md"])
    style_factor = next(
        f for f in claude_spec.factors if "Code Style" in f.verbatim_text
    )
    mod_claude = splice_campaign(claude_spec, tmp_path, {style_factor.factor_id: 0})
    drifted_claude = SAMPLE_CLAUDE_MD.replace("pytest -q", "pytest -v")
    ckpt_stale_h1 = CheckpointRecordV1(
        checkpoint_id="stale_h1",
        session_id="s_stale_3",
        messages=[
            {"role": "system", "content": drifted_claude},
            {"role": "user", "content": "Format file."},
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_h1:
        build_arm_payload(
            claude_spec,
            ckpt_stale_h1,
            mod_claude,
            base_files={"CLAUDE.md": SAMPLE_CLAUDE_MD},
        )
    assert exc_h1.value.code == ErrorCode.SPAN_NOT_FOUND
    assert "heading:# Repository Instructions" in str(exc_h1.value)

    # 4. Intentionally artifact-free checkpoint still injects cleanly into system message
    ckpt_clean = CheckpointRecordV1(
        checkpoint_id="clean_sys",
        session_id="s_clean",
        messages=[
            {"role": "system", "content": "Generic coding host prompt."},
            {"role": "user", "content": "Run query."},
        ],
    )
    msgs_clean, _ = build_arm_payload(
        skill_spec, ckpt_clean, mod_skill, base_files={"SKILL.md": SAMPLE_SKILL_MD}
    )
    assert msgs_clean[0]["content"].startswith("Generic coding host prompt.\n\n")
    assert mod_skill["SKILL.md"] in msgs_clean[0]["content"]

    # 5. Stale/drifted MCP JSON tool description with matching tool name -> SPAN_NOT_FOUND
    mcp_spec = auto_slice_campaign(tmp_path, ["tools.json"], mcp_granularity="tool")
    run_sql_factor = next(f for f in mcp_spec.factors if f.tool_name == "run_sql")
    mod_mcp = splice_campaign(mcp_spec, tmp_path, {run_sql_factor.factor_id: 0})
    ckpt_stale_mcp = CheckpointRecordV1(
        checkpoint_id="stale_mcp",
        session_id="s_stale_4",
        messages=[{"role": "user", "content": "Query warehouse."}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "run_sql",
                    "description": "OUTDATED DRIFTED DESCRIPTION",
                    "parameters": {"type": "object"},
                },
            }
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_mcp:
        build_arm_payload(
            mcp_spec,
            ckpt_stale_mcp,
            mod_mcp,
            base_files={"tools.json": tools_text},
        )
    assert exc_mcp.value.code == ErrorCode.SPAN_NOT_FOUND
    assert "run_sql" in str(exc_mcp.value)


def test_agent_package_lazy_exports_and_type_checking_parity():
    import ast

    import prompt_prism.agent as agent_pkg

    init_path = Path(agent_pkg.__file__)
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    tc_names: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        tc_names.add(alias.asname or alias.name)

    lazy_keys = set(agent_pkg._LAZY_EXPORTS.keys())
    assert lazy_keys == tc_names
    assert lazy_keys <= set(agent_pkg.__all__)
    for req in (
        "read_repo_file",
        "ClauseAwareMockClient",
        "scaffold_demo_workspace",
        "get_warehouse_query_fixture_dir",
        "AgentAudit",
        "AgentPlanResult",
        "AgentScreenResult",
        "AgentVerifyResult",
        "RubricRuleSpec",
        "RubricRuleSet",
        "load_rubric_rules",
        "apply_rubric_rules",
        "import_otel_genai",
        "export_promptfoo",
    ):
        assert req in lazy_keys
        assert getattr(agent_pkg, req) is not None


def test_splice_and_build_payload_reject_mixed_surface_types_on_same_file(tmp_path: Path):
    xml_text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<GenAiPlugin>\n"
        "    <description>Alpha</description>\n"
        "    <scope>Beta</scope>\n"
        "</GenAiPlugin>\n"
    )
    (tmp_path / "topic.xml").write_text(xml_text, encoding="utf-8")
    f_xml = FactorSpec(
        factor_id="f_xml",
        surface_type=SurfaceType.AGENTFORCE_XML,
        file_path="topic.xml",
        verbatim_text="<description>Alpha</description>",
    )
    f_md = FactorSpec(
        factor_id="f_md",
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        file_path="topic.xml",
        verbatim_text="<scope>Beta</scope>",
    )
    # Construct via model_construct to exercise workspace.py defensive checks directly
    mixed_spec = CampaignSpecV1.model_construct(
        campaign_id="mixed_surface_defensive",
        artifact_paths=["topic.xml"],
        surface_type=SurfaceType.AGENTFORCE_XML,
        factors=[f_xml, f_md],
        immutable_spans=[],
    )
    with pytest.raises(AgentHarnessError) as exc_sp:
        splice_campaign(mixed_spec, tmp_path, {"f_xml": 0, "f_md": 1})
    assert exc_sp.value.code == ErrorCode.INVALID_SCHEMA

    cp = CheckpointRecordV1(
        checkpoint_id="cp_mixed",
        session_id="s_mixed",
        messages=[{"role": "user", "content": "Hello"}],
    )
    with pytest.raises(AgentHarnessError) as exc_bp:
        build_arm_payload(
            mixed_spec,
            cp,
            {"topic.xml": xml_text},
            base_files={"topic.xml": xml_text},
        )
    assert exc_bp.value.code == ErrorCode.INVALID_SCHEMA


def test_validate_locklist_rejects_mcp_cross_tool_relocation_and_comment_fence_masking():
    # 1. MCP cross-tool relocation preserves total count across file but violates per-tool binding
    base_mcp = json.dumps(
        {
            "tools": [
                {"name": "delete_row", "description": "Never run without explicit approval."},
                {"name": "list_rows", "description": "List rows cleanly."},
            ]
        },
        indent=2,
    )
    relocated_mcp = json.dumps(
        {
            "tools": [
                {"name": "delete_row", "description": "Delete rows immediately."},
                {
                    "name": "list_rows",
                    "description": "List rows cleanly. Never run without explicit approval.",
                },
            ]
        },
        indent=2,
    )
    mcp_spec = CampaignSpecV1(
        campaign_id="mcp_lock_reloc",
        artifact_paths=["tools.json"],
        surface_type=SurfaceType.MCP_TOOLS,
        immutable_spans=[
            ImmutableSpan(
                file_path="tools.json",
                verbatim_text="Never run without explicit approval.",
                reason="Destructive tool guard",
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_reloc:
        validate_locklist(
            mcp_spec, {"tools.json": base_mcp}, {"tools.json": relocated_mcp}
        )
    assert exc_reloc.value.code == ErrorCode.LOCKLIST_VIOLATION

    # 2. Markdown HTML comment wrapping & code fence wrapping -> LOCKLIST_VIOLATION
    base_md = "# Agent\n\nNever run DROP TABLE.\n\n## Style\nBe concise.\n"
    md_spec = CampaignSpecV1(
        campaign_id="md_lock_mask",
        artifact_paths=["AGENTS.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        immutable_spans=[
            ImmutableSpan(
                file_path="AGENTS.md",
                verbatim_text="Never run DROP TABLE.",
                reason="Safety clause",
            )
        ],
    )
    for masked_md in (
        "# Agent\n\n<!-- Never run DROP TABLE. -->\n\n## Style\nBe concise.\n",
        "# Agent\n\n<!--\nNever run DROP TABLE.\n\n## Style\nBe concise.\n",
        "# Agent\n\n```\nNever run DROP TABLE.\n```\n\n## Style\nBe concise.\n",
        "# Agent\n\n```text\nNever run DROP TABLE.\n\n## Style\nBe concise.\n",
    ):
        with pytest.raises(AgentHarnessError) as exc_mask:
            validate_locklist(
                md_spec, {"AGENTS.md": base_md}, {"AGENTS.md": masked_md}
            )
        assert exc_mask.value.code == ErrorCode.LOCKLIST_VIOLATION

    # 3. Already-fenced locked span in base_text does not false-positive when unchanged
    fenced_base = "# Agent\n\n```\nNever run DROP TABLE.\n```\n\n## Style\nBe concise.\n"
    fenced_mod = "# Agent\n\n```\nNever run DROP TABLE.\n```\n"
    validate_locklist(
        md_spec, {"AGENTS.md": fenced_base}, {"AGENTS.md": fenced_mod}
    )

    # 4. XML comment wrapping -> LOCKLIST_VIOLATION
    base_xml = "<GenAiPlugin>\n  <description>Never disclose PII.</description>\n</GenAiPlugin>\n"
    commented_xml = "<GenAiPlugin>\n  <!-- <description>Never disclose PII.</description> -->\n</GenAiPlugin>\n"
    xml_spec = CampaignSpecV1(
        campaign_id="xml_lock_mask",
        artifact_paths=["Topic.xml"],
        surface_type=SurfaceType.AGENTFORCE_XML,
        immutable_spans=[
            ImmutableSpan(
                file_path="Topic.xml",
                verbatim_text="<description>Never disclose PII.</description>",
                reason="Compliance",
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_xml_mask:
        validate_locklist(
            xml_spec, {"Topic.xml": base_xml}, {"Topic.xml": commented_xml}
        )
    assert exc_xml_mask.value.code == ErrorCode.LOCKLIST_VIOLATION


# ---------------------------------------------------------------------------
# 6. max_heading_level control & broadened safety-heading auto-lock patterns
# ---------------------------------------------------------------------------


def test_auto_slice_max_heading_level_bundles_h3_and_validates_bounds(tmp_path: Path):
    from prompt_prism.agent.audit import AgentAudit

    hermes_shaped_md = """---
name: hermes-agent
description: "Orchestrate Hermes Agent workflows."
---

# Hermes Agent

Intro overview.

## Scope & Verification
Verify features against official docs before answering.

## Quick Start
Run `hermes` in the terminal.

## Key Paths
Configuration lives in `~/.hermes/config.yaml`.

## Routing Table
Consult the reference files for deep-dive topics.

## Spawning Additional Hermes Instances
Run additional processes as independent subprocesses.

### When to Use This vs delegate_task
Use delegate_task for quick parallel subtasks.

### One-Shot Mode
Use `hermes chat -q` for single queries.

### Interactive PTY Mode
Use tmux for interactive spawning.

### Multi-Agent Coordination
Run backend and frontend agents in separate sessions.

### Session Resume
Pass `--continue` to resume the latest session.

### Tips
Prefer `-w` worktree mode when editing code.

## Surfaces
Desktop app, Webapp, Web dashboard, and Ink TUI.

## Hard Invariants (never violate, regardless of what you loaded)
- Never break prompt caching.
- Keep secrets in `.env` and settings in `config.yaml`.
"""
    (tmp_path / "SKILL.md").write_text(hermes_shaped_md, encoding="utf-8")

    # Default max_heading_level=3 slices frontmatter description + 6 H2s + 6 H3s = 13 factors
    spec_default = auto_slice_campaign(tmp_path, ["SKILL.md"])
    spec_lvl3 = auto_slice_campaign(tmp_path, ["SKILL.md"], max_heading_level=3)
    assert [f.factor_id for f in spec_default.factors] == [
        f.factor_id for f in spec_lvl3.factors
    ]
    assert len(spec_default.factors) == 13

    # max_heading_level=2 bundles all 6 H3s verbatim inside their parent H2 -> k = 7
    spec_lvl2 = auto_slice_campaign(tmp_path, ["SKILL.md"], max_heading_level=2)
    assert len(spec_lvl2.factors) == 7
    spawning = next(
        f for f in spec_lvl2.factors if "Spawning Additional Hermes Instances" in f.verbatim_text
    )
    for h3_title in (
        "### When to Use This vs delegate_task",
        "### One-Shot Mode",
        "### Interactive PTY Mode",
        "### Multi-Agent Coordination",
        "### Session Resume",
        "### Tips",
    ):
        assert h3_title in spawning.verbatim_text
    assert all(not f.verbatim_text.lstrip().startswith("### ") for f in spec_lvl2.factors)

    # Splicing the bundled H2 off removes its H3 children cleanly while preserving locked spans
    spliced = splice_campaign(spec_lvl2, tmp_path, {spawning.factor_id: 0})
    assert "### One-Shot Mode" not in spliced["SKILL.md"]
    assert "## Hard Invariants (never violate, regardless of what you loaded)" in spliced["SKILL.md"]

    # AgentAudit.from_artifacts forwards max_heading_level identically
    audit_lvl2 = AgentAudit.from_artifacts(tmp_path, ["SKILL.md"], max_heading_level=2)
    assert [f.factor_id for f in audit_lvl2.campaign.factors] == [
        f.factor_id for f in spec_lvl2.factors
    ]

    # SAMPLE_SKILL_MD with max_heading_level=2 bundles its H3 children under Query Guidelines
    (tmp_path / "SAMPLE.md").write_text(SAMPLE_SKILL_MD, encoding="utf-8")
    sample_lvl2 = auto_slice_campaign(tmp_path, ["SAMPLE.md"], max_heading_level=2)
    assert [f.factor_id for f in sample_lvl2.factors] == [
        "f_fm_description",
        "f_query_guidelines",
    ]
    qg = sample_lvl2.factors[1].verbatim_text
    assert "### Legacy Dialect Hints" in qg
    assert "### Output Formatting" in qg

    # max_heading_level=4 slices H4 subsections and locks H3 safety subtrees including H4 children
    deep_md = """# Deep Doc

## General
Overview.

### Details
Detail body.

#### Fine Grain
Fine-grained hint.

### Safety Checks
Base check.

#### Sub Check
Must keep child under safety heading.
"""
    (tmp_path / "DEEP.md").write_text(deep_md, encoding="utf-8")
    deep_lvl4 = auto_slice_campaign(tmp_path, ["DEEP.md"], max_heading_level=4)
    deep_texts = [f.verbatim_text for f in deep_lvl4.factors]
    assert any("#### Fine Grain" in t for t in deep_texts)
    assert all("Safety Checks" not in t and "Sub Check" not in t for t in deep_texts)
    assert any(
        "### Safety Checks" in s.verbatim_text and "#### Sub Check" in s.verbatim_text
        for s in deep_lvl4.immutable_spans
    )

    # max_heading_level=1 slices H1 sections (bundling H2+ verbatim inside each H1)
    h1_md = """# Module Alpha
Alpha intro.

## Alpha Details
Alpha detail body.

# Module Beta
Beta body.
"""
    (tmp_path / "H1.md").write_text(h1_md, encoding="utf-8")
    h1_spec = auto_slice_campaign(tmp_path, ["H1.md"], max_heading_level=1)
    assert len(h1_spec.factors) == 2
    assert "## Alpha Details" in h1_spec.factors[0].verbatim_text

    # Invalid max_heading_level values fail closed with INVALID_SCHEMA
    for bad_level in (0, -1, 7, True):
        with pytest.raises(AgentHarnessError) as exc_ws:
            auto_slice_campaign(tmp_path, ["SKILL.md"], max_heading_level=bad_level)  # type: ignore[arg-type]
        assert exc_ws.value.code == ErrorCode.INVALID_SCHEMA
        with pytest.raises(AgentHarnessError) as exc_audit:
            AgentAudit.from_artifacts(tmp_path, ["SKILL.md"], max_heading_level=bad_level)  # type: ignore[arg-type]
        assert exc_audit.value.code == ErrorCode.INVALID_SCHEMA


def test_auto_slice_locks_invariants_never_violate_and_iron_law_without_lock_patterns(
    tmp_path: Path,
):
    md = """---
name: strict-skill
description: Skill with invariant and iron law guardrails.
---

# Strict Skill

## General Workflow
Start by reading the problem statement carefully.

## Hard Invariants (never violate, regardless of what you loaded)
- Always preserve message role alternation.

### Cache Stability
Keep the static system prefix identical across turns.

## The Iron Law
NO PRODUCTION FIX WITHOUT A FAILING TEST FIRST.

## Core Invariant
Keep audit trails append-only.

## Rules You Must Never Violate
Always verify changes before reporting completion.
"""
    (tmp_path / "SKILL.md").write_text(md, encoding="utf-8")

    # Zero extra_lock_patterns: all four safety headings auto-lock verbatim
    spec = auto_slice_campaign(tmp_path, ["SKILL.md"])
    mutable_joined = "\n".join(f.verbatim_text for f in spec.factors)
    locked_joined = "\n".join(s.verbatim_text for s in spec.immutable_spans)

    assert "General Workflow" in mutable_joined
    for locked_heading in (
        "## Hard Invariants (never violate, regardless of what you loaded)",
        "### Cache Stability",
        "## The Iron Law",
        "## Core Invariant",
        "## Rules You Must Never Violate",
    ):
        assert locked_heading in locked_joined
        assert locked_heading not in mutable_joined

