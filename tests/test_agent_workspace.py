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

    # Frontmatter fields sliced with frontmatter_key and L1_routing tags
    fm_factors = {
        f.frontmatter_key: f for f in spec.factors if f.frontmatter_key is not None
    }
    assert set(fm_factors) == {"name", "description"}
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

    # Entire H2 safety subtree locked in immutable_spans
    assert len(spec.immutable_spans) == 1
    locked = spec.immutable_spans[0].verbatim_text
    assert "## Safety & Permissions" in locked
    assert "### Destructive Commands" in locked
    assert "DROP TABLE" in locked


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
    spec = auto_slice_campaign(tmp_path, ["tools.json"])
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

    spec = auto_slice_campaign(tmp_path, ["SKILL.md", "tools.json"])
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
    spec = auto_slice_campaign(tmp_path, ["SKILL.md", "tools.json"])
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
                    "description": "OLD",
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
    ml_spec = auto_slice_campaign(tmp_path, ["ml_tools.json"])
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

    ascii_spec = auto_slice_campaign(repo, ["tools.json"])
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
