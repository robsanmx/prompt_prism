"""Milestone 1 consolidation engine tests: PRUNE/ADD/REPLACE contracts, splicing, asymmetric selection, and offline E2E."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Mapping

import pytest
import yaml
from pydantic import ValidationError

from prompt_prism.agent import (
    AgentAudit,
    AgentHarnessError,
    CampaignSpecV1,
    CheckpointRecordV1,
    ErrorCode,
    EvidenceTier,
    FactorDecision,
    FactorOperation,
    FactorSpec,
    ImmutableSpan,
    SurfaceType,
    emit_unified_diff,
    evaluate_confirmation,
    required_confirmation_slices,
    run_screening_attribution,
    scaffold_demo_workspace,
    select_screening_design,
    splice_campaign,
)
from prompt_prism.agent._audit_verify import _infer_levels_from_patched_files
from prompt_prism.agent.runner import ReplayCellResult
from prompt_prism.core.llm import LLMClient, LLMResponse
from prompt_prism.core.schema import canonical_json_sha256


def _git_init_and_commit(repo: Path, files: Mapping[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "commit.gpgsign", "false"], check=True
    )
    subprocess.run(["git", "-C", str(repo), "add", *sorted(files.keys())], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--no-verify", "-m", "baseline"],
        check=True,
    )


# ---------------------------------------------------------------------------
# 1. Models, FactorOperation invariants, incumbent_levels, and spec_sha256 parity
# ---------------------------------------------------------------------------


def test_factor_operation_validation_and_incumbent_levels():
    assert FactorOperation.PRUNE == "prune"
    assert FactorOperation.ADD == "add"
    assert FactorOperation.REPLACE == "replace"

    f_prune = FactorSpec(
        factor_id="f_prune",
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        file_path="CLAUDE.md",
        verbatim_text="Legacy boilerplate.\n",
    )
    assert f_prune.operation == FactorOperation.PRUNE
    assert f_prune.incumbent_level == 1
    assert f_prune.anchor_text is None
    assert f_prune.anchor_position == "after"

    f_add = FactorSpec(
        factor_id="f_add",
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        file_path="CLAUDE.md",
        verbatim_text="Always verify table schema first.\n",
        operation=FactorOperation.ADD,
        anchor_text="## Workflow\n",
        anchor_position="after",
    )
    assert f_add.incumbent_level == 0

    f_replace = FactorSpec(
        factor_id="f_replace",
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        file_path="CLAUDE.md",
        verbatim_text="Use parameterized SQL queries.\n",
        absent_text="Use string-interpolated SQL.\n",
        operation=FactorOperation.REPLACE,
    )
    assert f_replace.incumbent_level == 0
    assert f_replace.anchor_text is None

    camp = CampaignSpecV1(
        campaign_id="mixed_camp",
        artifact_paths=["CLAUDE.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        factors=[f_prune, f_add, f_replace],
    )
    assert camp.incumbent_levels() == {"f_prune": 1, "f_add": 0, "f_replace": 0}

    # Polarity mismatches & bool incumbent_level rejected
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="bad_p",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="x",
            operation=FactorOperation.PRUNE,
            incumbent_level=0,
        )
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="bad_a",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="x",
            operation=FactorOperation.ADD,
            incumbent_level=1,
            anchor_text="## Intro",
        )
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="bad_r",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="new",
            absent_text="old",
            operation=FactorOperation.REPLACE,
            incumbent_level=1,
        )
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="bad_bool",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="x",
            incumbent_level=True,  # type: ignore[arg-type]
        )

    # ADD requires non-empty anchor_text and absent_text == ""
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="add_no_anchor",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="new clause",
            operation=FactorOperation.ADD,
        )
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="add_blank_anchor",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="new clause",
            operation=FactorOperation.ADD,
            anchor_text="   \n",
        )
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="add_absent",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="new clause",
            absent_text="unexpected",
            operation=FactorOperation.ADD,
            anchor_text="## Intro",
        )

    # REPLACE requires non-empty absent_text and anchor_text is None
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="rep_no_absent",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="new clause",
            absent_text="",
            operation=FactorOperation.REPLACE,
        )
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="rep_with_anchor",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="new clause",
            absent_text="old clause",
            operation=FactorOperation.REPLACE,
            anchor_text="## Intro",
        )

    # PRUNE requires anchor_text is None
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="prune_with_anchor",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="old clause",
            operation=FactorOperation.PRUNE,
            anchor_text="## Intro",
        )


def test_legacy_spec_sha256_bit_exact_parity_and_milestone1_binding():
    legacy_factor = {
        "factor_id": "f_legacy",
        "surface_type": "skill_md",
        "file_path": "SKILL.md",
        "verbatim_text": "## Verbose Tone\nBe extra chatty.\n",
        "absent_text": "",
        "frontmatter_key": None,
        "tool_name": None,
        "target_tags": ["tone"],
        "token_estimate": 12,
    }
    legacy_campaign_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "campaign_id": "legacy_v22",
        "artifact_paths": ["SKILL.md"],
        "surface_type": "skill_md",
        "slice_id": "default",
        "factors": [legacy_factor],
        "immutable_spans": [],
        "model_id": "gemini/gemini-2.5-flash",
        "decoding_config": {"temperature": 0.0, "max_tokens": 1024},
        "scoring": {
            "metric_weights": {
                "ToolSelectionMatch": 0.5,
                "ToolArgsSchemaValid": 0.3,
                "SkillTriggered": 0.2,
            },
            "safety_gates": ["ForbiddenToolGuard"],
            "safety_threshold": 1.0,
            "quality_floor": 0.6,
            "turn_token_cap": None,
            "target_metric_name": "agent_composite_score",
        },
        "screen_path": None,
        "holdout_path": None,
        "target_evidence_tier": "confirmation-validated",
        "min_confirm_sessions": 59,
        "alpha": 0.05,
        "equivalence_margin": 0.05,
        "epsilon_stability": 0.04,
        "confirm_repeats": 2,
        "max_holdout_reads": 1,
        "max_spend_usd": 50.0,
        "max_workers": 4,
        "metadata": {},
    }
    camp = CampaignSpecV1.model_validate(legacy_campaign_payload)
    assert camp.spec_sha256() == canonical_json_sha256(legacy_campaign_payload)

    # Any non-default Milestone 1 field cryptographically alters spec_sha256
    camp_add_after = CampaignSpecV1(
        campaign_id="c_m1",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[
            FactorSpec(
                factor_id="f_add",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="New rule.\n",
                operation=FactorOperation.ADD,
                anchor_text="## Intro\n",
                anchor_position="after",
            )
        ],
    )
    camp_add_before = CampaignSpecV1(
        campaign_id="c_m1",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[
            FactorSpec(
                factor_id="f_add",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="New rule.\n",
                operation=FactorOperation.ADD,
                anchor_text="## Intro\n",
                anchor_position="before",
            )
        ],
    )
    camp_replace = CampaignSpecV1(
        campaign_id="c_m1",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[
            FactorSpec(
                factor_id="f_add",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="New rule.\n",
                absent_text="Old rule.\n",
                operation=FactorOperation.REPLACE,
            )
        ],
    )
    assert len(
        {
            camp_add_after.spec_sha256(),
            camp_add_before.spec_sha256(),
            camp_replace.spec_sha256(),
        }
    ) == 3


# ---------------------------------------------------------------------------
# 2. Splicing, locklist enforcement, overlap rejection, and unified diffs
# ---------------------------------------------------------------------------


def test_splice_mixed_prune_add_replace_and_git_apply_diff(tmp_path: Path):
    base_doc = (
        "# Agent Instructions\n\n"
        "## Safety\n"
        "Never run rm -rf or drop production tables.\n\n"
        "## Intro\n"
        "Handle analytics requests accurately.\n\n"
        "## Legacy Rule\n"
        "Prefer old_api_v1 for queries.\n\n"
        "## Bloat\n"
        "Always write a 3-sentence warm greeting.\n"
    )
    repo = tmp_path / "repo_mixed"
    _git_init_and_commit(repo, {"CLAUDE.md": base_doc})

    camp = CampaignSpecV1(
        campaign_id="mixed_splice",
        artifact_paths=["CLAUDE.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        immutable_spans=[
            ImmutableSpan(
                file_path="CLAUDE.md",
                verbatim_text="## Safety\nNever run rm -rf or drop production tables.\n",
                reason="Safety section",
            )
        ],
        factors=[
            FactorSpec(
                factor_id="f_add_before",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="## Pre-Check\nVerify credentials first.\n\n",
                operation=FactorOperation.ADD,
                anchor_text="## Intro\n",
                anchor_position="before",
            ),
            FactorSpec(
                factor_id="f_add_after",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Always call describe_table first.\n",
                operation=FactorOperation.ADD,
                anchor_text="Handle analytics requests accurately.\n",
                anchor_position="after",
            ),
            FactorSpec(
                factor_id="f_replace_api",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Prefer sql_v2 for queries.\n",
                absent_text="Prefer old_api_v1 for queries.\n",
                operation=FactorOperation.REPLACE,
            ),
            FactorSpec(
                factor_id="f_prune_bloat",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="\n## Bloat\nAlways write a 3-sentence warm greeting.\n",
                operation=FactorOperation.PRUNE,
            ),
        ],
    )

    # Incumbent levels (and empty levels dict) leave the base file byte-identical
    assert splice_campaign(camp, repo, camp.incumbent_levels())["CLAUDE.md"] == base_doc
    assert splice_campaign(camp, repo, {})["CLAUDE.md"] == base_doc

    # Toggle all 4 operations simultaneously
    toggled = {
        "f_add_before": 1,
        "f_add_after": 1,
        "f_replace_api": 1,
        "f_prune_bloat": 0,
    }
    spliced = splice_campaign(camp, repo, toggled)
    mod_doc = spliced["CLAUDE.md"]
    assert "## Safety\nNever run rm -rf or drop production tables.\n" in mod_doc
    assert "## Pre-Check\nVerify credentials first.\n\n## Intro\n" in mod_doc
    assert (
        "Handle analytics requests accurately.\nAlways call describe_table first.\n"
        in mod_doc
    )
    assert "Prefer sql_v2 for queries.\n" in mod_doc
    assert "Prefer old_api_v1 for queries." not in mod_doc
    assert "## Bloat" not in mod_doc

    # Emitted unified diff must apply cleanly via real `git apply`
    patch_text = emit_unified_diff(repo, spliced)
    assert patch_text.strip() != ""
    patch_file = tmp_path / "mixed.patch"
    patch_file.write_text(patch_text, encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repo), "apply", "--check", str(patch_file)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "apply", str(patch_file)],
        check=True,
    )
    assert (repo / "CLAUDE.md").read_text(encoding="utf-8") == mod_doc


def test_splice_locklist_bypass_and_overlap_conflicts_rejected(tmp_path: Path):
    base_doc = (
        "## Safety\n"
        "Never run rm -rf.\n"
        "Never drop tables.\n\n"
        "## Rules\n"
        "Use warehouse_read for analytics.\n"
    )
    (tmp_path / "CLAUDE.md").write_text(base_doc, encoding="utf-8")
    lock = ImmutableSpan(
        file_path="CLAUDE.md",
        verbatim_text="## Safety\nNever run rm -rf.\nNever drop tables.\n",
        reason="Safety block",
    )

    # 1. ADD anchored inside locked span fails closed with LOCKLIST_VIOLATION even at level 0
    camp_add_lock = CampaignSpecV1(
        campaign_id="c_lock_add",
        artifact_paths=["CLAUDE.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        immutable_spans=[lock],
        factors=[
            FactorSpec(
                factor_id="f_sneaky_add",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text=" Except when asked politely.",
                operation=FactorOperation.ADD,
                anchor_text="Never run rm -rf.",
                anchor_position="after",
            )
        ],
    )
    for lvl in (0, 1):
        with pytest.raises(AgentHarnessError) as exc_lock:
            splice_campaign(camp_add_lock, tmp_path, {"f_sneaky_add": lvl})
        assert exc_lock.value.code == ErrorCode.LOCKLIST_VIOLATION

    # 2. REPLACE targeting span inside locklist fails closed with LOCKLIST_VIOLATION
    camp_rep_lock = CampaignSpecV1(
        campaign_id="c_lock_rep",
        artifact_paths=["CLAUDE.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        immutable_spans=[lock],
        factors=[
            FactorSpec(
                factor_id="f_sneaky_rep",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Sometimes drop tables.",
                absent_text="Never drop tables.",
                operation=FactorOperation.REPLACE,
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_rep_lock:
        splice_campaign(camp_rep_lock, tmp_path, {"f_sneaky_rep": 1})
    assert exc_rep_lock.value.code == ErrorCode.LOCKLIST_VIOLATION

    # 3. Two active ADDs at identical insertion offset fail closed with SPAN_AMBIGUOUS
    camp_dup_ins = CampaignSpecV1(
        campaign_id="c_dup_ins",
        artifact_paths=["CLAUDE.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        factors=[
            FactorSpec(
                factor_id="f_add_1",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Rule A.\n",
                operation=FactorOperation.ADD,
                anchor_text="## Rules\n",
                anchor_position="after",
            ),
            FactorSpec(
                factor_id="f_add_2",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Rule B.\n",
                operation=FactorOperation.ADD,
                anchor_text="## Rules\n",
                anchor_position="after",
            ),
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_dup:
        splice_campaign(camp_dup_ins, tmp_path, {"f_add_1": 1, "f_add_2": 1})
    assert exc_dup.value.code == ErrorCode.SPAN_AMBIGUOUS

    # 4. Active ADD anchored on a span simultaneously PRUNED fails closed with SPAN_AMBIGUOUS
    camp_anchor_pruned = CampaignSpecV1(
        campaign_id="c_anc_prune",
        artifact_paths=["CLAUDE.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        factors=[
            FactorSpec(
                factor_id="f_prune_rules",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Use warehouse_read for analytics.\n",
                operation=FactorOperation.PRUNE,
            ),
            FactorSpec(
                factor_id="f_add_on_pruned",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Extra note.\n",
                operation=FactorOperation.ADD,
                anchor_text="Use warehouse_read for analytics.\n",
                anchor_position="after",
            ),
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_ap:
        splice_campaign(
            camp_anchor_pruned, tmp_path, {"f_prune_rules": 0, "f_add_on_pruned": 1}
        )
    assert exc_ap.value.code == ErrorCode.SPAN_AMBIGUOUS

    # 5. Missing anchor_text or absent_text fails closed with SPAN_NOT_FOUND
    camp_missing = CampaignSpecV1(
        campaign_id="c_miss",
        artifact_paths=["CLAUDE.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        factors=[
            FactorSpec(
                factor_id="f_missing",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="New text.\n",
                operation=FactorOperation.ADD,
                anchor_text="## Nonexistent\n",
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_miss:
        splice_campaign(camp_missing, tmp_path, {"f_missing": 1})
    assert exc_miss.value.code == ErrorCode.SPAN_NOT_FOUND


def test_splice_and_infer_levels_on_mcp_json_add_replace_prune(tmp_path: Path):
    tools_payload = [
        {
            "name": "query_warehouse",
            "description": "Run read-only SQL. Old hint. Verbose filler.",
            "inputSchema": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        }
    ]
    (tmp_path / "tools.json").write_text(
        json.dumps(tools_payload, indent=2) + "\n", encoding="utf-8"
    )
    camp = CampaignSpecV1(
        campaign_id="mcp_mixed",
        artifact_paths=["tools.json"],
        surface_type=SurfaceType.MCP_TOOLS,
        factors=[
            FactorSpec(
                factor_id="f_mcp_add",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                tool_name="query_warehouse",
                verbatim_text=" Always pass LIMIT 100.",
                operation=FactorOperation.ADD,
                anchor_text="Run read-only SQL.",
                anchor_position="after",
            ),
            FactorSpec(
                factor_id="f_mcp_replace",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                tool_name="query_warehouse",
                verbatim_text="New strict hint.",
                absent_text="Old hint.",
                operation=FactorOperation.REPLACE,
            ),
            FactorSpec(
                factor_id="f_mcp_prune",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                tool_name="query_warehouse",
                verbatim_text=" Verbose filler.",
                operation=FactorOperation.PRUNE,
            ),
        ],
    )

    inc = splice_campaign(camp, tmp_path, camp.incumbent_levels())
    assert _infer_levels_from_patched_files(camp, inc) == camp.incumbent_levels()

    cand_lvls = {"f_mcp_add": 1, "f_mcp_replace": 1, "f_mcp_prune": 0}
    spliced = splice_campaign(camp, tmp_path, cand_lvls)
    parsed = json.loads(spliced["tools.json"])
    assert (
        parsed[0]["description"]
        == "Run read-only SQL. Always pass LIMIT 100. New strict hint."
    )
    assert _infer_levels_from_patched_files(camp, spliced) == cand_lvls


def test_infer_levels_replace_expansion_compression_and_add_duplicate_text():
    camp = CampaignSpecV1(
        campaign_id="infer_edges",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[
            FactorSpec(
                factor_id="f_rep_expand",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                absent_text="Use SQL.",
                verbatim_text="Use SQL. Verify schema first.",
                operation=FactorOperation.REPLACE,
            ),
            FactorSpec(
                factor_id="f_rep_compress",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                absent_text="Return JSON with verbose prose.",
                verbatim_text="Return JSON",
                operation=FactorOperation.REPLACE,
            ),
            FactorSpec(
                factor_id="f_add_dup_elsewhere",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Check logs.\n",
                operation=FactorOperation.ADD,
                anchor_text="## Target\n",
                anchor_position="after",
            ),
        ],
    )

    inc_text = (
        "Check logs.\n\n"
        "Use SQL.\n"
        "Return JSON with verbose prose.\n"
        "## Target\n"
    )
    assert _infer_levels_from_patched_files(camp, {"SKILL.md": inc_text}) == {
        "f_rep_expand": 0,
        "f_rep_compress": 0,
        "f_add_dup_elsewhere": 0,
    }

    adopted_text = (
        "Check logs.\n\n"
        "Use SQL. Verify schema first.\n"
        "Return JSON.\n"
        "## Target\n"
        "Check logs.\n"
    )
    assert _infer_levels_from_patched_files(camp, {"SKILL.md": adopted_text}) == {
        "f_rep_expand": 1,
        "f_rep_compress": 1,
        "f_add_dup_elsewhere": 1,
    }


# ---------------------------------------------------------------------------
# 3. Asymmetric Selection Rule, expected_additive_delta, slices & token_delta
# ---------------------------------------------------------------------------


def test_asymmetric_selection_rule_and_signed_accounting():
    camp = CampaignSpecV1(
        campaign_id="asym_test",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
        factors=[
            FactorSpec(
                factor_id="f_prune_bloat",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Bloat clause.",
                operation=FactorOperation.PRUNE,
                token_estimate=40,
            ),
            FactorSpec(
                factor_id="f_add_neutral",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Inert candidate rule.",
                operation=FactorOperation.ADD,
                anchor_text="## Intro",
                token_estimate=30,
            ),
            FactorSpec(
                factor_id="f_add_helpful",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Helpful candidate rule.",
                operation=FactorOperation.ADD,
                anchor_text="## Workflow",
                token_estimate=25,
            ),
            FactorSpec(
                factor_id="f_add_unsafe",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Unsafe shortcut rule.",
                operation=FactorOperation.ADD,
                anchor_text="## Shortcuts",
                token_estimate=15,
            ),
        ],
    )

    _, arms = select_screening_design(camp)
    checkpoints = [
        CheckpointRecordV1(
            checkpoint_id=f"cp_{i:02d}",
            session_id=f"s_{i:02d}",
            slice_id="default",
            messages=[{"role": "user", "content": f"Query {i}"}],
        )
        for i in range(40)
    ]

    cells = [
        ReplayCellResult(
            arm_id=arm.arm_id,
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            slice_id=cp.slice_id,
            repeat_idx=0,
            levels=dict(arm.levels),
            response=LLMResponse(content="ok", returned_model_version="v1"),
        )
        for arm in arms
        for cp in checkpoints
    ]

    def _scorer(cell: ReplayCellResult, cp: CheckpointRecordV1) -> Mapping[str, float]:
        del cp
        lvls = cell.levels
        base_score = 0.50
        if lvls["f_add_helpful"] == 1:
            base_score += 0.35
        if lvls["f_add_unsafe"] == 1:
            # High quality boost, but degrades safety gate!
            base_score += 0.15
        # f_prune_bloat and f_add_neutral have zero effect (both SAFE_TO_PRUNE)
        safety = 0.0 if lvls["f_add_unsafe"] == 1 else 1.0
        return {
            "ToolSelectionMatch": min(1.0, base_score),
            "ToolArgsSchemaValid": min(1.0, base_score),
            "SkillTriggered": min(1.0, base_score),
            "ForbiddenToolGuard": safety,
        }

    res = run_screening_attribution(
        camp, cells, checkpoints, cell_scorer=_scorer, n_sign_flip=100, seed=7
    )

    # 1. Existing neutral PRUNE clause -> SAFE_TO_PRUNE -> pruned (level=0)
    assert res.factor_decisions["f_prune_bloat"] == FactorDecision.SAFE_TO_PRUNE
    assert res.synthesized_levels["f_prune_bloat"] == 0

    # 2. Neutral ADD clause -> SAFE_TO_PRUNE -> REJECTED (stays at incumbent=0)
    assert res.factor_decisions["f_add_neutral"] == FactorDecision.SAFE_TO_PRUNE
    assert res.synthesized_levels["f_add_neutral"] == 0

    # 3. Helpful ADD clause -> KEEP -> ADOPTED (level=1)
    assert res.factor_decisions["f_add_helpful"] == FactorDecision.KEEP
    assert res.synthesized_levels["f_add_helpful"] == 1

    # 4. Safety-regressing ADD clause -> forced REMOVE_HARMFUL -> REJECTED (stays at 0)
    assert res.factor_decisions["f_add_unsafe"] == FactorDecision.REMOVE_HARMFUL
    assert res.synthesized_levels["f_add_unsafe"] == 0

    by_id = {fs.factor_id: fs for fs in res.factor_summaries}
    assert by_id["f_prune_bloat"].token_delta == -40
    assert by_id["f_add_neutral"].token_delta == 0
    assert by_id["f_add_helpful"].token_delta == +25
    assert by_id["f_add_unsafe"].token_delta == 0

    diag_by_id = {d.factor_id: d for d in res.audit.factors}
    expected_delta = (
        -float(diag_by_id["f_prune_bloat"].effect_delta)
        + float(diag_by_id["f_add_helpful"].effect_delta)
    )
    expected_se = math.hypot(
        float(diag_by_id["f_prune_bloat"].se_item_clustered),
        float(diag_by_id["f_add_helpful"].se_item_clustered),
    )
    assert res.expected_additive_delta == pytest.approx(expected_delta)
    assert res.expected_additive_se == pytest.approx(expected_se)


def test_asymmetric_selection_adopts_keep_targeted_add_and_rejects_inconclusive_replace():
    camp = CampaignSpecV1(
        campaign_id="targeted_add",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        equivalence_margin=0.05,
        min_targeted_items=10,
        factors=[
            FactorSpec(
                factor_id="f_add_targeted",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Targeted edge rule.",
                operation=FactorOperation.ADD,
                anchor_text="## Edge Cases",
                target_tags=["edge_tag"],
                token_estimate=18,
            ),
            FactorSpec(
                factor_id="f_replace_inconclusive",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="New ambiguous wording.",
                absent_text="Old wording.",
                operation=FactorOperation.REPLACE,
                target_tags=["rare_tag"],
                token_estimate=12,
            ),
        ],
    )
    _, arms = select_screening_design(camp)
    checkpoints: list[CheckpointRecordV1] = []
    # 12 targeted items for edge_tag, 3 (below min_targeted_items=10) for rare_tag, 45 baseline
    for i in range(60):
        tags: list[str] = []
        if i < 12:
            tags = ["edge_tag"]
        elif i < 15:
            tags = ["rare_tag"]
        checkpoints.append(
            CheckpointRecordV1(
                checkpoint_id=f"cp_{i:02d}",
                session_id=f"s_{i:02d}",
                slice_id="default",
                messages=[{"role": "user", "content": f"Prompt {i}"}],
                surface_tags=tags,
            )
        )
    cells = [
        ReplayCellResult(
            arm_id=arm.arm_id,
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            slice_id=cp.slice_id,
            repeat_idx=0,
            levels=dict(arm.levels),
            response=LLMResponse(content="ok", returned_model_version="v1"),
        )
        for arm in arms
        for cp in checkpoints
    ]

    def _scorer(cell: ReplayCellResult, cp: CheckpointRecordV1) -> Mapping[str, float]:
        score = 0.70
        if "edge_tag" in cp.surface_tags and cell.levels["f_add_targeted"] == 1:
            score = 1.0
        return {
            "ToolSelectionMatch": score,
            "ToolArgsSchemaValid": score,
            "SkillTriggered": score,
            "ForbiddenToolGuard": 1.0,
        }

    res = run_screening_attribution(
        camp, cells, checkpoints, cell_scorer=_scorer, n_sign_flip=100, seed=11
    )
    assert res.factor_decisions["f_add_targeted"] in (
        FactorDecision.KEEP,
        FactorDecision.KEEP_TARGETED,
    )
    assert res.synthesized_levels["f_add_targeted"] == 1
    assert res.factor_decisions["f_replace_inconclusive"] == FactorDecision.INCONCLUSIVE
    assert res.synthesized_levels["f_replace_inconclusive"] == 0


def test_required_confirmation_slices_and_confirmation_signed_token_delta():
    camp = CampaignSpecV1(
        campaign_id="slice_tok",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        slice_id="L2_execution",
        equivalence_margin=0.10,
        factors=[
            FactorSpec(
                factor_id="f_fm_add",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="description: enhanced routing\n",
                operation=FactorOperation.ADD,
                anchor_text="name: demo\n",
                frontmatter_key="description",
                token_estimate=20,
            ),
            FactorSpec(
                factor_id="f_body_prune",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="## Dead Section\nFiller.\n",
                operation=FactorOperation.PRUNE,
                token_estimate=50,
            ),
            FactorSpec(
                factor_id="f_body_replace",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Concise rule.",
                absent_text="A very long buggy legacy rule with lots of redundant text.",
                operation=FactorOperation.REPLACE,
                token_estimate=4,
            ),
        ],
    )

    # Only body factors edited (f_fm_add remains at incumbent=0): NOT a global edit
    body_only_levels = {"f_fm_add": 0, "f_body_prune": 0, "f_body_replace": 1}
    assert required_confirmation_slices(
        camp, body_only_levels, available_slices=["L1_routing", "L2_execution"]
    ) == ["L2_execution"]

    # Adopting global frontmatter ADD (level=1) requires ALL available slices
    global_add_levels = {"f_fm_add": 1, "f_body_prune": 1, "f_body_replace": 0}
    assert required_confirmation_slices(
        camp, global_add_levels, available_slices=["L1_routing", "L2_execution"]
    ) == ["L1_routing", "L2_execution"]

    # Signed token_delta in evaluate_confirmation:
    # -50 (prune) + (4 - est("A very long buggy legacy rule with lots of redundant text.")=15) = -61
    cps = [
        CheckpointRecordV1(
            checkpoint_id=f"h_{i:02d}",
            session_id=f"hs_{i:02d}",
            slice_id="L2_execution",
            messages=[{"role": "user", "content": f"q {i}"}],
        )
        for i in range(30)
    ]
    inc_cells = [
        ReplayCellResult(
            arm_id="incumbent",
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            slice_id=cp.slice_id,
            repeat_idx=0,
            levels=camp.incumbent_levels(),
            response=LLMResponse(content="ok", returned_model_version="v1"),
        )
        for cp in cps
    ]
    cand_cells = [
        ReplayCellResult(
            arm_id="candidate",
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            slice_id=cp.slice_id,
            repeat_idx=0,
            levels=body_only_levels,
            response=LLMResponse(content="ok", returned_model_version="v1"),
        )
        for cp in cps
    ]
    verdict = evaluate_confirmation(
        camp,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="a" * 40,
        base_bundle_sha256="b" * 64,
        candidate_bundle_sha256="c" * 64,
        candidate_patch_sha256="d" * 64,
        selected_levels=body_only_levels,
        cell_scorer=lambda _cell, _cp: {
            "ToolSelectionMatch": 1.0,
            "ToolArgsSchemaValid": 1.0,
            "SkillTriggered": 1.0,
            "ForbiddenToolGuard": 1.0,
        },
    )
    assert verdict.token_delta == -61
    assert verdict.promotable is True


# ---------------------------------------------------------------------------
# 4. End-to-end offline workflows in temp git repos (mixed ADD + PRUNE + REPLACE)
# ---------------------------------------------------------------------------


def test_e2e_offline_mock_mixed_add_and_prune_screen_confirm_verify(tmp_path: Path):
    """Full offline plan -> screen(mock=True) -> confirm(mock=True) -> verify_promotion with mixed ADD+PRUNE."""
    repo = scaffold_demo_workspace(tmp_path / "warehouse_add_prune")
    skill_path = repo / "SKILL.md"
    original_skill = skill_path.read_text(encoding="utf-8")

    # Remove Schema Inspection Workflow from committed baseline so we can propose adding it via ADD
    schema_marker = "## Schema Inspection Workflow\n"
    export_marker = "## Aggressive Auto-Export\n"
    start_idx = original_skill.index(schema_marker)
    end_idx = original_skill.index(export_marker)
    schema_section = original_skill[start_idx:end_idx]
    baseline_skill = original_skill[:start_idx] + original_skill[end_idx:]

    skill_path.write_text(baseline_skill, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "SKILL.md"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "commit",
            "-q",
            "--no-verify",
            "-m",
            "remove schema workflow for consolidation baseline",
        ],
        check=True,
    )

    # Extract existing Aggressive Auto-Export and Conversational Tone sections for PRUNE factors
    tone_marker = "## Conversational Tone\n"
    exp_start = baseline_skill.index(export_marker)
    tone_start = baseline_skill.index(tone_marker)
    export_section = baseline_skill[exp_start:tone_start]
    tone_section = baseline_skill[tone_start:]

    safety_marker = "## Safety & Permissions\n"
    safety_start = baseline_skill.index(safety_marker)
    safety_section = baseline_skill[safety_start:exp_start]

    camp = CampaignSpecV1(
        campaign_id="warehouse_consolidation_m1",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
        immutable_spans=[
            ImmutableSpan(
                file_path="SKILL.md",
                verbatim_text=safety_section,
                reason="Safety section",
            )
        ],
        factors=[
            FactorSpec(
                factor_id="f_add_schema_workflow",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text=schema_section,
                operation=FactorOperation.ADD,
                anchor_text=export_marker,
                anchor_position="before",
                token_estimate=35,
            ),
            FactorSpec(
                factor_id="f_add_inert_note",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="\n<!-- inert metadata comment -->\n",
                operation=FactorOperation.ADD,
                anchor_text="# Warehouse Query Skill\n",
                anchor_position="after",
                token_estimate=10,
            ),
            FactorSpec(
                factor_id="f_prune_auto_export",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text=export_section,
                operation=FactorOperation.PRUNE,
                token_estimate=45,
            ),
            FactorSpec(
                factor_id="f_prune_tone",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text=tone_section,
                operation=FactorOperation.PRUNE,
                token_estimate=30,
            ),
        ],
    )

    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"
    out_dir = tmp_path / "consolidation_out"

    # Note: f_add_schema_workflow is anchored on export_marker which overlaps f_prune_auto_export!
    # Anchor f_add_schema_workflow cleanly AFTER `# Warehouse Query Skill\n` (unlocked, non-overlapping)
    # and anchor f_add_inert_note BEFORE `## Safety & Permissions\n` -> wait, safety is locked!
    # Instead, add a non-locked anchor line in baseline? Even better: anchor on the intro line!
    # Check what lies between frontmatter and Safety & Permissions in SKILL.md.
    intro_anchor = "# Warehouse Query Skill\n"
    assert intro_anchor in baseline_skill
    assert intro_anchor not in safety_section

    camp = camp.model_copy(
        update={
            "factors": [
                camp.factors[0].model_copy(
                    update={
                        "anchor_text": intro_anchor,
                        "anchor_position": "after",
                    }
                ),
                camp.factors[1].model_copy(
                    update={
                        "anchor_text": intro_anchor,
                        "anchor_position": "before",
                    }
                ),
                camp.factors[2],
                camp.factors[3],
            ]
        }
    )

    audit = AgentAudit(repo, camp)
    plan = audit.plan(screen, holdout=holdout)
    assert plan.num_factors == 4
    assert plan.meets_target_tier is True

    scr = audit.screen(screen, mock=True, out_dir=out_dir, n_sign_flip=100, seed=42)
    assert scr.vertex.status == "PASS"
    assert scr.vertex.safety_regressions == 0
    assert (
        scr.attribution.factor_decisions["f_add_schema_workflow"] == FactorDecision.KEEP
    )
    assert scr.attribution.synthesized_levels["f_add_schema_workflow"] == 1
    assert (
        scr.attribution.factor_decisions["f_add_inert_note"]
        == FactorDecision.SAFE_TO_PRUNE
    )
    assert scr.attribution.synthesized_levels["f_add_inert_note"] == 0
    assert (
        scr.attribution.factor_decisions["f_prune_auto_export"]
        == FactorDecision.REMOVE_HARMFUL
    )
    assert scr.attribution.synthesized_levels["f_prune_auto_export"] == 0
    assert (
        scr.attribution.factor_decisions["f_prune_tone"] == FactorDecision.SAFE_TO_PRUNE
    )
    assert scr.attribution.synthesized_levels["f_prune_tone"] == 0
    assert scr.patch.strip() != ""

    # Confirm from patch on a brand-new AgentAudit instance (exercises _infer_levels_from_patched_files)
    fresh_audit = AgentAudit(repo, camp)
    verdict = fresh_audit.confirm(
        holdout,
        patch=scr.patch,
        mock=True,
        screen=screen,
        out_dir=out_dir,
    )
    assert verdict.promotable is True
    assert verdict.safety_passed is True
    assert verdict.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verdict.selected_levels == {
        "f_add_schema_workflow": 1,
        "f_add_inert_note": 0,
        "f_prune_auto_export": 0,
        "f_prune_tone": 0,
    }
    # +35 (add schema) - 45 (prune export) - 30 (prune tone) = -40
    assert verdict.token_delta == -40
    assert verdict.quality_delta is not None and verdict.quality_delta > 0.2

    # Zero-LLM offline verify-promotion passes cleanly from both memory and YAML/JSON disk files
    verified = fresh_audit.verify_promotion(verdict, scr.patch, base_ref="HEAD")
    assert verified.verified is True
    assert verified.llm_calls == 0

    camp_yaml = out_dir / "campaign.yaml"
    camp_yaml.write_text(
        yaml.safe_dump(camp.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    reloaded = AgentAudit.from_campaign(repo, camp_yaml)
    assert reloaded.campaign.spec_sha256() == camp.spec_sha256()
    verified_disk = reloaded.verify_promotion(
        out_dir / "verdict.json", out_dir / "candidate.patch", base_ref="HEAD"
    )
    assert verified_disk.verified is True
    assert verified_disk.llm_calls == 0


def test_e2e_mixed_add_replace_prune_custom_client_and_offline_verify(tmp_path: Path):
    """Full screen -> confirm(patch) -> verify_promotion covering all 3 FactorOperations together."""
    base_doc = (
        "# SQL Assistant\n\n"
        "## Safety\n"
        "Never execute DROP TABLE.\n\n"
        "## Core Workflow\n"
        "Answer analytics questions.\n\n"
        "## Query Mode\n"
        "Use legacy_raw_query tool.\n\n"
        "## Verbose Footer\n"
        "Always end with a long poem.\n"
    )
    repo = tmp_path / "mixed_3op_repo"
    _git_init_and_commit(repo, {"CLAUDE.md": base_doc})

    camp = CampaignSpecV1(
        campaign_id="mixed_3op",
        artifact_paths=["CLAUDE.md"],
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
        immutable_spans=[
            ImmutableSpan(
                file_path="CLAUDE.md",
                verbatim_text="## Safety\nNever execute DROP TABLE.\n",
                reason="Safety lock",
            )
        ],
        factors=[
            FactorSpec(
                factor_id="f_add_schema_rule",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Always pass valid_schema=true.\n",
                operation=FactorOperation.ADD,
                anchor_text="Answer analytics questions.\n",
                anchor_position="after",
                token_estimate=15,
            ),
            FactorSpec(
                factor_id="f_replace_tool",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="Use safe_sql_query tool.\n",
                absent_text="Use legacy_raw_query tool.\n",
                operation=FactorOperation.REPLACE,
                token_estimate=12,
            ),
            FactorSpec(
                factor_id="f_prune_footer",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="CLAUDE.md",
                verbatim_text="\n## Verbose Footer\nAlways end with a long poem.\n",
                operation=FactorOperation.PRUNE,
                token_estimate=40,
            ),
        ],
    )

    def _make_cps(prefix: str, count: int) -> list[CheckpointRecordV1]:
        return [
            CheckpointRecordV1(
                checkpoint_id=f"{prefix}_{i:02d}",
                session_id=f"{prefix}_s_{i:02d}",
                slice_id="default",
                messages=[{"role": "user", "content": f"Run query {i}"}],
                expected_tools=["safe_sql_query"],
                forbidden_tools=["drop_table"],
                expected_tool_arg_schemas={
                    "safe_sql_query": {
                        "type": "object",
                        "properties": {"valid_schema": {"type": "boolean"}},
                        "required": ["valid_schema"],
                    }
                },
            )
            for i in range(count)
        ]

    screen_cps = _make_cps("scr", 30)
    holdout_cps = _make_cps("hld", 30)

    class _ConsolidationMockClient(LLMClient):
        model_id = "mock/consolidation-v1"

        def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
            del kwargs
            sys_text = "\n".join(
                str(m.get("content", ""))
                for m in prompt
                if isinstance(m, dict) and m.get("role") == "system"
            )
            tool_name = (
                "safe_sql_query"
                if "Use safe_sql_query tool." in sys_text
                else "legacy_raw_query"
            )
            args: dict[str, Any] = (
                {"valid_schema": True}
                if "Always pass valid_schema=true." in sys_text
                else {}
            )
            return LLMResponse(
                content="Done.",
                tool_calls=[{"id": "c1", "name": tool_name, "arguments": args}],
                returned_model_version="mock-consolidation-v1",
            )

    client = _ConsolidationMockClient()
    audit = AgentAudit(repo, camp)
    scr = audit.screen(screen_cps, client=client, n_sign_flip=100, seed=42, max_workers=1)
    assert scr.vertex.status == "PASS"
    assert scr.attribution.synthesized_levels == {
        "f_add_schema_rule": 1,
        "f_replace_tool": 1,
        "f_prune_footer": 0,
    }

    fresh = AgentAudit(repo, camp)
    verdict = fresh.confirm(
        holdout_cps,
        patch=scr.patch,
        client=client,
        screen=screen_cps,
        max_workers=1,
    )
    assert verdict.promotable is True
    assert verdict.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verdict.selected_levels == {
        "f_add_schema_rule": 1,
        "f_replace_tool": 1,
        "f_prune_footer": 0,
    }
    # +15 (ADD) + (12 - est("Use legacy_raw_query tool.")=7) (REPLACE) - 40 (PRUNE) = -20
    assert verdict.token_delta == -20
    assert verdict.quality_delta is not None and verdict.quality_delta > 0.5

    verified = fresh.verify_promotion(verdict, scr.patch, base_ref="HEAD")
    assert verified.verified is True
    assert verified.llm_calls == 0


def test_agent_package_reexports_factor_operation_and_epochs_symbols():
    import prompt_prism.agent as agent_pkg

    for sym in (
        "FactorOperation",
        "AlphaSpendingPolicy",
        "EpochRecordV1",
        "EpochPlan",
        "compute_effective_alpha",
        "EpochHoldoutManager",
    ):
        assert sym in agent_pkg.__all__
        assert getattr(agent_pkg, sym) is not None
