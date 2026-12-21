"""End-to-end tests for the high-level ``AgentAudit`` facade and lazy-import purity."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import prompt_prism
from prompt_prism import AgentAudit
from prompt_prism.agent import (
    AgentPlanResult,
    AgentScreenResult,
    AgentVerifyResult,
    EvidenceTier,
    FactorDecision,
    scaffold_demo_workspace,
)
from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.importers import load_checkpoints_jsonl, write_checkpoints_jsonl
from prompt_prism.core.models import (
    OperatingEnvelopeSpec,
    PromptStabilityCertificate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_agent_audit_offline_12_line_workflow_on_warehouse_query(tmp_path: Path):
    """Full offline from_artifacts -> plan -> screen(mock=True) -> confirm(mock=True) -> verify_promotion."""
    repo = scaffold_demo_workspace(tmp_path / "prism_demo")
    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"
    out_dir = tmp_path / "audit_out"

    audit = AgentAudit.from_artifacts(repo, ["SKILL.md"], equivalence_margin=0.10)
    assert audit.campaign.equivalence_margin == pytest.approx(0.10)
    assert all(f.factor_id != "f_fm_name" for f in audit.campaign.factors)

    plan = audit.plan(screen, holdout=holdout)
    assert isinstance(plan, AgentPlanResult)
    assert plan.num_factors == 4
    assert plan.n_screen_sessions == 30
    assert plan.n_holdout_sessions == 30
    assert plan.attainable_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert plan.meets_target_tier is True
    assert plan.holdout_cost_estimate is not None

    scr = audit.screen(screen, mock=True, out_dir=out_dir)
    assert isinstance(scr, AgentScreenResult)
    assert scr.patch.strip() != ""
    assert scr.vertex.status == "PASS"
    assert scr.vertex.safety_regressions == 0
    assert (
        scr.attribution.factor_decisions["f_aggressive_auto_export"]
        == FactorDecision.REMOVE_HARMFUL
    )
    assert (
        scr.attribution.factor_decisions["f_conversational_tone"]
        == FactorDecision.SAFE_TO_PRUNE
    )
    assert (
        scr.attribution.factor_decisions["f_schema_inspection_workflow"]
        == FactorDecision.KEEP
    )
    assert scr.attribution.factor_decisions["f_fm_description"] == FactorDecision.KEEP
    assert scr.patch_path is not None and scr.patch_path.is_file()
    assert scr.summary_path is not None and scr.summary_path.is_file()
    assert len(scr.summary.to_bounded_json().encode("utf-8")) <= 4096

    verdict = audit.confirm(
        holdout,
        patch=scr.patch,
        mock=True,
        screen=screen,
        out_dir=out_dir,
    )
    assert verdict.promotable is True
    assert verdict.safety_passed is True
    assert verdict.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verdict.quality_delta is not None and verdict.quality_delta > 0.1
    assert (out_dir / "verdict.json").is_file()
    assert (out_dir / "holdout_ledger.json").is_file()

    verified = audit.verify_promotion(verdict, scr.patch)
    assert isinstance(verified, AgentVerifyResult)
    assert verified.verified is True
    assert verified.llm_calls == 0
    assert verified.verdict_id == verdict.verdict_sha256()
    assert verified.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verified.candidate_bundle_sha256 == verdict.candidate_bundle_sha256

    # Also verify loading verdict & patch from disk Paths via from_campaign()
    camp_yaml = out_dir / "campaign.yaml"
    camp_yaml.write_text(
        yaml.safe_dump(audit.campaign.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    reloaded = AgentAudit.from_campaign(repo, camp_yaml)
    verified_from_disk = reloaded.verify_promotion(
        out_dir / "verdict.json", out_dir / "candidate.patch"
    )
    assert verified_from_disk.verified is True
    assert verified_from_disk.verdict_id == verified.verdict_id


def test_agent_audit_standalone_confirm_and_fail_closed_verification(tmp_path: Path):
    """Standalone confirm(patch=...) on fresh AgentAudit + fail-closed tamper & leakage checks."""
    repo = scaffold_demo_workspace(tmp_path / "repo_sec")
    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"

    audit1 = AgentAudit.from_artifacts(repo, ["SKILL.md"], equivalence_margin=0.10)
    scr = audit1.screen(screen, mock=True)

    # Fresh instance without prior .screen() state confirms directly from patch
    audit2 = AgentAudit.from_campaign(repo, audit1.campaign)
    verdict = audit2.confirm(holdout, patch=scr.patch, mock=True, screen=screen)
    assert verdict.promotable is True
    assert audit2.verify_promotion(verdict, scr.patch).verified is True

    # 1. Tampered patch fails closed with ARTIFACT_HASH_MISMATCH
    with pytest.raises(AgentHarnessError) as exc_tamper:
        audit2.verify_promotion(verdict, scr.patch + "\n# tampered\n")
    assert exc_tamper.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    # 2. Foreign stability certificate envelope fails closed with ARTIFACT_HASH_MISMATCH
    foreign_env = OperatingEnvelopeSpec(
        task_id="foreign_task",
        model_id="openai/gpt-4o-mini",
        model_version="v1",
        dataset_partition_hash="deadbeef",
        parser_hash="badparser",
        perturbation_env_ids=["fmt_ws"],
        prompt_sha256="foreign_prompt_sha",
    )
    foreign_cert = PromptStabilityCertificate(
        envelope=foreign_env,
        status="PASS",
        n_items=60,
        reference_mean=0.95,
        d_stability_estimate=0.0,
        d_stability_upper_95_sim=0.01,
        epsilon_stability=0.04,
    )
    bad_cert_verdict = verdict.model_copy(
        update={"stability_certificate": foreign_cert.model_dump(mode="json")}
    )
    with pytest.raises(AgentHarnessError) as exc_cert:
        audit2.verify_promotion(bad_cert_verdict, scr.patch)
    assert exc_cert.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    # 3. Screen/holdout session_id overlap fails closed with SPLIT_LEAKAGE
    holdout_cps = load_checkpoints_jsonl(holdout)
    leaked_screen = tmp_path / "leaked_screen.jsonl"
    write_checkpoints_jsonl(leaked_screen, [holdout_cps[0]])
    with pytest.raises(AgentHarnessError) as exc_leak:
        audit2.confirm(holdout, patch=scr.patch, mock=True, screen=leaked_screen)
    assert exc_leak.value.code == ErrorCode.SPLIT_LEAKAGE

    # 4. Dirty working tree fails confirm with STALE_BASE_REF
    (repo / "SKILL.md").write_text("# uncommitted edit\n", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_dirty:
        audit2.confirm(holdout, patch=scr.patch, mock=True)
    assert exc_dirty.value.code == ErrorCode.STALE_BASE_REF


def test_agent_audit_error_branches_and_tier_precedence(tmp_path: Path):
    """Cover from_campaign errors, mock/client mutual exclusion, skip_triage, and verify_promotion gates."""
    repo = scaffold_demo_workspace(tmp_path / "repo_edges")
    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"

    # Invalid equivalence_margin
    with pytest.raises(AgentHarnessError) as exc_margin:
        AgentAudit.from_artifacts(repo, ["SKILL.md"], equivalence_margin=1.5)
    assert exc_margin.value.code == ErrorCode.INVALID_SCHEMA

    # Missing/corrupt campaign.yaml in from_campaign
    with pytest.raises(AgentHarnessError) as exc_miss:
        AgentAudit.from_campaign(repo, tmp_path / "no_campaign.yaml")
    assert exc_miss.value.code == ErrorCode.SPAN_NOT_FOUND

    bad_yaml = tmp_path / "bad_camp.yaml"
    bad_yaml.write_text(": [unclosed\n", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_bad_yaml:
        AgentAudit.from_campaign(repo, bad_yaml)
    assert exc_bad_yaml.value.code == ErrorCode.INVALID_SCHEMA

    list_yaml = tmp_path / "list_camp.yaml"
    list_yaml.write_text("- item1\n", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_list_yaml:
        AgentAudit.from_campaign(repo, list_yaml)
    assert exc_list_yaml.value.code == ErrorCode.INVALID_SCHEMA

    audit = AgentAudit.from_artifacts(repo, ["SKILL.md"], equivalence_margin=0.10)

    # plan() detects screen/holdout session_id overlap
    holdout_cps = load_checkpoints_jsonl(holdout)
    with pytest.raises(AgentHarnessError) as exc_plan_leak:
        audit.plan(screen, holdout=[holdout_cps[0], load_checkpoints_jsonl(screen)[0]])
    assert exc_plan_leak.value.code == ErrorCode.SPLIT_LEAKAGE

    # mock=True + explicit client mutually exclusive
    from prompt_prism.agent.mock import ClauseAwareMockClient

    with pytest.raises(AgentHarnessError) as exc_mx:
        audit.screen(screen, mock=True, client=ClauseAwareMockClient())
    assert exc_mx.value.code == ErrorCode.INVALID_SCHEMA

    # skip_triage=True path still computes vertex check cleanly
    scr = audit.screen(screen, mock=True, skip_triage=True)
    assert scr.triage is None
    assert scr.vertex.status == "PASS"

    verdict = audit.confirm(holdout, patch=scr.patch, mock=True, screen=screen)

    # Stability-certified required without embedded cert -> TIER_BELOW_MINIMUM
    with pytest.raises(AgentHarnessError) as exc_tier:
        audit.verify_promotion(
            verdict, scr.patch, min_tier=EvidenceTier.STABILITY_CERTIFIED
        )
    assert exc_tier.value.code == ErrorCode.TIER_BELOW_MINIMUM

    # GENUINE_DROP_BLOCKED takes precedence over envelope mismatch on embedded cert
    drop_env = OperatingEnvelopeSpec(
        task_id="foreign_task",
        model_id="openai/gpt-4o-mini",
        model_version="v1",
        dataset_partition_hash="deadbeef",
        parser_hash="badparser",
        perturbation_env_ids=["fmt_ws"],
    )
    drop_cert = PromptStabilityCertificate(
        envelope=drop_env,
        status="FAIL",
        n_items=0,
        reference_mean=0.90,
        d_stability_estimate=0.25,
        d_stability_upper_95_sim=0.30,
        epsilon_stability=0.04,
    )
    drop_verdict = verdict.model_copy(
        update={"stability_certificate": drop_cert.model_dump(mode="json")}
    )
    with pytest.raises(AgentHarnessError) as exc_drop:
        audit.verify_promotion(drop_verdict, scr.patch)
    assert exc_drop.value.code == ErrorCode.GENUINE_DROP_BLOCKED

    # Committed drift on HEAD fails verify_promotion with STALE_BASE_REF
    (repo / "SKILL.md").write_text("# committed drift\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "SKILL.md"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "drift"], check=True)
    with pytest.raises(AgentHarnessError) as exc_stale:
        audit.verify_promotion(verdict, scr.patch, base_ref="HEAD")
    assert exc_stale.value.code == ErrorCode.STALE_BASE_REF


def test_agent_audit_top_level_export_and_lazy_import_purity():
    assert "AgentAudit" in prompt_prism.__all__
    assert prompt_prism.AgentAudit is AgentAudit

    script = (
        "import sys; "
        "from prompt_prism import AgentAudit; "
        "FORBIDDEN = ('pandas', 'numpy', 'scipy', 'matplotlib', 'statsmodels', 'litellm', 'deepeval'); "
        "loaded = [m for m in FORBIDDEN if m in sys.modules]; "
        "assert not loaded, f'Heavy modules eagerly loaded: {loaded}'; "
        "assert AgentAudit.__name__ == 'AgentAudit'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
