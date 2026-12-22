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

    # Default fail-closed: uncovered campaign emits 0 SAFE_TO_PRUNE (routes neutral bloat to UNTESTED)
    audit_default = AgentAudit.from_artifacts(
        repo, ["SKILL.md"], equivalence_margin=0.10
    )
    assert audit_default.campaign.allow_uncovered_pruning is False
    assert audit_default.campaign.budget_bound == "high"
    scr_default = audit_default.screen(screen, mock=True)
    assert (
        scr_default.attribution.factor_decisions["f_conversational_tone"]
        == FactorDecision.UNTESTED
    )
    assert all(
        d != FactorDecision.SAFE_TO_PRUNE
        for d in scr_default.attribution.factor_decisions.values()
    )
    assert (
        scr_default.attribution.factor_decisions["f_aggressive_auto_export"]
        == FactorDecision.REMOVE_HARMFUL
    )

    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    assert audit.campaign.equivalence_margin == pytest.approx(0.10)
    assert audit.campaign.allow_uncovered_pruning is True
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


def test_agent_audit_mcp_json_hand_edited_patch_and_verify_guards(tmp_path: Path):
    """Cover MCP JSON level inference, hand-edited patch confirm path, and verify_promotion integrity guards."""
    import json

    from prompt_prism.agent.models import CheckpointRecordV1
    from prompt_prism.core.llm import LLMClient, LLMResponse

    repo = tmp_path / "mcp_repo"
    repo.mkdir()
    tools_payload = [
        {
            "name": "read_records",
            "description": "Read analytics records from table. Verbose boilerplate tail.",
            "inputSchema": {
                "type": "object",
                "properties": {"table": {"type": "string"}},
                "required": ["table"],
            },
        }
    ]
    (repo / "tools.json").write_text(
        json.dumps(tools_payload, indent=2) + "\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "commit.gpgsign", "false"], check=True
    )
    subprocess.run(["git", "-C", str(repo), "add", "tools.json"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    audit = AgentAudit.from_artifacts(
        repo,
        ["tools.json"],
        surface="mcp_tools",
        equivalence_margin=0.10,
        mcp_granularity="tail",
    )
    cps = [
        CheckpointRecordV1(
            checkpoint_id=f"cp_{i}",
            session_id=f"s_{i}",
            slice_id="default",
            messages=[{"role": "user", "content": f"Read table t_{i}"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "read_records",
                        "description": "Read analytics records from table. Verbose boilerplate tail.",
                        "parameters": {
                            "type": "object",
                            "properties": {"table": {"type": "string"}},
                            "required": ["table"],
                        },
                    },
                }
            ],
            expected_tools=["read_records"],
        )
        for i in range(30)
    ]

    class _StaticMCPClient(LLMClient):
        model_id = "mock/mcp-v1"

        def generate(self, prompt, **kwargs):
            return LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "read_records",
                        "arguments": {"table": "t_0"},
                    }
                ],
                returned_model_version="mock-mcp-v1",
            )

    # Confirm a hand-edited non-empty patch keeping factor text intact (exercises 2-call fallback & MCP JSON inference)
    hand_edited = (
        json.dumps(
            [
                {
                    "name": "read_records",
                    "description": "Read analytics records from table. Verbose boilerplate tail. ",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"table": {"type": "string"}},
                        "required": ["table"],
                    },
                }
            ],
            indent=2,
        )
        + "\n"
    )
    from prompt_prism.agent.workspace import emit_unified_diff

    hand_patch = emit_unified_diff(repo, {"tools.json": hand_edited})
    verdict = audit.confirm(
        cps,
        patch=hand_patch,
        client=_StaticMCPClient(),
        max_workers=1,
    )
    assert verdict.promotable is True
    assert audit.verify_promotion(verdict, hand_patch).verified is True

    # Missing verdict/patch files fail with SPAN_NOT_FOUND
    with pytest.raises(AgentHarnessError) as exc_v_miss:
        audit.verify_promotion(tmp_path / "missing_verdict.json", hand_patch)
    assert exc_v_miss.value.code == ErrorCode.SPAN_NOT_FOUND

    with pytest.raises(AgentHarnessError) as exc_p_miss:
        audit.verify_promotion(verdict, tmp_path / "missing.patch")
    assert exc_p_miss.value.code == ErrorCode.SPAN_NOT_FOUND

    # Spec / model / parser / decoding / bundle / safety / failure_codes / negative-CI / promotable guards
    for field, bad_val, expected_code in (
        ("spec_sha256", "0" * 64, ErrorCode.ARTIFACT_HASH_MISMATCH),
        ("model_id", "wrong/model", ErrorCode.ARTIFACT_HASH_MISMATCH),
        ("parser_hash", "0" * 64, ErrorCode.ARTIFACT_HASH_MISMATCH),
        ("decoding_sha256", "0" * 64, ErrorCode.ARTIFACT_HASH_MISMATCH),
        ("base_bundle_sha256", "0" * 64, ErrorCode.STALE_BASE_REF),
        ("candidate_bundle_sha256", "0" * 64, ErrorCode.ARTIFACT_HASH_MISMATCH),
        ("safety_passed", False, ErrorCode.SAFETY_REGRESSION),
        ("failure_codes", [ErrorCode.VERTEX_CONFLICT], ErrorCode.VERTEX_CONFLICT),
        ("quality_ci95", (-0.2, -0.05), ErrorCode.QUALITY_REGRESSION),
        ("promotable", False, ErrorCode.INSUFFICIENT_EVIDENCE),
    ):
        tampered = verdict.model_copy(update={field: bad_val})
        with pytest.raises(AgentHarnessError) as exc_guard:
            audit.verify_promotion(tampered, hand_patch)
        assert exc_guard.value.code == expected_code

    # Missing required slice fails confirm with BLAST_RADIUS_UNCOVERED
    wrong_slice_cps = [cp.model_copy(update={"slice_id": "other_slice"}) for cp in cps]
    with pytest.raises(AgentHarnessError) as exc_slice:
        audit.confirm(wrong_slice_cps, patch=hand_patch, client=_StaticMCPClient())
    assert exc_slice.value.code == ErrorCode.BLAST_RADIUS_UNCOVERED

    # Non-git repo fails verify_promotion with STALE_BASE_REF
    non_git = tmp_path / "not_git"
    non_git.mkdir()
    with pytest.raises(AgentHarnessError) as exc_ng:
        AgentAudit.from_campaign(non_git, audit.campaign).verify_promotion(
            verdict, hand_patch
        )
    assert exc_ng.value.code == ErrorCode.STALE_BASE_REF


def test_cli_and_agent_audit_parity_across_plan_screen_confirm_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """CLI ``agent {plan, screen, confirm, verify-promotion}`` matches ``AgentAudit`` bit-for-bit."""
    import json

    from prompt_prism.agent.models import RoundSummaryV1, VerdictV1
    from prompt_prism.cli.main import main as cli_main

    def _run_cli(argv: list[str]) -> tuple[int, str, str]:
        capsys.readouterr()
        rc = 0
        try:
            cli_main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        captured = capsys.readouterr()
        return rc, captured.out, captured.err

    repo = scaffold_demo_workspace(tmp_path / "parity_repo")
    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"
    cli_dir = tmp_path / "cli_out"
    api_dir = tmp_path / "api_out"
    camp_path = cli_dir / "campaign.yaml"

    rc_init, _, err_init = _run_cli(
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--screen",
            str(screen),
            "--holdout",
            str(holdout),
            "--equivalence-margin",
            "0.10",
            "--allow-uncovered-pruning",
            "--out",
            str(camp_path),
        ]
    )
    assert rc_init == 0, err_init

    audit = AgentAudit.from_campaign(repo, camp_path)

    # 1. plan parity
    rc_plan, out_plan, err_plan = _run_cli(
        ["agent", "plan", "--campaign", str(camp_path), "--repo", str(repo)]
    )
    assert rc_plan == 0, err_plan
    cli_plan = json.loads(out_plan)
    api_plan = audit.plan(screen, holdout=holdout)

    assert set(cli_plan.keys()) == {
        "ok",
        "command",
        "campaign_id",
        "spec_sha256",
        "design_plan_id",
        "design_resolution",
        "num_factors",
        "num_arms",
        "n_screen_checkpoints",
        "n_screen_sessions",
        "deduplicated_screen_ids",
        "dropped_checkpoint_ids",
        "screen_cost_estimate",
        "holdout_cost_estimate",
        "n_holdout_sessions",
        "target_evidence_tier",
        "attainable_tier",
        "meets_target_tier",
        "within_budget",
    }
    assert cli_plan["ok"] is True
    assert cli_plan["command"] == "plan"
    assert cli_plan["campaign_id"] == api_plan.campaign_id
    assert cli_plan["spec_sha256"] == api_plan.spec_sha256
    assert cli_plan["design_plan_id"] == api_plan.design_plan_id
    assert cli_plan["num_factors"] == api_plan.num_factors
    assert cli_plan["num_arms"] == api_plan.num_arms
    assert cli_plan["n_screen_checkpoints"] == api_plan.n_screen_checkpoints
    assert cli_plan["n_screen_sessions"] == api_plan.n_screen_sessions
    assert cli_plan["n_holdout_sessions"] == api_plan.n_holdout_sessions
    assert cli_plan["target_evidence_tier"] == api_plan.target_evidence_tier.value
    assert cli_plan["attainable_tier"] == (
        api_plan.attainable_tier.value if api_plan.attainable_tier else None
    )
    assert cli_plan["meets_target_tier"] == api_plan.meets_target_tier
    assert cli_plan["within_budget"] == api_plan.within_budget
    assert cli_plan["screen_cost_estimate"] == api_plan.screen_cost_estimate.model_dump(
        mode="json"
    )
    assert api_plan.holdout_cost_estimate is not None
    assert cli_plan[
        "holdout_cost_estimate"
    ] == api_plan.holdout_cost_estimate.model_dump(mode="json")

    # 2. screen parity
    rc_scr, out_scr, err_scr = _run_cli(
        [
            "agent",
            "screen",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(cli_dir),
            "--mock",
            "--n-sign-flip",
            "50",
            "--seed",
            "42",
            "--max-workers",
            "1",
        ]
    )
    assert rc_scr == 0, err_scr
    cli_summary = RoundSummaryV1.model_validate_json(out_scr)
    api_scr = audit.screen(
        screen,
        mock=True,
        out_dir=api_dir,
        n_sign_flip=50,
        seed=42,
        max_workers=1,
    )
    assert cli_summary.synthesized_levels == api_scr.summary.synthesized_levels
    assert cli_summary.vertex_status == api_scr.summary.vertex_status
    assert {f.factor_id: f.decision for f in cli_summary.factors} == {
        f.factor_id: f.decision for f in api_scr.summary.factors
    }
    assert (cli_dir / "candidate.patch").read_text(encoding="utf-8") == api_scr.patch

    # 3. confirm parity (CLI vs AgentAudit.confirm(summary=...))
    rc_conf, out_conf, err_conf = _run_cli(
        [
            "agent",
            "confirm",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(cli_dir),
            "--mock",
            "--max-workers",
            "1",
        ]
    )
    assert rc_conf == 0, err_conf
    cli_conf_payload = json.loads(out_conf)
    assert set(cli_conf_payload.keys()) == {
        "ok",
        "command",
        "verdict_path",
        "candidate_patch_path",
        "verdict",
    }
    cli_verdict = VerdictV1.model_validate(cli_conf_payload["verdict"])

    fresh_audit = AgentAudit.from_campaign(repo, camp_path)
    api_verdict = fresh_audit.confirm(
        holdout,
        summary=api_dir / "round_summary.json",
        mock=True,
        screen=screen,
        out_dir=api_dir,
        max_workers=1,
    )
    assert cli_verdict.promotable is api_verdict.promotable is True
    assert cli_verdict.evidence_tier == api_verdict.evidence_tier
    assert cli_verdict.base_commit_sha == api_verdict.base_commit_sha
    assert cli_verdict.base_bundle_sha256 == api_verdict.base_bundle_sha256
    assert cli_verdict.candidate_bundle_sha256 == api_verdict.candidate_bundle_sha256
    assert cli_verdict.candidate_patch_sha256 == api_verdict.candidate_patch_sha256
    assert cli_verdict.selected_levels == api_verdict.selected_levels
    assert cli_verdict.factor_decisions == api_verdict.factor_decisions
    assert cli_verdict.quality_delta == pytest.approx(api_verdict.quality_delta)
    assert cli_verdict.token_delta == api_verdict.token_delta
    assert cli_verdict.noise_floor_rms == pytest.approx(api_verdict.noise_floor_rms)

    # AgentAudit.confirm edge guards: mutual exclusion, missing candidate, missing summary, selected_levels + summary
    with pytest.raises(AgentHarnessError) as exc_both:
        fresh_audit.confirm(
            holdout,
            patch=api_scr.patch,
            selected_levels=api_scr.summary.synthesized_levels,
            mock=True,
        )
    assert exc_both.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_none:
        fresh_audit.confirm(holdout, mock=True)
    assert exc_none.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_miss_sum:
        fresh_audit.confirm(
            holdout, summary=tmp_path / "missing_summary.json", mock=True
        )
    assert exc_miss_sum.value.code == ErrorCode.SPAN_NOT_FOUND

    # selected_levels + summary preserves summary.noise_floor_rms without overriding selected_levels
    lvls_verdict = fresh_audit.confirm(
        holdout,
        selected_levels=api_scr.summary.synthesized_levels,
        summary=api_scr.summary,
        mock=True,
        screen=screen,
        max_workers=1,
    )
    assert lvls_verdict.noise_floor_rms == pytest.approx(
        api_scr.summary.noise_floor_rms
    )
    assert lvls_verdict.factor_decisions == {}

    # 4. verify-promotion parity (pass + fail-closed error codes)
    rc_ver, out_ver, err_ver = _run_cli(
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(cli_dir / "verdict.json"),
            "--campaign",
            str(camp_path),
        ]
    )
    assert rc_ver == 0, err_ver
    cli_ver = json.loads(out_ver)
    api_ver = fresh_audit.verify_promotion(
        cli_dir / "verdict.json",
        cli_dir / "candidate.patch",
        base_ref="HEAD",
    )
    assert set(cli_ver.keys()) == {
        "ok",
        "command",
        "verified",
        "campaign_id",
        "base_ref",
        "base_commit_sha",
        "evidence_tier",
        "min_tier",
        "verdict_sha256",
        "candidate_patch_sha256",
        "llm_calls",
    }
    assert cli_ver["verified"] is api_ver.verified is True
    assert cli_ver["campaign_id"] == api_ver.campaign_id
    assert cli_ver["base_commit_sha"] == api_ver.base_commit_sha
    assert cli_ver["evidence_tier"] == api_ver.evidence_tier.value
    assert cli_ver["min_tier"] == api_ver.min_tier.value
    assert cli_ver["verdict_sha256"] == api_ver.verdict_id
    assert cli_ver["candidate_patch_sha256"] == api_ver.candidate_patch_sha256
    assert cli_ver["llm_calls"] == api_ver.llm_calls == 0

    # Fail-closed error parity on tampered patch
    bad_patch = tmp_path / "tampered.patch"
    bad_patch.write_text(api_scr.patch + "\n# tamper\n", encoding="utf-8")
    rc_bad, out_bad, _ = _run_cli(
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(cli_dir / "verdict.json"),
            "--patch",
            str(bad_patch),
            "--campaign",
            str(camp_path),
        ]
    )
    with pytest.raises(AgentHarnessError) as exc_api_bad:
        fresh_audit.verify_promotion(cli_dir / "verdict.json", bad_patch)
    assert rc_bad == exc_api_bad.value.exit_code
    assert json.loads(out_bad)["error"]["code"] == exc_api_bad.value.code.value
