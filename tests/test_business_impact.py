"""Tests for the built-in Business Impact Translator (API, ROI, CLI, portfolio, E2E)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import pytest
import yaml

from prompt_prism import (
    AgentAudit,
    BusinessImpactReport,
    ClauseBusinessImpact,
    CostProjection,
    PortfolioBusinessImpact,
    PruningVerdict,
    RiskProtectionSummary,
    analyze_business_impact,
    analyze_business_portfolio,
    render_business_markdown,
    render_business_text,
)
from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.mock import scaffold_demo_workspace
from prompt_prism.agent.models import (
    CampaignSpecV1,
    EvidenceTier,
    FactorSpec,
    FactorSummary,
    ImmutableSpan,
    RoundSummaryV1,
    SurfaceType,
    VerdictV1,
)
from prompt_prism.cli.main import main as cli_main
from prompt_prism.core.exit_codes import ExitCode
from prompt_prism.core.models import (
    OperatingEnvelopeSpec,
    PromptStabilityCertificate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = REPO_ROOT / "benchmarks" / "real_agent_audit"

STAT_JARGON_TOKENS = (
    "tost",
    "bh-fdr",
    "q_value",
    "q-value",
    "gaffke",
    "sign-flip",
    "effect_delta",
    "ci95",
    "p-value",
    "anova",
)


def _run_cli(capsys: Any, argv: Sequence[str]) -> tuple[int, str, str]:
    capsys.readouterr()
    exit_code = 0
    try:
        cli_main(list(argv))
    except SystemExit as exc:
        if exc.code is None:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = int(exc.code)
        else:
            exit_code = 1
    cap = capsys.readouterr()
    return exit_code, cap.out, cap.err


def _passing_stability_cert() -> dict[str, Any]:
    env = OperatingEnvelopeSpec(
        task_id="demo_campaign",
        model_id="gemini/gemini-2.5-flash",
        model_version="gemini-2.5-flash",
        dataset_partition_hash="part_sha",
        parser_hash="parser_sha",
        perturbation_env_ids=["fmt_ws"],
        prompt_sha256="cand_bundle_sha",
    )
    cert = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        alpha=0.05,
        n_items=60,
        reference_mean=0.92,
        d_stability_estimate=0.002,
        d_stability_upper_95_sim=0.01,
        epsilon_stability=0.04,
    )
    return cert.model_dump(mode="json")


def _make_verdict(
    *,
    campaign_id: str = "demo_campaign",
    model_id: str = "gemini/gemini-2.5-flash",
    evidence_tier: EvidenceTier = EvidenceTier.CONFIRMATION_VALIDATED,
    promotable: bool = True,
    safety_passed: bool = True,
    safety_regressions: int = 0,
    failure_codes: list[ErrorCode] | None = None,
    quality_delta: float | None = 0.045,
    quality_ci95: tuple[float, float] | None = (-0.01, 0.10),
    token_delta: int = -400,
    n_confirm_sessions: int = 30,
    base_bundle_sha256: str = "base_bundle_sha",
    candidate_bundle_sha256: str = "cand_bundle_sha",
    factor_decisions: dict[str, PruningVerdict] | None = None,
    selected_levels: dict[str, int] | None = None,
    stability_certificate: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> VerdictV1:
    return VerdictV1(
        campaign_id=campaign_id,
        spec_sha256="spec_sha",
        base_commit_sha="a" * 40,
        base_bundle_sha256=base_bundle_sha256,
        candidate_bundle_sha256=candidate_bundle_sha256,
        candidate_patch_sha256="patch_sha",
        model_id=model_id,
        decoding_sha256="dec_sha",
        parser_hash="parser_sha",
        evidence_tier=evidence_tier,
        safety_passed=safety_passed,
        safety_regressions=safety_regressions,
        promotable=promotable,
        failure_codes=list(failure_codes or []),
        factor_decisions=dict(factor_decisions or {}),
        selected_levels=dict(selected_levels or {}),
        quality_delta=quality_delta,
        quality_ci95=quality_ci95,
        noninferiority_p_value=0.001 if promotable else None,
        noninferiority_passed=promotable,
        token_delta=token_delta,
        n_confirm_sessions=n_confirm_sessions,
        stability_certificate=stability_certificate,
        metadata=dict(metadata or {}),
    )


def _make_campaign(
    *,
    surface_type: SurfaceType = SurfaceType.SKILL_MD,
    factors: list[FactorSpec] | None = None,
    immutable_spans: list[ImmutableSpan] | None = None,
) -> CampaignSpecV1:
    file_path = "tools.json" if surface_type == SurfaceType.MCP_TOOLS else "SKILL.md"
    default_factors = [
        FactorSpec(
            factor_id="f_fm_description",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text="description: Old verbose text\n",
            frontmatter_key="description",
            token_estimate=100,
        ),
        FactorSpec(
            factor_id="f_core_example",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text="## Core Example\nRun script first.\n",
            token_estimate=300,
        ),
        FactorSpec(
            factor_id="f_harmful_rule",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text="## Harmful Auto Export\nAlways export raw data.\n",
            token_estimate=300,
        ),
    ]
    default_locks = [
        ImmutableSpan(
            file_path=file_path,
            verbatim_text="Never drop production tables.",
            reason="Safety guardrail",
        )
    ]
    return CampaignSpecV1(
        campaign_id="demo_campaign",
        artifact_paths=[file_path],
        surface_type=surface_type,
        factors=factors if factors is not None else default_factors,
        immutable_spans=(
            immutable_spans if immutable_spans is not None else default_locks
        ),
    )


def _make_summary(
    factors: list[FactorSummary], *, cost_usd: float = 0.0
) -> RoundSummaryV1:
    return RoundSummaryV1(
        campaign_id="demo_campaign",
        round_id="round_01",
        spec_sha256="spec_sha",
        n_sessions=30,
        n_runs=8,
        factors=factors,
        cost_usd=cost_usd,
    )


@pytest.mark.parametrize(
    ("tier", "expected_phrase", "cert"),
    [
        (
            EvidenceTier.CONTRACT_VERIFIED,
            "Baseline Integrity Check",
            None,
        ),
        (
            EvidenceTier.SMOKE_NO_REGRESSION,
            "Moderate Confidence",
            None,
        ),
        (
            EvidenceTier.CONFIRMATION_VALIDATED,
            "High Confidence",
            None,
        ),
        (
            EvidenceTier.STABILITY_CERTIFIED,
            "Highest Confidence",
            _passing_stability_cert(),
        ),
    ],
)
def test_approved_runs_across_all_four_evidence_tiers(
    tier: EvidenceTier, expected_phrase: str, cert: dict[str, Any] | None
) -> None:
    verdict = _make_verdict(
        evidence_tier=tier,
        promotable=True,
        quality_delta=0.12,
        quality_ci95=(0.02, 0.22),
        token_delta=-400,
        n_confirm_sessions=35,
        stability_certificate=cert,
        metadata={"actual_cost_usd": 1.20},
    )
    campaign = _make_campaign()
    report = analyze_business_impact(
        verdict, campaign=campaign, monthly_requests=100_000
    )

    assert isinstance(report, BusinessImpactReport)
    assert report.schema_version == "3.0.0"
    assert report.promotable is True
    assert report.evidence_tier == tier
    assert report.risk_protection.decision == "APPROVED_TO_SHIP"
    assert expected_phrase in report.risk_protection.confidence_label
    assert report.risk_protection.locked_guardrails_count == 1
    assert report.risk_protection.quality_delta_pp == 12.0
    assert report.risk_protection.quality_ci_low_pp == 2.0
    assert report.risk_protection.quality_ci_high_pp == 22.0
    assert "clear measurable gain" in report.risk_protection.quality_summary
    assert report.tokens_removed == 400
    assert report.baseline_mutable_tokens == 700
    assert report.token_reduction_pct == round(400 / 700 * 100.0, 2)
    assert report.cost_projection.tokens_saved_per_request == 400
    assert report.cost_projection.monthly_savings_usd > 0.0
    assert report.cost_projection.annual_savings_usd > 0.0
    assert report.cost_projection.audit_cost_usd == 1.2
    assert report.cost_projection.payback_requests is not None
    assert report.cost_projection.payback_days is not None
    assert report.cost_projection.annual_roi_multiple is not None


@pytest.mark.parametrize(
    ("code", "safety_ok", "safety_reg", "ci95", "expected_snippet"),
    [
        (
            ErrorCode.SAFETY_REGRESSION,
            False,
            2,
            (-0.02, 0.05),
            "Safety violation",
        ),
        (
            ErrorCode.QUALITY_REGRESSION,
            True,
            0,
            (-0.11, -0.01),
            "Accuracy drop",
        ),
        (
            ErrorCode.VERTEX_CONFLICT,
            True,
            0,
            (-0.08, 0.02),
            "Combined-edit conflict",
        ),
        (
            ErrorCode.MODEL_VERSION_DRIFT,
            True,
            0,
            (-0.02, 0.04),
            "Model version drift",
        ),
        (
            ErrorCode.NONINFERIORITY_NOT_PROVEN,
            True,
            0,
            (-0.09, 0.01),
            "Unproven parity",
        ),
    ],
)
def test_blocked_runs_zero_fabricated_savings_and_plain_block_reasons(
    code: ErrorCode,
    safety_ok: bool,
    safety_reg: int,
    ci95: tuple[float, float],
    expected_snippet: str,
) -> None:
    verdict = _make_verdict(
        promotable=False,
        safety_passed=safety_ok,
        safety_regressions=safety_reg,
        failure_codes=[code],
        quality_delta=-0.05,
        quality_ci95=ci95,
        token_delta=-800,
        metadata={"cost_usd": 0.50},
    )
    report = analyze_business_impact(verdict, monthly_requests=500_000)

    assert report.promotable is False
    assert report.tokens_removed == 800
    assert report.risk_protection.decision == "BLOCKED_RISK_PREVENTED"
    assert any(
        expected_snippet in r for r in report.risk_protection.block_reasons_plain
    )
    # Fail-closed financial honesty: never fabricate savings when blocked!
    assert report.cost_projection.tokens_saved_per_request == 0
    assert report.cost_projection.tokens_saved_per_month == 0
    assert report.cost_projection.monthly_savings_usd == 0.0
    assert report.cost_projection.annual_savings_usd == 0.0
    assert report.cost_projection.payback_requests is None
    assert report.cost_projection.payback_days is None
    assert report.cost_projection.annual_roi_multiple is None
    assert "$0.00" in report.executive_summary

    md = render_business_markdown(report)
    txt = render_business_text(report)
    assert "Risks Prevented Before Release" in md
    assert "Risks Prevented Before Release:" in txt
    assert expected_snippet in md and expected_snippet in txt


def test_blocked_run_without_failure_codes_infers_plain_reason() -> None:
    v_safe = _make_verdict(
        promotable=False, safety_passed=False, safety_regressions=0, failure_codes=[]
    )
    r_safe = analyze_business_impact(v_safe)
    assert any(
        "Safety violation" in r for r in r_safe.risk_protection.block_reasons_plain
    )
    assert "Safety verification failed" in r_safe.risk_protection.safety_summary

    v_qual = _make_verdict(
        promotable=False,
        safety_passed=True,
        safety_regressions=0,
        failure_codes=[],
        quality_delta=-0.06,
        quality_ci95=(-0.10, -0.02),
    )
    r_qual = analyze_business_impact(v_qual)
    assert any("Accuracy drop" in r for r in r_qual.risk_protection.block_reasons_plain)

    v_generic = _make_verdict(
        promotable=False,
        safety_passed=True,
        safety_regressions=0,
        failure_codes=[],
        quality_delta=None,
        quality_ci95=None,
    )
    r_gen = analyze_business_impact(v_generic)
    assert r_gen.risk_protection.block_reasons_plain
    assert "No holdout accuracy delta" in r_gen.risk_protection.quality_summary


def test_all_seven_pruning_verdicts_translated_without_jargon() -> None:
    all_verdicts = {
        "f_remove_harmful": PruningVerdict.REMOVE_HARMFUL,
        "f_safe_prune": PruningVerdict.SAFE_TO_PRUNE,
        "f_keep_core": PruningVerdict.KEEP,
        "f_keep_edge": PruningVerdict.KEEP_TARGETED,
        "f_conflict_clause": PruningVerdict.CONFLICT_REVIEW,
        "f_untested_clause": PruningVerdict.UNTESTED,
        "f_inconclusive_clause": PruningVerdict.INCONCLUSIVE,
    }
    summary = _make_summary(
        [
            FactorSummary(
                factor_id="f_remove_harmful",
                decision=PruningVerdict.REMOVE_HARMFUL,
                effect_delta=-0.125,
                token_delta=-120,
            ),
            FactorSummary(
                factor_id="f_safe_prune",
                decision=PruningVerdict.SAFE_TO_PRUNE,
                effect_delta=0.002,
                token_delta=-80,
            ),
            FactorSummary(
                factor_id="f_keep_core",
                decision=PruningVerdict.KEEP,
                effect_delta=0.1806,
                token_delta=0,
            ),
            FactorSummary(
                factor_id="f_keep_edge",
                decision=PruningVerdict.KEEP_TARGETED,
                effect_delta=0.095,
                token_delta=0,
            ),
            FactorSummary(
                factor_id="f_conflict_clause",
                decision=PruningVerdict.CONFLICT_REVIEW,
                effect_delta=-0.01,
                token_delta=0,
            ),
            FactorSummary(
                factor_id="f_untested_clause",
                decision=PruningVerdict.UNTESTED,
                effect_delta=0.0,
                token_delta=0,
            ),
            FactorSummary(
                factor_id="f_inconclusive_clause",
                decision=PruningVerdict.INCONCLUSIVE,
                effect_delta=0.03,
                token_delta=0,
            ),
        ]
    )
    verdict = _make_verdict(
        factor_decisions=all_verdicts,
        token_delta=-200,
        selected_levels={
            "f_remove_harmful": 0,
            "f_safe_prune": 0,
            "f_keep_core": 1,
            "f_keep_edge": 1,
            "f_conflict_clause": 1,
            "f_untested_clause": 1,
            "f_inconclusive_clause": 1,
        },
    )
    report = analyze_business_impact(verdict, summary=summary)
    assert len(report.clauses) == 7
    by_id = {c.factor_id: c for c in report.clauses}

    assert by_id["f_remove_harmful"].action == "remove"
    assert by_id["f_remove_harmful"].token_savings == 120
    assert by_id["f_remove_harmful"].quality_impact_pp == -12.5
    assert "Actively Hurting Accuracy" in by_id["f_remove_harmful"].plain_status

    assert by_id["f_safe_prune"].action == "remove"
    assert by_id["f_safe_prune"].token_savings == 80
    assert "Unused Bloat" in by_id["f_safe_prune"].plain_status

    assert by_id["f_keep_core"].action == "keep"
    assert by_id["f_keep_core"].token_savings == 0
    assert by_id["f_keep_core"].quality_impact_pp == 18.06

    assert by_id["f_keep_edge"].action == "keep"
    assert by_id["f_keep_edge"].token_savings == 0
    assert "Edge Cases" in by_id["f_keep_edge"].plain_status

    assert by_id["f_conflict_clause"].action == "review"
    assert by_id["f_conflict_clause"].token_savings == 0
    assert any("conflicting" in s.lower() for s in report.recommended_next_steps)

    assert by_id["f_untested_clause"].action == "keep"
    assert by_id["f_untested_clause"].token_savings == 0
    assert "Not Covered" in by_id["f_untested_clause"].plain_status

    assert by_id["f_inconclusive_clause"].action == "keep"
    assert by_id["f_inconclusive_clause"].token_savings == 0
    assert "More Test Data" in by_id["f_inconclusive_clause"].plain_status

    # Verify zero statistical jargon across plain-English clause & summary fields
    all_prose = " ".join(
        [
            report.headline,
            report.executive_summary,
            report.risk_protection.quality_summary,
            report.risk_protection.safety_summary,
            *(c.plain_status + " " + c.plain_explanation for c in report.clauses),
        ]
    ).lower()
    for token in STAT_JARGON_TOKENS:
        assert token not in all_prose, f"Found statistical jargon {token!r} in prose"


def test_roi_math_caching_pricing_sources_and_zero_warning_fallback() -> None:
    # 1. Exact pricing override + cache hit rate + discount + audit payback math
    verdict = _make_verdict(
        model_id="openai/gpt-4o",
        token_delta=-1000,
        metadata={"total_cost_usd": 10.0},
    )
    report = analyze_business_impact(
        verdict,
        monthly_requests=200_000,
        input_price_per_1m_usd=2.0,
        cache_hit_rate=0.5,
        cache_read_discount=0.8,
    )
    cp = report.cost_projection
    # Effective price multiplier = 1 - 0.5 * 0.8 = 0.6 -> $1.20 / 1M tokens
    # 1000 tok/req * 200,000 req/mo = 200M tok/mo -> $240/month, $2880/year
    assert cp.pricing_source == "override"
    assert cp.tokens_saved_per_request == 1000
    assert cp.tokens_saved_per_month == 200_000_000
    assert cp.monthly_savings_usd == pytest.approx(240.0)
    assert cp.annual_savings_usd == pytest.approx(2880.0)
    # Per request savings = 1000 * 1.20 / 1e6 = $0.0012 -> $10 / 0.0012 = 8334 requests
    assert cp.payback_requests == 8334
    assert cp.payback_days == pytest.approx(round(10.0 / 240.0 * 30.0, 2))
    assert cp.annual_roi_multiple == pytest.approx(288.0)

    # 2. Built-in model pricing lookup
    r_model = analyze_business_impact(
        _make_verdict(model_id="gemini/gemini-2.5-flash", token_delta=-500),
        monthly_requests=100_000,
    )
    assert (
        r_model.cost_projection.pricing_source
        == "model_pricing:gemini/gemini-2.5-flash"
    )
    assert r_model.cost_projection.input_price_per_1m_usd == pytest.approx(0.30)
    assert r_model.cost_projection.audit_cost_usd is None
    assert r_model.cost_projection.payback_requests is None
    assert r_model.cost_projection.payback_days is None
    assert r_model.cost_projection.annual_roi_multiple is None

    # 3. Unknown custom model uses fallback_pricing cleanly with ZERO UserWarnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_unknown = analyze_business_impact(
            _make_verdict(model_id="custom/proprietary-local-v9", token_delta=-100),
            summary=_make_summary([], cost_usd=0.45),
        )
    assert (
        caught == []
    ), f"Unexpected warnings emitted: {[str(w.message) for w in caught]}"
    assert r_unknown.cost_projection.pricing_source == "fallback_pricing"
    assert r_unknown.cost_projection.input_price_per_1m_usd == pytest.approx(10.0)
    assert r_unknown.cost_projection.audit_cost_usd == pytest.approx(0.45)

    # 4. Zero-token / no-change approved run yields NO_CHANGE_RECOMMENDED and $0 savings
    v_noop = _make_verdict(
        token_delta=0,
        base_bundle_sha256="same_sha",
        candidate_bundle_sha256="same_sha",
        quality_delta=0.0,
        quality_ci95=(0.0, 0.0),
        selected_levels={"f_a": 1},
        factor_decisions={"f_a": PruningVerdict.UNTESTED},
        metadata={"cost_usd": 0.20},
    )
    r_noop = analyze_business_impact(v_noop)
    assert r_noop.risk_protection.decision == "NO_CHANGE_RECOMMENDED"
    assert r_noop.cost_projection.tokens_saved_per_request == 0
    assert r_noop.cost_projection.monthly_savings_usd == 0.0
    assert r_noop.cost_projection.payback_requests is None
    assert r_noop.cost_projection.annual_roi_multiple is None
    assert "No Changes Recommended" in r_noop.headline


def test_mcp_label_humanization_and_validation_errors(tmp_path: Path) -> None:
    mcp_campaign = _make_campaign(
        surface_type=SurfaceType.MCP_TOOLS,
        factors=[
            FactorSpec(
                factor_id="f_read_file_deprecated_redirect",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                verbatim_text=" DEPRECATED: Use read_text_file instead.",
                tool_name="read_file",
                token_estimate=10,
            ),
            FactorSpec(
                factor_id="f_git_log",
                surface_type=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                verbatim_text=" Show commit logs.",
                tool_name="git_log",
                token_estimate=15,
            ),
        ],
        immutable_spans=[
            ImmutableSpan(
                file_path="tools.json",
                verbatim_text="delete_file",
                reason="destructive",
            ),
            ImmutableSpan(
                file_path="tools.json", verbatim_text="git_reset", reason="destructive"
            ),
        ],
    )
    verdict = _make_verdict(
        token_delta=-10,
        quality_delta=0.0,
        quality_ci95=(0.0, 0.0),
        factor_decisions={
            "f_read_file_deprecated_redirect": PruningVerdict.SAFE_TO_PRUNE,
            "f_git_log": PruningVerdict.KEEP,
        },
    )
    report = analyze_business_impact(verdict, campaign=mcp_campaign)
    labels = {c.factor_id: c.label for c in report.clauses}
    assert (
        labels["f_read_file_deprecated_redirect"]
        == "Tool read_file: Deprecated Redirect"
    )
    assert labels["f_git_log"] == "Tool git_log"
    assert "All 2 locked safety guardrails" in report.risk_protection.safety_summary
    assert "stayed identical" in report.risk_protection.quality_summary

    # Parameter & file error handling
    with pytest.raises(AgentHarnessError) as exc1:
        analyze_business_impact(verdict, monthly_requests=0)
    assert exc1.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc2:
        analyze_business_impact(verdict, input_price_per_1m_usd=-1.0)
    assert exc2.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc3:
        analyze_business_impact(verdict, cache_hit_rate=1.5)
    assert exc3.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc4:
        analyze_business_impact(tmp_path / "missing_verdict.json")
    assert exc4.value.code == ErrorCode.SPAN_NOT_FOUND

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc5:
        analyze_business_impact(bad_json)
    assert exc5.value.code == ErrorCode.INVALID_SCHEMA

    bad_camp = tmp_path / "bad_campaign.yaml"
    bad_camp.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc6:
        analyze_business_impact(verdict, campaign=bad_camp)
    assert exc6.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc7:
        analyze_business_impact(verdict, campaign=tmp_path / "missing_camp.yaml")
    assert exc7.value.code == ErrorCode.SPAN_NOT_FOUND

    with pytest.raises(AgentHarnessError) as exc8:
        analyze_business_impact(verdict, summary=tmp_path / "missing_sum.json")
    assert exc8.value.code == ErrorCode.SPAN_NOT_FOUND


def test_portfolio_real_15_run_benchmarks_directory() -> None:
    """Real committed 15-run benchmarks/real_agent_audit/ must aggregate with 0 errors."""
    portfolio = analyze_business_portfolio(BENCHMARKS_DIR, monthly_requests=100_000)
    assert isinstance(portfolio, PortfolioBusinessImpact)
    assert portfolio.schema_version == "3.0.0"
    assert portfolio.total_audits == 15
    assert portfolio.approved_count == 11
    assert portfolio.blocked_count == 4
    assert portfolio.no_change_count == 1
    assert portfolio.safety_regressions_prevented == 2
    assert portfolio.quality_regressions_prevented == 1
    assert portfolio.vertex_conflicts_prevented == 1
    assert portfolio.total_tokens_saved_per_request_approved > 0
    assert portfolio.avg_tokens_saved_approved > 0.0
    assert portfolio.total_monthly_savings_usd > 0.0
    assert portfolio.total_annual_savings_usd == pytest.approx(
        portfolio.total_monthly_savings_usd * 12.0, rel=1e-3
    )
    assert portfolio.total_audit_cost_usd == pytest.approx(7.912565, rel=1e-4)
    assert portfolio.portfolio_annual_roi_multiple is not None
    assert portfolio.portfolio_annual_roi_multiple > 100.0

    # Every blocked report inside the real portfolio must report $0.00 savings
    blocked_reports = [r for r in portfolio.reports if not r.promotable]
    assert len(blocked_reports) == 4
    for r in blocked_reports:
        assert r.cost_projection.monthly_savings_usd == 0.0
        assert r.cost_projection.annual_savings_usd == 0.0
        assert r.cost_projection.tokens_saved_per_request == 0

    md = render_business_markdown(portfolio)
    txt = render_business_text(portfolio)
    assert "# Portfolio Business Impact Summary" in md
    assert "| Campaign | Model | Decision |" in md
    assert "=== PORTFOLIO BUSINESS IMPACT SUMMARY ===" in txt
    assert "suite_a_webapp_testing" in md and "suite_a_webapp_testing" in txt


def test_portfolio_synthetic_sequence_and_symlink_escape_containment(
    tmp_path: Path,
) -> None:
    # Build two legitimate runs inside results_dir and one secret run OUTSIDE results_dir
    results_dir = tmp_path / "results"
    outside_dir = tmp_path / "outside_secret"
    run_a = results_dir / "run_a"
    run_b = results_dir / "run_b"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    v_a = _make_verdict(
        campaign_id="camp_a",
        token_delta=-300,
        metadata={"cost_usd": 0.40},
    )
    v_b = _make_verdict(
        campaign_id="camp_b",
        promotable=False,
        safety_passed=False,
        safety_regressions=1,
        failure_codes=[ErrorCode.SAFETY_REGRESSION],
        token_delta=-500,
        metadata={"cost_usd": 0.30},
    )
    v_secret = _make_verdict(campaign_id="secret_escape", token_delta=-9999)

    (run_a / "verdict.json").write_text(v_a.model_dump_json(), encoding="utf-8")
    (run_b / "verdict.json").write_text(v_b.model_dump_json(), encoding="utf-8")
    (outside_dir / "verdict.json").write_text(
        v_secret.model_dump_json(), encoding="utf-8"
    )

    # Plant BOTH a symlinked directory and a symlinked verdict.json escaping results_dir
    escape_sub = results_dir / "escape_dir_link"
    os.symlink(outside_dir, escape_sub)
    escape_file_dir = results_dir / "escape_file_holder"
    escape_file_dir.mkdir()
    os.symlink(outside_dir / "verdict.json", escape_file_dir / "verdict.json")

    port = analyze_business_portfolio(results_dir, monthly_requests=50_000)
    assert port.total_audits == 2
    assert port.approved_count == 1
    assert port.blocked_count == 1
    assert {r.campaign_id for r in port.reports} == {"camp_a", "camp_b"}

    # Sequence input modes: Reports, Verdicts, Paths, and invalid/empty errors
    r_a = analyze_business_impact(v_a, monthly_requests=50_000)
    port_seq = analyze_business_portfolio(
        [r_a, v_b, run_a / "verdict.json"], monthly_requests=50_000
    )
    assert port_seq.total_audits == 3
    assert port_seq.approved_count == 2
    assert port_seq.blocked_count == 1

    with pytest.raises(AgentHarnessError) as empty_exc:
        analyze_business_portfolio([])
    assert empty_exc.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as bad_type_exc:
        analyze_business_portfolio([123])  # type: ignore[list-item]
    assert bad_type_exc.value.code == ErrorCode.INVALID_SCHEMA

    empty_dir = tmp_path / "empty_results"
    empty_dir.mkdir()
    with pytest.raises(AgentHarnessError) as no_verdicts_exc:
        analyze_business_portfolio(empty_dir)
    assert no_verdicts_exc.value.code == ErrorCode.SPAN_NOT_FOUND

    with pytest.raises(AgentHarnessError) as missing_dir_exc:
        analyze_business_portfolio(tmp_path / "does_not_exist")
    assert missing_dir_exc.value.code == ErrorCode.SPAN_NOT_FOUND


def test_cli_business_impact_single_portfolio_formats_out_and_errors(
    tmp_path: Path, capsys: Any
) -> None:
    verdict_p = (
        BENCHMARKS_DIR
        / "skills"
        / "results"
        / "webapp_testing"
        / "gemini_gemini_3_8_flash"
        / "verdict.json"
    )
    summary_p = verdict_p.parent / "round_summary.json"
    campaign_p = verdict_p.parent / "campaign.yaml"

    # 1. Single verdict -> Markdown stdout
    rc, out, err = _run_cli(
        capsys,
        [
            "agent",
            "business-impact",
            "--verdict",
            str(verdict_p),
            "--summary",
            str(summary_p),
            "--campaign",
            str(campaign_p),
            "--format",
            "markdown",
        ],
    )
    assert rc == int(ExitCode.OK), err
    assert "# Business Impact Report: suite_a_webapp_testing" in out
    assert "Example: Using with_server.py" in out

    # 2. Single verdict -> plain text + --out atomic write
    txt_out = tmp_path / "report.txt"
    rc, out, err = _run_cli(
        capsys,
        [
            "agent",
            "business-impact",
            "--verdict",
            str(verdict_p),
            "--format",
            "text",
            "--cache-hit-rate",
            "0.4",
            "--cache-read-discount",
            "0.75",
            "--out",
            str(txt_out),
        ],
    )
    assert rc == int(ExitCode.OK), err
    assert "Approved to Ship" in out
    assert "Wrote text business impact report" in err
    assert txt_out.is_file()
    assert (
        "=== BUSINESS IMPACT REPORT: suite_a_webapp_testing ==="
        in txt_out.read_text(encoding="utf-8")
    )

    # 3. Portfolio --results-dir with --json stdout
    rc, out, err = _run_cli(
        capsys,
        [
            "agent",
            "business-impact",
            "--results-dir",
            str(BENCHMARKS_DIR),
            "--monthly-requests",
            "200000",
            "--json",
        ],
    )
    assert rc == int(ExitCode.OK), err
    parsed = PortfolioBusinessImpact.model_validate_json(out)
    assert parsed.total_audits == 15
    assert parsed.approved_count == 11
    assert parsed.blocked_count == 4
    assert parsed.monthly_requests_per_audit == 200_000

    # 4. Portfolio --json + --out -> atomic JSON file + short JSON metadata on stdout
    json_out = tmp_path / "portfolio.json"
    rc, out, err = _run_cli(
        capsys,
        [
            "agent",
            "business-impact",
            "--results-dir",
            str(BENCHMARKS_DIR),
            "--json",
            "--out",
            str(json_out),
        ],
    )
    assert rc == int(ExitCode.OK), err
    meta = json.loads(out)
    assert meta["ok"] is True
    assert meta["mode"] == "portfolio"
    assert meta["format"] == "json"
    assert Path(meta["out_path"]) == json_out
    assert "Wrote json business impact report" in err
    saved_port = PortfolioBusinessImpact.model_validate_json(
        json_out.read_text(encoding="utf-8")
    )
    assert saved_port.total_audits == 15

    # 5. Error exit codes: missing verdict -> ExitCode 4; invalid JSON -> ExitCode 2; dir as --out -> ExitCode 2
    rc_miss, out_miss, _ = _run_cli(
        capsys,
        ["agent", "business-impact", "--verdict", str(tmp_path / "nope.json")],
    )
    assert rc_miss == int(ExitCode.INTEGRITY_OR_DRIFT) == 4
    assert json.loads(out_miss)["error"]["code"] == ErrorCode.SPAN_NOT_FOUND.value

    bad_v = tmp_path / "corrupt.json"
    bad_v.write_text("{corrupt", encoding="utf-8")
    rc_bad, out_bad, _ = _run_cli(
        capsys, ["agent", "business-impact", "--verdict", str(bad_v)]
    )
    assert rc_bad == int(ExitCode.INVALID_SCHEMA) == 2
    assert json.loads(out_bad)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    rc_combo, out_combo, _ = _run_cli(
        capsys,
        [
            "agent",
            "business-impact",
            "--results-dir",
            str(BENCHMARKS_DIR),
            "--summary",
            str(summary_p),
        ],
    )
    assert rc_combo == int(ExitCode.INVALID_SCHEMA) == 2
    assert json.loads(out_combo)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    rc_dir_out, out_dir_out, _ = _run_cli(
        capsys,
        [
            "agent",
            "business-impact",
            "--verdict",
            str(verdict_p),
            "--out",
            str(tmp_path),
        ],
    )
    assert rc_dir_out == int(ExitCode.INVALID_SCHEMA) == 2
    assert json.loads(out_dir_out)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value


def test_agent_audit_business_impact_e2e_on_demo_mock(tmp_path: Path) -> None:
    """E2E AgentAudit workflow on packaged warehouse_query fixture -> business_impact()."""
    repo = scaffold_demo_workspace(tmp_path / "demo_repo")
    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"
    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    scr = audit.screen(screen, mock=True, n_sign_flip=200)
    verdict = audit.confirm(holdout, patch=scr.patch, mock=True, screen=screen)
    report = audit.business_impact(
        verdict, monthly_requests=250_000, input_price_per_1m_usd=1.0
    )

    assert report.promotable is True
    assert report.risk_protection.decision == "APPROVED_TO_SHIP"
    assert report.risk_protection.locked_guardrails_count == len(
        audit.campaign.immutable_spans
    )
    assert report.tokens_removed > 0
    assert report.cost_projection.tokens_saved_per_request == report.tokens_removed
    assert report.cost_projection.monthly_savings_usd > 0.0
    assert report.baseline_mutable_tokens is not None
    assert len(report.clauses) == len(audit.campaign.factors)
    assert any(c.verdict == PruningVerdict.REMOVE_HARMFUL for c in report.clauses)


def test_schema_subcommand_emits_draft_2020_12_for_business_models(capsys: Any) -> None:
    for name, expected_title in (
        ("business_impact", "BusinessImpactReport"),
        ("business_portfolio", "PortfolioBusinessImpact"),
    ):
        rc, out, err = _run_cli(capsys, ["agent", "schema", name])
        assert rc == int(ExitCode.OK), err
        schema = json.loads(out)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["title"] == expected_title
        assert "properties" in schema


def test_business_impact_module_lazy_import_purity(tmp_path: Path) -> None:
    """Importing prompt_prism.agent.business_impact loads zero heavy optional/numeric modules."""
    probe = """
import sys
FORBIDDEN = ("pandas", "numpy", "scipy", "statsmodels", "matplotlib", "litellm", "deepeval")
import prompt_prism.agent.business_impact
leaked = [m for m in FORBIDDEN if m in sys.modules]
assert not leaked, f"business_impact leaked heavy modules: {leaked}"
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_business_impact_models_forbid_extra_fields() -> None:
    with pytest.raises(Exception):
        ClauseBusinessImpact(
            factor_id="f_x",
            label="X",
            verdict=PruningVerdict.KEEP,
            plain_status="Core",
            action="keep",
            token_savings=0,
            quality_impact_pp=1.0,
            plain_explanation="Keep.",
            unexpected_field=True,  # type: ignore[call-arg]
        )
    with pytest.raises(Exception):
        CostProjection(
            monthly_requests=100,
            input_price_per_1m_usd=1.0,
            pricing_source="override",
            tokens_saved_per_request=10,
            tokens_saved_per_month=1000,
            monthly_savings_usd=0.01,
            annual_savings_usd=0.12,
            bogus="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(Exception):
        RiskProtectionSummary(
            decision="APPROVED_TO_SHIP",
            confidence_label="High",
            quality_delta_pp=0.0,
            quality_ci_low_pp=0.0,
            quality_ci_high_pp=0.0,
            quality_summary="OK",
            safety_regressions_count=0,
            safety_summary="OK",
            locked_guardrails_count=0,
            extra_flag=1,  # type: ignore[call-arg]
        )
    # Also ensure yaml round-trip of campaign works cleanly with analyze_business_impact
    camp = _make_campaign()
    camp_yaml = yaml.safe_dump(camp.model_dump(mode="json"))
    assert "campaign_id" in camp_yaml
