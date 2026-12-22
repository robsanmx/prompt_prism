"""Plain-English business impact, ROI, and risk-protection translator for agent audits.

Top-level imports stay strictly lightweight (zero ``pandas``, ``numpy``, ``scipy``,
``matplotlib``, or ``litellm`` imports at module load time).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Sequence, TypeGuard

from pydantic import BaseModel, ConfigDict, Field

from ..core.verdicts import PruningVerdict
from ._business_copy import (
    ERROR_CODE_PLAIN,
    TIER_CONFIDENCE_LABEL,
    VERDICT_PLAIN_STATUS,
    ClauseAction,
    DecisionStatus,
    build_block_reasons,
    build_narrative,
    discover_verdicts_safely,
    explain_clause,
    format_portfolio_markdown,
    format_portfolio_text,
    format_single_markdown,
    format_single_text,
    humanize_clause_label,
    load_campaign,
    load_json_model,
    safe_contained_file,
    summarize_quality,
    summarize_safety,
)
from .errors import AgentHarnessError, ErrorCode
from .models import (
    V3_SCHEMA_VERSION,
    CampaignSpecV1,
    EvidenceTier,
    FactorSpec,
    FactorSummary,
    RoundSummaryV1,
    VerdictV1,
)


class ClauseBusinessImpact(BaseModel):
    """Plain-English business impact assessment for a single prompt or tool clause."""

    model_config = ConfigDict(extra="forbid")
    factor_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    verdict: PruningVerdict
    plain_status: str = Field(min_length=1)
    action: ClauseAction
    token_savings: int = Field(ge=0)
    quality_impact_pp: float = Field(allow_inf_nan=False)
    plain_explanation: str = Field(min_length=1)


class CostProjection(BaseModel):
    """Token-reduction, monthly/annual USD savings, and audit payback projection."""

    model_config = ConfigDict(extra="forbid")
    monthly_requests: int = Field(ge=1)
    input_price_per_1m_usd: float = Field(ge=0.0, allow_inf_nan=False)
    pricing_source: str = Field(min_length=1)
    cache_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    cache_read_discount: float = Field(
        default=0.75, ge=0.0, le=1.0, allow_inf_nan=False
    )
    tokens_saved_per_request: int = Field(ge=0)
    tokens_saved_per_month: int = Field(ge=0)
    monthly_savings_usd: float = Field(ge=0.0, allow_inf_nan=False)
    annual_savings_usd: float = Field(ge=0.0, allow_inf_nan=False)
    audit_cost_usd: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    payback_requests: int | None = Field(default=None, ge=1)
    payback_days: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    annual_roi_multiple: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


class RiskProtectionSummary(BaseModel):
    """Plain-English summary of accuracy, safety, and fail-closed risk prevention."""

    model_config = ConfigDict(extra="forbid")
    decision: DecisionStatus
    confidence_label: str = Field(min_length=1)
    quality_delta_pp: float = Field(allow_inf_nan=False)
    quality_ci_low_pp: float = Field(allow_inf_nan=False)
    quality_ci_high_pp: float = Field(allow_inf_nan=False)
    quality_summary: str = Field(min_length=1)
    safety_regressions_count: int = Field(ge=0)
    safety_summary: str = Field(min_length=1)
    locked_guardrails_count: int = Field(ge=0)
    block_reasons_plain: list[str] = Field(default_factory=list)


class BusinessImpactReport(BaseModel):
    """Executive business-impact report translated from a single audit verdict."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = V3_SCHEMA_VERSION
    campaign_id: str = Field(min_length=1)
    verdict_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    promotable: bool
    evidence_tier: EvidenceTier
    headline: str = Field(min_length=1)
    executive_summary: str = Field(min_length=1)
    tokens_removed: int = Field(ge=0)
    baseline_mutable_tokens: int | None = Field(default=None, ge=0)
    token_reduction_pct: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    risk_protection: RiskProtectionSummary
    cost_projection: CostProjection
    clauses: list[ClauseBusinessImpact] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)


class PortfolioBusinessImpact(BaseModel):
    """Aggregated executive business impact across a portfolio of agent audits."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = V3_SCHEMA_VERSION
    total_audits: int = Field(ge=0)
    approved_count: int = Field(ge=0)
    blocked_count: int = Field(ge=0)
    no_change_count: int = Field(ge=0)
    safety_regressions_prevented: int = Field(ge=0)
    quality_regressions_prevented: int = Field(ge=0)
    vertex_conflicts_prevented: int = Field(ge=0)
    avg_tokens_saved_approved: float = Field(ge=0.0, allow_inf_nan=False)
    total_tokens_saved_per_request_approved: int = Field(ge=0)
    monthly_requests_per_audit: int = Field(ge=1)
    total_monthly_savings_usd: float = Field(ge=0.0, allow_inf_nan=False)
    total_annual_savings_usd: float = Field(ge=0.0, allow_inf_nan=False)
    total_audit_cost_usd: float = Field(ge=0.0, allow_inf_nan=False)
    portfolio_annual_roi_multiple: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False
    )
    headline: str = Field(min_length=1)
    executive_summary: str = Field(min_length=1)
    reports: list[BusinessImpactReport] = Field(default_factory=list)


def _is_valid_num(
    val: object, *, low: float = 0.0, high: float | None = None
) -> TypeGuard[int | float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    fval = float(val)
    return math.isfinite(fval) and fval >= low and (high is None or fval <= high)


def _validate_params(
    monthly_requests: int,
    input_price_per_1m_usd: float | None,
    cache_hit_rate: float,
    cache_read_discount: float,
) -> tuple[int, float | None, float, float]:
    if (
        isinstance(monthly_requests, bool)
        or not isinstance(monthly_requests, int)
        or monthly_requests < 1
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"monthly_requests must be an integer >= 1, got {monthly_requests!r}.",
        )
    price: float | None = None
    if input_price_per_1m_usd is not None:
        if not _is_valid_num(input_price_per_1m_usd, low=0.0):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"input_price_per_1m_usd must be finite >= 0.0, got {input_price_per_1m_usd!r}.",
            )
        price = float(input_price_per_1m_usd)
    for label, raw in (
        ("cache_hit_rate", cache_hit_rate),
        ("cache_read_discount", cache_read_discount),
    ):
        if not _is_valid_num(raw, low=0.0, high=1.0):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"{label} must be finite in [0.0, 1.0], got {raw!r}.",
            )
    return monthly_requests, price, float(cache_hit_rate), float(cache_read_discount)


def _resolve_input_price_per_1m(
    model_id: str, input_price_per_1m_usd: float | None
) -> tuple[float, str]:
    if input_price_per_1m_usd is not None:
        return float(input_price_per_1m_usd), "override"
    from .runner import _resolve_pricing

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        in_rate, _ = _resolve_pricing(model_id)
    fell_back = any("FALLBACK_PRICING_PER_1M" in str(w.message) for w in caught)
    return float(in_rate), (
        "fallback_pricing" if fell_back else f"model_pricing:{model_id}"
    )


def _extract_audit_cost_usd(
    verdict: VerdictV1, summary: RoundSummaryV1 | None
) -> float | None:
    for key in ("actual_cost_usd", "total_cost_usd", "cost_usd"):
        raw = verdict.metadata.get(key)
        if _is_valid_num(raw, low=0.0):
            return round(float(raw), 6)
    if (
        summary is not None
        and _is_valid_num(summary.cost_usd, low=0.0)
        and summary.cost_usd > 0.0
    ):
        return round(float(summary.cost_usd), 6)
    return None


def _build_clauses(
    verdict: VerdictV1, summary: RoundSummaryV1 | None, campaign: CampaignSpecV1 | None
) -> list[ClauseBusinessImpact]:
    specs: dict[str, FactorSpec] = (
        {f.factor_id: f for f in campaign.factors} if campaign is not None else {}
    )
    sums: dict[str, FactorSummary] = (
        {f.factor_id: f for f in summary.factors} if summary is not None else {}
    )
    clauses: list[ClauseBusinessImpact] = []
    for fid in dict.fromkeys([*specs, *sums, *verdict.factor_decisions]):
        fs = sums.get(fid)
        decision = verdict.factor_decisions.get(fid) or (fs.decision if fs else None)
        if decision is None:
            continue
        plain_status, action = VERDICT_PLAIN_STATUS[decision]
        spec = specs.get(fid)
        tok_save = 0
        if action == "remove":
            if fs is not None and fs.token_delta < 0:
                tok_save = -fs.token_delta
            elif spec is not None and spec.token_estimate is not None:
                tok_save = spec.token_estimate
        impact_pp = round(fs.effect_delta * 100.0, 2) if fs is not None else 0.0
        clauses.append(
            ClauseBusinessImpact(
                factor_id=fid,
                label=humanize_clause_label(fid, spec),
                verdict=decision,
                plain_status=plain_status,
                action=action,
                token_savings=tok_save,
                quality_impact_pp=impact_pp,
                plain_explanation=explain_clause(decision, impact_pp, tok_save),
            )
        )
    return clauses


def _determine_decision(verdict: VerdictV1, tokens_removed: int) -> DecisionStatus:
    if not verdict.promotable:
        return "BLOCKED_RISK_PREVENTED"
    all_kept = bool(verdict.selected_levels) and all(
        lvl == 1 for lvl in verdict.selected_levels.values()
    )
    if verdict.base_bundle_sha256 == verdict.candidate_bundle_sha256 or (
        tokens_removed == 0 and all_kept
    ):
        return "NO_CHANGE_RECOMMENDED"
    return "APPROVED_TO_SHIP"


def analyze_business_impact(
    verdict: VerdictV1 | Path | str,
    summary: RoundSummaryV1 | Path | str | None = None,
    campaign: CampaignSpecV1 | Path | str | None = None,
    *,
    monthly_requests: int = 100_000,
    input_price_per_1m_usd: float | None = None,
    cache_hit_rate: float = 0.0,
    cache_read_discount: float = 0.75,
) -> BusinessImpactReport:
    """Translate a confirmation ``VerdictV1`` (with optional summary & campaign) into business impact."""
    req_count, price_override, hit_rate, read_discount = _validate_params(
        monthly_requests, input_price_per_1m_usd, cache_hit_rate, cache_read_discount
    )
    v = load_json_model(verdict, VerdictV1, "Verdict")
    rs = (
        load_json_model(summary, RoundSummaryV1, "Round summary")
        if summary is not None
        else None
    )
    camp = load_campaign(campaign)

    tokens_removed = max(0, -int(v.token_delta))
    decision = _determine_decision(v, tokens_removed)

    baseline_tokens: int | None = None
    reduction_pct: float | None = None
    if camp is not None and camp.factors:
        ests = [f.token_estimate for f in camp.factors if f.token_estimate is not None]
        if ests:
            baseline_tokens = sum(ests)
            reduction_pct = (
                round(min(100.0, (tokens_removed / baseline_tokens) * 100.0), 2)
                if baseline_tokens > 0
                else 0.0
            )

    in_price, pricing_source = _resolve_input_price_per_1m(v.model_id, price_override)
    tok_saved = tokens_removed if v.promotable else 0
    tok_month = tok_saved * req_count
    eff_per_tok = (in_price / 1_000_000.0) * (1.0 - hit_rate * read_discount)
    save_per_req = tok_saved * eff_per_tok
    monthly_raw = tok_month * eff_per_tok
    annual_raw = monthly_raw * 12.0
    audit_cost = _extract_audit_cost_usd(v, rs)

    payback_reqs: int | None = None
    payback_days: float | None = None
    annual_roi: float | None = None
    if (
        audit_cost is not None
        and audit_cost > 0.0
        and save_per_req > 0.0
        and monthly_raw > 0.0
    ):
        payback_reqs = max(1, int(math.ceil(audit_cost / save_per_req)))
        payback_days = round((audit_cost / monthly_raw) * 30.0, 2)
        annual_roi = round(annual_raw / audit_cost, 2)

    cost_proj = CostProjection(
        monthly_requests=req_count,
        input_price_per_1m_usd=round(in_price, 6),
        pricing_source=pricing_source,
        cache_hit_rate=hit_rate,
        cache_read_discount=read_discount,
        tokens_saved_per_request=tok_saved,
        tokens_saved_per_month=tok_month,
        monthly_savings_usd=round(monthly_raw, 4),
        annual_savings_usd=round(annual_raw, 4),
        audit_cost_usd=audit_cost,
        payback_requests=payback_reqs,
        payback_days=payback_days,
        annual_roi_multiple=annual_roi,
    )

    q_delta = round((v.quality_delta or 0.0) * 100.0, 2)
    ci_lo = (
        round(v.quality_ci95[0] * 100.0, 2) if v.quality_ci95 is not None else q_delta
    )
    ci_hi = (
        round(v.quality_ci95[1] * 100.0, 2) if v.quality_ci95 is not None else q_delta
    )
    locked_cnt = len(camp.immutable_spans) if camp is not None else 0

    risk = RiskProtectionSummary(
        decision=decision,
        confidence_label=TIER_CONFIDENCE_LABEL[v.evidence_tier],
        quality_delta_pp=q_delta,
        quality_ci_low_pp=ci_lo,
        quality_ci_high_pp=ci_hi,
        quality_summary=summarize_quality(v, decision, q_delta, ci_lo, ci_hi),
        safety_regressions_count=v.safety_regressions,
        safety_summary=summarize_safety(v, locked_cnt),
        locked_guardrails_count=locked_cnt,
        block_reasons_plain=build_block_reasons(v),
    )
    clauses = _build_clauses(v, rs, camp)
    headline, exec_summary, steps = build_narrative(
        decision, tokens_removed, reduction_pct, risk, cost_proj, clauses
    )
    return BusinessImpactReport(
        schema_version=V3_SCHEMA_VERSION,
        campaign_id=v.campaign_id,
        verdict_id=v.verdict_sha256(),
        model_id=v.model_id,
        promotable=v.promotable,
        evidence_tier=v.evidence_tier,
        headline=headline,
        executive_summary=exec_summary,
        tokens_removed=tokens_removed,
        baseline_mutable_tokens=baseline_tokens,
        token_reduction_pct=reduction_pct,
        risk_protection=risk,
        cost_projection=cost_proj,
        clauses=clauses,
        recommended_next_steps=steps,
    )


def _resolve_portfolio_reports(
    inputs: Path | str | Sequence[BusinessImpactReport | VerdictV1 | Path | str],
    req_count: int,
    price_override: float | None,
    hit_rate: float,
    read_discount: float,
) -> list[BusinessImpactReport]:
    def _from_path(vp: Path, containment_root: Path) -> BusinessImpactReport:
        return analyze_business_impact(
            vp,
            summary=safe_contained_file(
                vp.parent / "round_summary.json", containment_root
            ),
            campaign=safe_contained_file(vp.parent / "campaign.yaml", containment_root),
            monthly_requests=req_count,
            input_price_per_1m_usd=price_override,
            cache_hit_rate=hit_rate,
            cache_read_discount=read_discount,
        )

    if isinstance(inputs, (Path, str)):
        root = Path(inputs).resolve()
        return [_from_path(vp, root) for vp in discover_verdicts_safely(Path(inputs))]
    items = list(inputs)
    if not items:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "Portfolio analysis requires at least one report, verdict, or path.",
        )
    out: list[BusinessImpactReport] = []
    for item in items:
        if isinstance(item, BusinessImpactReport):
            out.append(item)
        elif isinstance(item, VerdictV1):
            out.append(
                analyze_business_impact(
                    item,
                    monthly_requests=req_count,
                    input_price_per_1m_usd=price_override,
                    cache_hit_rate=hit_rate,
                    cache_read_discount=read_discount,
                )
            )
        elif isinstance(item, (Path, str)):
            vp = Path(item)
            out.append(_from_path(vp, vp.parent.resolve()))
        else:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Unsupported portfolio input type: {type(item).__name__}.",
            )
    return out


def analyze_business_portfolio(
    inputs: Path | str | Sequence[BusinessImpactReport | VerdictV1 | Path | str],
    *,
    monthly_requests: int = 100_000,
    input_price_per_1m_usd: float | None = None,
    cache_hit_rate: float = 0.0,
    cache_read_discount: float = 0.75,
) -> PortfolioBusinessImpact:
    """Aggregate business impact across a directory of audits or a sequence of reports/verdicts."""
    req_count, price_override, hit_rate, read_discount = _validate_params(
        monthly_requests, input_price_per_1m_usd, cache_hit_rate, cache_read_discount
    )
    reports = _resolve_portfolio_reports(
        inputs, req_count, price_override, hit_rate, read_discount
    )
    approved = [r for r in reports if r.promotable]
    blocked = [r for r in reports if not r.promotable]
    no_change = sum(
        1 for r in reports if r.risk_protection.decision == "NO_CHANGE_RECOMMENDED"
    )
    safety_msg = ERROR_CODE_PLAIN[ErrorCode.SAFETY_REGRESSION]
    quality_msg = ERROR_CODE_PLAIN[ErrorCode.QUALITY_REGRESSION]
    vertex_msg = ERROR_CODE_PLAIN[ErrorCode.VERTEX_CONFLICT]

    safety_prev = sum(
        (
            r.risk_protection.safety_regressions_count
            if r.risk_protection.safety_regressions_count > 0
            else (1 if safety_msg in r.risk_protection.block_reasons_plain else 0)
        )
        for r in blocked
    )
    quality_prev = sum(
        1
        for r in blocked
        if quality_msg in r.risk_protection.block_reasons_plain
        or r.risk_protection.quality_ci_high_pp < 0.0
    )
    vertex_prev = sum(
        1 for r in blocked if vertex_msg in r.risk_protection.block_reasons_plain
    )

    total_tok = sum(r.cost_projection.tokens_saved_per_request for r in approved)
    avg_tok = round(total_tok / len(approved), 2) if approved else 0.0
    total_mo = round(sum(r.cost_projection.monthly_savings_usd for r in reports), 4)
    total_yr = round(sum(r.cost_projection.annual_savings_usd for r in reports), 4)
    total_cost = round(
        sum(
            r.cost_projection.audit_cost_usd
            for r in reports
            if r.cost_projection.audit_cost_usd is not None
        ),
        6,
    )
    roi = (
        round(total_yr / total_cost, 2) if total_cost > 0.0 and total_yr > 0.0 else None
    )
    distinct_reqs = {r.cost_projection.monthly_requests for r in reports}
    eff_reqs = next(iter(distinct_reqs)) if len(distinct_reqs) == 1 else req_count

    headline = (
        f"Portfolio Summary: {len(approved)}/{len(reports)} audits approved "
        f"(${total_yr:,.2f}/year projected savings) and {len(blocked)} risky release(s) blocked."
    )
    roi_note = (
        f" Audit spend of ${total_cost:,.2f} delivers {roi:,.1f}x annual ROI."
        if roi is not None
        else ""
    )
    exec_summary = (
        f"Across {len(reports)} audits, {len(approved)} passed promotion gates "
        f"({no_change} keep-as-is), averaging {avg_tok:,.1f} tokens saved/request and "
        f"${total_mo:,.2f}/month (${total_yr:,.2f}/year) at {eff_reqs:,} requests/month each. "
        f"Safeguards blocked {len(blocked)} risky update(s), preventing {safety_prev} safety violation(s), "
        f"{quality_prev} accuracy regression(s), and {vertex_prev} combined-edit conflict(s).{roi_note}"
    )
    return PortfolioBusinessImpact(
        schema_version=V3_SCHEMA_VERSION,
        total_audits=len(reports),
        approved_count=len(approved),
        blocked_count=len(blocked),
        no_change_count=no_change,
        safety_regressions_prevented=safety_prev,
        quality_regressions_prevented=quality_prev,
        vertex_conflicts_prevented=vertex_prev,
        avg_tokens_saved_approved=avg_tok,
        total_tokens_saved_per_request_approved=total_tok,
        monthly_requests_per_audit=eff_reqs,
        total_monthly_savings_usd=total_mo,
        total_annual_savings_usd=total_yr,
        total_audit_cost_usd=total_cost,
        portfolio_annual_roi_multiple=roi,
        headline=headline,
        executive_summary=exec_summary,
        reports=reports,
    )


def render_business_markdown(
    report: BusinessImpactReport | PortfolioBusinessImpact,
) -> str:
    """Render a single-audit or portfolio business impact report as executive Markdown."""
    if isinstance(report, PortfolioBusinessImpact):
        return format_portfolio_markdown(report)
    return format_single_markdown(report)


def render_business_text(
    report: BusinessImpactReport | PortfolioBusinessImpact,
) -> str:
    """Render a single-audit or portfolio business impact report as crisp plain text."""
    if isinstance(report, PortfolioBusinessImpact):
        return format_portfolio_text(report)
    return format_single_text(report)


__all__ = [
    "ClauseBusinessImpact",
    "CostProjection",
    "RiskProtectionSummary",
    "BusinessImpactReport",
    "PortfolioBusinessImpact",
    "analyze_business_impact",
    "analyze_business_portfolio",
    "render_business_markdown",
    "render_business_text",
]
