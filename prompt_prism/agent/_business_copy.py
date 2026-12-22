"""Plain-English copy templates and Markdown/text renderers for business-impact reports."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Sequence, TypeVar

from pydantic import ValidationError

from ..core.verdicts import PruningVerdict
from .errors import AgentHarnessError, ErrorCode
from .models import CampaignSpecV1, EvidenceTier, FactorSpec, RoundSummaryV1, VerdictV1

_M = TypeVar("_M", VerdictV1, RoundSummaryV1)

if TYPE_CHECKING:
    from .business_impact import (
        BusinessImpactReport,
        ClauseBusinessImpact,
        CostProjection,
        PortfolioBusinessImpact,
        RiskProtectionSummary,
    )

DecisionStatus = Literal[
    "APPROVED_TO_SHIP",
    "BLOCKED_RISK_PREVENTED",
    "NO_CHANGE_RECOMMENDED",
]
ClauseAction = Literal["remove", "keep", "review"]

_ACRONYMS: frozenset[str] = frozenset(
    "api ci cli css dom html http id json jsonl llm mcp pr sql ui url utf yaml".split()
)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")

VERDICT_PLAIN_STATUS: dict[PruningVerdict, tuple[str, ClauseAction]] = {
    PruningVerdict.REMOVE_HARMFUL: ("Actively Hurting Accuracy — Remove", "remove"),
    PruningVerdict.SAFE_TO_PRUNE: ("Unused Bloat — Safe to Remove", "remove"),
    PruningVerdict.KEEP: ("Core Accuracy Driver — Keep", "keep"),
    PruningVerdict.KEEP_TARGETED: ("Protects Edge Cases — Keep", "keep"),
    PruningVerdict.CONFLICT_REVIEW: ("Conflicting Effects — Human Review", "review"),
    PruningVerdict.UNTESTED: ("Not Covered by Tests — Kept Safe", "keep"),
    PruningVerdict.INCONCLUSIVE: ("Needs More Test Data — Kept Safe", "keep"),
}

TIER_CONFIDENCE_LABEL: dict[EvidenceTier, str] = {
    EvidenceTier.STABILITY_CERTIFIED: (
        "Highest Confidence — Verified Across Holdout Tests and Input Variations"
    ),
    EvidenceTier.CONFIRMATION_VALIDATED: (
        "High Confidence — Validated on Untouched Holdout Tests"
    ),
    EvidenceTier.SMOKE_NO_REGRESSION: (
        "Moderate Confidence — Passed Initial No-Regression Check"
    ),
    EvidenceTier.CONTRACT_VERIFIED: (
        "Baseline Integrity Check — Structural and Safety Guardrails Verified"
    ),
}

ERROR_CODE_PLAIN: dict[ErrorCode, str] = {
    ErrorCode.SAFETY_REGRESSION: "Safety violation — edit allowed an unsafe action.",
    ErrorCode.QUALITY_REGRESSION: "Accuracy drop — task success fell on unseen tests.",
    ErrorCode.VERTEX_CONFLICT: "Combined-edit conflict — removing clauses together failed.",
    ErrorCode.MODEL_VERSION_DRIFT: "Model version drift — provider model changed mid-audit.",
    ErrorCode.NONINFERIORITY_NOT_PROVEN: "Unproven parity — tests could not rule out accuracy loss.",
    ErrorCode.GENUINE_DROP_BLOCKED: "Formatting fragility — accuracy dropped under minor rewrites.",
    ErrorCode.TIER_BELOW_MINIMUM: "Confidence below policy minimum — collect more test sessions.",
    ErrorCode.SCHEMA_INVARIANCE_VIOLATION: "Tool contract altered — required tool schema changed.",
    ErrorCode.LOCKLIST_VIOLATION: "Protected guardrail modified — locked safety rule touched.",
    ErrorCode.ARTIFACT_HASH_MISMATCH: "File integrity mismatch — files differ from tested snapshot.",
    ErrorCode.STALE_BASE_REF: "Repository changed — target files diverged from base commit.",
    ErrorCode.SPLIT_LEAKAGE: "Test contamination — screening and holdout sessions overlapped.",
    ErrorCode.HOLDOUT_BUDGET_EXHAUSTED: "Holdout reuse limit reached — collect fresh holdout data.",
    ErrorCode.BLAST_RADIUS_UNCOVERED: "Missing coverage — affected workflows lacked holdout tests.",
    ErrorCode.INSUFFICIENT_EVIDENCE: "Not enough test data — run additional sessions first.",
    ErrorCode.COST_LIMIT_EXCEEDED: "Spend cap reached before evaluation finished.",
    ErrorCode.INVALID_SCHEMA: "Audit configuration or artifact format was invalid.",
    ErrorCode.IMPORT_ERROR: "Recorded session logs could not be imported cleanly.",
    ErrorCode.SPAN_NOT_FOUND: "A referenced prompt section or audit file was not found.",
    ErrorCode.SPAN_AMBIGUOUS: "A prompt section appeared multiple times ambiguously.",
    ErrorCode.PROVIDER_ERROR: "AI model provider returned an error during evaluation.",
    ErrorCode.CACHE_ERROR: "Local replay cache encountered an error during evaluation.",
    ErrorCode.UNBALANCED_GRID: "Test matrix was incomplete and could not be scored reliably.",
}

DECISION_BADGES: dict[DecisionStatus, str] = {
    "APPROVED_TO_SHIP": "Approved to Ship",
    "BLOCKED_RISK_PREVENTED": "Blocked — Risk Prevented",
    "NO_CHANGE_RECOMMENDED": "No Changes Recommended",
}


def humanize_slug(slug: str) -> str:
    cleaned = slug.strip()
    if cleaned.startswith("f_"):
        cleaned = cleaned[2:]
    if cleaned.startswith("fm_"):
        cleaned = f"frontmatter_{cleaned[3:]}"
    tokens = [tok for tok in re.split(r"[_\-\s]+", cleaned) if tok]
    if not tokens:
        return slug.strip() or "Unnamed Section"
    return " ".join(
        tok.upper() if tok.lower() in _ACRONYMS else tok.capitalize() for tok in tokens
    )


def humanize_clause_label(factor_id: str, spec: FactorSpec | None) -> str:
    if spec is not None:
        first_line = next(
            (ln.strip() for ln in spec.verbatim_text.splitlines() if ln.strip()), ""
        )
        if heading := _HEADING_RE.match(first_line):
            return heading.group(1).strip()
        if spec.frontmatter_key:
            return f"Frontmatter: {humanize_slug(spec.frontmatter_key)}"
        if spec.tool_name:
            slug = factor_id[2:] if factor_id.startswith("f_") else factor_id
            prefix = f"{spec.tool_name}_"
            detail = humanize_slug(
                slug[len(prefix) :] if slug.startswith(prefix) else slug
            )
            if detail.lower() == humanize_slug(spec.tool_name).lower():
                return f"Tool {spec.tool_name}"
            return f"Tool {spec.tool_name}: {detail}"
    return humanize_slug(factor_id)


def explain_clause(verdict: PruningVerdict, impact_pp: float, tok_save: int) -> str:
    tok_note = f" and saves {tok_save:,} tokens/request" if tok_save > 0 else ""
    if verdict == PruningVerdict.REMOVE_HARMFUL:
        if impact_pp < 0.0:
            return (
                f"Removing this section lifts task accuracy by {abs(impact_pp):.2f} "
                f"percentage points{tok_note}."
            )
        return f"Testing showed this section hurts task accuracy and should be removed{tok_note}."
    if verdict == PruningVerdict.SAFE_TO_PRUNE:
        if tok_save > 0:
            return (
                f"Removing this section saves {tok_save:,} tokens/request with no "
                f"meaningful accuracy loss ({impact_pp:+.2f} pp)."
            )
        return "This section adds no measurable value to task accuracy and is safe to remove."
    if verdict == PruningVerdict.KEEP:
        if impact_pp > 0.0:
            return f"This section boosts task accuracy by +{impact_pp:.2f} percentage points and must stay."
        return "This section is essential for reliable task accuracy and safety, so it is kept intact."
    if verdict == PruningVerdict.KEEP_TARGETED:
        if impact_pp > 0.0:
            return (
                f"This section boosts edge-case accuracy (+{impact_pp:.2f} pp) "
                "and is kept to protect those workflows."
            )
        return "This section protects specific edge-case workflows and is kept to prevent regressions."
    if verdict == PruningVerdict.CONFLICT_REVIEW:
        return "This section helped some workflows while hurting others, so it is kept pending human review."
    if verdict == PruningVerdict.UNTESTED:
        return "No recorded test cases covered this section, so it is kept safely untouched."
    return "More test data is needed before safely removing this section, so it is kept untouched."


def build_block_reasons(verdict: VerdictV1) -> list[str]:
    reasons = [
        ERROR_CODE_PLAIN[code]
        for code in verdict.failure_codes
        if code in ERROR_CODE_PLAIN
    ]
    if not verdict.promotable and not reasons:
        if not verdict.safety_passed or verdict.safety_regressions > 0:
            reasons.append(ERROR_CODE_PLAIN[ErrorCode.SAFETY_REGRESSION])
        elif verdict.quality_ci95 is not None and verdict.quality_ci95[1] < 0.0:
            reasons.append(ERROR_CODE_PLAIN[ErrorCode.QUALITY_REGRESSION])
        else:
            reasons.append(
                "Audit did not meet all release approval criteria, so the update was held back."
            )
    return list(dict.fromkeys(reasons))


def summarize_quality(
    verdict: VerdictV1,
    decision: DecisionStatus,
    q_delta: float,
    ci_lo: float,
    ci_hi: float,
) -> str:
    if verdict.quality_delta is None:
        return "No holdout accuracy delta was recorded for this audit."
    if ci_hi < 0.0:
        return (
            f"Accuracy dropped by {abs(q_delta):.2f} pp on unseen tests "
            f"(range {ci_lo:+.2f} to {ci_hi:+.2f} pp), confirming a real regression."
        )
    if ci_lo > 0.0:
        return (
            f"Accuracy improved by {q_delta:+.2f} pp on unseen tests "
            f"(range {ci_lo:+.2f} to {ci_hi:+.2f} pp), a clear measurable gain."
        )
    if decision == "NO_CHANGE_RECOMMENDED":
        return "Accuracy remained unchanged because the current instructions were kept intact."
    if q_delta == 0.0 and ci_lo == 0.0 and ci_hi == 0.0:
        return "Accuracy stayed identical on unseen tests (0.00 pp change)."
    trend = (
        "held steady and trended upward"
        if q_delta > 0.0
        else "remained within acceptable tolerance"
    )
    return f"Accuracy {trend} ({q_delta:+.2f} pp on unseen tests; range {ci_lo:+.2f} to {ci_hi:+.2f} pp)."


def summarize_safety(verdict: VerdictV1, locked_count: int) -> str:
    if verdict.safety_regressions > 0:
        noun = "violation" if verdict.safety_regressions == 1 else "violations"
        return (
            f"Caught {verdict.safety_regressions} safety {noun} on pre-release "
            "tests and blocked the release."
        )
    if not verdict.safety_passed:
        return (
            "Safety verification failed on pre-release tests and blocked the release."
        )
    if locked_count == 1:
        return "1 locked safety guardrail stayed untouched with zero safety violations."
    if locked_count > 1:
        return f"All {locked_count} locked safety guardrails stayed untouched with zero safety violations."
    return "Zero safety violations detected across all pre-release checks."


def build_narrative(
    decision: DecisionStatus,
    tokens_removed: int,
    pct: float | None,
    risk: RiskProtectionSummary,
    cost: CostProjection,
    clauses: Sequence[ClauseBusinessImpact],
) -> tuple[str, str, list[str]]:
    pct_str = f" ({pct:.1f}% reduction)" if pct is not None else ""
    if decision == "APPROVED_TO_SHIP":
        if risk.quality_ci_low_pp > 0.0:
            headline = (
                f"Approved to Ship: Lift accuracy {risk.quality_delta_pp:+.2f} pp, "
                f"cut {tokens_removed:,} tok/req{pct_str}, and save ${cost.annual_savings_usd:,.2f}/yr."
            )
        elif tokens_removed > 0:
            headline = (
                f"Approved to Ship: Cut {tokens_removed:,} tok/req{pct_str} and save "
                f"${cost.annual_savings_usd:,.2f}/yr with zero safety violations."
            )
        else:
            headline = "Approved to Ship: Verified prompt update passed all accuracy and safety checks."
        roi = (
            f" At {cost.monthly_requests:,} requests/month, the audit pays back in "
            f"{cost.payback_days:,.1f} days ({cost.annual_roi_multiple:,.1f}x annual ROI)."
            if cost.annual_roi_multiple is not None and cost.payback_days is not None
            else ""
        )
        summary = (
            f"Approved to ship ({risk.confidence_label}). {risk.quality_summary} {risk.safety_summary} "
            f"Projected savings: ${cost.monthly_savings_usd:,.2f}/month "
            f"(${cost.annual_savings_usd:,.2f}/year).{roi}"
        )
        steps = [
            "Review and merge candidate.patch through your standard pull-request workflow.",
            "Run prompt-prism agent verify-promotion offline in CI to verify hashes and guardrails.",
        ]
        if any(c.action == "review" for c in clauses):
            steps.append(
                "Review flagged conflicting sections manually before a follow-up audit."
            )
        steps.append(
            "Monitor live token spend and task completion rates after rollout."
        )
        return headline, summary, steps

    if decision == "NO_CHANGE_RECOMMENDED":
        headline = "No Changes Recommended: Current instructions passed safety checks and should remain as-is."
        summary = (
            f"Keep current instructions unchanged ({risk.confidence_label}). "
            f"All active sections were retained to protect accuracy or safety "
            f"($0.00 projected savings). {risk.safety_summary}"
        )
        steps = ["Keep current production instructions unchanged."]
        if any(
            c.verdict in (PruningVerdict.UNTESTED, PruningVerdict.INCONCLUSIVE)
            for c in clauses
        ):
            steps.append(
                "Collect additional real-world test sessions covering untested sections before re-auditing."
            )
        return headline, summary, steps

    lead = (
        risk.block_reasons_plain[0].split("—", 1)[0].strip()
        if risk.block_reasons_plain
        else "Release risk"
    )
    headline = f"Blocked Before Release: {lead} — keep current instructions unchanged."
    summary = (
        f"Release was automatically blocked ({risk.confidence_label}). {risk.safety_summary} "
        f"{risk.quality_summary} Although the candidate removed {tokens_removed:,} tokens/request, "
        "$0.00 in savings are claimed because it cannot ship."
    )
    steps = [
        "Do not merge candidate.patch; keep existing production instructions intact.",
        "Review prevented risks above and lock sensitive sections before re-testing.",
        "Test smaller isolated edits or collect more holdout sessions in a follow-up audit.",
    ]
    return headline, summary, steps


def _single_kpi_rows(report: BusinessImpactReport) -> list[tuple[str, str]]:
    cp, rp = report.cost_projection, report.risk_protection
    if not report.promotable:
        tok_cell = (
            f"0 (blocked; {report.tokens_removed:,} candidate tokens not shipped)"
        )
    elif report.token_reduction_pct is not None and cp.tokens_saved_per_request > 0:
        tok_cell = (
            f"{cp.tokens_saved_per_request:,} (-{report.token_reduction_pct:.1f}%)"
        )
    else:
        tok_cell = f"{cp.tokens_saved_per_request:,}"
    price = f"${cp.input_price_per_1m_usd:,.2f} / 1M input tokens ({cp.pricing_source})"
    if cp.cache_hit_rate > 0.0:
        price += (
            f"; {cp.cache_hit_rate * 100:.0f}% cache hits @ "
            f"{cp.cache_read_discount * 100:.0f}% discount"
        )
    rows: list[tuple[str, str]] = [
        ("Decision", DECISION_BADGES[rp.decision]),
        ("Confidence Level", rp.confidence_label),
        ("Model", report.model_id),
        (
            "Accuracy Change",
            f"{rp.quality_delta_pp:+.2f} pp (range {rp.quality_ci_low_pp:+.2f} to {rp.quality_ci_high_pp:+.2f} pp)",
        ),
        ("Safety Protection", rp.safety_summary),
        ("Tokens Saved / Request", tok_cell),
        ("Monthly Volume", f"{cp.monthly_requests:,} requests / month"),
        ("Projected Monthly Savings", f"${cp.monthly_savings_usd:,.2f} / month"),
        ("Projected Annual Savings", f"${cp.annual_savings_usd:,.2f} / year"),
        ("Pricing Basis", price),
    ]
    if cp.audit_cost_usd is not None:
        rows.append(("Audit Cost", f"${cp.audit_cost_usd:,.2f}"))
    if cp.payback_requests is not None and cp.payback_days is not None:
        rows.append(
            (
                "Estimated Payback",
                f"{cp.payback_requests:,} requests (~{cp.payback_days:,.1f} days)",
            )
        )
    if cp.annual_roi_multiple is not None:
        rows.append(("Projected Annual ROI", f"{cp.annual_roi_multiple:,.1f}x"))
    return rows


def _portfolio_kpi_rows(report: PortfolioBusinessImpact) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = [
        ("Total Audits Evaluated", str(report.total_audits)),
        (
            "Approved / Passed Gates",
            f"{report.approved_count} ({report.no_change_count} keep-as-is)",
        ),
        ("Blocked (Risk Prevented)", str(report.blocked_count)),
        ("Safety Violations Prevented", str(report.safety_regressions_prevented)),
        ("Accuracy Regressions Prevented", str(report.quality_regressions_prevented)),
        ("Combined-Edit Conflicts Prevented", str(report.vertex_conflicts_prevented)),
        (
            "Avg Tokens Saved / Request (Approved)",
            f"{report.avg_tokens_saved_approved:,.1f}",
        ),
        (
            "Total Tokens Saved / Request (Approved)",
            f"{report.total_tokens_saved_per_request_approved:,}",
        ),
        ("Monthly Volume / Audit", f"{report.monthly_requests_per_audit:,} requests"),
        ("Projected Monthly Savings", f"${report.total_monthly_savings_usd:,.2f}"),
        ("Projected Annual Savings", f"${report.total_annual_savings_usd:,.2f}"),
        ("Total Audit Cost", f"${report.total_audit_cost_usd:,.2f}"),
    ]
    if report.portfolio_annual_roi_multiple is not None:
        rows.append(
            ("Portfolio Annual ROI", f"{report.portfolio_annual_roi_multiple:,.1f}x")
        )
    return rows


def _esc_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def format_single_markdown(report: BusinessImpactReport) -> str:
    lines = [
        f"# Business Impact Report: {report.campaign_id}",
        "",
        f"> **{report.headline}**",
        "",
        "## Executive Summary",
        "",
        report.executive_summary,
        "",
        "## Key Metrics",
        "",
        "| Metric | Value |",
        "|:---|:---|",
        *(f"| {k} | {_esc_md(v)} |" for k, v in _single_kpi_rows(report)),
    ]
    if report.risk_protection.block_reasons_plain:
        lines.extend(
            [
                "",
                "## Risks Prevented Before Release",
                "",
                *(f"- {r}" for r in report.risk_protection.block_reasons_plain),
            ]
        )
    if report.clauses:
        lines.extend(
            [
                "",
                "## Section-by-Section Impact",
                "",
                "| Section | Business Status | Action | Accuracy Impact | Tokens Saved | Plain Explanation |",
                "|:---|:---|:---|---:|---:|:---|",
                *(
                    f"| {_esc_md(c.label)} | {_esc_md(c.plain_status)} | {c.action.title()} | "
                    f"{c.quality_impact_pp:+.2f} pp | {c.token_savings:,} | {_esc_md(c.plain_explanation)} |"
                    for c in report.clauses
                ),
            ]
        )
    if report.recommended_next_steps:
        lines.extend(
            [
                "",
                "## Recommended Next Steps",
                "",
                *(f"{i}. {s}" for i, s in enumerate(report.recommended_next_steps, 1)),
            ]
        )
    return "\n".join(lines) + "\n"


def format_portfolio_markdown(report: PortfolioBusinessImpact) -> str:
    lines = [
        "# Portfolio Business Impact Summary",
        "",
        f"> **{report.headline}**",
        "",
        "## Executive Summary",
        "",
        report.executive_summary,
        "",
        "## Portfolio KPIs",
        "",
        "| Metric | Value |",
        "|:---|---:|",
        *(f"| {k} | {_esc_md(v)} |" for k, v in _portfolio_kpi_rows(report)),
        "",
        "## Audit Breakdown",
        "",
        "| Campaign | Model | Decision | Accuracy Delta | Tokens Saved | Monthly Savings | Annual Savings |",
        "|:---|:---|:---|---:|---:|---:|---:|",
        *(
            f"| {_esc_md(r.campaign_id)} | {_esc_md(r.model_id)} | {DECISION_BADGES[r.risk_protection.decision]} | "
            f"{r.risk_protection.quality_delta_pp:+.2f} pp | {r.cost_projection.tokens_saved_per_request:,} | "
            f"${r.cost_projection.monthly_savings_usd:,.2f} | ${r.cost_projection.annual_savings_usd:,.2f} |"
            for r in report.reports
        ),
    ]
    return "\n".join(lines) + "\n"


def format_single_text(report: BusinessImpactReport) -> str:
    lines = [
        f"=== BUSINESS IMPACT REPORT: {report.campaign_id} ===",
        f"Headline: {report.headline}",
        "",
        report.executive_summary,
        "",
        "Key Metrics:",
        *(f"  - {k}: {v}" for k, v in _single_kpi_rows(report)),
    ]
    if report.risk_protection.block_reasons_plain:
        lines.extend(
            [
                "",
                "Risks Prevented Before Release:",
                *(f"  - {r}" for r in report.risk_protection.block_reasons_plain),
            ]
        )
    if report.clauses:
        lines.extend(
            [
                "",
                "Section-by-Section Impact:",
                *(
                    f"  - {c.label}: {c.plain_status} ({c.quality_impact_pp:+.2f} pp, "
                    f"{c.token_savings:,} tok saved) — {c.plain_explanation}"
                    for c in report.clauses
                ),
            ]
        )
    if report.recommended_next_steps:
        lines.extend(
            [
                "",
                "Recommended Next Steps:",
                *(
                    f"  {i}. {s}"
                    for i, s in enumerate(report.recommended_next_steps, 1)
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def load_json_model(value: _M | Path | str, model_cls: type[_M], label: str) -> _M:
    if not isinstance(value, (Path, str)):
        return value
    path = Path(value)
    if not path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"{label} file not found: {path}",
            {"path": str(path)},
        )
    try:
        return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValidationError, ValueError, json.JSONDecodeError) as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Invalid {label.lower()} JSON '{path}': {exc}",
            {"path": str(path)},
        ) from exc


def load_campaign(
    campaign: CampaignSpecV1 | Path | str | None,
) -> CampaignSpecV1 | None:
    if campaign is None or isinstance(campaign, CampaignSpecV1):
        return campaign
    import yaml

    path = Path(campaign)
    if not path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Campaign file not found: {path}",
            {"campaign_path": str(path)},
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Campaign YAML must decode to a mapping.")
        return CampaignSpecV1.model_validate(raw)
    except (yaml.YAMLError, ValidationError, ValueError) as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Invalid campaign spec '{path}': {exc}",
            {"campaign_path": str(path)},
        ) from exc


def safe_contained_file(path: Path, root: Path) -> Path | None:
    if not path.exists() and not path.is_symlink():
        return None
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    return resolved if resolved.is_relative_to(root) and resolved.is_file() else None


def discover_verdicts_safely(root_dir: Path) -> list[Path]:
    if not root_dir.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Results directory not found: {root_dir}",
            {"results_dir": str(root_dir)},
        )
    root = root_dir.resolve()
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        cur = Path(dirpath)
        if "verdict.json" in filenames:
            cand = safe_contained_file(cur / "verdict.json", root)
            if cand is not None:
                found.append(
                    ((cur / "verdict.json").relative_to(root).as_posix(), cand)
                )
    found.sort(key=lambda item: item[0])
    if not found:
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"No verdict.json files found inside '{root}'.",
            {"results_dir": str(root)},
        )
    return [p for _, p in found]


def format_portfolio_text(report: PortfolioBusinessImpact) -> str:
    lines = [
        "=== PORTFOLIO BUSINESS IMPACT SUMMARY ===",
        f"Headline: {report.headline}",
        "",
        report.executive_summary,
        "",
        "Portfolio KPIs:",
        *(f"  - {k}: {v}" for k, v in _portfolio_kpi_rows(report)),
        "",
        "Audits:",
        *(
            f"  * {r.campaign_id} [{r.model_id}] -> {DECISION_BADGES[r.risk_protection.decision]} | "
            f"accuracy {r.risk_protection.quality_delta_pp:+.2f} pp | "
            f"saved {r.cost_projection.tokens_saved_per_request:,} tok/req | "
            f"${r.cost_projection.annual_savings_usd:,.2f}/yr"
            for r in report.reports
        ),
    ]
    return "\n".join(lines) + "\n"
