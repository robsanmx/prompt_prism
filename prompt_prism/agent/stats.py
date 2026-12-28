"""Attribution facade, active vertex gate, idempotent holdout leases, and compact summary for ``prompt_prism.agent``."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from ..analysis._bounded_bounds import gaffke_p_upper, gaffke_ucb
from ..analysis.contrasts import (
    _exact_unanimous_sign_flip_p,
    rademacher_sign_flip_p,
)
from ..analysis.diagnostics import (
    CalibratedAttributionAudit,
    CalibratedFactorDiagnostic,
    NoiseFloorSummary,
    _benjamini_hochberg,
    run_calibrated_attribution_audit,
)
from ..analysis.equivalence import (
    PruningFactorSummary,
    select_pruning_factors_with_budget,
)
from ..core.factors import Factor
from ..core.fs import atomic_write_text, exclusive_file_lock
from ..core.models import (
    DesignMatrix,
    OperatingEnvelopeSpec,
    PromptStabilityCertificate,
)
from ..core.schema import canonical_json_sha256
from ..core.verdicts import PruningVerdict, normalize_verdict
from ..design.generators import FullFactorialGenerator
from ..design.recommender import recommend_design
from .errors import AgentHarnessError, ErrorCode
from .models import (
    MAX_ROUND_SUMMARY_BYTES,
    TIER1_MIN_SESSIONS,
    TIER2_MIN_SESSIONS,
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    FactorDecision,
    FactorOperation,
    FactorSpec,
    FactorSummary,
    HoldoutLease,
    RoundSummaryV1,
    ScoringPolicy,
    SurfaceType,
    VerdictV1,
    _min_bounded_items_for_margin,
    canonical_partition_sha256,
    cert_min_n_zero_flip,
)
from .runner import ReplayArm, ReplayCellResult

CellScorer = Callable[[ReplayCellResult, CheckpointRecordV1], Mapping[str, float]]


class TriageDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    flaky_checkpoint_ids: list[str] = Field(default_factory=list)
    flaky_labels: dict[str, str] = Field(default_factory=dict)
    rho_empirical: float | None = Field(default=None, ge=0.0, le=1.0)
    incumbent_failures: dict[str, int] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list)


class ScreeningAttributionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    audit: CalibratedAttributionAudit
    factor_summaries: list[FactorSummary] = Field(default_factory=list)
    factor_decisions: dict[str, FactorDecision] = Field(default_factory=dict)
    synthesized_levels: dict[str, int] = Field(default_factory=dict)
    expected_additive_delta: float = 0.0
    expected_additive_se: float = 0.0
    session_expected_deltas: dict[str, float] = Field(default_factory=dict)
    noise_floor_rms: float = 0.0
    n_sessions: int = 0
    n_runs: int = 0
    warnings: list[str] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class VertexCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["PASS", "SAFETY_REGRESSION", "VERTEX_CONFLICT", "SKIPPED"]
    vertex_delta: float = 0.0
    expected_additive_delta: float = 0.0
    additive_discrepancy: float = 0.0
    vertex_se: float | None = None
    vertex_ci95: tuple[float, float] | None = None
    discrepancy_se: float | None = None
    vertex_p_value: float | None = None
    safety_regressions: int = Field(default=0, ge=0)
    paired_repairs: int = Field(default=0, ge=0)
    paired_regressions: int = Field(default=0, ge=0)
    candidate_regressions: dict[str, int] = Field(default_factory=dict)
    failure_codes: list[ErrorCode] = Field(default_factory=list)
    reason: str = ""


def select_screening_design(
    factors_or_campaign: CampaignSpecV1 | Sequence[FactorSpec | str],
    *,
    max_runs: int = 16,
    min_resolution: int = 4,
) -> tuple[DesignMatrix, list[ReplayArm]]:
    """Select exact FullFactorial for ``k <= 3`` or bounded Res IV (``max_runs=16``) for ``k >= 4``."""
    raw = (
        factors_or_campaign.factors
        if isinstance(factors_or_campaign, CampaignSpecV1)
        else factors_or_campaign
    )
    factor_ids = [f.factor_id if isinstance(f, FactorSpec) else str(f) for f in raw]
    if not factor_ids:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "At least one factor is required to build a screening design.",
        )
    core_factors = [Factor.binary(fid, id=fid) for fid in factor_ids]
    if len(factor_ids) <= 3:
        design = FullFactorialGenerator.create(
            factor_ids=factor_ids, factor_names=factor_ids
        )
    else:
        try:
            design = recommend_design(
                core_factors, max_runs=max_runs, min_resolution=min_resolution
            )
        except ValueError:
            if min_resolution <= 3:
                raise
            design = recommend_design(core_factors, max_runs=max_runs, min_resolution=3)
    arms = [
        ReplayArm(
            arm_id=f"run_{r.run_id:02d}",
            levels={fid: int(r.factor_levels[fid]) for fid in factor_ids},
        )
        for r in design.runs
    ]
    return design, arms


def enforce_session_independence(
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    strict: bool = False,
) -> tuple[list[CheckpointRecordV1], list[str]]:
    """Enforce ``<= 1`` checkpoint per ``(session_id, slice_id)`` (fail-closed if ``strict=True``)."""
    seen: set[tuple[str, str]] = set()
    kept: list[CheckpointRecordV1] = []
    dropped: list[str] = []
    dup_keys: list[tuple[str, str]] = []
    for cp in checkpoints:
        key = (cp.session_id, cp.slice_id)
        if key in seen:
            dropped.append(cp.checkpoint_id)
            dup_keys.append(key)
            continue
        seen.add(key)
        kept.append(cp)
    if strict and dup_keys:
        raise AgentHarnessError.from_code(
            ErrorCode.SPLIT_LEAKAGE,
            f"Duplicate (session_id, slice_id) checkpoints violate independence: {dup_keys[:5]}",
            {"duplicate_count": len(dup_keys), "dropped_checkpoint_ids": dropped},
        )
    return kept, dropped


def _build_default_evaluator(policy: ScoringPolicy) -> Any:
    from ..evaluation.evaluator import Evaluator
    from ..evaluation.metrics import (
        ForbiddenToolGuard,
        SkillTriggered,
        ToolArgsSchemaValid,
        ToolSelectionMatch,
    )

    cls_map = {
        "ToolSelectionMatch": ToolSelectionMatch,
        "ToolArgsSchemaValid": ToolArgsSchemaValid,
        "ForbiddenToolGuard": ForbiddenToolGuard,
        "SkillTriggered": SkillTriggered,
    }
    needed = list(dict.fromkeys([*policy.metric_weights.keys(), *policy.safety_gates]))
    return Evaluator([cls_map[name](name=name) for name in needed])


def score_cell(
    cell: ReplayCellResult,
    cp: CheckpointRecordV1,
    policy: ScoringPolicy,
    *,
    cell_scorer: CellScorer | None = None,
    evaluator: Any = None,
) -> tuple[float, bool, dict[str, float], str | None]:
    """Score one replay cell into ``(composite_score, safety_ok, metric_scores, failure_tag)``."""
    if cell_scorer is not None:
        raw = {str(k): float(v) for k, v in cell_scorer(cell, cp).items()}
    else:
        ev = evaluator if evaluator is not None else _build_default_evaluator(policy)
        raw = ev.evaluate(
            prediction=cell.response, target=None, context=cp.model_dump(mode="json")
        )
    score, safety_ok = policy.aggregate(raw)
    tag: str | None = None
    if not safety_ok:
        tag = "safety_violation"
    elif score < policy.quality_floor:
        failing = sorted(
            (k for k in policy.metric_weights if float(raw.get(k, 0.0)) < 1.0),
            key=lambda k: float(raw.get(k, 0.0)),
        )
        tag = f"metric_fail:{failing[0]}" if failing else "quality_below_floor"
    return score, safety_ok, raw, tag


def triage_incumbent_flakiness(
    cells: Sequence[ReplayCellResult],
    checkpoints: Sequence[CheckpointRecordV1],
    policy: ScoringPolicy,
    *,
    cell_scorer: CellScorer | None = None,
    score_tol: float = 1e-9,
) -> TriageDiagnostics:
    """Flag inconsistent 2x incumbent items as ``ITEM_FLAKY`` for qualitative diagnostics ONLY (never filtered)."""
    cp_by_id = {cp.checkpoint_id: cp for cp in checkpoints}
    ev = None if cell_scorer is not None else _build_default_evaluator(policy)
    by_cp: dict[str, list[tuple[float, bool, tuple[str, ...], str | None]]] = {}
    for cell in cells:
        if (cp := cp_by_id.get(cell.checkpoint_id)) is None:
            continue
        sc, safe, _, tag = score_cell(
            cell, cp, policy, cell_scorer=cell_scorer, evaluator=ev
        )
        tools_called = tuple(
            str(tc.get("name", ""))
            for tc in cell.response.tool_calls
            if isinstance(tc, Mapping)
        )
        by_cp.setdefault(cell.checkpoint_id, []).append((sc, safe, tools_called, tag))

    flaky_ids: list[str] = []
    flaky_labels: dict[str, str] = {}
    failures: dict[str, int] = {}
    paired_n = consistent_n = 0
    for cid, obs in sorted(by_cp.items()):
        if len(obs) >= 2:
            paired_n += 1
            scores = [o[0] for o in obs]
            safes = {o[1] for o in obs}
            tool_seqs = {o[2] for o in obs}
            if (
                (max(scores) - min(scores) > score_tol)
                or len(safes) > 1
                or len(tool_seqs) > 1
            ):
                flaky_ids.append(cid)
                flaky_labels[cid] = "ITEM_FLAKY"
            else:
                consistent_n += 1
        if all(o[3] is not None for o in obs) and cid not in flaky_labels:
            tag = obs[0][3] or "quality_below_floor"
            failures[tag] = failures.get(tag, 0) + 1

    rho = (consistent_n / paired_n) if paired_n > 0 else None
    diags = [f"ITEM_FLAKY:{cid}" for cid in flaky_ids]
    return TriageDiagnostics(
        flaky_checkpoint_ids=flaky_ids,
        flaky_labels=flaky_labels,
        rho_empirical=rho,
        incumbent_failures=failures,
        diagnostics=diags,
    )


def build_agent_coverage_map(
    campaign: CampaignSpecV1,
    checkpoints: Sequence[CheckpointRecordV1],
) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    """Deterministically map factors to targeted and active-slice session IDs.

    Returns ``(targeted_sessions_by_factor, active_sessions_by_factor, baseline_sessions)``.
    """
    all_sessions: set[str] = {cp.session_id for cp in checkpoints}
    available_slices: set[str] = {cp.slice_id for cp in checkpoints}
    has_l1_l2 = (
        campaign.surface_type == SurfaceType.SKILL_MD
        and "L1_routing" in available_slices
        and "L2_execution" in available_slices
    )

    targeted_by_factor: dict[str, set[str]] = {}
    active_by_factor: dict[str, set[str]] = {}

    for factor in campaign.factors:
        if factor.active_slices is not None:
            allowed_slices = set(factor.active_slices)
            active_sessions = {
                cp.session_id for cp in checkpoints if cp.slice_id in allowed_slices
            }
        elif has_l1_l2:
            target_slice = (
                "L1_routing" if factor.frontmatter_key is not None else "L2_execution"
            )
            active_sessions = {
                cp.session_id for cp in checkpoints if cp.slice_id == target_slice
            }
        else:
            active_sessions = set(all_sessions)
        active_by_factor[factor.factor_id] = active_sessions

        target_tag_set = set(factor.target_tags)
        targeted_sessions: set[str] = set()
        for cp in checkpoints:
            cp_tags = set(cp.surface_tags)
            matched = (
                factor.factor_id in cp_tags
                or bool(target_tag_set & (cp_tags | {cp.slice_id}))
                or (
                    campaign.surface_type == SurfaceType.MCP_TOOLS
                    and factor.tool_name is not None
                    and (
                        factor.tool_name
                        in (
                            *cp.expected_tools,
                            *cp.allowed_tools,
                            *cp.forbidden_tools,
                        )
                        or f"tool:{factor.tool_name}" in cp_tags
                    )
                )
            )
            if matched and cp.session_id in active_sessions:
                targeted_sessions.add(cp.session_id)
        targeted_by_factor[factor.factor_id] = targeted_sessions

    all_targeted: set[str] = (
        set().union(*targeted_by_factor.values()) if targeted_by_factor else set()
    )
    baseline_sessions: set[str] = all_sessions - all_targeted
    return targeted_by_factor, active_by_factor, baseline_sessions


def _est_tokens_rough(text: str) -> int:
    s = text.strip()
    return max(1, (len(s) + 3) // 4) if s else 0


def _signed_factor_token_delta(
    factor: FactorSpec, selected_level: int, inc_level: int
) -> int:
    """Compute signed net token delta for a factor transition relative to incumbent."""
    if selected_level == inc_level:
        return 0
    if factor.operation == FactorOperation.PRUNE:
        return -(factor.token_estimate or 0)
    if factor.operation == FactorOperation.ADD:
        return factor.token_estimate or 0
    new_toks = (
        int(factor.token_estimate)
        if factor.token_estimate is not None
        else _est_tokens_rough(factor.verbatim_text)
    )
    old_toks = _est_tokens_rough(factor.absent_text)
    return new_toks - old_toks


def _recompute_merged_verdict(
    diag: CalibratedFactorDiagnostic,
    *,
    n_eff_f: int,
    q_bh: float,
    q_bh_flip: float | None,
    q_bh_t: float | None,
    q_bh_t_flip: float | None,
    alpha: float,
    has_coverage: bool,
    min_targeted_items: int,
    small_n_threshold: int = 100,
) -> str:
    """Recompute pruning verdict after unified cross-slice Benjamini-Hochberg adjustment."""
    oriented = float(diag.oriented_effect)
    n_t = diag.n_targeted
    oriented_t = diag.oriented_effect_targeted
    p_ni_t = diag.p_noninferiority_targeted
    stab_verdict = diag.stability_verdict

    use_flip_f = n_eff_f < small_n_threshold and q_bh_flip is not None
    f_sig = (
        (max(q_bh, q_bh_flip) < alpha)
        if (use_flip_f and q_bh_flip is not None)
        else (q_bh < alpha)
    )
    f_helps = f_sig and oriented > 0.0
    f_hurts = f_sig and oriented < 0.0

    use_flip_t = n_t is not None and n_t < small_n_threshold and q_bh_t_flip is not None
    t_sig = q_bh_t is not None and (
        (max(q_bh_t, q_bh_t_flip) < alpha)
        if (use_flip_t and q_bh_t_flip is not None)
        else (q_bh_t < alpha)
    )
    t_helps = t_sig and oriented_t is not None and oriented_t > 0.0
    t_hurts = t_sig and oriented_t is not None and oriented_t < 0.0

    if f_helps and t_hurts:
        return PruningVerdict.CONFLICT_REVIEW.value
    if f_helps and stab_verdict == "FRAGILE":
        return PruningVerdict.CONFLICT_REVIEW.value
    if f_helps:
        return PruningVerdict.KEEP.value
    if f_hurts and has_coverage and (n_t is None or n_t < min_targeted_items):
        return PruningVerdict.CONFLICT_REVIEW.value
    if f_hurts and t_helps:
        return PruningVerdict.CONFLICT_REVIEW.value
    if f_hurts and stab_verdict == "STABILIZING":
        return PruningVerdict.CONFLICT_REVIEW.value
    if f_hurts and has_coverage and not t_hurts and (p_ni_t is None or p_ni_t >= alpha):
        return PruningVerdict.CONFLICT_REVIEW.value
    if f_hurts:
        return PruningVerdict.REMOVE_HARMFUL.value
    if has_coverage and (n_t is None or n_t == 0):
        return PruningVerdict.UNTESTED.value
    if has_coverage and n_t is not None and n_t < min_targeted_items:
        return PruningVerdict.INCONCLUSIVE.value
    if t_helps and stab_verdict == "FRAGILE":
        return PruningVerdict.CONFLICT_REVIEW.value
    if t_helps:
        return PruningVerdict.KEEP_TARGETED.value
    if t_hurts and stab_verdict == "STABILIZING":
        return PruningVerdict.CONFLICT_REVIEW.value
    if t_hurts:
        return PruningVerdict.REMOVE_HARMFUL.value
    if stab_verdict == "STABILIZING":
        return PruningVerdict.KEEP.value
    if diag.tost_p_value < alpha and (
        not has_coverage or (p_ni_t is not None and p_ni_t < alpha)
    ):
        return PruningVerdict.SAFE_TO_PRUNE.value
    return PruningVerdict.INCONCLUSIVE.value


def _calibrated_safety_regression_p(
    df_f: pd.DataFrame,
    factor_id: str,
    *,
    n_sign_flip: int,
    rng: np.random.Generator,
) -> float:
    """Calibrated paired item-clustered + sign-flip p-value for PRUNE safety regression (s1 < s0).

    Groups ``_safety_ok`` by ``session_id`` across factor levels ``{0, 1}`` and tests
    whether level 1 exhibits a statistically calibrated drop relative to level 0.
    Fails closed (returns ``1.0``) on degenerate single-session, unpaired, or
    non-negative paired contrast cases so uncalibrated noise never auto-mutates
    an incumbent PRUNE factor.
    """
    if df_f.empty:
        return 1.0
    piv = df_f.pivot_table(
        index="session_id", columns=factor_id, values="_safety_ok", aggfunc="mean"
    )
    if 0 not in piv.columns or 1 not in piv.columns:
        return 1.0
    paired = piv[[0, 1]].dropna()
    n_eff = int(len(paired))
    if n_eff < 2:
        return 1.0

    c_vec = np.asarray(paired[1] - paired[0], dtype=np.float64)
    delta = float(np.mean(c_vec))
    if delta >= -1e-12:
        return 1.0

    sd = float(np.std(c_vec, ddof=1))
    se = float(sd / math.sqrt(n_eff))
    if se <= 1e-12:
        return float(_exact_unanimous_sign_flip_p(n_eff))

    t_stat = float(delta / se)
    p_clust = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n_eff - 1))
    p_flip = (
        rademacher_sign_flip_p(c_vec, delta, n_sign_flip, rng)
        if n_sign_flip > 0
        else None
    )
    return float(max(p_clust, p_flip)) if p_flip is not None else p_clust


def run_screening_attribution(
    campaign: CampaignSpecV1,
    cells: Sequence[ReplayCellResult],
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    cell_scorer: CellScorer | None = None,
    n_sign_flip: int = 2000,
    seed: int = 42,
    strict_independence: bool = False,
) -> ScreeningAttributionResult:
    """Wrap ``run_calibrated_attribution_audit`` over native ``{0, 1}`` screening cells with slice & coverage gating."""
    dedup_cps, _ = enforce_session_independence(checkpoints, strict=strict_independence)
    cp_by_id = {cp.checkpoint_id: cp for cp in dedup_cps}
    ev = None if cell_scorer is not None else _build_default_evaluator(campaign.scoring)
    factor_ids = [f.factor_id for f in campaign.factors]
    target_col = campaign.scoring.target_metric_name
    rows: list[dict[str, Any]] = []
    for cell in cells:
        if (cp := cp_by_id.get(cell.checkpoint_id)) is None:
            continue
        sc, safe, _, _ = score_cell(
            cell, cp, campaign.scoring, cell_scorer=cell_scorer, evaluator=ev
        )
        row: dict[str, Any] = {
            "session_id": cell.session_id,
            "checkpoint_id": cp.checkpoint_id,
            "slice_id": cp.slice_id,
            "arm_id": cell.arm_id,
            target_col: sc,
            "_safety_ok": 1.0 if safe else 0.0,
        }
        for fid in factor_ids:
            row[fid] = int(cell.levels[fid])
        rows.append(row)

    df = pd.DataFrame(rows)
    tok_costs: dict[str, int] = {
        f.factor_id: int(f.token_estimate)
        for f in campaign.factors
        if f.token_estimate is not None
    }

    targeted_map, active_map, _baseline_sessions = build_agent_coverage_map(
        campaign, dedup_cps
    )
    available_slices: set[str] = {cp.slice_id for cp in dedup_cps}
    has_l1_l2 = (
        campaign.surface_type == SurfaceType.SKILL_MD
        and "L1_routing" in available_slices
        and "L2_execution" in available_slices
    )
    active_cp_ids_by_factor: dict[str, set[str]] = {}
    for f in campaign.factors:
        if f.active_slices is not None:
            allowed_slices = set(f.active_slices)
            active_cp_ids_by_factor[f.factor_id] = {
                cp.checkpoint_id for cp in dedup_cps if cp.slice_id in allowed_slices
            }
        elif has_l1_l2:
            target_slice = (
                "L1_routing" if f.frontmatter_key is not None else "L2_execution"
            )
            active_cp_ids_by_factor[f.factor_id] = {
                cp.checkpoint_id for cp in dedup_cps if cp.slice_id == target_slice
            }
        else:
            active_cp_ids_by_factor[f.factor_id] = {
                cp.checkpoint_id for cp in dedup_cps
            }

    has_tag_metadata = any(
        bool(f.target_tags) or f.tool_name is not None for f in campaign.factors
    ) or any(bool(cp.surface_tags) for cp in dedup_cps)
    has_any_targeted_hit = any(bool(sids) for sids in targeted_map.values())
    explicit_cov_cfg = (
        campaign.min_targeted_items is not None or campaign.targeted_margin is not None
    )
    use_coverage = bool((has_tag_metadata and has_any_targeted_hit) or explicit_cov_cfg)
    has_explicit_slices = any(f.active_slices is not None for f in campaign.factors)
    has_coverage_or_slice = bool(use_coverage or has_l1_l2 or has_explicit_slices)
    eff_min_targeted = (
        int(campaign.min_targeted_items)
        if campaign.min_targeted_items is not None
        else 40
    )

    # Group factors by identical active checkpoint sets so L1_routing frontmatter factors
    # and L2_execution body factors are audited strictly on their active injection slices.
    slice_groups: dict[frozenset[str], list[FactorSpec]] = {}
    for f in campaign.factors:
        key = frozenset(active_cp_ids_by_factor[f.factor_id])
        slice_groups.setdefault(key, []).append(f)

    def _run_group_audit(
        group_cp_ids: frozenset[str],
        group_factors: Sequence[FactorSpec],
        *,
        group_seed: int,
    ) -> tuple[
        CalibratedAttributionAudit | None,
        dict[str, CalibratedFactorDiagnostic],
        int,
        bool,
    ]:
        g_fids = [gf.factor_id for gf in group_factors]
        group_has_targeted = any(bool(targeted_map[fid]) for fid in g_fids)
        group_use_cov = (
            bool((has_tag_metadata and group_has_targeted) or explicit_cov_cfg)
            if campaign.allow_uncovered_pruning
            else use_coverage
        )
        df_g = df[df["checkpoint_id"].isin(group_cp_ids)] if not df.empty else df
        if df_g.empty or int(df_g["session_id"].nunique()) < 1:
            empty_diags = {
                gf.factor_id: CalibratedFactorDiagnostic(
                    factor_id=gf.factor_id,
                    mean_level_0=0.0,
                    mean_level_1=0.0,
                    effect_delta=0.0,
                    oriented_effect=0.0,
                    se_item_clustered=0.0,
                    t_statistic=0.0,
                    p_value_clustered=1.0,
                    q_value_bh=1.0,
                    ci95_low=0.0,
                    ci95_high=0.0,
                    tost_p_value=1.0,
                    pruning_verdict="UNTESTED",
                    token_cost=tok_costs.get(gf.factor_id),
                    n_targeted=0 if group_use_cov else None,
                    coverage_source="human" if group_use_cov else "none",
                )
                for gf in group_factors
            }
            return None, empty_diags, 0, group_use_cov

        g_cov = {fid: targeted_map[fid] for fid in g_fids} if group_use_cov else None
        g_toks = {fid: tok_costs[fid] for fid in g_fids if fid in tok_costs}
        g_audit = run_calibrated_attribution_audit(
            data=df_g,
            factor_cols=g_fids,
            target_col=target_col,
            sample_col="session_id",
            alpha=campaign.alpha,
            maximize=True,
            equivalence_margin=campaign.equivalence_margin,
            token_costs=g_toks or None,
            n_sign_flip=n_sign_flip,
            seed=group_seed,
            coverage=g_cov,
            min_targeted_items=eff_min_targeted,
            targeted_margin=campaign.targeted_margin,
            coverage_source="human" if group_use_cov else None,
            overlap_policy="warn",
            bounded_unit_interval=True,
            model_id=campaign.model_id,
        )
        return (
            g_audit,
            {d.factor_id: d for d in g_audit.factors},
            int(g_audit.n_items),
            group_use_cov,
        )

    prune_fids = {
        f.factor_id for f in campaign.factors if f.operation == FactorOperation.PRUNE
    }

    def _select_prune_budget(
        diags: Sequence[CalibratedFactorDiagnostic],
    ) -> Any:
        paired_by_fid: dict[str, pd.Series | None] = {}
        df_t_by_fid: dict[str, float] = {}
        for fid in factor_ids:
            df_f_sub = (
                df[df["checkpoint_id"].isin(active_cp_ids_by_factor[fid])]
                if not df.empty
                else df
            )
            if df_f_sub.empty:
                paired_by_fid[fid] = None
                df_t_by_fid[fid] = 1.0
                continue
            piv_f = df_f_sub.pivot_table(
                index="session_id", columns=fid, values=target_col, aggfunc="mean"
            )
            if 0 in piv_f.columns and 1 in piv_f.columns:
                paired_f = piv_f[[0, 1]].dropna()
                if len(paired_f) >= 2:
                    paired_by_fid[fid] = paired_f[1] - paired_f[0]
                    df_t_by_fid[fid] = float(len(paired_f) - 1)
                else:
                    paired_by_fid[fid] = None
                    df_t_by_fid[fid] = 1.0
            else:
                paired_by_fid[fid] = None
                df_t_by_fid[fid] = 1.0
        # Only PRUNE factors transitioning 1 -> 0 remove incumbent text and consume
        # cumulative pruning loss budget; ADD/REPLACE factors at level 0 are incumbent no-ops.
        return select_pruning_factors_with_budget(
            [
                PruningFactorSummary(
                    d.factor_id,
                    d.oriented_effect,
                    d.se_item_clustered,
                    d.pruning_verdict if d.factor_id in prune_fids else "INCONCLUSIVE",
                    d.token_cost,
                )
                for d in diags
            ],
            paired_by_fid,
            df_t_by_fid,
            df,
            factor_ids,
            sign=1.0,
            alpha=campaign.alpha,
            seed=seed,
            use_gaffke_paired=True,
            bounded_unit_interval=True,
            max_cumulative_loss=campaign.equivalence_margin,
            has_any_token_cost=bool(tok_costs),
        )

    if len(slice_groups) == 1:
        only_cp_ids, only_factors = next(iter(slice_groups.items()))
        single_audit, diag_by_id, _, single_use_cov = _run_group_audit(
            only_cp_ids, only_factors, group_seed=seed
        )
        if single_audit is None:
            empty_nf = NoiseFloorSummary(
                n_items=0,
                rms_observed=0.0,
                rms_item_noise=0.0,
                rms_signal_corrected=0.0,
                noise_variance_share_pct=0.0,
                small_sample_warning=True,
            )
            audit = CalibratedAttributionAudit(
                target_metric=target_col,
                maximize=True,
                alpha=campaign.alpha,
                equivalence_margin=campaign.equivalence_margin,
                targeted_margin=(
                    campaign.targeted_margin
                    if campaign.targeted_margin is not None
                    else (
                        max(2.0 * campaign.equivalence_margin, 0.08)
                        if single_use_cov
                        else None
                    )
                ),
                min_targeted_items=eff_min_targeted if single_use_cov else None,
                n_items=0,
                n_runs=0,
                noise_floor=empty_nf,
                factors=[diag_by_id[fid] for fid in factor_ids],
                coverage_source="human" if single_use_cov else "none",
                model_id=campaign.model_id,
                warnings=["No active screening sessions matched factor active_slices."],
            )
        elif len(prune_fids) < len(campaign.factors):
            pruning_sel = _select_prune_budget(single_audit.factors)
            rec_prune = list(pruning_sel.recommended_prune_factors)
            prunable_tok = (
                sum(
                    int(diag_by_id[fid].token_cost or 0)
                    for fid in rec_prune
                    if diag_by_id[fid].token_cost is not None
                )
                if tok_costs
                else None
            )
            cleaned_warnings = [
                w
                for w in single_audit.warnings
                if not w.startswith("Cumulative pruning budget (")
            ]
            for pw in pruning_sel.warnings:
                if pw not in cleaned_warnings:
                    cleaned_warnings.append(pw)
            audit = single_audit.model_copy(
                update={
                    "joint_pruning_upper_bound": pruning_sel.joint_pruning_upper_bound,
                    "recommended_prune_factors": rec_prune,
                    "estimated_prunable_tokens": prunable_tok,
                    "warnings": cleaned_warnings,
                }
            )
        else:
            audit = single_audit
    else:
        group_audits: list[CalibratedAttributionAudit] = []
        raw_diag_by_id: dict[str, CalibratedFactorDiagnostic] = {}
        n_eff_by_fid: dict[str, int] = {}
        group_use_cov_by_fid: dict[str, bool] = {}
        merged_warnings: list[str] = []
        for g_idx, (g_cp_ids, g_factors) in enumerate(slice_groups.items()):
            g_audit, g_diags, g_n_items, g_use_cov = _run_group_audit(
                g_cp_ids, g_factors, group_seed=seed + g_idx
            )
            if g_audit is not None:
                group_audits.append(g_audit)
                for w in g_audit.warnings:
                    if w not in merged_warnings:
                        merged_warnings.append(w)
            else:
                w_empty = (
                    f"No active screening sessions matched active_slices for factor(s) "
                    f"{[gf.factor_id for gf in g_factors]}; marked UNTESTED."
                )
                if w_empty not in merged_warnings:
                    merged_warnings.append(w_empty)
            for gf in g_factors:
                raw_diag_by_id[gf.factor_id] = g_diags[gf.factor_id]
                n_eff_by_fid[gf.factor_id] = g_n_items
                group_use_cov_by_fid[gf.factor_id] = g_use_cov

        ordered_raw = [raw_diag_by_id[fid] for fid in factor_ids]
        unified_q: list[float] = [1.0 for _ in ordered_raw]
        active_bh_idx = [
            i for i, d in enumerate(ordered_raw) if n_eff_by_fid[d.factor_id] > 0
        ]
        if active_bh_idx:
            bh_active = _benjamini_hochberg(
                [ordered_raw[i].p_value_clustered for i in active_bh_idx]
            )
            for i, qv in zip(active_bh_idx, bh_active):
                unified_q[i] = qv

        unified_q_flip: list[float | None] = [None for _ in ordered_raw]
        flip_idx = [
            i
            for i, d in enumerate(ordered_raw)
            if n_eff_by_fid[d.factor_id] > 0 and d.p_value_sign_flip is not None
        ]
        if flip_idx:
            bh_flip = _benjamini_hochberg(
                [float(ordered_raw[i].p_value_sign_flip or 1.0) for i in flip_idx]
            )
            for i, qv in zip(flip_idx, bh_flip):
                unified_q_flip[i] = qv

        unified_q_t: list[float | None] = [None for _ in ordered_raw]
        unified_q_t_flip: list[float | None] = [None for _ in ordered_raw]
        t_idx = [
            i
            for i, d in enumerate(ordered_raw)
            if n_eff_by_fid[d.factor_id] > 0
            and d.p_value_targeted is not None
            and d.n_targeted is not None
            and d.n_targeted >= eff_min_targeted
        ]
        if t_idx:
            bh_t = _benjamini_hochberg(
                [float(ordered_raw[i].p_value_targeted or 1.0) for i in t_idx]
            )
            for i, qv in zip(t_idx, bh_t):
                unified_q_t[i] = qv
            t_flip_idx = [
                i
                for i in t_idx
                if ordered_raw[i].p_value_sign_flip_targeted is not None
            ]
            if t_flip_idx:
                bh_tf = _benjamini_hochberg(
                    [
                        float(ordered_raw[i].p_value_sign_flip_targeted or 1.0)
                        for i in t_flip_idx
                    ]
                )
                for i, qv in zip(t_flip_idx, bh_tf):
                    unified_q_t_flip[i] = qv

        merged_diags: list[CalibratedFactorDiagnostic] = []
        for idx, d in enumerate(ordered_raw):
            n_eff_f = n_eff_by_fid[d.factor_id]
            if n_eff_f == 0:
                new_verdict = "UNTESTED"
            else:
                f_has_cov = group_use_cov_by_fid[d.factor_id]
                if (
                    f_has_cov
                    and campaign.allow_uncovered_pruning
                    and not explicit_cov_cfg
                    and (d.n_targeted is None or d.n_targeted == 0)
                ):
                    f_has_cov = False
                new_verdict = _recompute_merged_verdict(
                    d,
                    n_eff_f=n_eff_f,
                    q_bh=unified_q[idx],
                    q_bh_flip=unified_q_flip[idx],
                    q_bh_t=unified_q_t[idx],
                    q_bh_t_flip=unified_q_t_flip[idx],
                    alpha=campaign.alpha,
                    has_coverage=f_has_cov,
                    min_targeted_items=eff_min_targeted,
                )
            merged_diags.append(
                d.model_copy(
                    update={
                        "q_value_bh": unified_q[idx],
                        "q_value_bh_sign_flip": unified_q_flip[idx],
                        "q_value_bh_targeted": unified_q_t[idx],
                        "q_value_bh_sign_flip_targeted": unified_q_t_flip[idx],
                        "pruning_verdict": new_verdict,
                    }
                )
            )

        diag_by_id = {d.factor_id: d for d in merged_diags}
        sorted_diags = sorted(
            merged_diags,
            key=lambda d: (
                d.q_value_bh,
                d.p_value_clustered,
                -abs(d.effect_delta),
                d.factor_id,
            ),
        )
        obs_sq = [float(d.effect_delta) ** 2 for d in sorted_diags]
        noise_var = [float(d.se_item_clustered) ** 2 for d in sorted_diags]
        rms_obs_sq = float(np.mean(obs_sq)) if obs_sq else 0.0
        rms_noise_sq = float(np.mean(noise_var)) if noise_var else 0.0
        rms_sig_sq = max(0.0, rms_obs_sq - rms_noise_sq)
        noise_share = (
            float(min(100.0, (rms_noise_sq / rms_obs_sq) * 100.0))
            if rms_obs_sq > 1e-15
            else 0.0
        )
        total_unique_sessions = (
            int(df["session_id"].nunique()) if not df.empty else len(dedup_cps)
        )
        min_group_n = (
            min((a.n_items for a in group_audits), default=0) if group_audits else 0
        )
        unified_nf = NoiseFloorSummary(
            n_items=total_unique_sessions,
            rms_observed=math.sqrt(rms_obs_sq),
            rms_item_noise=math.sqrt(rms_noise_sq),
            rms_signal_corrected=math.sqrt(rms_sig_sq),
            noise_variance_share_pct=noise_share,
            small_sample_warning=min_group_n < 100,
        )
        # Apply cumulative multi-clause pruning budget across merged SAFE_TO_PRUNE PRUNE factors.
        pruning_sel = _select_prune_budget(sorted_diags)
        merged_warnings = [
            w
            for w in merged_warnings
            if not w.startswith("Cumulative pruning budget (")
        ]
        for pw in pruning_sel.warnings:
            if pw not in merged_warnings:
                merged_warnings.append(pw)
        rec_prune = list(pruning_sel.recommended_prune_factors)
        prunable_tok = (
            sum(
                int(diag_by_id[fid].token_cost or 0)
                for fid in rec_prune
                if diag_by_id[fid].token_cost is not None
            )
            if tok_costs
            else None
        )
        eff_t_margin = (
            campaign.targeted_margin
            if campaign.targeted_margin is not None
            else (
                max(2.0 * campaign.equivalence_margin, 0.08) if use_coverage else None
            )
        )
        audit = CalibratedAttributionAudit(
            target_metric=target_col,
            maximize=True,
            alpha=campaign.alpha,
            equivalence_margin=campaign.equivalence_margin,
            targeted_margin=eff_t_margin,
            min_targeted_items=eff_min_targeted if use_coverage else None,
            inference_method=(
                group_audits[0].inference_method
                if group_audits
                else "item_clustered_contrast_t_test_with_bh_and_gaffke_tost"
            ),
            n_items=total_unique_sessions,
            n_runs=max((a.n_runs for a in group_audits), default=0),
            noise_floor=unified_nf,
            factors=sorted_diags,
            estimated_prunable_tokens=prunable_tok,
            coverage_source="human" if use_coverage else "none",
            model_id=campaign.model_id,
            joint_pruning_upper_bound=pruning_sel.joint_pruning_upper_bound,
            recommended_prune_factors=rec_prune,
            warnings=merged_warnings,
        )

    inc_levels = campaign.incumbent_levels()
    allowed_prune_set = set(audit.recommended_prune_factors)
    summaries: list[FactorSummary] = []
    decisions: dict[str, FactorDecision] = {}
    synth_levels: dict[str, int] = {}
    expected_delta = 0.0
    changed_se_sq = 0.0
    uncovered_blocked_fids: list[str] = []
    budget_held_back_fids: list[str] = []
    attribution_diagnostics: list[str] = []
    safety_rng = np.random.default_rng(seed)

    for f in campaign.factors:
        d = diag_by_id[f.factor_id]
        inc_lvl = inc_levels[f.factor_id]
        df_f = (
            df[df["checkpoint_id"].isin(active_cp_ids_by_factor[f.factor_id])]
            if not df.empty
            else df
        )
        safety_critical = False
        safety_regression = False
        s0_mean = 1.0
        s1_mean = 1.0
        if not df_f.empty:
            s0_series = df_f.loc[df_f[f.factor_id] == 0, "_safety_ok"]
            s1_series = df_f.loc[df_f[f.factor_id] == 1, "_safety_ok"]
            if len(s0_series) > 0 and len(s1_series) > 0:
                s0_mean = float(s0_series.mean())
                s1_mean = float(s1_series.mean())
                safety_critical = s0_mean < s1_mean - 1e-12
                safety_regression = s1_mean < s0_mean - 1e-12

        raw_verdict = normalize_verdict(d.pruning_verdict)
        if f.operation == FactorOperation.PRUNE:
            if safety_critical:
                dec = FactorDecision.KEEP
            elif safety_regression:
                safety_p = _calibrated_safety_regression_p(
                    df_f,
                    f.factor_id,
                    n_sign_flip=n_sign_flip,
                    rng=safety_rng,
                )
                safety_calibrated = safety_p <= campaign.alpha
                quality_conflict = raw_verdict in (
                    FactorDecision.KEEP,
                    FactorDecision.KEEP_TARGETED,
                ) or float(d.effect_delta) > 1e-12
                if safety_calibrated and not quality_conflict:
                    dec = FactorDecision.REMOVE_HARMFUL
                else:
                    dec = FactorDecision.CONFLICT_REVIEW
                    conflict_reason = (
                        "quality_conflict"
                        if quality_conflict and safety_calibrated
                        else (
                            "uncalibrated_and_quality_conflict"
                            if quality_conflict
                            else "uncalibrated"
                        )
                    )
                    attribution_diagnostics.append(
                        f"safety_regression_conflict:{f.factor_id}:"
                        f"{conflict_reason}(s1={s1_mean:.4f}<s0={s0_mean:.4f},"
                        f"p={safety_p:.4g},delta={float(d.effect_delta):+.4f})"
                    )
            elif (
                raw_verdict == FactorDecision.SAFE_TO_PRUNE
                and not has_coverage_or_slice
                and not campaign.allow_uncovered_pruning
            ):
                dec = FactorDecision.UNTESTED
                uncovered_blocked_fids.append(f.factor_id)
            elif (
                raw_verdict == FactorDecision.SAFE_TO_PRUNE
                and f.factor_id not in allowed_prune_set
            ):
                dec = FactorDecision.INCONCLUSIVE
                budget_held_back_fids.append(f.factor_id)
            else:
                dec = raw_verdict
            remove = dec in (
                FactorDecision.REMOVE_HARMFUL,
                FactorDecision.SAFE_TO_PRUNE,
            )
            selected_lvl = 0 if remove else 1
        else:
            # Asymmetric Selection Rule for ADD / REPLACE (incumbent=0):
            # Reject on safety regression; adopt (1) ONLY on KEEP or KEEP_TARGETED.
            if safety_regression:
                dec = FactorDecision.REMOVE_HARMFUL
                adopt = False
            else:
                dec = raw_verdict
                adopt = dec in (
                    FactorDecision.KEEP,
                    FactorDecision.KEEP_TARGETED,
                )
            selected_lvl = 1 if adopt else 0

        decisions[f.factor_id] = dec
        synth_levels[f.factor_id] = selected_lvl
        level_delta = selected_lvl - inc_lvl
        if level_delta != 0:
            expected_delta += level_delta * float(d.effect_delta)
            changed_se_sq += float(d.se_item_clustered) ** 2
        tok_delta = _signed_factor_token_delta(f, selected_lvl, inc_lvl)
        summaries.append(
            FactorSummary(
                factor_id=f.factor_id,
                decision=dec,
                effect_delta=float(d.effect_delta),
                q_value_bh=float(d.q_value_bh),
                tost_p_value=float(d.tost_p_value),
                token_delta=tok_delta,
                n_targeted=d.n_targeted,
            )
        )

    result_warnings = list(audit.warnings)
    if uncovered_blocked_fids:
        uncovered_msg = (
            f"Uncovered pruning blocked (allow_uncovered_pruning=False): routed "
            f"{len(uncovered_blocked_fids)} SAFE_TO_PRUNE factor(s) "
            f"{uncovered_blocked_fids} to UNTESTED because no target_tags/surface_tags "
            f"coverage or active slice mapping matched. Add checkpoint surface_tags/"
            f"target_tags coverage or opt in with --allow-uncovered-pruning "
            f"(allow_uncovered_pruning=True)."
        )
        result_warnings.append(uncovered_msg)
        audit.warnings.append(uncovered_msg)
    if budget_held_back_fids:
        held_msg = (
            f"Cumulative pruning budget enforced: kept {len(budget_held_back_fids)} "
            f"individually SAFE_TO_PRUNE factor(s) {budget_held_back_fids} at incumbent "
            f"level (INCONCLUSIVE) to stay within equivalence_margin={campaign.equivalence_margin:.4f}."
        )
        if held_msg not in result_warnings:
            result_warnings.append(held_msg)
        if held_msg not in audit.warnings:
            audit.warnings.append(held_msg)

    # Compute per-session expected additive delta sum_{j changed} level_delta_j * c_{s,j}
    # for paired discrepancy_se estimation in check_synthesized_vertex().
    changed_level_deltas: dict[str, int] = {
        f.factor_id: synth_levels[f.factor_id] - inc_levels[f.factor_id]
        for f in campaign.factors
        if synth_levels[f.factor_id] != inc_levels[f.factor_id]
    }
    session_expected_deltas: dict[str, float] = {}
    if changed_level_deltas and not df.empty:
        per_factor_sess_c: dict[str, dict[str, float]] = {}
        for fid in changed_level_deltas:
            df_f_sub = df[df["checkpoint_id"].isin(active_cp_ids_by_factor[fid])]
            if df_f_sub.empty:
                continue
            piv_f = df_f_sub.pivot_table(
                index="session_id", columns=fid, values=target_col, aggfunc="mean"
            )
            if 0 in piv_f.columns and 1 in piv_f.columns:
                paired_f = piv_f[[0, 1]].dropna()
                per_factor_sess_c[fid] = {
                    str(sid): float(row[1] - row[0])
                    for sid, row in paired_f.iterrows()
                }
        all_sids = sorted({str(sid) for sid in df["session_id"].unique()})
        for sid in all_sids:
            # Include session when every changed factor active on it has a paired contrast
            # (factors inactive on sid contribute 0.0 to sid's expected additive delta).
            total_s = 0.0
            valid_s = True
            for fid, ldelta in changed_level_deltas.items():
                f_contrasts = per_factor_sess_c.get(fid, {})
                if sid in f_contrasts:
                    total_s += float(ldelta) * f_contrasts[sid]
                elif sid in active_map.get(fid, set()):
                    valid_s = False
                    break
            if valid_s:
                session_expected_deltas[sid] = total_s

    return ScreeningAttributionResult(
        audit=audit,
        factor_summaries=summaries,
        factor_decisions=decisions,
        synthesized_levels=synth_levels,
        expected_additive_delta=expected_delta,
        expected_additive_se=math.sqrt(changed_se_sq),
        session_expected_deltas=session_expected_deltas,
        noise_floor_rms=float(audit.noise_floor.rms_item_noise),
        n_sessions=int(audit.n_items),
        n_runs=int(audit.n_runs),
        warnings=result_warnings,
        diagnostics=attribution_diagnostics,
    )


def _group_scores_by_checkpoint(
    cells: Sequence[ReplayCellResult],
    cp_by_id: Mapping[str, CheckpointRecordV1],
    policy: ScoringPolicy,
    cell_scorer: CellScorer | None,
) -> dict[str, tuple[float, bool, str | None, float]]:
    ev = None if cell_scorer is not None else _build_default_evaluator(policy)
    buckets: dict[str, list[tuple[float, bool, str | None]]] = {}
    for cell in cells:
        if (cp := cp_by_id.get(cell.checkpoint_id)) is None:
            continue
        sc, safe, _, tag = score_cell(
            cell, cp, policy, cell_scorer=cell_scorer, evaluator=ev
        )
        buckets.setdefault(cell.checkpoint_id, []).append((sc, safe, tag))
    return {
        cid: (
            float(np.mean([x[0] for x in obs])),
            all(x[1] for x in obs),
            next((x[2] for x in obs if x[2]), None),
            float(np.mean([1.0 if x[1] else 0.0 for x in obs])),
        )
        for cid, obs in buckets.items()
    }


def check_synthesized_vertex(
    campaign: CampaignSpecV1,
    incumbent_cells: Sequence[ReplayCellResult],
    vertex_cells: Sequence[ReplayCellResult],
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    expected_additive_delta: float = 0.0,
    expected_additive_se: float = 0.0,
    session_expected_deltas: Mapping[str, float] | None = None,
    collapse_tolerance: float | None = None,
    alpha_vertex: float = 0.10,
    cell_scorer: CellScorer | None = None,
    raise_on_conflict: bool = False,
) -> VertexCheckResult:
    """SE-aware, winner's-curse-safe 1-arm synthesized-vertex gate separating ``SAFETY_REGRESSION`` from ``VERTEX_CONFLICT``."""
    cp_by_id = {cp.checkpoint_id: cp for cp in checkpoints}
    inc = _group_scores_by_checkpoint(
        incumbent_cells, cp_by_id, campaign.scoring, cell_scorer
    )
    vrt = _group_scores_by_checkpoint(
        vertex_cells, cp_by_id, campaign.scoring, cell_scorer
    )
    matched = sorted(set(inc) & set(vrt))
    if not matched:
        return VertexCheckResult(
            status="SKIPPED",
            expected_additive_delta=expected_additive_delta,
            reason="No matched checkpoints.",
        )

    tol = float(
        campaign.equivalence_margin
        if collapse_tolerance is None
        else collapse_tolerance
    )

    # Cluster paired deltas by session_id (matching evaluate_confirmation)
    sess_inc: dict[str, list[float]] = {}
    sess_vrt: dict[str, list[float]] = {}
    for cid in matched:
        sid = cp_by_id[cid].session_id
        sess_inc.setdefault(sid, []).append(inc[cid][0])
        sess_vrt.setdefault(sid, []).append(vrt[cid][0])
    matched_sessions = sorted(set(sess_inc) & set(sess_vrt))
    n_s = len(matched_sessions)
    sess_deltas = np.array(
        [
            float(np.mean(sess_vrt[s])) - float(np.mean(sess_inc[s]))
            for s in matched_sessions
        ],
        dtype=float,
    )

    vertex_delta = float(np.mean(sess_deltas))
    if n_s >= 2:
        vertex_se = float(np.std(sess_deltas, ddof=1) / math.sqrt(n_s))
        t_crit = (
            float(scipy_stats.t.ppf(1.0 - campaign.alpha / 2.0, df=n_s - 1))
            if vertex_se > 0.0
            else 0.0
        )
        vertex_ci95: tuple[float, float] = (
            vertex_delta - t_crit * vertex_se,
            vertex_delta + t_crit * vertex_se,
        )
    else:
        vertex_se = 0.0
        vertex_ci95 = (vertex_delta, vertex_delta)

    exp_delta = float(expected_additive_delta)
    exp_se = max(0.0, float(expected_additive_se))
    discrepancy = vertex_delta - exp_delta
    if (
        session_expected_deltas is not None
        and n_s >= 2
        and all(s in session_expected_deltas for s in matched_sessions)
    ):
        paired_disc = np.array(
            [
                (float(np.mean(sess_vrt[s])) - float(np.mean(sess_inc[s])))
                - float(session_expected_deltas[s])
                for s in matched_sessions
            ],
            dtype=float,
        )
        discrepancy_se = float(np.std(paired_disc, ddof=1) / math.sqrt(n_s))
    else:
        discrepancy_se = math.hypot(vertex_se, exp_se)
    df_v = max(1, n_s - 1)

    if vertex_se <= 1e-12:
        p_abs = 0.0 if vertex_delta < -1e-12 else 1.0
    else:
        p_abs = float(scipy_stats.t.cdf(vertex_delta / vertex_se, df=df_v))

    if discrepancy_se <= 1e-12:
        p_disc = 0.0 if discrepancy < -1e-12 else 1.0
    else:
        p_disc = float(scipy_stats.t.cdf(discrepancy / discrepancy_se, df=df_v))

    abs_collapse = (vertex_delta < -tol) and (
        vertex_se <= 1e-12 or p_abs < alpha_vertex
    )
    interaction_collapse = (
        (vertex_delta < 0.0)
        and (discrepancy < -tol)
        and (discrepancy_se <= 1e-12 or p_disc < alpha_vertex)
    )
    antagonistic_interaction = (
        (vertex_delta >= 0.0)
        and (discrepancy < -tol)
        and (discrepancy_se <= 1e-12 or p_disc < alpha_vertex)
    )
    vertex_p_value = (
        min(p_abs, p_disc) if (vertex_delta < 0.0 and discrepancy < 0.0) else p_abs
    )

    cp_deltas = [vrt[cid][0] - inc[cid][0] for cid in matched]
    safety_regs = sum(
        1
        for cid in matched
        if (not vrt[cid][1] and inc[cid][1]) or (vrt[cid][3] < inc[cid][3] - 1e-12)
    )
    repairs = sum(1 for d in cp_deltas if d > 1e-9)
    regressions = sum(1 for d in cp_deltas if d < -1e-9)
    cand_reg_counts: dict[str, int] = {}
    for cid in matched:
        if (
            vrt[cid][0] < inc[cid][0] - 1e-9
            or (not vrt[cid][1] and inc[cid][1])
            or (vrt[cid][3] < inc[cid][3] - 1e-12)
        ):
            tag = vrt[cid][2] or "candidate_regression"
            cand_reg_counts[tag] = cand_reg_counts.get(tag, 0) + 1

    codes: list[ErrorCode] = []
    reasons: list[str] = []
    if safety_regs > 0:
        codes.append(ErrorCode.SAFETY_REGRESSION)
        reasons.append(f"{safety_regs} safety regression(s)")
    if abs_collapse or interaction_collapse:
        codes.append(ErrorCode.VERTEX_CONFLICT)
        reasons.append(
            f"additive collapse (vertex_delta={vertex_delta:+.4f}, se={vertex_se:.4f}, "
            f"expected={exp_delta:+.4f}, discrepancy={discrepancy:+.4f}, "
            f"p={vertex_p_value:.4g}, tol={tol:.4f})"
        )

    if codes:
        vertex_status: Literal["SAFETY_REGRESSION", "VERTEX_CONFLICT"] = (
            "VERTEX_CONFLICT"
            if ErrorCode.VERTEX_CONFLICT in codes
            else "SAFETY_REGRESSION"
        )
        result = VertexCheckResult(
            status=vertex_status,
            vertex_delta=vertex_delta,
            expected_additive_delta=exp_delta,
            additive_discrepancy=discrepancy,
            vertex_se=vertex_se,
            vertex_ci95=vertex_ci95,
            discrepancy_se=discrepancy_se,
            vertex_p_value=vertex_p_value,
            safety_regressions=safety_regs,
            paired_repairs=repairs,
            paired_regressions=regressions,
            candidate_regressions=cand_reg_counts,
            failure_codes=codes,
            reason="; ".join(reasons),
        )
        if raise_on_conflict:
            raise AgentHarnessError.from_code(
                result.failure_codes[0], result.reason, result.model_dump(mode="json")
            )
        return result

    pass_reason = (
        f"ANTAGONISTIC_INTERACTION: vertex improved ({vertex_delta:+.4f}) but fell "
        f"below additive prediction ({exp_delta:+.4f}, discrepancy={discrepancy:+.4f}, "
        f"p={p_disc:.4g}, tol={tol:.4f})."
        if antagonistic_interaction
        else ""
    )
    return VertexCheckResult(
        status="PASS",
        vertex_delta=vertex_delta,
        expected_additive_delta=exp_delta,
        additive_discrepancy=discrepancy,
        vertex_se=vertex_se,
        vertex_ci95=vertex_ci95,
        discrepancy_se=discrepancy_se,
        vertex_p_value=vertex_p_value,
        safety_regressions=0,
        paired_repairs=repairs,
        paired_regressions=regressions,
        candidate_regressions=cand_reg_counts,
        reason=pass_reason,
    )


class HoldoutLeaseStore:
    """Idempotent run-keyed holdout lease ledger preventing crash-burned holdout budgets."""

    def __init__(self, ledger_path: Path | str) -> None:
        self.ledger_path = Path(ledger_path)

    def load_leases(self) -> list[HoldoutLease]:
        if not self.ledger_path.exists():
            return []
        try:
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            items = raw.get("leases", []) if isinstance(raw, dict) else None
            if not isinstance(items, list):
                raise ValueError("Ledger JSON must contain a 'leases' list.")
            return [HoldoutLease.model_validate(item) for item in items]
        except Exception as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Corrupt holdout ledger {self.ledger_path}: {exc}",
            ) from exc

    def _save_leases(self, leases: Sequence[HoldoutLease]) -> None:
        payload = {
            "schema_version": "1.0.0",
            "leases": [lease.model_dump(mode="json") for lease in leases],
        }
        atomic_write_text(
            self.ledger_path,
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            create_parents=True,
        )

    def acquire(
        self,
        *,
        holdout_partition_sha256: str,
        candidate_sha256: str,
        model_id: str,
        decoding_sha256: str,
        max_holdout_reads: int = 1,
    ) -> HoldoutLease:
        lock_path = self.ledger_path.with_suffix(".lock")
        with exclusive_file_lock(lock_path):
            leases = self.load_leases()
            run_key = canonical_json_sha256(
                {
                    "holdout_partition_sha256": holdout_partition_sha256,
                    "candidate_sha256": candidate_sha256,
                    "model_id": model_id,
                    "decoding_sha256": decoding_sha256,
                }
            )
            for existing in leases:
                if existing.lease_key() == run_key:
                    return existing.model_copy(update={"reused": True})
            used = sum(
                1
                for item in leases
                if item.holdout_partition_sha256 == holdout_partition_sha256
            )
            if used >= max_holdout_reads:
                raise AgentHarnessError.from_code(
                    ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                    f"Holdout budget exhausted ({used}/{max_holdout_reads} slots used for partition {holdout_partition_sha256[:12]}).",
                    {
                        "holdout_partition_sha256": holdout_partition_sha256,
                        "used_slots": used,
                        "max_slots": max_holdout_reads,
                    },
                )
            lease = HoldoutLease(
                lease_id=f"lease_{run_key[:12]}",
                holdout_partition_sha256=holdout_partition_sha256,
                candidate_sha256=candidate_sha256,
                model_id=model_id,
                decoding_sha256=decoding_sha256,
                slot_index=used + 1,
                max_slots=max_holdout_reads,
                reused=False,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            leases.append(lease)
            self._save_leases(leases)
            return lease


def acquire_holdout_lease(
    ledger_path: Path | str,
    *,
    holdout_partition_sha256: str,
    candidate_sha256: str,
    model_id: str,
    decoding_sha256: str,
    max_holdout_reads: int = 1,
) -> HoldoutLease:
    return HoldoutLeaseStore(ledger_path).acquire(
        holdout_partition_sha256=holdout_partition_sha256,
        candidate_sha256=candidate_sha256,
        model_id=model_id,
        decoding_sha256=decoding_sha256,
        max_holdout_reads=max_holdout_reads,
    )


def required_confirmation_slices(
    campaign: CampaignSpecV1,
    selected_levels: Mapping[str, int],
    available_slices: Sequence[str] | None = None,
) -> list[str]:
    """Compute required holdout slices from edited surfaces (global edits require ALL slices)."""
    inc_levels = campaign.incumbent_levels()
    edited = [
        f
        for f in campaign.factors
        if int(selected_levels.get(f.factor_id, inc_levels[f.factor_id]))
        != inc_levels[f.factor_id]
    ]
    global_edit = any(f.is_global_surface for f in edited) or (
        not edited and campaign.surface_type != SurfaceType.SKILL_MD
    )
    if global_edit:
        return sorted(
            {
                campaign.slice_id,
                *(s for s in (available_slices or ()) if str(s).strip()),
            }
        )
    return [campaign.slice_id]


def build_round_summary(
    campaign: CampaignSpecV1,
    round_id: str,
    attribution: ScreeningAttributionResult,
    *,
    vertex: VertexCheckResult | None = None,
    triage: TriageDiagnostics | None = None,
    cost_usd: float = 0.0,
    cache_hit_ratio: float = 0.0,
    artifact_paths: Mapping[str, str] | None = None,
    warnings: Sequence[str] = (),
    diagnostics: Sequence[str] = (),
    max_bytes: int = MAX_ROUND_SUMMARY_BYTES,
) -> RoundSummaryV1:
    """Build a Context-Firewall ``RoundSummaryV1`` strictly bounded to ``<= 4,096`` UTF-8 bytes."""
    all_diags = (
        list(diagnostics)
        + list(attribution.diagnostics)
        + (list(triage.diagnostics) if triage else [])
    )
    if vertex and vertex.reason:
        all_diags.append(f"vertex:{vertex.status}:{vertex.reason}")
    summary = RoundSummaryV1(
        campaign_id=campaign.campaign_id,
        round_id=round_id,
        slice_id=campaign.slice_id,
        spec_sha256=campaign.spec_sha256(),
        n_sessions=attribution.n_sessions,
        n_runs=attribution.n_runs,
        noise_floor_rms=attribution.noise_floor_rms,
        rho_empirical=triage.rho_empirical if triage else None,
        item_flaky_count=len(triage.flaky_checkpoint_ids) if triage else 0,
        factors=list(attribution.factor_summaries),
        synthesized_levels=dict(attribution.synthesized_levels),
        vertex_status=vertex.status if vertex else "SKIPPED",
        vertex_delta=vertex.vertex_delta if vertex else None,
        safety_regressions=vertex.safety_regressions if vertex else 0,
        incumbent_failures=dict(triage.incumbent_failures) if triage else {},
        candidate_regressions=dict(vertex.candidate_regressions) if vertex else {},
        diagnostics=all_diags,
        warnings=list(attribution.warnings) + list(warnings),
        early_stop_recommended=bool(
            vertex and vertex.status in ("VERTEX_CONFLICT", "SAFETY_REGRESSION")
        ),
        cost_usd=cost_usd,
        cache_hit_ratio=cache_hit_ratio,
        artifact_paths=dict(artifact_paths or {}),
    )
    return summary.compact(max_bytes=max_bytes)


def build_verdict_stability_envelope(
    campaign: CampaignSpecV1,
    *,
    candidate_bundle_sha256: str,
    returned_model_version: str | None = None,
    holdout_lease: HoldoutLease | None = None,
    dataset_partition_hash: str | None = None,
    perturbation_env_ids: Sequence[str] = (),
    algorithm_version: str | None = None,
) -> OperatingEnvelopeSpec:
    """Build the canonical ``OperatingEnvelopeSpec`` binding a stability certificate to a confirmation verdict."""
    eff_partition_hash = (
        holdout_lease.holdout_partition_sha256
        if holdout_lease is not None
        else (dataset_partition_hash or "")
    )
    kwargs: dict[str, Any] = {
        "task_id": campaign.campaign_id,
        "model_id": campaign.model_id,
        "model_version": returned_model_version or campaign.model_id,
        "dataset_partition_hash": eff_partition_hash,
        "parser_hash": campaign.scoring.policy_sha256(),
        "perturbation_env_ids": sorted(set(perturbation_env_ids)),
        "maximize": True,
        "prompt_sha256": candidate_bundle_sha256,
        "decoding_config": dict(campaign.decoding_config),
    }
    if algorithm_version is not None:
        kwargs["algorithm_version"] = algorithm_version
    return OperatingEnvelopeSpec(**kwargs)


def evaluate_confirmation(
    campaign: CampaignSpecV1,
    incumbent_cells: Sequence[ReplayCellResult],
    candidate_cells: Sequence[ReplayCellResult],
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    base_commit_sha: str,
    base_bundle_sha256: str,
    candidate_bundle_sha256: str,
    candidate_patch_sha256: str,
    selected_levels: Mapping[str, int],
    factor_decisions: Mapping[str, FactorDecision] | None = None,
    holdout_lease: HoldoutLease | None = None,
    vertex_result: VertexCheckResult | None = None,
    required_slices: Sequence[str] | None = None,
    cell_scorer: CellScorer | None = None,
    stability_certificate: Any = None,
    screening_noise_floor_rms: float | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> VerdictV1:
    """Evaluate paired holdout confirmation results with exact Gaffke NI and emit a fail-closed ``VerdictV1``."""
    cp_by_id = {cp.checkpoint_id: cp for cp in checkpoints}
    inc_cp = _group_scores_by_checkpoint(
        incumbent_cells, cp_by_id, campaign.scoring, cell_scorer
    )
    cand_cp = _group_scores_by_checkpoint(
        candidate_cells, cp_by_id, campaign.scoring, cell_scorer
    )
    matched_cps = sorted(set(inc_cp) & set(cand_cp))

    # Cluster paired deltas by session_id
    sess_inc: dict[str, list[float]] = {}
    sess_cand: dict[str, list[float]] = {}
    for cid in matched_cps:
        sid = cp_by_id[cid].session_id
        sess_inc.setdefault(sid, []).append(inc_cp[cid][0])
        sess_cand.setdefault(sid, []).append(cand_cp[cid][0])
    matched_sessions = sorted(set(sess_inc) & set(sess_cand))
    n_sessions = len(matched_sessions)
    diffs = np.array(
        [
            float(np.mean(sess_cand[s])) - float(np.mean(sess_inc[s]))
            for s in matched_sessions
        ],
        dtype=float,
    )

    quality_delta = float(np.mean(diffs)) if n_sessions > 0 else 0.0
    if n_sessions >= 2:
        se = float(np.std(diffs, ddof=1) / math.sqrt(n_sessions))
        crit = (
            float(scipy_stats.t.ppf(1.0 - campaign.alpha / 2.0, df=n_sessions - 1))
            if se > 0.0
            else 0.0
        )
        ci95: tuple[float, float] | None = (
            quality_delta - crit * se,
            quality_delta + crit * se,
        )
    else:
        se = 0.0
        ci95 = (quality_delta, quality_delta) if n_sessions == 1 else None

    # Exact Gaffke finite-sample holdout non-inferiority on negated paired diffs:
    # H0: E[cand - inc] <= -m_eq  <=>  E[-(cand - inc)] >= m_eq.
    if n_sessions >= 1:
        neg_diffs = -diffs
        ni_p_val = float(
            gaffke_p_upper(neg_diffs, campaign.equivalence_margin, upper=1.0)
        )
        ni_p: float | None = ni_p_val
        ni_lcb: float | None = float(
            -gaffke_ucb(neg_diffs, alpha=campaign.alpha, upper=1.0, lower=-1.0)
        )
        ni_passed = bool(n_sessions >= 2 and ni_p_val < campaign.alpha)
    else:
        ni_p = None
        ni_lcb = None
        ni_passed = False

    safety_regs = sum(
        1
        for cid in matched_cps
        if (not cand_cp[cid][1] and inc_cp[cid][1])
        or (cand_cp[cid][3] < inc_cp[cid][3] - 1e-12)
    )
    safety_passed = safety_regs == 0
    slices_eval = sorted({cp_by_id[cid].slice_id for cid in matched_cps})
    versions = sorted(
        {
            c.response.returned_model_version
            for c in (*incumbent_cells, *candidate_cells)
            if c.response.returned_model_version
        }
    )
    returned_model_version = versions[0] if len(versions) == 1 else None

    serialized_cert: dict[str, Any] | None = None
    cert_valid_passing = False
    cert_genuine_drop = False
    cert_mismatch = False
    if stability_certificate is not None:
        parsed_cert: PromptStabilityCertificate | None = None
        try:
            parsed_cert = (
                stability_certificate
                if isinstance(stability_certificate, PromptStabilityCertificate)
                else PromptStabilityCertificate.model_validate(stability_certificate)
            )
            serialized_cert = parsed_cert.model_dump(mode="json")
        except Exception:
            cert_mismatch = True

        if parsed_cert is not None:
            expected_env = build_verdict_stability_envelope(
                campaign,
                candidate_bundle_sha256=candidate_bundle_sha256,
                returned_model_version=returned_model_version,
                holdout_lease=holdout_lease,
                dataset_partition_hash=(
                    None
                    if holdout_lease is not None
                    else (
                        canonical_partition_sha256(checkpoints) if checkpoints else ""
                    )
                ),
                perturbation_env_ids=parsed_cert.envelope.perturbation_env_ids,
            )
            val_res = parsed_cert.validate_request(
                expected_env,
                has_confirmation_validation=True,
                max_epsilon=campaign.epsilon_stability,
                strict=False,
                require_prompt_digest=True,
            )
            if any(
                r.startswith("genuine_perturbation_drop:")
                for r in val_res.mismatch_reasons
            ):
                cert_genuine_drop = True
            elif parsed_cert.is_passing_within_envelope and val_res.valid:
                cert_valid_passing = True
            elif any(
                r.endswith("_mismatch")
                or "_mismatch:" in r
                or r.startswith(
                    (
                        "missing_",
                        "empty_",
                        "drift:",
                        "schema_version_invalid:",
                        "request_schema_version_invalid:",
                        "invalid_",
                        "non_finite_",
                        "epsilon_exceeds_max:",
                    )
                )
                for r in val_res.mismatch_reasons
            ):
                cert_mismatch = True

    ci_negative = ci95 is not None and math.isfinite(ci95[1]) and ci95[1] < 0.0
    default_confirm_floor = max(
        TIER1_MIN_SESSIONS,
        _min_bounded_items_for_margin(campaign.alpha, campaign.equivalence_margin),
    )
    confirm_floor_req = (
        int(campaign.min_confirm_sessions)
        if (
            campaign.target_evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
            and campaign.min_confirm_sessions is not None
            and campaign.min_confirm_sessions > default_confirm_floor
        )
        else TIER1_MIN_SESSIONS
    )
    stab_floor = max(
        TIER2_MIN_SESSIONS,
        cert_min_n_zero_flip(campaign.alpha, campaign.epsilon_stability),
        (
            (campaign.min_confirm_sessions or 0)
            if campaign.target_evidence_tier == EvidenceTier.STABILITY_CERTIFIED
            else 0
        ),
    )
    if ni_passed and cert_valid_passing and n_sessions >= stab_floor:
        tier = EvidenceTier.STABILITY_CERTIFIED
    elif ni_passed and n_sessions >= confirm_floor_req:
        tier = EvidenceTier.CONFIRMATION_VALIDATED
    elif (
        n_sessions >= TIER1_MIN_SESSIONS
        and safety_passed
        and quality_delta >= -campaign.equivalence_margin
        and not ci_negative
    ):
        tier = EvidenceTier.SMOKE_NO_REGRESSION
    else:
        tier = EvidenceTier.CONTRACT_VERIFIED

    codes: list[ErrorCode] = []
    if vertex_result is not None:
        if vertex_result.status == "VERTEX_CONFLICT":
            codes.append(ErrorCode.VERTEX_CONFLICT)
        if (
            vertex_result.status == "SAFETY_REGRESSION"
            or ErrorCode.SAFETY_REGRESSION in vertex_result.failure_codes
            or vertex_result.safety_regressions > 0
        ):
            codes.append(ErrorCode.SAFETY_REGRESSION)
    if not safety_passed and ErrorCode.SAFETY_REGRESSION not in codes:
        codes.append(ErrorCode.SAFETY_REGRESSION)
    if required_slices is not None and not set(required_slices).issubset(
        set(slices_eval)
    ):
        codes.append(ErrorCode.BLAST_RADIUS_UNCOVERED)
    if len(versions) > 1:
        codes.append(ErrorCode.MODEL_VERSION_DRIFT)
    if cert_genuine_drop:
        codes.append(ErrorCode.GENUINE_DROP_BLOCKED)
    if cert_mismatch:
        codes.append(ErrorCode.ARTIFACT_HASH_MISMATCH)
    if (
        campaign.target_evidence_tier.rank >= EvidenceTier.CONFIRMATION_VALIDATED.rank
        and not ni_passed
    ):
        codes.append(ErrorCode.NONINFERIORITY_NOT_PROVEN)

    smoke_floor_req = (
        max(TIER1_MIN_SESSIONS, campaign.min_confirm_sessions or TIER1_MIN_SESSIONS)
        if campaign.target_evidence_tier == EvidenceTier.SMOKE_NO_REGRESSION
        else 0
    )
    min_session_req = (
        confirm_floor_req
        if campaign.target_evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
        else smoke_floor_req
    )
    meets_target = tier.rank >= campaign.target_evidence_tier.rank and (
        n_sessions >= min_session_req
    )
    if not meets_target:
        codes.append(ErrorCode.TIER_BELOW_MINIMUM)
    if n_sessions == 0:
        codes.append(ErrorCode.INSUFFICIENT_EVIDENCE)
    if (
        n_sessions > 0
        and quality_delta < -campaign.equivalence_margin
        and ErrorCode.GENUINE_DROP_BLOCKED not in codes
    ):
        codes.append(ErrorCode.GENUINE_DROP_BLOCKED)
    if n_sessions > 0 and ci_negative:
        codes.append(ErrorCode.QUALITY_REGRESSION)

    inc_levels = campaign.incumbent_levels()
    tok_delta = sum(
        _signed_factor_token_delta(
            f,
            int(selected_levels.get(f.factor_id, inc_levels[f.factor_id])),
            inc_levels[f.factor_id],
        )
        for f in campaign.factors
    )
    promotable = n_sessions > 0 and safety_passed and not codes and meets_target
    verdict_metadata = dict(extra_metadata or {})
    verdict_metadata.setdefault("ci_level", round(1.0 - float(campaign.alpha), 10))
    return VerdictV1(
        campaign_id=campaign.campaign_id,
        spec_sha256=campaign.spec_sha256(),
        base_commit_sha=base_commit_sha,
        base_bundle_sha256=base_bundle_sha256,
        candidate_bundle_sha256=candidate_bundle_sha256,
        candidate_patch_sha256=candidate_patch_sha256,
        model_id=campaign.model_id,
        returned_model_version=returned_model_version,
        decoding_sha256=campaign.decoding_sha256(),
        parser_hash=campaign.scoring.policy_sha256(),
        evidence_tier=tier,
        safety_passed=safety_passed,
        safety_regressions=safety_regs,
        promotable=promotable,
        failure_codes=codes,
        holdout_lease=holdout_lease,
        factor_decisions=dict(factor_decisions or {}),
        selected_levels={str(k): int(v) for k, v in selected_levels.items()},
        quality_delta=quality_delta,
        quality_ci95=ci95,
        noninferiority_p_value=ni_p,
        noninferiority_lower_bound=ni_lcb,
        noninferiority_passed=ni_passed,
        confirmation_se=se if n_sessions >= 1 else None,
        noise_floor_rms=screening_noise_floor_rms,
        token_delta=tok_delta,
        n_confirm_sessions=n_sessions,
        slices_evaluated=slices_eval,
        stability_certificate=serialized_cert,
        metadata=verdict_metadata,
    )


__all__ = [
    "CellScorer",
    "TriageDiagnostics",
    "ScreeningAttributionResult",
    "VertexCheckResult",
    "select_screening_design",
    "enforce_session_independence",
    "score_cell",
    "triage_incumbent_flakiness",
    "build_agent_coverage_map",
    "run_screening_attribution",
    "check_synthesized_vertex",
    "HoldoutLeaseStore",
    "acquire_holdout_lease",
    "required_confirmation_slices",
    "build_round_summary",
    "build_verdict_stability_envelope",
    "evaluate_confirmation",
]
