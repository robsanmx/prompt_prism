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

from ..analysis.diagnostics import (
    CalibratedAttributionAudit,
    run_calibrated_attribution_audit,
)
from ..core.factors import Factor
from ..core.fs import atomic_write_text, exclusive_file_lock
from ..core.models import (
    DesignMatrix,
    OperatingEnvelopeSpec,
    PromptStabilityCertificate,
)
from ..core.schema import canonical_json_sha256
from ..design.generators import FullFactorialGenerator
from ..design.recommender import recommend_design
from .errors import AgentHarnessError, ErrorCode
from .models import (
    MAX_ROUND_SUMMARY_BYTES,
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    FactorDecision,
    FactorSpec,
    FactorSummary,
    HoldoutLease,
    RoundSummaryV1,
    ScoringPolicy,
    SurfaceType,
    VerdictV1,
    canonical_partition_sha256,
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
    noise_floor_rms: float = 0.0
    n_sessions: int = 0
    n_runs: int = 0
    warnings: list[str] = Field(default_factory=list)


class VertexCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["PASS", "SAFETY_REGRESSION", "VERTEX_CONFLICT", "SKIPPED"]
    vertex_delta: float = 0.0
    expected_additive_delta: float = 0.0
    additive_discrepancy: float = 0.0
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
    kept, dropped, dup_keys = [], [], []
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


def run_screening_attribution(
    campaign: CampaignSpecV1,
    cells: Sequence[ReplayCellResult],
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    cell_scorer: CellScorer | None = None,
    n_sign_flip: int = 500,
    seed: int = 42,
    strict_independence: bool = False,
) -> ScreeningAttributionResult:
    """Wrap ``run_calibrated_attribution_audit`` over native ``{0, 1}`` screening cells (all items kept)."""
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
            "arm_id": cell.arm_id,
            target_col: sc,
            "_safety_ok": 1.0 if safe else 0.0,
        }
        for fid in factor_ids:
            row[fid] = int(cell.levels[fid])
        rows.append(row)

    df = pd.DataFrame(rows)
    tok_costs = {
        f.factor_id: int(f.token_estimate)
        for f in campaign.factors
        if f.token_estimate is not None
    }
    audit = run_calibrated_attribution_audit(
        data=df,
        factor_cols=factor_ids,
        target_col=target_col,
        sample_col="session_id",
        alpha=campaign.alpha,
        maximize=True,
        equivalence_margin=campaign.equivalence_margin,
        token_costs=tok_costs or None,
        n_sign_flip=n_sign_flip,
        seed=seed,
        bounded_unit_interval=True,
        model_id=campaign.model_id,
    )

    diag_by_id = {d.factor_id: d for d in audit.factors}
    summaries: list[FactorSummary] = []
    decisions: dict[str, FactorDecision] = {}
    synth_levels: dict[str, int] = {}
    expected_delta = 0.0

    for f in campaign.factors:
        d = diag_by_id[f.factor_id]
        s0 = float(df.loc[df[f.factor_id] == 0, "_safety_ok"].mean())
        s1 = float(df.loc[df[f.factor_id] == 1, "_safety_ok"].mean())
        safety_critical = s0 < s1 - 1e-12

        if safety_critical or d.pruning_verdict in (
            "KEEP",
            "KEEP_TARGETED",
            "CONFLICT_REVIEW",
        ):
            dec = FactorDecision.KEEP
        elif d.pruning_verdict == "REMOVE_HARMFUL":
            dec = FactorDecision.REMOVE_HARMFUL
        elif (
            d.pruning_verdict == "SAFE_TO_PRUNE"
            and d.ci95_high < campaign.equivalence_margin
            and d.effect_delta < campaign.equivalence_margin
        ):
            dec = FactorDecision.SAFE_TO_PRUNE
        else:
            dec = FactorDecision.INSUFFICIENT_EVIDENCE

        decisions[f.factor_id] = dec
        remove = dec in (FactorDecision.REMOVE_HARMFUL, FactorDecision.SAFE_TO_PRUNE)
        synth_levels[f.factor_id] = 0 if remove else 1
        if remove:
            expected_delta += -float(d.effect_delta)
        tok_delta = -(f.token_estimate or 0) if remove else 0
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

    return ScreeningAttributionResult(
        audit=audit,
        factor_summaries=summaries,
        factor_decisions=decisions,
        synthesized_levels=synth_levels,
        expected_additive_delta=expected_delta,
        noise_floor_rms=float(audit.noise_floor.rms_item_noise),
        n_sessions=int(audit.n_items),
        n_runs=int(audit.n_runs),
        warnings=list(audit.warnings),
    )


def _group_scores_by_checkpoint(
    cells: Sequence[ReplayCellResult],
    cp_by_id: Mapping[str, CheckpointRecordV1],
    policy: ScoringPolicy,
    cell_scorer: CellScorer | None,
) -> dict[str, tuple[float, bool, str | None]]:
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
    collapse_tolerance: float | None = None,
    cell_scorer: CellScorer | None = None,
    raise_on_conflict: bool = False,
) -> VertexCheckResult:
    """Active 1-arm synthesized-vertex gate separating ``SAFETY_REGRESSION`` from ``VERTEX_CONFLICT``."""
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
    deltas = [vrt[cid][0] - inc[cid][0] for cid in matched]
    vertex_delta = float(np.mean(deltas))
    discrepancy = vertex_delta - float(expected_additive_delta)
    safety_regs = sum(1 for cid in matched if not vrt[cid][1] and inc[cid][1])
    repairs = sum(1 for d in deltas if d > 1e-9)
    regressions = sum(1 for d in deltas if d < -1e-9)
    cand_reg_counts: dict[str, int] = {}
    for cid in matched:
        if vrt[cid][0] < inc[cid][0] - 1e-9 or (not vrt[cid][1] and inc[cid][1]):
            tag = vrt[cid][2] or "candidate_regression"
            cand_reg_counts[tag] = cand_reg_counts.get(tag, 0) + 1

    codes: list[ErrorCode] = []
    reasons: list[str] = []
    if safety_regs > 0:
        codes.append(ErrorCode.SAFETY_REGRESSION)
        reasons.append(f"{safety_regs} safety regression(s)")
    if vertex_delta < -tol or discrepancy < -tol:
        codes.append(ErrorCode.VERTEX_CONFLICT)
        reasons.append(
            f"additive collapse (vertex_delta={vertex_delta:+.4f}, expected={expected_additive_delta:+.4f}, tol={tol:.4f})"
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
            expected_additive_delta=expected_additive_delta,
            additive_discrepancy=discrepancy,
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

    return VertexCheckResult(
        status="PASS",
        vertex_delta=vertex_delta,
        expected_additive_delta=expected_additive_delta,
        additive_discrepancy=discrepancy,
        safety_regressions=0,
        paired_repairs=repairs,
        paired_regressions=regressions,
        candidate_regressions=cand_reg_counts,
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
    edited = [
        f for f in campaign.factors if int(selected_levels.get(f.factor_id, 1)) == 0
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
    all_diags = list(diagnostics) + (list(triage.diagnostics) if triage else [])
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
) -> VerdictV1:
    """Evaluate paired holdout confirmation results and emit a fail-closed ``VerdictV1``."""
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
        ci95 = (quality_delta - crit * se, quality_delta + crit * se)
    else:
        se = 0.0
        ci95 = (quality_delta, quality_delta) if n_sessions == 1 else None

    safety_regs = sum(
        1 for cid in matched_cps if not cand_cp[cid][1] and inc_cp[cid][1]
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

    base_tier = campaign.attainable_tier(n_sessions)
    if base_tier == EvidenceTier.STABILITY_CERTIFIED and not cert_valid_passing:
        tier = EvidenceTier.CONFIRMATION_VALIDATED
    else:
        tier = base_tier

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
    meets_target = (
        campaign.meets_target_tier(n_sessions)
        and tier.rank >= campaign.target_evidence_tier.rank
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
    if n_sessions > 0 and ci95 is not None and math.isfinite(ci95[1]) and ci95[1] < 0.0:
        codes.append(ErrorCode.QUALITY_REGRESSION)

    tok_delta = -sum(
        (f.token_estimate or 0)
        for f in campaign.factors
        if int(selected_levels.get(f.factor_id, 1)) == 0
    )
    promotable = n_sessions > 0 and safety_passed and not codes and meets_target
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
        noise_floor_rms=se,
        token_delta=tok_delta,
        n_confirm_sessions=n_sessions,
        slices_evaluated=slices_eval,
        stability_certificate=serialized_cert,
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
    "run_screening_attribution",
    "check_synthesized_vertex",
    "HoldoutLeaseStore",
    "acquire_holdout_lease",
    "required_confirmation_slices",
    "build_round_summary",
    "build_verdict_stability_envelope",
    "evaluate_confirmation",
]
