"""High-level ergonomic Python facade (``AgentAudit``) for ``prompt_prism.agent``."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, AbstractSet, Any, Callable, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core.fs import atomic_write_text
from ..core.schema import canonical_json_sha256
from ._audit_verify import (
    _COMMIT_SHA_RE,
    AgentVerifyResult,
    _apply_patch_in_temp_dir,
    _git_run,
    _git_show_file,
    _infer_levels_from_patched_files,
    _read_patch_bytes,
    _resolve_git_context,
    load_campaign_yaml,
    verify_promotion_artifacts,
)
from .errors import AgentHarnessError, ErrorCode
from .models import (
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    FactorDecision,
    HoldoutLease,
    RoundSummaryV1,
    SurfaceType,
    VerdictV1,
    canonical_bundle_sha256,
    canonical_partition_sha256,
)
from .workspace import (
    auto_slice_campaign,
    build_arm_payload,
    emit_unified_diff,
    read_repo_file,
    splice_campaign,
    validate_locklist,
)

if TYPE_CHECKING:
    from ..core.llm import LLMClient
    from ..core.models import DesignMatrix
    from .business_impact import BusinessImpactReport
    from .distill import DistillConfig, DistillResult
    from .epochs import AlphaSpendingPolicy, EpochPlan, EpochRecordV1
    from .runner import CostEstimate, ReplayArm, ReplayCellResult
    from .stats import (
        ScreeningAttributionResult,
        TriageDiagnostics,
        VertexCheckResult,
    )

CheckpointInput = Path | str | Sequence[CheckpointRecordV1]


def _ensure_plan_result_rebuilt() -> None:
    if AgentPlanResult.__pydantic_complete__:
        return
    from ..core.models import DesignMatrix
    from .runner import CostEstimate, ReplayArm

    AgentPlanResult.model_rebuild(
        _types_namespace={
            "DesignMatrix": DesignMatrix,
            "ReplayArm": ReplayArm,
            "CostEstimate": CostEstimate,
        }
    )


def _ensure_screen_result_rebuilt() -> None:
    if AgentScreenResult.__pydantic_complete__:
        return
    from .stats import (
        ScreeningAttributionResult,
        TriageDiagnostics,
        VertexCheckResult,
    )

    AgentScreenResult.model_rebuild(
        _types_namespace={
            "ScreeningAttributionResult": ScreeningAttributionResult,
            "VertexCheckResult": VertexCheckResult,
            "TriageDiagnostics": TriageDiagnostics,
        }
    )


class AgentPlanResult(BaseModel):
    """Typed pre-flight planning preview returned by ``AgentAudit.plan()``."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    campaign_id: str
    spec_sha256: str
    design: DesignMatrix
    arms: list[ReplayArm]
    design_plan_id: str
    design_resolution: int | None = None
    num_factors: int
    num_arms: int
    n_screen_checkpoints: int
    n_screen_sessions: int
    deduplicated_screen_ids: list[str] = Field(default_factory=list)
    dropped_checkpoint_ids: list[str] = Field(default_factory=list)
    screen_cost_estimate: CostEstimate
    holdout_cost_estimate: CostEstimate | None = None
    n_holdout_sessions: int | None = None
    target_evidence_tier: EvidenceTier
    attainable_tier: EvidenceTier | None = None
    meets_target_tier: bool | None = None
    within_budget: bool

    if not TYPE_CHECKING:

        def __init__(self, **data: Any) -> None:
            _ensure_plan_result_rebuilt()
            super().__init__(**data)


class AgentScreenResult(BaseModel):
    """Typed screening result returned by ``AgentAudit.screen()``."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    summary: RoundSummaryV1
    patch: str
    attribution: ScreeningAttributionResult
    vertex: VertexCheckResult
    triage: TriageDiagnostics | None = None
    cost_usd: float = Field(default=0.0, ge=0.0)
    cache_hit_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    truncated_count: int = Field(default=0, ge=0)
    patch_path: Path | None = None
    summary_path: Path | None = None

    if not TYPE_CHECKING:

        def __init__(self, **data: Any) -> None:
            _ensure_screen_result_rebuilt()
            super().__init__(**data)


def _ensure_distill_result_rebuilt() -> None:
    if AgentDistillResult.__pydantic_complete__:
        return
    from .distill import DistillResult

    AgentDistillResult.model_rebuild(
        _types_namespace={"DistillResult": DistillResult}
    )


def _ensure_consolidate_result_rebuilt() -> None:
    if AgentConsolidateResult.__pydantic_complete__:
        return
    from .epochs import EpochPlan, EpochRecordV1

    _ensure_distill_result_rebuilt()
    _ensure_screen_result_rebuilt()
    AgentConsolidateResult.model_rebuild(
        _types_namespace={
            "EpochPlan": EpochPlan,
            "EpochRecordV1": EpochRecordV1,
            "AgentDistillResult": AgentDistillResult,
            "AgentScreenResult": AgentScreenResult,
        }
    )


class AgentDistillResult(BaseModel):
    """Typed upstream distillation result returned by ``AgentAudit.distill()``."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    distill_result: DistillResult
    campaign: CampaignSpecV1
    campaign_path: Path | None = None
    accepted_count: int = Field(default=0, ge=0)
    rejected_count: int = Field(default=0, ge=0)
    estimated_added_tokens: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)

    if not TYPE_CHECKING:

        def __init__(self, **data: Any) -> None:
            _ensure_distill_result_rebuilt()
            super().__init__(**data)


class AgentConsolidateResult(BaseModel):
    """Typed single-epoch sleep-time consolidation result returned by ``AgentAudit.consolidate()``."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    epoch_plan: EpochPlan
    epoch_record: EpochRecordV1
    campaign: CampaignSpecV1
    distill: AgentDistillResult | None = None
    screen: AgentScreenResult
    verdict: VerdictV1
    verification: AgentVerifyResult | None = None
    campaign_path: Path | None = None
    patch_path: Path | None = None
    summary_path: Path | None = None
    verdict_path: Path | None = None
    epoch_ledger_path: Path
    promotable: bool = False
    verified: bool = False

    if not TYPE_CHECKING:

        def __init__(self, **data: Any) -> None:
            _ensure_consolidate_result_rebuilt()
            super().__init__(**data)


def _carry_forward_vertex_result(
    summary: RoundSummaryV1,
) -> VertexCheckResult | None:
    """Reconstruct carry-forward blocking ``VertexCheckResult`` from ``RoundSummaryV1``."""
    from .stats import VertexCheckResult

    if summary.vertex_status == "VERTEX_CONFLICT":
        v_codes = [ErrorCode.VERTEX_CONFLICT]
        if summary.safety_regressions > 0:
            v_codes.append(ErrorCode.SAFETY_REGRESSION)
        return VertexCheckResult(
            status="VERTEX_CONFLICT",
            vertex_delta=summary.vertex_delta or 0.0,
            safety_regressions=summary.safety_regressions,
            failure_codes=v_codes,
            reason="Carry-forward VERTEX_CONFLICT from round_summary.json",
        )
    if summary.vertex_status == "SAFETY_REGRESSION" or summary.safety_regressions > 0:
        return VertexCheckResult(
            status="SAFETY_REGRESSION",
            vertex_delta=summary.vertex_delta or 0.0,
            safety_regressions=summary.safety_regressions,
            failure_codes=[ErrorCode.SAFETY_REGRESSION],
            reason="Carry-forward SAFETY_REGRESSION from round_summary.json",
        )
    return None


def _resolve_round_summary(
    summary: RoundSummaryV1 | Path | str | None,
) -> RoundSummaryV1 | None:
    if summary is None or isinstance(summary, RoundSummaryV1):
        return summary
    s_path = Path(summary)
    if not s_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Round summary file not found: {s_path}",
            {"summary_path": str(s_path)},
        )
    return RoundSummaryV1.model_validate_json(s_path.read_text(encoding="utf-8"))


class AgentAudit:
    """Ergonomic Python orchestrator for ``SKILL.md``, ``CLAUDE.md``/``AGENTS.md``, and MCP tool audits."""

    def __init__(self, repo_root: Path | str, campaign: CampaignSpecV1) -> None:
        self.repo_root: Path = Path(repo_root).resolve()
        self.campaign: CampaignSpecV1 = campaign
        self._last_screen: AgentScreenResult | None = None

    @classmethod
    def from_artifacts(
        cls,
        repo_root: Path | str,
        artifacts: Sequence[str],
        *,
        surface: SurfaceType | str | None = None,
        model_id: str = "gemini/gemini-2.5-flash",
        equivalence_margin: float = 0.05,
        extra_lock_patterns: Sequence[str] | None = None,
        mcp_granularity: Literal["tool", "tail", "sentence"] = "tail",
        campaign_id: str | None = None,
        allow_uncovered_pruning: bool = False,
        max_heading_level: int = 3,
    ) -> AgentAudit:
        """Auto-slice target repository artifacts into an ``AgentAudit`` instance."""
        root = Path(repo_root).resolve()
        resolved_surface: SurfaceType | None = None
        if surface is not None:
            resolved_surface = (
                surface
                if isinstance(surface, SurfaceType)
                else SurfaceType(str(surface))
            )
        campaign = auto_slice_campaign(
            repo_root=root,
            artifact_paths=artifacts,
            campaign_id=campaign_id,
            surface_type=resolved_surface,
            model_id=model_id,
            extra_lock_patterns=extra_lock_patterns,
            mcp_granularity=mcp_granularity,
            allow_uncovered_pruning=allow_uncovered_pruning,
            max_heading_level=max_heading_level,
        )
        merged = campaign.model_dump(mode="json")
        merged["equivalence_margin"] = float(equivalence_margin)
        merged["allow_uncovered_pruning"] = bool(allow_uncovered_pruning)
        merged["min_confirm_sessions"] = None
        try:
            validated = CampaignSpecV1.model_validate(merged)
        except (ValidationError, ValueError) as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid campaign configuration: {exc}",
            ) from exc
        return cls(repo_root=root, campaign=validated)

    @classmethod
    def from_campaign(
        cls,
        repo_root: Path | str,
        campaign: CampaignSpecV1 | Path | str,
    ) -> AgentAudit:
        """Instantiate an ``AgentAudit`` from a ``CampaignSpecV1`` or ``campaign.yaml`` path."""
        root = Path(repo_root).resolve()
        if isinstance(campaign, CampaignSpecV1):
            return cls(repo_root=root, campaign=campaign)
        return cls(repo_root=root, campaign=load_campaign_yaml(Path(campaign)))

    def _load_checkpoints(self, data: CheckpointInput) -> list[CheckpointRecordV1]:
        if isinstance(data, (str, Path)):
            from .importers import load_checkpoints_jsonl

            cand = Path(data)
            if not cand.is_file():
                rel_cand = self.repo_root / cand
                if rel_cand.is_file():
                    cand = rel_cand
            return load_checkpoints_jsonl(cand)
        return list(data)

    def _resolve_client(
        self, client: LLMClient | None, *, mock: bool
    ) -> LLMClient | None:
        if mock and client is not None:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "mock=True and client are mutually exclusive.",
            )
        if mock:
            from .mock import ClauseAwareMockClient

            return ClauseAwareMockClient()
        return client

    def plan(
        self,
        screen: CheckpointInput,
        holdout: CheckpointInput | None = None,
        *,
        cache_db: Path | str | None = None,
        round_id: str = "round_01",
        max_spend_usd: float | None = None,
    ) -> AgentPlanResult:
        """Preview screening DoE matrix, attainable evidence tier, and cache-aware USD bounds."""
        from .runner import (
            ReplayArm,
            env_id_screen_control,
            estimate_run_cost,
            filter_eligible_checkpoints,
            make_default_payload_builder,
        )
        from .stats import enforce_session_independence, select_screening_design

        _ensure_plan_result_rebuilt()

        raw_screen = self._load_checkpoints(screen)
        screen_cps, dropped_dups = enforce_session_independence(
            raw_screen, strict=False
        )
        design, arms = select_screening_design(self.campaign)
        builder = make_default_payload_builder(self.campaign, self.repo_root)
        eligible_screen, dropped_incompat = filter_eligible_checkpoints(
            screen_cps, arms=arms, arm_payload_builder=builder
        )

        cache_path = Path(cache_db) if cache_db is not None else None
        if cache_path is not None and not cache_path.is_file():
            cache_path = None

        screen_cost = estimate_run_cost(
            self.campaign,
            arms,
            eligible_screen,
            repeats=1,
            env_id=env_id_screen_control(self.campaign.campaign_id, round_id),
            cache_path=cache_path,
            repo_root=self.repo_root,
            arm_payload_builder=builder,
            max_spend_usd=max_spend_usd,
            enforce_budget=False,
        )

        n_holdout_sessions: int | None = None
        attainable_tier: EvidenceTier | None = None
        meets_target: bool | None = None
        holdout_cost: CostEstimate | None = None

        if holdout is not None:
            holdout_cps = self._load_checkpoints(holdout)
            screen_sids = {cp.session_id for cp in eligible_screen}
            holdout_sids = {cp.session_id for cp in holdout_cps}
            if overlap := sorted(screen_sids & holdout_sids):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Screen and holdout splits share {len(overlap)} session_id(s): {overlap[:5]}",
                    {"overlap_sessions": overlap[:10]},
                )
            n_holdout_sessions = len(holdout_sids)
            attainable_tier = self.campaign.attainable_tier(n_holdout_sessions)
            meets_target = self.campaign.meets_target_tier(n_holdout_sessions)
            inc_levels = self.campaign.incumbent_levels()
            inc_arm = ReplayArm(
                arm_id="incumbent",
                levels=inc_levels,
            )
            cand_arm = ReplayArm(
                arm_id="candidate",
                levels={fid: 1 - lvl for fid, lvl in inc_levels.items()},
            )
            holdout_cost = estimate_run_cost(
                self.campaign,
                [inc_arm, cand_arm],
                holdout_cps,
                repeats=self.campaign.confirm_repeats,
                env_id="holdout:plan_preview",
                cache_path=cache_path,
                repo_root=self.repo_root,
                arm_payload_builder=builder,
                max_spend_usd=max_spend_usd,
                enforce_budget=False,
            )

        return AgentPlanResult(
            campaign_id=self.campaign.campaign_id,
            spec_sha256=self.campaign.spec_sha256(),
            design=design,
            arms=arms,
            design_plan_id=design.plan_id,
            design_resolution=design.resolution,
            num_factors=len(self.campaign.factors),
            num_arms=len(arms),
            n_screen_checkpoints=len(eligible_screen),
            n_screen_sessions=len({cp.session_id for cp in eligible_screen}),
            deduplicated_screen_ids=dropped_dups,
            dropped_checkpoint_ids=dropped_incompat,
            screen_cost_estimate=screen_cost,
            holdout_cost_estimate=holdout_cost,
            n_holdout_sessions=n_holdout_sessions,
            target_evidence_tier=self.campaign.target_evidence_tier,
            attainable_tier=attainable_tier,
            meets_target_tier=meets_target,
            within_budget=screen_cost.within_budget,
        )

    def screen(
        self,
        screen: CheckpointInput,
        *,
        client: LLMClient | None = None,
        mock: bool = False,
        out_dir: Path | str | None = None,
        cache_db: Path | str | None = None,
        n_sign_flip: int = 2000,
        max_workers: int | None = None,
        round_id: str = "round_01",
        skip_triage: bool = False,
        seed: int = 42,
        max_spend_usd: float | None = None,
        spend_tracker: Any | None = None,
        precomputed_triage_cells: Sequence[ReplayCellResult] | None = None,
        precomputed_incumbent_cells: Sequence[ReplayCellResult] | None = None,
        fail_on_truncation: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> AgentScreenResult:
        """Run calibrated screening DoE, active synthesized-vertex check, and emit ``candidate.patch``."""
        from .runner import (
            ReplayArm,
            SpendTracker,
            env_id_incumbent_triage,
            env_id_screen_control,
            run_replay_matrix,
        )
        from .stats import (
            VertexCheckResult,
            build_round_summary,
            check_synthesized_vertex,
            enforce_session_independence,
            run_screening_attribution,
            select_screening_design,
            triage_incumbent_flakiness,
        )

        _ensure_screen_result_rebuilt()

        screen_cps, _ = enforce_session_independence(
            self._load_checkpoints(screen), strict=False
        )
        eff_client = self._resolve_client(client, mock=mock)

        out_path: Path | None = Path(out_dir).resolve() if out_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        cache_path: Path | None
        if cache_db is not None:
            cache_path = Path(cache_db)
        elif out_path is not None:
            cache_path = out_path / "replay_cache.sqlite"
        else:
            cache_path = None

        design, arms = select_screening_design(self.campaign)
        inc_levels = self.campaign.incumbent_levels()
        inc_arm = ReplayArm(arm_id="incumbent", levels=inc_levels)

        total_cost = 0.0
        total_cells = 0
        total_cached = 0
        total_truncated = 0
        triage: TriageDiagnostics | None = None
        inc_control_cells: list[ReplayCellResult] | None = (
            list(precomputed_incumbent_cells)
            if precomputed_incumbent_cells is not None
            else None
        )
        eff_budget = float(
            self.campaign.max_spend_usd if max_spend_usd is None else max_spend_usd
        )
        eff_tracker = (
            spend_tracker
            if spend_tracker is not None
            else SpendTracker(budget_usd=eff_budget)
        )

        if not skip_triage:
            if precomputed_triage_cells is not None:
                triage_cells = list(precomputed_triage_cells)
                triage = triage_incumbent_flakiness(
                    triage_cells, screen_cps, self.campaign.scoring
                )
                inc_control_cells = [c for c in triage_cells if c.repeat_idx == 0]
                total_truncated += sum(
                    1
                    for c in triage_cells
                    if isinstance(c.response.metadata, Mapping)
                    and str(c.response.metadata.get("finish_reason") or "").lower()
                    == "length"
                )
            else:
                if on_progress is not None:
                    on_progress(
                        f"Running 2x incumbent flakiness triage on {len(screen_cps)} checkpoints..."
                    )
                triage_run = run_replay_matrix(
                    self.campaign,
                    [inc_arm],
                    screen_cps,
                    repeats=2,
                    env_id=env_id_incumbent_triage(self.campaign.campaign_id, round_id),
                    client=eff_client,
                    cache_path=cache_path,
                    repo_root=self.repo_root,
                    max_spend_usd=max_spend_usd,
                    max_workers=max_workers,
                    spend_tracker=eff_tracker,
                    fail_on_truncation=fail_on_truncation,
                )
                triage = triage_incumbent_flakiness(
                    triage_run.cells, screen_cps, self.campaign.scoring
                )
                inc_control_cells = [c for c in triage_run.cells if c.repeat_idx == 0]
                total_cost += triage_run.actual_cost_usd
                total_cells += len(triage_run.cells)
                total_cached += triage_run.cached_count
                total_truncated += triage_run.truncated_count

        screen_env = env_id_screen_control(self.campaign.campaign_id, round_id)
        if on_progress is not None:
            on_progress(
                f"Running screening DoE ({design.plan_id}, {len(arms)} arms x {len(screen_cps)} checkpoints)..."
            )
        screen_run = run_replay_matrix(
            self.campaign,
            arms,
            screen_cps,
            repeats=1,
            env_id=screen_env,
            client=eff_client,
            cache_path=cache_path,
            repo_root=self.repo_root,
            max_spend_usd=max_spend_usd,
            max_workers=max_workers,
            spend_tracker=eff_tracker,
            fail_on_truncation=fail_on_truncation,
        )
        total_cost += screen_run.actual_cost_usd
        total_cells += len(screen_run.cells)
        total_cached += screen_run.cached_count
        total_truncated += screen_run.truncated_count

        attribution = run_screening_attribution(
            self.campaign,
            screen_run.cells,
            screen_cps,
            n_sign_flip=int(n_sign_flip),
            seed=int(seed),
        )

        synth_levels = dict(attribution.synthesized_levels)
        if synth_levels == inc_levels:
            vertex = VertexCheckResult(
                status="SKIPPED",
                reason="Synthesized levels match incumbent; no changes applied.",
            )
        else:
            if inc_control_cells is None:
                inc_run = run_replay_matrix(
                    self.campaign,
                    [inc_arm],
                    screen_cps,
                    repeats=1,
                    env_id=f"{screen_env}:incumbent",
                    client=eff_client,
                    cache_path=cache_path,
                    repo_root=self.repo_root,
                    max_spend_usd=max_spend_usd,
                    max_workers=max_workers,
                    spend_tracker=eff_tracker,
                    fail_on_truncation=fail_on_truncation,
                )
                inc_control_cells = inc_run.cells
                total_cost += inc_run.actual_cost_usd
                total_cells += len(inc_run.cells)
                total_cached += inc_run.cached_count
                total_truncated += inc_run.truncated_count

            vertex_arm = ReplayArm(arm_id="synthesized_vertex", levels=synth_levels)
            if on_progress is not None:
                on_progress("Running active 1-arm synthesized-vertex check...")
            vertex_run = run_replay_matrix(
                self.campaign,
                [vertex_arm],
                screen_cps,
                repeats=1,
                env_id=f"{screen_env}:vertex",
                client=eff_client,
                cache_path=cache_path,
                repo_root=self.repo_root,
                max_spend_usd=max_spend_usd,
                max_workers=max_workers,
                spend_tracker=eff_tracker,
                fail_on_truncation=fail_on_truncation,
            )
            total_cost += vertex_run.actual_cost_usd
            total_cells += len(vertex_run.cells)
            total_cached += vertex_run.cached_count
            total_truncated += vertex_run.truncated_count
            vertex = check_synthesized_vertex(
                self.campaign,
                inc_control_cells,
                vertex_run.cells,
                screen_cps,
                expected_additive_delta=attribution.expected_additive_delta,
                expected_additive_se=attribution.expected_additive_se,
                session_expected_deltas=attribution.session_expected_deltas,
                raise_on_conflict=False,
            )

        mod_files = splice_campaign(self.campaign, self.repo_root, synth_levels)
        patch_text = emit_unified_diff(self.repo_root, mod_files)

        artifact_paths_map: dict[str, str] = {}
        patch_path: Path | None = None
        summary_path: Path | None = None
        if out_path is not None:
            patch_path = out_path / "candidate.patch"
            summary_path = out_path / "round_summary.json"
            atomic_write_text(patch_path, patch_text, encoding="utf-8")
            artifact_paths_map = {
                "candidate_patch": str(patch_path),
                "round_summary": str(summary_path),
            }

        cache_ratio = (total_cached / total_cells) if total_cells > 0 else 0.0
        extra_warnings: list[str] = []
        if total_truncated > 0:
            extra_warnings.append(
                f"Detected {total_truncated} truncated response(s) with finish_reason='length' "
                "during screening; increase decoding_config['max_tokens']."
            )
        summary = build_round_summary(
            self.campaign,
            round_id,
            attribution,
            vertex=vertex,
            triage=triage,
            cost_usd=round(total_cost, 6),
            cache_hit_ratio=cache_ratio,
            artifact_paths=artifact_paths_map,
            warnings=extra_warnings,
        )
        if summary_path is not None:
            atomic_write_text(
                summary_path, summary.to_bounded_json() + "\n", encoding="utf-8"
            )

        result = AgentScreenResult(
            summary=summary,
            patch=patch_text,
            attribution=attribution,
            vertex=vertex,
            triage=triage,
            cost_usd=round(total_cost, 6),
            cache_hit_ratio=cache_ratio,
            truncated_count=total_truncated,
            patch_path=patch_path,
            summary_path=summary_path,
        )
        self._last_screen = result
        return result

    def _read_clean_base_files(
        self, base_ref: str
    ) -> tuple[str, dict[str, str], list[str]]:
        """Verify tracked campaign and locklist artifacts match committed ``base_ref``."""
        git_top, prefix, base_commit_sha = _resolve_git_context(
            self.repo_root, base_ref
        )
        all_artifact_paths = list(
            dict.fromkeys(
                [
                    *self.campaign.artifact_paths,
                    *(s.file_path for s in self.campaign.immutable_spans),
                ]
            )
        )
        base_files: dict[str, str] = {}
        for rel in all_artifact_paths:
            norm_rel, disk = read_repo_file(self.repo_root, rel)
            committed = _git_show_file(git_top, base_commit_sha, f"{prefix}{norm_rel}")
            if disk != committed:
                raise AgentHarnessError.from_code(
                    ErrorCode.STALE_BASE_REF,
                    f"Working tree file '{norm_rel}' differs from committed base_ref '{base_ref}'; "
                    "commit or stash before confirming.",
                    {"file_path": norm_rel, "base_ref": base_ref},
                )
            base_files[norm_rel] = committed
        return base_commit_sha, base_files, list(self.campaign.artifact_paths)

    def _select_confirmation_checkpoints(
        self,
        holdout_cps: Sequence[CheckpointRecordV1],
        eff_levels: Mapping[str, int],
    ) -> tuple[list[str], list[CheckpointRecordV1]]:
        """Filter holdout checkpoints to required confirmation slices or fail closed."""
        from .stats import required_confirmation_slices

        available_slices = sorted({cp.slice_id for cp in holdout_cps})
        req_slices = required_confirmation_slices(
            self.campaign, eff_levels, available_slices=available_slices
        )
        eval_cps = [cp for cp in holdout_cps if cp.slice_id in set(req_slices)]
        if not set(req_slices).issubset({cp.slice_id for cp in eval_cps}):
            raise AgentHarnessError.from_code(
                ErrorCode.BLAST_RADIUS_UNCOVERED,
                f"Holdout split missing required confirmation slice(s): {req_slices}.",
                {"required_slices": req_slices, "available_slices": available_slices},
            )
        return req_slices, eval_cps

    def confirm(
        self,
        holdout: CheckpointInput,
        *,
        patch: str | Path | None = None,
        selected_levels: Mapping[str, int] | None = None,
        summary: RoundSummaryV1 | Path | str | None = None,
        base_ref: str = "HEAD",
        client: LLMClient | None = None,
        mock: bool = False,
        screen: CheckpointInput | None = None,
        out_dir: Path | str | None = None,
        cache_db: Path | str | None = None,
        max_workers: int | None = None,
        ledger_path: Path | str | None = None,
        max_spend_usd: float | None = None,
        stability_certificate: Any = None,
        spend_tracker: Any | None = None,
        allow_noop_patch: bool = False,
        extra_metadata: Mapping[str, Any] | None = None,
        fail_on_truncation: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> VerdictV1:
        """Run paired holdout confirmation for ``patch``, ``selected_levels``, or ``summary`` at ``base_ref``."""
        from .runner import ReplayArm, SpendTracker, env_id_holdout, run_replay_matrix
        from .stats import (
            acquire_holdout_lease,
            enforce_session_independence,
            evaluate_confirmation,
        )

        if patch is not None and selected_levels is not None:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "Pass either patch or selected_levels to confirm(), not both.",
            )

        holdout_cps, _ = enforce_session_independence(
            self._load_checkpoints(holdout), strict=True
        )

        screen_source: CheckpointInput | None = (
            screen if screen is not None else self.campaign.screen_path
        )
        if screen_source is not None:
            screen_cps = self._load_checkpoints(screen_source)
            screen_sids = {cp.session_id for cp in screen_cps}
            holdout_sids = {cp.session_id for cp in holdout_cps}
            if overlap := sorted(screen_sids & holdout_sids):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Holdout split overlaps screen split on {len(overlap)} session_id(s): {overlap[:5]}",
                    {"overlap_sessions": overlap[:10]},
                )

        resolved_summary = _resolve_round_summary(summary)
        factor_decisions: dict[str, FactorDecision] = {}
        vertex_result: VertexCheckResult | None = None
        screening_noise_floor_rms: float | None = (
            resolved_summary.noise_floor_rms if resolved_summary is not None else None
        )

        if patch is not None:
            patch_bytes = _read_patch_bytes(patch)
            patch_sha = hashlib.sha256(patch_bytes).hexdigest()
            base_commit_sha, base_files, bundle_paths = self._read_clean_base_files(
                base_ref
            )
            bundle_set = set(bundle_paths)
            patched_files = _apply_patch_in_temp_dir(
                base_files, patch_bytes, allowed_patch_paths=bundle_set
            )
            for rel in base_files:
                if rel not in bundle_set and patched_files[rel] != base_files[rel]:
                    raise AgentHarnessError.from_code(
                        ErrorCode.ARTIFACT_HASH_MISMATCH,
                        f"Patch mutated locked-only file outside campaign.artifact_paths: {rel!r}.",
                        {"path": rel},
                    )
            validate_locklist(self.campaign, base_files, patched_files)

            if (
                self._last_screen is not None
                and hashlib.sha256(self._last_screen.patch.encode("utf-8")).hexdigest()
                == patch_sha
            ):
                eff_levels = dict(self._last_screen.attribution.synthesized_levels)
                factor_decisions = dict(self._last_screen.attribution.factor_decisions)
                vertex_result = self._last_screen.vertex
                screening_noise_floor_rms = self._last_screen.summary.noise_floor_rms
            else:
                eff_levels = _infer_levels_from_patched_files(
                    self.campaign, patched_files
                )
            req_slices, eval_cps = self._select_confirmation_checkpoints(
                holdout_cps, eff_levels
            )
        else:
            if selected_levels is not None:
                eff_levels = {str(k): int(v) for k, v in selected_levels.items()}
            elif resolved_summary is not None:
                eff_levels = dict(resolved_summary.synthesized_levels)
                factor_decisions = {
                    f.factor_id: f.decision for f in resolved_summary.factors
                }
                vertex_result = _carry_forward_vertex_result(resolved_summary)
            else:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    "confirm() requires patch, selected_levels, or summary.",
                )

            req_slices, eval_cps = self._select_confirmation_checkpoints(
                holdout_cps, eff_levels
            )

            base_commit_sha, base_files, bundle_paths = self._read_clean_base_files(
                base_ref
            )
            mod_files = splice_campaign(self.campaign, self.repo_root, eff_levels)
            patch_text = emit_unified_diff(self.repo_root, mod_files)
            patch_bytes = patch_text.encode("utf-8")
            patch_sha = hashlib.sha256(patch_bytes).hexdigest()
            patched_files = {**base_files, **mod_files}
            validate_locklist(self.campaign, base_files, patched_files)

        base_bundle = {p: base_files[p] for p in bundle_paths}
        cand_bundle = {p: patched_files[p] for p in bundle_paths}
        base_bundle_sha = canonical_bundle_sha256(base_bundle)
        cand_bundle_sha = canonical_bundle_sha256(cand_bundle)
        if not allow_noop_patch and (
            not patch_bytes.strip() or cand_bundle_sha == base_bundle_sha
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.NO_OP_PATCH,
                "Candidate patch produces no artifact changes relative to base_ref; "
                "refusing to burn a holdout lease on a no-op patch "
                "(pass allow_noop_patch=True to override).",
                {
                    "base_bundle_sha256": base_bundle_sha,
                    "candidate_bundle_sha256": cand_bundle_sha,
                },
            )
        holdout_part_sha = canonical_partition_sha256(eval_cps)

        out_path: Path | None = Path(out_dir).resolve() if out_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                out_path / "candidate.patch",
                patch_bytes.decode("utf-8"),
                encoding="utf-8",
            )

        eff_ledger: Path | None = (
            Path(ledger_path)
            if ledger_path is not None
            else (out_path / "holdout_ledger.json" if out_path is not None else None)
        )
        if eff_ledger is not None:
            lease = acquire_holdout_lease(
                eff_ledger,
                holdout_partition_sha256=holdout_part_sha,
                candidate_sha256=cand_bundle_sha,
                model_id=self.campaign.model_id,
                decoding_sha256=self.campaign.decoding_sha256(),
                max_holdout_reads=self.campaign.max_holdout_reads,
            )
        else:
            run_key = canonical_json_sha256(
                {
                    "holdout_partition_sha256": holdout_part_sha,
                    "candidate_sha256": cand_bundle_sha,
                    "model_id": self.campaign.model_id,
                    "decoding_sha256": self.campaign.decoding_sha256(),
                }
            )
            lease = HoldoutLease(
                lease_id=f"lease_{run_key[:12]}",
                holdout_partition_sha256=holdout_part_sha,
                candidate_sha256=cand_bundle_sha,
                model_id=self.campaign.model_id,
                decoding_sha256=self.campaign.decoding_sha256(),
                slot_index=1,
                max_slots=self.campaign.max_holdout_reads,
                reused=False,
                created_at=datetime.now(timezone.utc).isoformat(),
            )

        if on_progress is not None:
            on_progress(
                f"Holdout lease {lease.lease_id} (slot {lease.slot_index}/{lease.max_slots}, "
                f"reused={lease.reused}); running {self.campaign.confirm_repeats}x paired confirmation "
                f"on {len(eval_cps)} checkpoints..."
            )

        eff_client = self._resolve_client(client, mock=mock)
        cache_path: Path | None
        if cache_db is not None:
            cache_path = Path(cache_db)
        elif out_path is not None:
            cache_path = out_path / "replay_cache.sqlite"
        else:
            cache_path = None

        inc_levels = self.campaign.incumbent_levels()
        inc_arm = ReplayArm(arm_id="incumbent", levels=inc_levels)
        cand_arm = ReplayArm(arm_id="candidate", levels=eff_levels)
        cand_matches_inc = all(
            int(eff_levels.get(f.factor_id, inc_levels[f.factor_id]))
            == inc_levels[f.factor_id]
            for f in self.campaign.factors
        )

        def _confirm_payload_builder(
            cp: CheckpointRecordV1, levels: Mapping[str, int]
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
            is_incumbent = all(
                int(levels.get(f.factor_id, inc_levels[f.factor_id]))
                == inc_levels[f.factor_id]
                for f in self.campaign.factors
            ) and (not cand_matches_inc or cand_bundle == base_bundle)
            surface_files = base_bundle if is_incumbent else cand_bundle
            return build_arm_payload(
                self.campaign, cp, surface_files, base_files=base_bundle
            )

        # If eff_levels matches inc_levels but patch was non-empty (e.g. hand-edited patch),
        # dispatch explicitly per arm by running incumbent and candidate against exact bundles.
        eff_confirm_budget = float(
            self.campaign.max_spend_usd if max_spend_usd is None else max_spend_usd
        )
        confirm_tracker = (
            spend_tracker
            if spend_tracker is not None
            else SpendTracker(budget_usd=eff_confirm_budget)
        )
        if cand_matches_inc and cand_bundle != base_bundle:
            inc_run = run_replay_matrix(
                self.campaign,
                [inc_arm],
                eval_cps,
                repeats=self.campaign.confirm_repeats,
                env_id=env_id_holdout(lease.lease_id),
                client=eff_client,
                cache_path=cache_path,
                arm_payload_builder=lambda cp, _lvl: build_arm_payload(
                    self.campaign, cp, base_bundle, base_files=base_bundle
                ),
                max_spend_usd=max_spend_usd,
                max_workers=max_workers,
                spend_tracker=confirm_tracker,
                fail_on_truncation=fail_on_truncation,
            )
            cand_run = run_replay_matrix(
                self.campaign,
                [cand_arm],
                eval_cps,
                repeats=self.campaign.confirm_repeats,
                env_id=env_id_holdout(lease.lease_id),
                client=eff_client,
                cache_path=cache_path,
                arm_payload_builder=lambda cp, _lvl: build_arm_payload(
                    self.campaign, cp, cand_bundle, base_files=base_bundle
                ),
                max_spend_usd=max_spend_usd,
                max_workers=max_workers,
                spend_tracker=confirm_tracker,
                fail_on_truncation=fail_on_truncation,
            )
            inc_cells = inc_run.cells
            cand_cells = cand_run.cells
            total_cost = inc_run.actual_cost_usd + cand_run.actual_cost_usd
            total_cells = len(inc_cells) + len(cand_cells)
            total_truncated = inc_run.truncated_count + cand_run.truncated_count
            cache_ratio = (
                (inc_run.cached_count + cand_run.cached_count) / total_cells
                if total_cells > 0
                else 0.0
            )
        else:
            run_res = run_replay_matrix(
                self.campaign,
                [inc_arm, cand_arm],
                eval_cps,
                repeats=self.campaign.confirm_repeats,
                env_id=env_id_holdout(lease.lease_id),
                client=eff_client,
                cache_path=cache_path,
                arm_payload_builder=_confirm_payload_builder,
                max_spend_usd=max_spend_usd,
                max_workers=max_workers,
                spend_tracker=confirm_tracker,
                fail_on_truncation=fail_on_truncation,
            )
            inc_cells = [c for c in run_res.cells if c.arm_id == "incumbent"]
            cand_cells = [c for c in run_res.cells if c.arm_id == "candidate"]
            total_cost = run_res.actual_cost_usd
            total_truncated = run_res.truncated_count
            cache_ratio = run_res.cache_hit_ratio

        verdict_meta: dict[str, Any] = {
            "artifact_paths": list(self.campaign.artifact_paths),
            "cost_usd": total_cost,
            "cache_hit_ratio": cache_ratio,
            "truncated_cells": total_truncated,
        }
        if extra_metadata:
            verdict_meta.update(dict(extra_metadata))

        verdict = evaluate_confirmation(
            self.campaign,
            inc_cells,
            cand_cells,
            eval_cps,
            base_commit_sha=base_commit_sha,
            base_bundle_sha256=base_bundle_sha,
            candidate_bundle_sha256=cand_bundle_sha,
            candidate_patch_sha256=patch_sha,
            selected_levels=eff_levels,
            factor_decisions=factor_decisions,
            holdout_lease=lease,
            vertex_result=vertex_result,
            required_slices=req_slices,
            stability_certificate=stability_certificate,
            screening_noise_floor_rms=screening_noise_floor_rms,
            extra_metadata=verdict_meta,
        )
        if out_path is not None:
            atomic_write_text(
                out_path / "verdict.json",
                verdict.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
        return verdict

    def distill(
        self,
        screen_checkpoints: CheckpointInput,
        *,
        client: LLMClient | None = None,
        mock: bool = False,
        config: DistillConfig | None = None,
        incumbent_cells: Sequence[ReplayCellResult] | None = None,
        forbidden_holdout_session_ids: AbstractSet[str] | None = None,
        forbidden_holdout_sha256: str | None = None,
        out_campaign_path: Path | str | None = None,
    ) -> AgentDistillResult:
        """Screen-only upstream distillation producing pre-validated candidate factors (holdout-firewalled)."""
        import yaml

        from .distill import distill_candidates

        _ensure_distill_result_rebuilt()

        if mock and client is not None:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "mock=True and client are mutually exclusive.",
            )

        resolved_screen_path: Path | None = None
        screen_arg: Path | Sequence[CheckpointRecordV1]
        if isinstance(screen_checkpoints, (str, Path)):
            cand = Path(screen_checkpoints)
            if not cand.is_file():
                rel_cand = self.repo_root / cand
                if rel_cand.is_file():
                    cand = rel_cand
            resolved_screen_path = cand
            screen_arg = cand
        else:
            screen_arg = list(screen_checkpoints)

        eff_forbidden_ids: set[str] = set(forbidden_holdout_session_ids or ())
        eff_forbidden_sha: str | None = forbidden_holdout_sha256

        if self.campaign.holdout_path:
            holdout_cand = Path(self.campaign.holdout_path)
            if not holdout_cand.is_file():
                rel_h = self.repo_root / holdout_cand
                if rel_h.is_file():
                    holdout_cand = rel_h
            if (
                resolved_screen_path is not None
                and resolved_screen_path.resolve() == holdout_cand.resolve()
            ):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    "Holdout firewall blocked distill(): screen_checkpoints matches campaign.holdout_path.",
                    {"holdout_path": str(holdout_cand)},
                )
            if holdout_cand.is_file():
                h_cps = self._load_checkpoints(holdout_cand)
                eff_forbidden_ids.update(cp.session_id for cp in h_cps)
                if eff_forbidden_sha is None:
                    eff_forbidden_sha = canonical_partition_sha256(h_cps)

        eff_client = client
        if not mock and eff_client is None and (
            config is None or not config.allow_mock_fallback
        ):
            from .runner import build_default_litellm_client

            eff_client = build_default_litellm_client(self.campaign)

        distill_res = distill_candidates(
            self.campaign,
            self.repo_root,
            screen_arg,
            client=eff_client,
            mock=mock,
            config=config,
            incumbent_cells=incumbent_cells,
            screen_path=resolved_screen_path,
            forbidden_holdout_session_ids=eff_forbidden_ids or None,
            forbidden_holdout_sha256=eff_forbidden_sha,
        )

        saved_path: Path | None = None
        if out_campaign_path is not None:
            saved_path = Path(out_campaign_path).resolve()
            if saved_path.exists() and saved_path.is_dir():
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"out_campaign_path '{saved_path}' is a directory; expected a file path.",
                )
            atomic_write_text(
                saved_path,
                yaml.safe_dump(
                    distill_res.campaign.model_dump(mode="json"),
                    sort_keys=False,
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

        return AgentDistillResult(
            distill_result=distill_res,
            campaign=distill_res.campaign,
            campaign_path=saved_path,
            accepted_count=len(distill_res.accepted_factors),
            rejected_count=len(distill_res.rejected_proposals),
            estimated_added_tokens=distill_res.estimated_added_tokens,
            warnings=list(distill_res.warnings),
        )

    def consolidate(
        self,
        incoming_checkpoints: CheckpointInput | None = None,
        *,
        epoch_ledger_path: Path | str,
        out_dir: Path | str,
        base_ref: str = "HEAD",
        distill: bool = True,
        distill_config: DistillConfig | None = None,
        base_alpha: float | None = None,
        holdout_fraction: float = 0.5,
        min_holdout_sessions: int = 1,
        max_replay_sessions: int | None = None,
        alpha_policy: AlphaSpendingPolicy | str = "fresh_only",
        max_reuse_budget: int = 1,
        seed: int = 42,
        client: LLMClient | None = None,
        distill_client: LLMClient | None = None,
        mock: bool = False,
        cache_db: Path | str | None = None,
        n_sign_flip: int = 2000,
        max_spend_usd: float | None = None,
        max_workers: int | None = None,
        skip_triage: bool = False,
        verify: bool = True,
        min_verify_tier: EvidenceTier | str | None = None,
        active_holdout_checkpoints: CheckpointInput | None = None,
        previous_holdout_checkpoints: CheckpointInput | None = None,
        stability_certificate: Any = None,
        spend_tracker: Any | None = None,
        fail_on_truncation: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> AgentConsolidateResult:
        """Execute one full sleep-time consolidation epoch without mutating live repository files."""
        import yaml

        from .epochs import AlphaSpendingPolicy, EpochHoldoutManager
        from .runner import (
            ReplayArm,
            SpendTracker,
            env_id_incumbent_triage,
            run_replay_matrix,
        )
        from .stats import enforce_session_independence

        _ensure_consolidate_result_rebuilt()

        if mock and client is not None:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "mock=True and client are mutually exclusive.",
            )

        out_path = Path(out_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        ledger_p = Path(epoch_ledger_path).resolve()

        incoming_cps: list[CheckpointRecordV1] = (
            self._load_checkpoints(incoming_checkpoints)
            if incoming_checkpoints is not None
            else []
        )
        active_h_cps: list[CheckpointRecordV1] | None = (
            self._load_checkpoints(active_holdout_checkpoints)
            if active_holdout_checkpoints is not None
            else None
        )
        prev_h_cps: list[CheckpointRecordV1] | None = (
            self._load_checkpoints(previous_holdout_checkpoints)
            if previous_holdout_checkpoints is not None
            else None
        )

        eff_policy = (
            alpha_policy
            if isinstance(alpha_policy, AlphaSpendingPolicy)
            else AlphaSpendingPolicy(str(alpha_policy))
        )
        eff_base_alpha = float(
            self.campaign.alpha if base_alpha is None else base_alpha
        )

        manager = EpochHoldoutManager(ledger_p)
        if on_progress is not None:
            on_progress(
                f"Preparing consolidation epoch (policy={eff_policy.value}, incoming={len(incoming_cps)})..."
            )
        # Stage epoch without committing so failures in distill/screen/confirm or no-op patches
        # never crash-burn seen sessions or alpha-spending slots.
        epoch_plan = manager.prepare_epoch(
            incoming_cps,
            base_alpha=eff_base_alpha,
            holdout_fraction=float(holdout_fraction),
            min_holdout_sessions=int(min_holdout_sessions),
            max_replay_sessions=max_replay_sessions,
            alpha_policy=eff_policy,
            max_reuse_budget=int(max_reuse_budget),
            seed=int(seed),
            out_dir=out_path,
            active_holdout_checkpoints=active_h_cps,
            previous_holdout_checkpoints=prev_h_cps,
            commit=False,
        )
        if not epoch_plan.screen_checkpoints:
            raise AgentHarnessError.from_code(
                ErrorCode.INSUFFICIENT_EVIDENCE,
                f"Consolidation epoch {epoch_plan.epoch_record.epoch_id} has 0 screening checkpoints "
                "(no new sessions and no retired holdout replay sessions available); "
                "refusing to run screening or consume a holdout slot on an empty screen.",
                {
                    "epoch_id": epoch_plan.epoch_record.epoch_id,
                    "holdout_reused": epoch_plan.epoch_record.holdout_reused,
                    "alpha_policy": eff_policy.value,
                },
            )

        camp_updates: dict[str, Any] = {}
        if abs(epoch_plan.effective_alpha - self.campaign.alpha) > 1e-15:
            camp_updates["alpha"] = float(epoch_plan.effective_alpha)
            camp_updates["min_confirm_sessions"] = None
        if (
            eff_policy != AlphaSpendingPolicy.FRESH_ONLY
            and int(max_reuse_budget) > self.campaign.max_holdout_reads
        ):
            camp_updates["max_holdout_reads"] = int(max_reuse_budget)
        if epoch_plan.screen_path is not None:
            camp_updates["screen_path"] = str(epoch_plan.screen_path)
        if epoch_plan.holdout_path is not None:
            camp_updates["holdout_path"] = str(epoch_plan.holdout_path)

        if camp_updates:
            merged_camp = self.campaign.model_dump(mode="json")
            merged_camp.update(camp_updates)
            epoch_campaign = CampaignSpecV1.model_validate(merged_camp)
        else:
            epoch_campaign = self.campaign

        eff_budget = float(
            epoch_campaign.max_spend_usd if max_spend_usd is None else max_spend_usd
        )
        shared_tracker = (
            spend_tracker
            if spend_tracker is not None
            else SpendTracker(budget_usd=eff_budget)
        )
        eff_cache_path = (
            Path(cache_db)
            if cache_db is not None
            else (out_path / "replay_cache.sqlite")
        )

        campaign_path = out_path / "campaign.yaml"
        epoch_audit = AgentAudit(repo_root=self.repo_root, campaign=epoch_campaign)
        distill_out: AgentDistillResult | None = None
        precomputed_triage_cells: list[ReplayCellResult] | None = None
        precomputed_inc_cells: list[ReplayCellResult] | None = None

        if distill:
            dedup_screen, _ = enforce_session_independence(
                epoch_plan.screen_checkpoints, strict=False
            )
            inc_cells_for_distill: list[ReplayCellResult] | None = None
            if dedup_screen:
                eff_replay_client = epoch_audit._resolve_client(client, mock=mock)
                inc_arm = ReplayArm(
                    arm_id="incumbent", levels=epoch_campaign.incumbent_levels()
                )
                pre_repeats = 1 if skip_triage else 2
                pre_env = env_id_incumbent_triage(
                    epoch_campaign.campaign_id, epoch_plan.epoch_record.epoch_id
                )
                if on_progress is not None:
                    on_progress(
                        f"Evaluating incumbent baseline ({pre_repeats}x) on {len(dedup_screen)} "
                        "screen checkpoints before distillation..."
                    )
                pre_run = run_replay_matrix(
                    epoch_campaign,
                    [inc_arm],
                    dedup_screen,
                    repeats=pre_repeats,
                    env_id=pre_env,
                    client=eff_replay_client,
                    cache_path=eff_cache_path,
                    repo_root=self.repo_root,
                    max_spend_usd=max_spend_usd,
                    max_workers=max_workers,
                    spend_tracker=shared_tracker,
                    fail_on_truncation=fail_on_truncation,
                )
                inc_cells_for_distill = [
                    c for c in pre_run.cells if c.repeat_idx == 0
                ]
                if not skip_triage:
                    precomputed_triage_cells = list(pre_run.cells)
                else:
                    precomputed_inc_cells = list(inc_cells_for_distill)

            if on_progress is not None:
                on_progress(
                    f"Distilling candidate rules on {len(epoch_plan.screen_checkpoints)} screen checkpoints..."
                )
            eff_distill_client = distill_client if distill_client is not None else client
            eff_distill_mock = bool(mock and distill_client is None)
            distill_out = epoch_audit.distill(
                epoch_plan.screen_checkpoints,
                client=None if eff_distill_mock else eff_distill_client,
                mock=eff_distill_mock,
                config=distill_config,
                incumbent_cells=inc_cells_for_distill,
                forbidden_holdout_session_ids=set(
                    epoch_plan.epoch_record.holdout_session_ids
                ),
                forbidden_holdout_sha256=epoch_plan.epoch_record.holdout_partition_sha256,
                out_campaign_path=campaign_path,
            )
            epoch_campaign = distill_out.campaign
            epoch_audit = AgentAudit(repo_root=self.repo_root, campaign=epoch_campaign)
        else:
            atomic_write_text(
                campaign_path,
                yaml.safe_dump(
                    epoch_campaign.model_dump(mode="json"),
                    sort_keys=False,
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

        screen_res = epoch_audit.screen(
            epoch_plan.screen_checkpoints,
            client=client,
            mock=mock,
            out_dir=out_path,
            cache_db=eff_cache_path,
            n_sign_flip=int(n_sign_flip),
            max_workers=max_workers,
            round_id=epoch_plan.epoch_record.epoch_id,
            skip_triage=skip_triage,
            seed=int(seed),
            max_spend_usd=max_spend_usd,
            spend_tracker=shared_tracker,
            precomputed_triage_cells=precomputed_triage_cells,
            precomputed_incumbent_cells=precomputed_inc_cells,
            fail_on_truncation=fail_on_truncation,
            on_progress=on_progress,
        )

        # Short-circuit empty/no-op patches without burning a holdout lease/alpha slot or LLM calls.
        if not screen_res.patch.strip():
            base_commit_sha, base_files, bundle_paths = (
                epoch_audit._read_clean_base_files(base_ref)
            )
            base_bundle_sha = canonical_bundle_sha256(
                {p: base_files[p] for p in bundle_paths}
            )
            empty_patch_sha = hashlib.sha256(b"").hexdigest()
            verdict = VerdictV1(
                campaign_id=epoch_campaign.campaign_id,
                spec_sha256=epoch_campaign.spec_sha256(),
                base_commit_sha=base_commit_sha,
                base_bundle_sha256=base_bundle_sha,
                candidate_bundle_sha256=base_bundle_sha,
                candidate_patch_sha256=empty_patch_sha,
                model_id=epoch_campaign.model_id,
                returned_model_version=None,
                decoding_sha256=epoch_campaign.decoding_sha256(),
                parser_hash=epoch_campaign.scoring.policy_sha256(),
                evidence_tier=EvidenceTier.CONTRACT_VERIFIED,
                safety_passed=screen_res.vertex.safety_regressions == 0,
                safety_regressions=screen_res.vertex.safety_regressions,
                promotable=False,
                failure_codes=[ErrorCode.NO_OP_PATCH],
                holdout_lease=None,
                factor_decisions=dict(screen_res.attribution.factor_decisions),
                selected_levels=dict(screen_res.attribution.synthesized_levels),
                quality_delta=0.0,
                quality_ci95=None,
                noninferiority_p_value=None,
                noninferiority_lower_bound=None,
                noninferiority_passed=False,
                confirmation_se=None,
                noise_floor_rms=screen_res.summary.noise_floor_rms,
                token_delta=0,
                n_confirm_sessions=0,
                slices_evaluated=[],
                stability_certificate=None,
                metadata={
                    "artifact_paths": list(epoch_campaign.artifact_paths),
                    "cost_usd": screen_res.cost_usd,
                    "cache_hit_ratio": screen_res.cache_hit_ratio,
                    "truncated_cells": screen_res.truncated_count,
                    "epoch_id": epoch_plan.epoch_record.epoch_id,
                    "reuse_slot_index": epoch_plan.epoch_record.reuse_slot_index,
                    "noop_patch": True,
                },
            )
            atomic_write_text(
                out_path / "verdict.json",
                verdict.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            noop_record = epoch_plan.epoch_record.model_copy(
                update={
                    "promoted": False,
                    "verdict_sha256": verdict.verdict_sha256(),
                }
            )
            return AgentConsolidateResult(
                epoch_plan=epoch_plan,
                epoch_record=noop_record,
                campaign=epoch_campaign,
                distill=distill_out,
                screen=screen_res,
                verdict=verdict,
                verification=None,
                campaign_path=campaign_path,
                patch_path=out_path / "candidate.patch",
                summary_path=out_path / "round_summary.json",
                verdict_path=out_path / "verdict.json",
                epoch_ledger_path=ledger_p,
                promotable=False,
                verified=False,
            )

        shared_holdout_ledger = ledger_p.with_name(
            f"{ledger_p.stem}_holdout_leases.json"
        )
        verdict = epoch_audit.confirm(
            epoch_plan.holdout_checkpoints,
            patch=screen_res.patch,
            base_ref=base_ref,
            client=client,
            mock=mock,
            screen=epoch_plan.screen_checkpoints,
            out_dir=out_path,
            cache_db=eff_cache_path,
            max_workers=max_workers,
            ledger_path=shared_holdout_ledger,
            max_spend_usd=max_spend_usd,
            stability_certificate=stability_certificate,
            spend_tracker=shared_tracker,
            extra_metadata={
                "epoch_id": epoch_plan.epoch_record.epoch_id,
                "reuse_slot_index": epoch_plan.epoch_record.reuse_slot_index,
            },
            fail_on_truncation=fail_on_truncation,
            on_progress=on_progress,
        )

        updated_record = manager.commit_epoch(
            epoch_plan,
            base_alpha=eff_base_alpha,
            max_reuse_budget=int(max_reuse_budget),
            promoted=verdict.promotable,
            verdict_sha256=verdict.verdict_sha256(),
        )

        verification: AgentVerifyResult | None = None
        if verify and verdict.promotable:
            eff_min_tier: EvidenceTier | str = (
                min_verify_tier
                if min_verify_tier is not None
                else epoch_campaign.target_evidence_tier
            )
            verification = epoch_audit.verify_promotion(
                verdict,
                screen_res.patch,
                base_ref=base_ref,
                min_tier=eff_min_tier,
            )

        return AgentConsolidateResult(
            epoch_plan=epoch_plan,
            epoch_record=updated_record,
            campaign=epoch_campaign,
            distill=distill_out,
            screen=screen_res,
            verdict=verdict,
            verification=verification,
            campaign_path=campaign_path,
            patch_path=out_path / "candidate.patch",
            summary_path=out_path / "round_summary.json",
            verdict_path=out_path / "verdict.json",
            epoch_ledger_path=ledger_p,
            promotable=verdict.promotable,
            verified=bool(verification is not None and verification.verified),
        )

    def verify_promotion(
        self,
        verdict: VerdictV1 | Path | str,
        patch: str | Path,
        *,
        base_ref: str = "HEAD",
        min_tier: EvidenceTier | str = EvidenceTier.CONFIRMATION_VALIDATED,
    ) -> AgentVerifyResult:
        """Offline zero-LLM verification of patch integrity, locklist, bundle SHAs, and stability cert."""
        return verify_promotion_artifacts(
            self.repo_root,
            self.campaign,
            verdict,
            patch,
            base_ref=base_ref,
            min_tier=min_tier,
        )

    def business_impact(
        self,
        verdict: VerdictV1 | Path | str,
        summary: RoundSummaryV1 | Path | str | None = None,
        *,
        monthly_requests: int = 100_000,
        input_price_per_1m_usd: float | None = None,
        cache_hit_rate: float = 0.0,
        cache_read_discount: float = 0.75,
    ) -> BusinessImpactReport:
        """Translate a confirmation verdict into plain-English ROI and risk-protection metrics."""
        from .business_impact import analyze_business_impact

        eff_summary: RoundSummaryV1 | Path | str | None = summary
        if (
            eff_summary is None
            and self._last_screen is not None
            and isinstance(verdict, VerdictV1)
            and verdict.spec_sha256 == self._last_screen.summary.spec_sha256
        ):
            eff_summary = self._last_screen.summary
        return analyze_business_impact(
            verdict,
            summary=eff_summary,
            campaign=self.campaign,
            monthly_requests=monthly_requests,
            input_price_per_1m_usd=input_price_per_1m_usd,
            cache_hit_rate=cache_hit_rate,
            cache_read_discount=cache_read_discount,
        )


__all__ = [
    "AgentPlanResult",
    "AgentScreenResult",
    "AgentDistillResult",
    "AgentConsolidateResult",
    "AgentVerifyResult",
    "AgentAudit",
    "_COMMIT_SHA_RE",
    "_apply_patch_in_temp_dir",
    "_git_run",
    "_git_show_file",
    "_infer_levels_from_patched_files",
    "_read_patch_bytes",
    "_resolve_git_context",
]
