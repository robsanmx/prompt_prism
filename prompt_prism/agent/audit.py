"""High-level ergonomic Python facade (``AgentAudit``) for ``prompt_prism.agent``."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, AbstractSet, Any, Literal, Mapping, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core.schema import canonical_json_sha256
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
    _validate_rel_path,
    canonical_bundle_sha256,
    canonical_partition_sha256,
)
from .patch_utils import (
    run_git,
    validate_git_ref,
    validate_unified_patch,
    verify_patch_with_git_apply,
    verify_workspace_tree_post_apply,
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
    from .runner import CostEstimate, ReplayArm, ReplayCellResult
    from .stats import (
        ScreeningAttributionResult,
        TriageDiagnostics,
        VertexCheckResult,
    )

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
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
    patch_path: Path | None = None
    summary_path: Path | None = None

    if not TYPE_CHECKING:

        def __init__(self, **data: Any) -> None:
            _ensure_screen_result_rebuilt()
            super().__init__(**data)


class AgentVerifyResult(BaseModel):
    """Typed offline zero-LLM promotion verification result."""

    model_config = ConfigDict(extra="forbid")

    verified: bool
    verdict_id: str
    campaign_id: str
    base_ref: str
    base_commit_sha: str
    evidence_tier: EvidenceTier
    min_tier: EvidenceTier
    candidate_bundle_sha256: str
    candidate_patch_sha256: str
    llm_calls: int = 0


def _git_run(repo_root: Path, git_args: Sequence[str]) -> tuple[int, str, str]:
    proc = run_git(repo_root, git_args)
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", errors="replace"),
        proc.stderr.decode("utf-8", errors="replace"),
    )


def _resolve_git_context(repo_root: Path, base_ref: str) -> tuple[Path, str, str]:
    safe_ref = validate_git_ref(base_ref)
    if not repo_root.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Repository directory not found: '{repo_root}'.",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    rc_top, out_top, err_top = _git_run(repo_root, ["rev-parse", "--show-toplevel"])
    if rc_top != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"'{repo_root}' is not inside a git repository: {err_top.strip()}",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    git_top = Path(out_top.strip()).resolve()
    try:
        rel_sub = repo_root.resolve().relative_to(git_top).as_posix()
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Cannot compute repo prefix relative to git root '{git_top}': {exc}",
        ) from exc
    prefix = "" if rel_sub in ("", ".") else f"{rel_sub}/"

    rc_sha, out_sha, err_sha = _git_run(
        git_top,
        ["rev-parse", "--verify", "--end-of-options", f"{safe_ref}^{{commit}}"],
    )
    resolved_sha = out_sha.strip()
    if rc_sha != 0 or not _COMMIT_SHA_RE.fullmatch(resolved_sha):
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Cannot resolve git base ref '{base_ref}': {err_sha.strip()}",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    return git_top, prefix, resolved_sha


def _git_show_file(git_top: Path, base_commit_sha: str, git_rel_path: str) -> str:
    safe_sha = validate_git_ref(base_commit_sha)
    if not _COMMIT_SHA_RE.fullmatch(safe_sha):
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Expected resolved 40/64-hex commit SHA for git show, got {base_commit_sha!r}.",
            {"base_commit_sha": base_commit_sha, "path": git_rel_path},
        )
    try:
        norm_rel = _validate_rel_path(git_rel_path)
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Invalid repository path for git show: {git_rel_path!r}: {exc}",
            {"base_commit_sha": safe_sha, "path": git_rel_path},
        ) from exc
    spec = f"{safe_sha}:{norm_rel}"
    rc, out, err = _git_run(git_top, ["show", "--end-of-options", spec])
    if rc != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Failed to read '{spec}' via git show: {err.strip()}",
            {"base_commit_sha": safe_sha, "path": norm_rel},
        )
    return out


def _apply_patch_in_temp_dir(
    base_files: Mapping[str, str],
    patch_bytes: bytes,
    *,
    allowed_patch_paths: AbstractSet[str] | None = None,
) -> dict[str, str]:
    key_map: dict[str, str] = {}
    norm_base: dict[str, str] = {}
    for rel, content in base_files.items():
        try:
            norm_rel = _validate_rel_path(rel)
        except ValueError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Unsafe base artifact path: {rel!r}: {exc}",
                {"path": rel},
            ) from exc
        if any(part in ("", ".", "..") for part in norm_rel.split("/")):
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Non-canonical base artifact path: {rel!r}.",
                {"path": rel},
            )
        key_map[rel] = norm_rel
        norm_base[norm_rel] = content

    expected_ws_files = set(norm_base)
    allowed = (
        set(allowed_patch_paths)
        if allowed_patch_paths is not None
        else set(expected_ws_files)
    )
    validate_unified_patch(patch_bytes, allowed)

    if not patch_bytes.strip():
        return dict(base_files)

    with (
        tempfile.TemporaryDirectory(prefix="prism_audit_ws_") as ws_tmp,
        tempfile.TemporaryDirectory(prefix="prism_audit_patch_") as patch_tmp,
    ):
        tmp_root = Path(ws_tmp).resolve()
        for norm_rel, content in norm_base.items():
            dest = (tmp_root / norm_rel).resolve()
            if not dest.is_relative_to(tmp_root):
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Base artifact path escapes temp workspace: {norm_rel!r}.",
                    {"path": norm_rel},
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        rc_init, _, err_init = _git_run(tmp_root, ["init", "-q"])
        if rc_init != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"Failed to initialize isolated verification workspace: {err_init.strip()}",
            )

        patch_file = Path(patch_tmp).resolve() / "candidate.patch"
        patch_file.write_bytes(patch_bytes)

        verify_patch_with_git_apply(tmp_root, patch_file, allowed)

        rc_chk, _, err_chk = _git_run(
            tmp_root, ["apply", "--check", "--", str(patch_file)]
        )
        if rc_chk != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"candidate.patch does not apply cleanly to base closure: {err_chk.strip()}",
            )

        rc_app, _, err_app = _git_run(tmp_root, ["apply", "--", str(patch_file)])
        if rc_app != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"candidate.patch failed to apply in isolated workspace: {err_app.strip()}",
            )

        verify_workspace_tree_post_apply(tmp_root, expected_ws_files)

        return {
            rel: (tmp_root / norm_rel).read_text(encoding="utf-8")
            for rel, norm_rel in key_map.items()
        }


def _read_patch_bytes(patch: str | Path) -> bytes:
    if isinstance(patch, Path):
        if not patch.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Candidate patch file not found: {patch}",
                {"patch_path": str(patch)},
            )
        return patch.read_bytes()
    return patch.encode("utf-8")


def _infer_levels_from_patched_files(
    campaign: CampaignSpecV1,
    patched_files: Mapping[str, str],
) -> dict[str, int]:
    levels: dict[str, int] = {}
    parsed_json_cache: dict[str, list[dict[str, Any]]] = {}
    for factor in campaign.factors:
        content = patched_files.get(factor.file_path, "")
        if (
            factor.surface_type == SurfaceType.MCP_TOOLS
            and factor.file_path.lower().endswith(".json")
        ):
            if factor.file_path not in parsed_json_cache:
                try:
                    raw = json.loads(content)
                    if isinstance(raw, list):
                        parsed_json_cache[factor.file_path] = [
                            x for x in raw if isinstance(x, dict)
                        ]
                    elif isinstance(raw, dict) and isinstance(raw.get("tools"), list):
                        parsed_json_cache[factor.file_path] = [
                            x for x in raw["tools"] if isinstance(x, dict)
                        ]
                    else:
                        parsed_json_cache[factor.file_path] = []
                except json.JSONDecodeError:
                    parsed_json_cache[factor.file_path] = []
            found = False
            for entry in parsed_json_cache[factor.file_path]:
                target = (
                    entry["function"]
                    if isinstance(entry.get("function"), dict)
                    else entry
                )
                t_name = target.get("name")
                t_desc = target.get("description")
                if (
                    (factor.tool_name is None or t_name == factor.tool_name)
                    and isinstance(t_desc, str)
                    and factor.verbatim_text in t_desc
                ):
                    found = True
                    break
            levels[factor.factor_id] = 1 if found else 0
        else:
            levels[factor.factor_id] = 1 if factor.verbatim_text in content else 0
    return levels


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
        camp_path = Path(campaign)
        if not camp_path.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Campaign file not found: {camp_path}",
                {"campaign_path": str(camp_path)},
            )
        try:
            data = yaml.safe_load(camp_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Failed to parse campaign YAML '{camp_path}': {exc}",
            ) from exc
        if not isinstance(data, dict):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Campaign file '{camp_path}' must decode to a mapping.",
            )
        try:
            spec = CampaignSpecV1.model_validate(data)
        except (ValidationError, ValueError) as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid campaign YAML '{camp_path}': {exc}",
            ) from exc
        return cls(repo_root=root, campaign=spec)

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
            inc_arm = ReplayArm(
                arm_id="incumbent",
                levels={f.factor_id: 1 for f in self.campaign.factors},
            )
            cand_arm = ReplayArm(
                arm_id="candidate",
                levels={f.factor_id: 0 for f in self.campaign.factors},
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
        max_workers: int = 4,
        round_id: str = "round_01",
        skip_triage: bool = False,
        seed: int = 42,
        max_spend_usd: float | None = None,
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

        _, arms = select_screening_design(self.campaign)
        inc_levels = {f.factor_id: 1 for f in self.campaign.factors}
        inc_arm = ReplayArm(arm_id="incumbent", levels=inc_levels)

        total_cost = 0.0
        total_cells = 0
        total_cached = 0
        triage: TriageDiagnostics | None = None
        inc_control_cells: list[ReplayCellResult] | None = None
        eff_budget = float(
            self.campaign.max_spend_usd if max_spend_usd is None else max_spend_usd
        )
        spend_tracker = SpendTracker(budget_usd=eff_budget)

        if not skip_triage:
            triage_run = run_replay_matrix(
                self.campaign,
                [inc_arm],
                screen_cps,
                repeats=2,
                env_id=env_id_incumbent_triage(),
                client=eff_client,
                cache_path=cache_path,
                repo_root=self.repo_root,
                max_spend_usd=max_spend_usd,
                max_workers=max_workers,
                spend_tracker=spend_tracker,
            )
            triage = triage_incumbent_flakiness(
                triage_run.cells, screen_cps, self.campaign.scoring
            )
            inc_control_cells = [c for c in triage_run.cells if c.repeat_idx == 0]
            total_cost += triage_run.actual_cost_usd
            total_cells += len(triage_run.cells)
            total_cached += triage_run.cached_count

        screen_env = env_id_screen_control(self.campaign.campaign_id, round_id)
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
            spend_tracker=spend_tracker,
        )
        total_cost += screen_run.actual_cost_usd
        total_cells += len(screen_run.cells)
        total_cached += screen_run.cached_count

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
                reason="Synthesized levels match incumbent; no clauses pruned.",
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
                    spend_tracker=spend_tracker,
                )
                inc_control_cells = inc_run.cells
                total_cost += inc_run.actual_cost_usd
                total_cells += len(inc_run.cells)
                total_cached += inc_run.cached_count

            vertex_arm = ReplayArm(arm_id="synthesized_vertex", levels=synth_levels)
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
                spend_tracker=spend_tracker,
            )
            total_cost += vertex_run.actual_cost_usd
            total_cells += len(vertex_run.cells)
            total_cached += vertex_run.cached_count
            vertex = check_synthesized_vertex(
                self.campaign,
                inc_control_cells,
                vertex_run.cells,
                screen_cps,
                expected_additive_delta=attribution.expected_additive_delta,
                expected_additive_se=attribution.expected_additive_se,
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
            patch_path.write_text(patch_text, encoding="utf-8")
            artifact_paths_map = {
                "candidate_patch": str(patch_path),
                "round_summary": str(summary_path),
            }

        cache_ratio = (total_cached / total_cells) if total_cells > 0 else 0.0
        summary = build_round_summary(
            self.campaign,
            round_id,
            attribution,
            vertex=vertex,
            triage=triage,
            cost_usd=round(total_cost, 6),
            cache_hit_ratio=cache_ratio,
            artifact_paths=artifact_paths_map,
        )
        if summary_path is not None:
            summary_path.write_text(summary.to_bounded_json() + "\n", encoding="utf-8")

        result = AgentScreenResult(
            summary=summary,
            patch=patch_text,
            attribution=attribution,
            vertex=vertex,
            triage=triage,
            cost_usd=round(total_cost, 6),
            cache_hit_ratio=cache_ratio,
            patch_path=patch_path,
            summary_path=summary_path,
        )
        self._last_screen = result
        return result

    def confirm(
        self,
        holdout: CheckpointInput,
        *,
        patch: str | Path,
        base_ref: str = "HEAD",
        client: LLMClient | None = None,
        mock: bool = False,
        screen: CheckpointInput | None = None,
        out_dir: Path | str | None = None,
        cache_db: Path | str | None = None,
        max_workers: int = 4,
        ledger_path: Path | str | None = None,
        max_spend_usd: float | None = None,
        stability_certificate: Any = None,
    ) -> VerdictV1:
        """Run paired holdout confirmation for ``patch`` at ``base_ref`` and emit a hash-bound ``VerdictV1``."""
        from .runner import ReplayArm, SpendTracker, env_id_holdout, run_replay_matrix
        from .stats import (
            acquire_holdout_lease,
            enforce_session_independence,
            evaluate_confirmation,
            required_confirmation_slices,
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

        patch_bytes = _read_patch_bytes(patch)
        patch_sha = hashlib.sha256(patch_bytes).hexdigest()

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

        bundle_paths = list(self.campaign.artifact_paths)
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

        factor_decisions: dict[str, FactorDecision] = {}
        vertex_result: VertexCheckResult | None = None
        screening_noise_floor_rms: float | None = None
        if (
            self._last_screen is not None
            and hashlib.sha256(self._last_screen.patch.encode("utf-8")).hexdigest()
            == patch_sha
        ):
            selected_levels = dict(self._last_screen.attribution.synthesized_levels)
            factor_decisions = dict(self._last_screen.attribution.factor_decisions)
            vertex_result = self._last_screen.vertex
            screening_noise_floor_rms = self._last_screen.summary.noise_floor_rms
        else:
            selected_levels = _infer_levels_from_patched_files(
                self.campaign, patched_files
            )

        available_slices = sorted({cp.slice_id for cp in holdout_cps})
        req_slices = required_confirmation_slices(
            self.campaign, selected_levels, available_slices=available_slices
        )
        eval_cps = [cp for cp in holdout_cps if cp.slice_id in set(req_slices)]
        if not set(req_slices).issubset({cp.slice_id for cp in eval_cps}):
            raise AgentHarnessError.from_code(
                ErrorCode.BLAST_RADIUS_UNCOVERED,
                f"Holdout split missing required confirmation slice(s): {req_slices}.",
                {"required_slices": req_slices, "available_slices": available_slices},
            )

        base_bundle = {p: base_files[p] for p in bundle_paths}
        cand_bundle = {p: patched_files[p] for p in bundle_paths}
        base_bundle_sha = canonical_bundle_sha256(base_bundle)
        cand_bundle_sha = canonical_bundle_sha256(cand_bundle)
        holdout_part_sha = canonical_partition_sha256(eval_cps)

        out_path: Path | None = Path(out_dir).resolve() if out_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / "candidate.patch").write_bytes(patch_bytes)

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

        eff_client = self._resolve_client(client, mock=mock)
        cache_path: Path | None
        if cache_db is not None:
            cache_path = Path(cache_db)
        elif out_path is not None:
            cache_path = out_path / "replay_cache.sqlite"
        else:
            cache_path = None

        inc_levels = {f.factor_id: 1 for f in self.campaign.factors}
        inc_arm = ReplayArm(arm_id="incumbent", levels=inc_levels)
        cand_arm = ReplayArm(arm_id="candidate", levels=selected_levels)

        def _confirm_payload_builder(
            cp: CheckpointRecordV1, levels: Mapping[str, int]
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
            is_incumbent = all(
                int(levels.get(f.factor_id, 1)) == 1 for f in self.campaign.factors
            ) and (selected_levels != inc_levels or cand_bundle == base_bundle)
            surface_files = base_bundle if is_incumbent else cand_bundle
            return build_arm_payload(
                self.campaign, cp, surface_files, base_files=base_bundle
            )

        # If selected_levels == inc_levels but patch was non-empty (e.g. hand-edited patch),
        # dispatch explicitly per arm by running incumbent and candidate against exact bundles.
        eff_confirm_budget = float(
            self.campaign.max_spend_usd if max_spend_usd is None else max_spend_usd
        )
        confirm_tracker = SpendTracker(budget_usd=eff_confirm_budget)
        if selected_levels == inc_levels and cand_bundle != base_bundle:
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
            )
            inc_cells = inc_run.cells
            cand_cells = cand_run.cells
            total_cost = inc_run.actual_cost_usd + cand_run.actual_cost_usd
            total_cells = len(inc_cells) + len(cand_cells)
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
            )
            inc_cells = [c for c in run_res.cells if c.arm_id == "incumbent"]
            cand_cells = [c for c in run_res.cells if c.arm_id == "candidate"]
            total_cost = run_res.actual_cost_usd
            cache_ratio = run_res.cache_hit_ratio

        verdict = evaluate_confirmation(
            self.campaign,
            inc_cells,
            cand_cells,
            eval_cps,
            base_commit_sha=base_commit_sha,
            base_bundle_sha256=base_bundle_sha,
            candidate_bundle_sha256=cand_bundle_sha,
            candidate_patch_sha256=patch_sha,
            selected_levels=selected_levels,
            factor_decisions=factor_decisions,
            holdout_lease=lease,
            vertex_result=vertex_result,
            required_slices=req_slices,
            stability_certificate=stability_certificate,
            screening_noise_floor_rms=screening_noise_floor_rms,
        )
        verdict = verdict.model_copy(
            update={
                "metadata": {
                    "artifact_paths": list(self.campaign.artifact_paths),
                    "cost_usd": total_cost,
                    "cache_hit_ratio": cache_ratio,
                }
            }
        )
        if out_path is not None:
            (out_path / "verdict.json").write_text(
                verdict.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
        return verdict

    def verify_promotion(
        self,
        verdict: VerdictV1 | Path | str,
        patch: str | Path,
        *,
        base_ref: str = "HEAD",
        min_tier: EvidenceTier | str = EvidenceTier.CONFIRMATION_VALIDATED,
    ) -> AgentVerifyResult:
        """Offline zero-LLM verification of patch integrity, locklist, bundle SHAs, and stability cert."""
        from ..core.models import PromptStabilityCertificate
        from .stats import build_verdict_stability_envelope

        eff_min_tier = (
            min_tier
            if isinstance(min_tier, EvidenceTier)
            else EvidenceTier(str(min_tier))
        )

        if isinstance(verdict, VerdictV1):
            resolved_verdict = verdict
        else:
            v_path = Path(verdict)
            if not v_path.is_file():
                raise AgentHarnessError.from_code(
                    ErrorCode.SPAN_NOT_FOUND,
                    f"Verdict file not found: {v_path}",
                    {"verdict_path": str(v_path)},
                )
            resolved_verdict = VerdictV1.model_validate_json(
                v_path.read_text(encoding="utf-8")
            )

        patch_bytes = _read_patch_bytes(patch)
        actual_patch_sha = hashlib.sha256(patch_bytes).hexdigest()
        if actual_patch_sha != resolved_verdict.candidate_patch_sha256:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "candidate.patch SHA-256 does not match verdict.candidate_patch_sha256.",
                {
                    "expected": resolved_verdict.candidate_patch_sha256,
                    "actual": actual_patch_sha,
                },
            )

        if self.campaign.spec_sha256() != resolved_verdict.spec_sha256:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "campaign spec_sha256 does not match verdict.spec_sha256.",
                {
                    "expected": resolved_verdict.spec_sha256,
                    "actual": self.campaign.spec_sha256(),
                },
            )
        if self.campaign.model_id != resolved_verdict.model_id:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "campaign model_id does not match verdict.model_id.",
                {
                    "expected": resolved_verdict.model_id,
                    "actual": self.campaign.model_id,
                },
            )
        if self.campaign.scoring.policy_sha256() != resolved_verdict.parser_hash:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "Scoring policy hash does not match verdict.parser_hash.",
            )
        if self.campaign.decoding_sha256() != resolved_verdict.decoding_sha256:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "Decoding config hash does not match verdict.decoding_sha256.",
            )

        git_top, prefix, actual_base_sha = _resolve_git_context(
            self.repo_root, base_ref
        )
        if actual_base_sha != resolved_verdict.base_commit_sha:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"Base ref '{base_ref}' resolved to {actual_base_sha}, "
                f"expected verdict.base_commit_sha={resolved_verdict.base_commit_sha}.",
                {
                    "base_ref": base_ref,
                    "expected_base_commit_sha": resolved_verdict.base_commit_sha,
                    "actual_base_commit_sha": actual_base_sha,
                },
            )

        artifact_paths = list(
            dict.fromkeys(
                [
                    *self.campaign.artifact_paths,
                    *(s.file_path for s in self.campaign.immutable_spans),
                ]
            )
        )
        base_files: dict[str, str] = {}
        for rel in artifact_paths:
            norm_rel = rel.strip().replace("\\", "/")
            base_files[norm_rel] = _git_show_file(
                git_top, actual_base_sha, f"{prefix}{norm_rel}"
            )

        base_bundle_paths = list(self.campaign.artifact_paths)
        base_bundle_set = set(base_bundle_paths)
        actual_base_bundle = canonical_bundle_sha256(
            {p: base_files[p] for p in base_bundle_paths}
        )
        if actual_base_bundle != resolved_verdict.base_bundle_sha256:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                "Base artifact bundle SHA-256 at base_ref does not match verdict.base_bundle_sha256.",
                {
                    "expected": resolved_verdict.base_bundle_sha256,
                    "actual": actual_base_bundle,
                },
            )

        patched_files = _apply_patch_in_temp_dir(
            base_files, patch_bytes, allowed_patch_paths=base_bundle_set
        )
        for rel in base_files:
            if rel not in base_bundle_set and patched_files[rel] != base_files[rel]:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Patch mutated locked-only file outside campaign.artifact_paths: {rel!r}.",
                    {"path": rel},
                )

        actual_cand_bundle = canonical_bundle_sha256(
            {p: patched_files[p] for p in base_bundle_paths}
        )
        if actual_cand_bundle != resolved_verdict.candidate_bundle_sha256:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "Patched candidate bundle SHA-256 does not match verdict.candidate_bundle_sha256.",
                {
                    "expected": resolved_verdict.candidate_bundle_sha256,
                    "actual": actual_cand_bundle,
                },
            )

        validate_locklist(self.campaign, base_files, patched_files)

        if (
            not resolved_verdict.safety_passed
            or resolved_verdict.safety_regressions > 0
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.SAFETY_REGRESSION,
                f"Promotion blocked: safety_passed={resolved_verdict.safety_passed}, "
                f"safety_regressions={resolved_verdict.safety_regressions}.",
            )

        if resolved_verdict.failure_codes:
            primary_code = resolved_verdict.failure_codes[0]
            raise AgentHarnessError.from_code(
                primary_code,
                f"Promotion blocked by verdict failure_codes: "
                f"{[c.value for c in resolved_verdict.failure_codes]}.",
                {"failure_codes": [c.value for c in resolved_verdict.failure_codes]},
            )

        if (
            resolved_verdict.quality_ci95 is not None
            and math.isfinite(resolved_verdict.quality_ci95[1])
            and resolved_verdict.quality_ci95[1] < 0.0
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.QUALITY_REGRESSION,
                f"Promotion blocked: holdout 95% CI upper bound is strictly negative "
                f"({resolved_verdict.quality_ci95[0]:+.4f}, {resolved_verdict.quality_ci95[1]:+.4f}).",
                {
                    "quality_delta": resolved_verdict.quality_delta,
                    "quality_ci95": list(resolved_verdict.quality_ci95),
                },
            )

        if resolved_verdict.stability_certificate is not None:
            cert = PromptStabilityCertificate.model_validate(
                resolved_verdict.stability_certificate
            )
            expected_env = build_verdict_stability_envelope(
                self.campaign,
                candidate_bundle_sha256=actual_cand_bundle,
                returned_model_version=resolved_verdict.returned_model_version,
                holdout_lease=resolved_verdict.holdout_lease,
                perturbation_env_ids=cert.envelope.perturbation_env_ids,
            )
            val_res = cert.validate_request(
                expected_env,
                has_confirmation_validation=True,
                max_epsilon=self.campaign.epsilon_stability,
                strict=False,
                require_prompt_digest=True,
            )
            # Preserve GENUINE_DROP_BLOCKED-first precedence before envelope/digest checks.
            if any(
                r.startswith("genuine_perturbation_drop:")
                for r in val_res.mismatch_reasons
            ) or (
                cert.d_stability_estimate is not None
                and math.isfinite(float(cert.d_stability_estimate))
                and math.isfinite(float(cert.epsilon_stability))
                and float(cert.d_stability_estimate)
                >= min(
                    float(cert.epsilon_stability),
                    float(self.campaign.epsilon_stability),
                )
            ):
                eff_eps = min(
                    float(cert.epsilon_stability),
                    float(self.campaign.epsilon_stability),
                )
                raise AgentHarnessError.from_code(
                    ErrorCode.GENUINE_DROP_BLOCKED,
                    f"Embedded stability certificate shows genuine perturbation drop "
                    f"({float(cert.d_stability_estimate or 0.0):.4f} >= {eff_eps:.4f}).",
                    {"mismatch_reasons": list(val_res.mismatch_reasons)},
                )
            envelope_or_integrity_reasons = [
                r
                for r in val_res.mismatch_reasons
                if (
                    r.endswith("_mismatch")
                    or "_mismatch:" in r
                    or r.startswith(
                        (
                            "missing_request_envelope",
                            "missing_prompt_sha256",
                            "missing_cells:",
                            "empty_",
                            "drift:",
                            "schema_version_invalid:",
                            "request_schema_version_invalid:",
                            "invalid_",
                            "non_finite_",
                            "epsilon_exceeds_max:",
                        )
                    )
                )
            ]
            if envelope_or_integrity_reasons:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    "Embedded stability certificate failed envelope/digest verification: "
                    + "; ".join(envelope_or_integrity_reasons),
                    {"mismatch_reasons": envelope_or_integrity_reasons},
                )
            if (
                eff_min_tier == EvidenceTier.STABILITY_CERTIFIED
                or resolved_verdict.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
            ) and not (val_res.valid and cert.is_passing_within_envelope):
                raise AgentHarnessError.from_code(
                    ErrorCode.TIER_BELOW_MINIMUM,
                    f"Embedded stability certificate is not passing (status={cert.status}).",
                    {"mismatch_reasons": list(val_res.mismatch_reasons)},
                )
        elif (
            eff_min_tier == EvidenceTier.STABILITY_CERTIFIED
            or resolved_verdict.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.TIER_BELOW_MINIMUM,
                "stability-certified tier requires a passing embedded stability_certificate.",
            )

        if not resolved_verdict.promotable:
            raise AgentHarnessError.from_code(
                ErrorCode.INSUFFICIENT_EVIDENCE,
                "Verdict is marked promotable=False.",
            )

        if not resolved_verdict.meets_min_tier(eff_min_tier):
            raise AgentHarnessError.from_code(
                ErrorCode.TIER_BELOW_MINIMUM,
                f"Achieved evidence tier '{resolved_verdict.evidence_tier.value}' is below "
                f"required minimum '{eff_min_tier.value}'.",
                {
                    "achieved": resolved_verdict.evidence_tier.value,
                    "required": eff_min_tier.value,
                },
            )

        return AgentVerifyResult(
            verified=True,
            verdict_id=resolved_verdict.verdict_sha256(),
            campaign_id=resolved_verdict.campaign_id,
            base_ref=base_ref,
            base_commit_sha=actual_base_sha,
            evidence_tier=resolved_verdict.evidence_tier,
            min_tier=eff_min_tier,
            candidate_bundle_sha256=actual_cand_bundle,
            candidate_patch_sha256=actual_patch_sha,
            llm_calls=0,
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
    "AgentVerifyResult",
    "AgentAudit",
]
