"""Pydantic v2 contracts and canonical digest helpers for ``prompt_prism.agent``."""

from __future__ import annotations

import hashlib
import json
import math
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Any, ClassVar, Literal, Mapping, Sequence

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ..core.schema import canonical_json_sha256, validate_schema_version
from ..core.verdicts import PruningVerdict, normalize_verdict
from .errors import AgentHarnessError, ErrorCode

SCHEMA_MAJOR = 1
SUPPORTED_SCHEMA_MAJORS: tuple[int, ...] = (1, 2, 3)
DEFAULT_SCHEMA_VERSION = "1.0.0"
V3_SCHEMA_VERSION = "3.0.0"
MAX_ROUND_SUMMARY_BYTES = 4096
TIER1_MIN_SESSIONS = 15
TIER2_MIN_SESSIONS = 30
BUILTIN_AGENT_METRICS: tuple[str, ...] = (
    "ToolSelectionMatch",
    "ToolArgsSchemaValid",
    "ForbiddenToolGuard",
    "SkillTriggered",
)
AgentMetricName = Literal[
    "ToolSelectionMatch", "ToolArgsSchemaValid", "ForbiddenToolGuard", "SkillTriggered"
]


class SurfaceType(StrEnum):
    SKILL_MD = "skill_md"
    INSTRUCTIONS_MD = "instructions_md"
    MCP_TOOLS = "mcp_tools"
    ADK_MEMORY_JSON = "adk_memory_json"
    LANGMEM_STORE_JSON = "langmem_store_json"
    AGENTFORCE_XML = "agentforce_xml"


class FactorOperation(StrEnum):
    PRUNE = "prune"
    ADD = "add"
    REPLACE = "replace"


class EvidenceTier(StrEnum):
    CONTRACT_VERIFIED = "contract-verified"
    SMOKE_NO_REGRESSION = "smoke-no-regression"
    CONFIRMATION_VALIDATED = "confirmation-validated"
    STABILITY_CERTIFIED = "stability-certified"

    @property
    def rank(self) -> int:
        return (
            self.CONTRACT_VERIFIED,
            self.SMOKE_NO_REGRESSION,
            self.CONFIRMATION_VALIDATED,
            self.STABILITY_CERTIFIED,
        ).index(self)


FactorDecision = PruningVerdict


def _min_bounded_items_for_margin(alpha: float, margin: float) -> int:
    """Pure-stdlib exact zero-flip Gaffke floor ``ceil(log(alpha) / log(1 - margin))``."""
    if not (math.isfinite(alpha) and 0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be finite in (0, 0.5), got {alpha!r}.")
    if not (math.isfinite(margin) and 0.0 < margin < 1.0):
        raise ValueError(
            f"equivalence_margin must be finite in (0, 1), got {margin!r}."
        )
    return max(1, int(math.ceil(math.log(alpha) / math.log(1.0 - margin))))


def cert_min_n_zero_flip(
    alpha: float = 0.05,
    epsilon_stability: float = 0.04,
    n_envs: int = 1,
) -> int:
    if not (math.isfinite(alpha) and 0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be finite in (0, 0.5), got {alpha!r}.")
    if not (math.isfinite(epsilon_stability) and 0.0 < epsilon_stability < 1.0):
        raise ValueError(
            f"epsilon_stability must be finite in (0, 1), got {epsilon_stability!r}."
        )
    if isinstance(n_envs, bool) or not isinstance(n_envs, int) or n_envs < 1:
        raise ValueError(f"n_envs must be an int >= 1, got {n_envs!r}.")
    alpha_eff = alpha / n_envs
    return math.ceil(math.log(alpha_eff) / math.log(1.0 - epsilon_stability))


def classify_attainable_tier(
    n_sessions: int,
    *,
    alpha: float = 0.05,
    equivalence_margin: float = 0.05,
    epsilon_stability: float = 0.04,
    tier1_min_sessions: int = TIER1_MIN_SESSIONS,
    tier2_min_sessions: int = TIER2_MIN_SESSIONS,
    n_envs: int = 1,
) -> EvidenceTier:
    if isinstance(n_sessions, bool) or n_sessions < 0:
        raise ValueError(f"n_sessions must be a non-negative int, got {n_sessions!r}.")
    if isinstance(tier1_min_sessions, bool) or tier1_min_sessions < TIER1_MIN_SESSIONS:
        raise ValueError(
            f"tier1_min_sessions must be >= {TIER1_MIN_SESSIONS}, got {tier1_min_sessions!r}."
        )
    if isinstance(tier2_min_sessions, bool) or tier2_min_sessions < TIER2_MIN_SESSIONS:
        raise ValueError(
            f"tier2_min_sessions must be >= {TIER2_MIN_SESSIONS}, got {tier2_min_sessions!r}."
        )
    smoke_floor = tier1_min_sessions
    confirm_floor = max(
        tier1_min_sessions,
        _min_bounded_items_for_margin(alpha, equivalence_margin),
    )
    tier2_floor = max(
        tier2_min_sessions,
        confirm_floor,
        cert_min_n_zero_flip(alpha, epsilon_stability, n_envs=n_envs),
    )
    if n_sessions >= tier2_floor:
        return EvidenceTier.STABILITY_CERTIFIED
    if n_sessions >= confirm_floor:
        return EvidenceTier.CONFIRMATION_VALIDATED
    if n_sessions >= smoke_floor:
        return EvidenceTier.SMOKE_NO_REGRESSION
    return EvidenceTier.CONTRACT_VERIFIED


def canonical_bundle_sha256(files: Mapping[str, str | bytes]) -> str:
    return canonical_json_sha256(
        {
            path: hashlib.sha256(
                data.encode("utf-8") if isinstance(data, str) else bytes(data)
            ).hexdigest()
            for path, data in sorted(files.items())
        }
    )


def canonical_partition_sha256(records: Sequence[CheckpointRecordV1]) -> str:
    return canonical_json_sha256([rec.model_dump(mode="json") for rec in records])


def _validate_rel_path(value: str) -> str:
    stripped = value.strip()
    norm = stripped.replace("\\", "/")
    if (
        not stripped
        or PurePosixPath(norm).is_absolute()
        or PureWindowsPath(stripped).is_absolute()
        or ".." in PurePosixPath(norm).parts
    ):
        raise ValueError(f"Path must be a safe non-empty relative path, got {value!r}.")
    return norm


def _validate_binary_levels(raw: Any) -> Any:
    if not isinstance(raw, Mapping):
        return raw
    for key, val in raw.items():
        if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
            raise ValueError(
                f"Factor level {key!r} must be 0 (absent) or 1 (present), got {val!r}."
            )
    return dict(raw)


RelPath = Annotated[str, AfterValidator(_validate_rel_path)]
BinaryLevels = Annotated[dict[str, int], BeforeValidator(_validate_binary_levels)]


class _VersionedModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    SUPPORTED_MAJORS: ClassVar[tuple[int, ...]] = (SCHEMA_MAJOR,)
    schema_version: str = DEFAULT_SCHEMA_VERSION

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        validate_schema_version(value, cls.SUPPORTED_MAJORS, cls.__name__)
        return value

    def canonical_sha256(self) -> str:
        return canonical_json_sha256(self.model_dump(mode="json"))


def _default_metric_weights() -> dict[AgentMetricName, float]:
    return {
        "ToolSelectionMatch": 0.5,
        "ToolArgsSchemaValid": 0.3,
        "SkillTriggered": 0.2,
    }


def _default_safety_gates() -> list[AgentMetricName]:
    return ["ForbiddenToolGuard"]


class ScoringPolicy(BaseModel):
    """Inline scalar scorer over built-in deterministic agent metrics + hard safety gates."""

    model_config = ConfigDict(extra="forbid")
    metric_weights: dict[AgentMetricName, float] = Field(
        default_factory=_default_metric_weights
    )
    safety_gates: list[AgentMetricName] = Field(default_factory=_default_safety_gates)
    safety_threshold: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    quality_floor: float = Field(default=0.6, ge=0.0, le=1.0, allow_inf_nan=False)
    turn_token_cap: int | None = Field(default=None, ge=1)
    target_metric_name: str = Field(default="agent_composite_score", min_length=1)

    @field_validator("metric_weights")
    @classmethod
    def _check_weights(
        cls, weights: dict[AgentMetricName, float]
    ) -> dict[AgentMetricName, float]:
        if (
            not weights
            or any(not math.isfinite(w) or w < 0.0 for w in weights.values())
            or sum(weights.values()) <= 0.0
        ):
            raise ValueError(
                "metric_weights must be non-empty, finite, >= 0, and sum > 0."
            )
        return weights

    @field_validator("safety_gates")
    @classmethod
    def _dedupe_gates(cls, gates: list[AgentMetricName]) -> list[AgentMetricName]:
        return list(dict.fromkeys(gates))

    def aggregate(self, metric_scores: Mapping[str, float]) -> tuple[float, bool]:
        def _num(val: Any) -> float | None:
            return (
                float(val)
                if not isinstance(val, bool)
                and isinstance(val, (int, float))
                and math.isfinite(val)
                else None
            )

        total_w = sum(self.metric_weights.values())
        score = (
            sum(
                w * max(0.0, min(1.0, _num(metric_scores.get(k)) or 0.0))
                for k, w in self.metric_weights.items()
            )
            / total_w
        )
        safety_ok = all(
            (v := _num(metric_scores.get(g))) is not None and v >= self.safety_threshold
            for g in self.safety_gates
        )
        return score, safety_ok

    def policy_sha256(self) -> str:
        return canonical_json_sha256(self.model_dump(mode="json"))


class ImmutableSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: RelPath
    verbatim_text: str = Field(min_length=1)
    reason: str = ""

    @field_validator("verbatim_text")
    @classmethod
    def _check_verbatim(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ImmutableSpan.verbatim_text must not be blank.")
        return value


class FactorSpec(BaseModel):
    """Binary ablation/consolidation factor using native polarity (``0 = absent, 1 = present``)."""

    model_config = ConfigDict(extra="forbid")
    ABSENT_LEVEL: ClassVar[int] = 0
    PRESENT_LEVEL: ClassVar[int] = 1

    factor_id: str = Field(min_length=1)
    surface_type: SurfaceType
    file_path: RelPath
    verbatim_text: str = Field(min_length=1)
    absent_text: str = ""
    operation: FactorOperation = FactorOperation.PRUNE
    incumbent_level: Literal[0, 1] | None = None
    anchor_text: str | None = None
    anchor_position: Literal["before", "after"] = "after"
    frontmatter_key: str | None = None
    tool_name: str | None = None
    target_tags: list[str] = Field(default_factory=list)
    active_slices: list[str] | None = None
    token_estimate: int | None = Field(default=None, ge=0)

    @field_validator("incumbent_level", mode="before")
    @classmethod
    def _reject_bool_incumbent_level(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(
                f"incumbent_level must be 0 or 1, not bool ({value!r})."
            )
        return value

    @model_validator(mode="after")
    def _check_invariants(self) -> FactorSpec:
        if self.verbatim_text == self.absent_text:
            raise ValueError(
                "verbatim_text and absent_text must differ for a binary factor."
            )
        expected_incumbent: Literal[0, 1] = (
            1 if self.operation == FactorOperation.PRUNE else 0
        )
        if self.incumbent_level is None:
            self.incumbent_level = expected_incumbent
        elif self.incumbent_level != expected_incumbent:
            raise ValueError(
                f"operation={self.operation.value!r} requires "
                f"incumbent_level={expected_incumbent}, got {self.incumbent_level!r}."
            )
        if self.operation == FactorOperation.ADD:
            if self.anchor_text is None or not self.anchor_text.strip():
                raise ValueError(
                    "anchor_text must be non-empty when operation == 'add'."
                )
            if self.absent_text != "":
                raise ValueError(
                    "absent_text must be '' when operation == 'add'."
                )
        elif self.operation == FactorOperation.REPLACE:
            if self.anchor_text is not None:
                raise ValueError(
                    "anchor_text must be None when operation == 'replace'."
                )
            if not self.absent_text:
                raise ValueError(
                    "absent_text must be non-empty when operation == 'replace'."
                )
        else:
            if self.anchor_text is not None:
                raise ValueError(
                    "anchor_text must be None when operation == 'prune'."
                )
        if (
            self.frontmatter_key is not None
            and self.surface_type != SurfaceType.SKILL_MD
        ):
            raise ValueError(
                "frontmatter_key is only valid when surface_type == 'skill_md'."
            )
        if self.tool_name is not None and self.surface_type != SurfaceType.MCP_TOOLS:
            raise ValueError(
                "tool_name is only valid when surface_type == 'mcp_tools'."
            )
        return self

    @property
    def is_global_surface(self) -> bool:
        return (
            self.surface_type != SurfaceType.SKILL_MD
            or self.frontmatter_key is not None
        )


class CampaignSpecV1(_VersionedModel):
    """Top-level ``campaign.yaml`` contract for ``prism agent`` audits."""

    SUPPORTED_MAJORS: ClassVar[tuple[int, ...]] = SUPPORTED_SCHEMA_MAJORS

    campaign_id: str = Field(min_length=1)
    artifact_paths: list[RelPath] = Field(min_length=1)
    surface_type: SurfaceType
    slice_id: str = Field(default="default", min_length=1)
    factors: list[FactorSpec] = Field(default_factory=list)
    immutable_spans: list[ImmutableSpan] = Field(default_factory=list)
    model_id: str = Field(default="gemini/gemini-2.5-flash", min_length=1)
    decoding_config: dict[str, Any] = Field(
        default_factory=lambda: {"temperature": 0.0, "max_tokens": 1024}
    )
    scoring: ScoringPolicy = Field(default_factory=ScoringPolicy)
    screen_path: str | None = None
    holdout_path: str | None = None
    target_evidence_tier: EvidenceTier = EvidenceTier.CONFIRMATION_VALIDATED
    min_confirm_sessions: int | None = Field(default=None, ge=0)
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5, allow_inf_nan=False)
    equivalence_margin: float = Field(default=0.05, gt=0.0, lt=1.0, allow_inf_nan=False)
    epsilon_stability: float = Field(default=0.04, gt=0.0, lt=1.0, allow_inf_nan=False)
    confirm_repeats: int = Field(default=2, ge=2, le=5)
    max_holdout_reads: int = Field(default=1, ge=1)
    max_spend_usd: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    budget_bound: Literal["mid", "high"] = "high"
    allow_uncovered_pruning: bool = False
    min_targeted_items: int | None = Field(default=None, ge=1)
    targeted_margin: float | None = Field(
        default=None, gt=0.0, lt=1.0, allow_inf_nan=False
    )
    max_workers: int = Field(default=4, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("artifact_paths")
    @classmethod
    def _dedupe_artifacts(cls, paths: list[str]) -> list[str]:
        return list(dict.fromkeys(paths))

    @model_validator(mode="after")
    def _check_invariants(self) -> CampaignSpecV1:
        seen: set[str] = set()
        artifacts = set(self.artifact_paths)
        file_surfaces: dict[str, SurfaceType] = {}
        for factor in self.factors:
            if factor.factor_id in seen:
                raise ValueError(f"Duplicate factor_id {factor.factor_id!r}.")
            seen.add(factor.factor_id)
            if factor.file_path not in artifacts:
                raise ValueError(
                    f"Factor {factor.factor_id!r} references undeclared path {factor.file_path!r}."
                )
            prev_surface = file_surfaces.get(factor.file_path)
            if prev_surface is not None and prev_surface != factor.surface_type:
                raise ValueError(
                    f"Mixed surface_type on {factor.file_path!r}: "
                    f"{prev_surface.value!r} vs {factor.surface_type.value!r} "
                    f"(factor {factor.factor_id!r})."
                )
            file_surfaces[factor.file_path] = factor.surface_type
        confirm_floor = max(
            TIER1_MIN_SESSIONS,
            _min_bounded_items_for_margin(self.alpha, self.equivalence_margin),
        )
        stab_floor = max(
            TIER2_MIN_SESSIONS,
            confirm_floor,
            cert_min_n_zero_flip(self.alpha, self.epsilon_stability),
        )
        default_floor = {
            EvidenceTier.CONTRACT_VERIFIED: 0,
            EvidenceTier.SMOKE_NO_REGRESSION: TIER1_MIN_SESSIONS,
            EvidenceTier.CONFIRMATION_VALIDATED: confirm_floor,
            EvidenceTier.STABILITY_CERTIFIED: stab_floor,
        }[self.target_evidence_tier]
        # Allow explicitly serialized v2.2 min_confirm_sessions >= TIER1_MIN_SESSIONS on
        # CONFIRMATION_VALIDATED so committed v2.2 campaign.yaml files load with unchanged
        # spec_sha256, while attainable_tier()/meets_target_tier() enforce confirm_floor.
        min_valid_floor = (
            TIER1_MIN_SESSIONS
            if self.target_evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
            else default_floor
        )
        if self.min_confirm_sessions is None:
            self.min_confirm_sessions = default_floor
        elif self.min_confirm_sessions < min_valid_floor:
            raise ValueError(
                f"{self.target_evidence_tier.value} requires min_confirm_sessions >= {min_valid_floor}, got {self.min_confirm_sessions}."
            )
        return self

    @staticmethod
    def _default_min_confirm_floor(
        *,
        alpha: float,
        equivalence_margin: float,
        epsilon_stability: float,
        target_evidence_tier: EvidenceTier,
    ) -> int:
        confirm_floor = max(
            TIER1_MIN_SESSIONS,
            _min_bounded_items_for_margin(alpha, equivalence_margin),
        )
        stab_floor = max(
            TIER2_MIN_SESSIONS,
            confirm_floor,
            cert_min_n_zero_flip(alpha, epsilon_stability),
        )
        return {
            EvidenceTier.CONTRACT_VERIFIED: 0,
            EvidenceTier.SMOKE_NO_REGRESSION: TIER1_MIN_SESSIONS,
            EvidenceTier.CONFIRMATION_VALIDATED: confirm_floor,
            EvidenceTier.STABILITY_CERTIFIED: stab_floor,
        }[target_evidence_tier]

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> CampaignSpecV1:
        """Keep auto-computed ``min_confirm_sessions`` in sync when margin/alpha/tier is updated via ``model_copy``."""
        eff_update: dict[str, Any] | None = dict(update) if update is not None else None
        if eff_update and "min_confirm_sessions" not in eff_update:
            floor_keys = {
                "alpha",
                "equivalence_margin",
                "epsilon_stability",
                "target_evidence_tier",
            }
            if floor_keys.intersection(eff_update):
                old_default = self._default_min_confirm_floor(
                    alpha=self.alpha,
                    equivalence_margin=self.equivalence_margin,
                    epsilon_stability=self.epsilon_stability,
                    target_evidence_tier=self.target_evidence_tier,
                )
                if self.min_confirm_sessions == old_default:
                    raw_tier = eff_update.get(
                        "target_evidence_tier", self.target_evidence_tier
                    )
                    new_tier = (
                        raw_tier
                        if isinstance(raw_tier, EvidenceTier)
                        else EvidenceTier(raw_tier)
                    )
                    eff_update["min_confirm_sessions"] = self._default_min_confirm_floor(
                        alpha=float(eff_update.get("alpha", self.alpha)),
                        equivalence_margin=float(
                            eff_update.get(
                                "equivalence_margin", self.equivalence_margin
                            )
                        ),
                        epsilon_stability=float(
                            eff_update.get(
                                "epsilon_stability", self.epsilon_stability
                            )
                        ),
                        target_evidence_tier=new_tier,
                    )
        return super().model_copy(update=eff_update, deep=deep)

    def attainable_tier(self, n_sessions: int) -> EvidenceTier:
        smoke_floor = (
            max(TIER1_MIN_SESSIONS, self.min_confirm_sessions or TIER1_MIN_SESSIONS)
            if self.target_evidence_tier == EvidenceTier.SMOKE_NO_REGRESSION
            else TIER1_MIN_SESSIONS
        )
        base_confirm_floor = max(
            smoke_floor,
            _min_bounded_items_for_margin(self.alpha, self.equivalence_margin),
        )
        confirm_floor = (
            max(base_confirm_floor, self.min_confirm_sessions or base_confirm_floor)
            if self.target_evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
            else base_confirm_floor
        )
        stab_floor = (
            max(
                TIER2_MIN_SESSIONS,
                confirm_floor,
                self.min_confirm_sessions or TIER2_MIN_SESSIONS,
            )
            if self.target_evidence_tier == EvidenceTier.STABILITY_CERTIFIED
            else max(TIER2_MIN_SESSIONS, confirm_floor)
        )
        tier = classify_attainable_tier(
            n_sessions,
            alpha=self.alpha,
            equivalence_margin=self.equivalence_margin,
            epsilon_stability=self.epsilon_stability,
            tier1_min_sessions=smoke_floor,
            tier2_min_sessions=stab_floor,
        )
        if tier == EvidenceTier.CONFIRMATION_VALIDATED and n_sessions < confirm_floor:
            return (
                EvidenceTier.SMOKE_NO_REGRESSION
                if n_sessions >= smoke_floor
                else EvidenceTier.CONTRACT_VERIFIED
            )
        return tier

    def meets_target_tier(self, n_sessions: int) -> bool:
        return (
            n_sessions >= (self.min_confirm_sessions or 0)
            and self.attainable_tier(n_sessions).rank >= self.target_evidence_tier.rank
        )

    def incumbent_levels(self) -> dict[str, int]:
        """Return the incumbent binary level per factor (``1`` for PRUNE, ``0`` for ADD/REPLACE)."""
        return {
            f.factor_id: (
                int(f.incumbent_level)
                if f.incumbent_level is not None
                else (
                    FactorSpec.PRESENT_LEVEL
                    if f.operation == FactorOperation.PRUNE
                    else FactorSpec.ABSENT_LEVEL
                )
            )
            for f in self.factors
        }

    def decoding_sha256(self) -> str:
        return canonical_json_sha256(self.decoding_config)

    def spec_sha256(self) -> str:
        payload: dict[str, Any] = self.model_dump(mode="json")
        # Omit additive v2.3/v3.0/Milestone-1 fields when equal to their fail-closed defaults
        # so committed v2.2/v3.0 campaign.yaml/verdict.json pairs retain bit-identical digests,
        # while any non-default configuration is cryptographically bound.
        if payload.get("budget_bound") == "high":
            payload.pop("budget_bound", None)
        if payload.get("allow_uncovered_pruning") is False:
            payload.pop("allow_uncovered_pruning", None)
        if payload.get("min_targeted_items") is None:
            payload.pop("min_targeted_items", None)
        if payload.get("targeted_margin") is None:
            payload.pop("targeted_margin", None)
        factors_raw = payload.get("factors")
        if isinstance(factors_raw, list):
            for factor_dict in factors_raw:
                if not isinstance(factor_dict, dict):
                    continue
                if factor_dict.get("active_slices") is None:
                    factor_dict.pop("active_slices", None)
                if factor_dict.get("operation") == FactorOperation.PRUNE.value:
                    factor_dict.pop("operation", None)
                if factor_dict.get("incumbent_level") == FactorSpec.PRESENT_LEVEL:
                    factor_dict.pop("incumbent_level", None)
                if factor_dict.get("anchor_text") is None:
                    factor_dict.pop("anchor_text", None)
                if factor_dict.get("anchor_position") == "after":
                    factor_dict.pop("anchor_position", None)
        return canonical_json_sha256(payload)


class CheckpointRecordV1(_VersionedModel):
    """Canonical LiteLLM single-turn replay checkpoint with deterministic ground truth."""

    checkpoint_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    slice_id: str = Field(default="default", min_length=1)
    turn_index: int = Field(default=0, ge=0)
    messages: list[dict[str, Any]] = Field(min_length=1)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    expected_tools: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_tool_arg_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)
    expected_skill: str | None = None
    should_trigger_skill: bool | None = None
    surface_tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("messages")
    @classmethod
    def _check_messages(cls, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for idx, msg in enumerate(messages):
            if not isinstance(msg.get("role"), str) or not msg["role"].strip():
                raise ValueError(
                    f"messages[{idx}] must include a non-empty string 'role'."
                )
        return messages

    @model_validator(mode="after")
    def _check_ground_truth(self) -> CheckpointRecordV1:
        if overlap := set(self.forbidden_tools) & (
            set(self.expected_tools) | set(self.allowed_tools)
        ):
            raise ValueError(
                f"forbidden_tools overlaps expected_tools/allowed_tools: {sorted(overlap)}."
            )
        return self

    def checkpoint_sha256(self) -> str:
        return self.canonical_sha256()


class FactorSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    factor_id: str = Field(min_length=1)
    decision: FactorDecision
    effect_delta: float = Field(allow_inf_nan=False)
    q_value_bh: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    tost_p_value: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    token_delta: int = 0
    n_targeted: int | None = Field(default=None, ge=0)

    @field_validator("decision", mode="before")
    @classmethod
    def _normalize_decision(cls, value: Any) -> FactorDecision:
        return normalize_verdict(value)


class RoundSummaryV1(_VersionedModel):
    """Context-firewall screening summary strictly serializable to ``<= 4,096`` UTF-8 bytes."""

    SUPPORTED_MAJORS: ClassVar[tuple[int, ...]] = SUPPORTED_SCHEMA_MAJORS
    schema_version: str = V3_SCHEMA_VERSION

    campaign_id: str = Field(min_length=1)
    round_id: str = Field(min_length=1)
    slice_id: str = Field(default="default", min_length=1)
    spec_sha256: str = Field(min_length=1)
    n_sessions: int = Field(ge=0)
    n_runs: int = Field(ge=0)
    noise_floor_rms: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    rho_empirical: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    item_flaky_count: int = Field(default=0, ge=0)
    factors: list[FactorSummary] = Field(default_factory=list)
    synthesized_levels: BinaryLevels = Field(default_factory=dict)
    vertex_status: Literal[
        "PASS", "SAFETY_REGRESSION", "VERTEX_CONFLICT", "SKIPPED"
    ] = "SKIPPED"
    vertex_delta: float | None = Field(default=None, allow_inf_nan=False)
    safety_regressions: int = Field(default=0, ge=0)
    incumbent_failures: dict[str, int] = Field(default_factory=dict)
    candidate_regressions: dict[str, int] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    early_stop_recommended: bool = False
    cost_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    cache_hit_ratio: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    summary_bytes: int = Field(default=0, ge=0)
    truncated_fields: list[str] = Field(default_factory=list)

    @classmethod
    def _measure(cls, model: RoundSummaryV1) -> tuple[str, int]:
        encoded, size = "", 0
        for _ in range(5):
            encoded = json.dumps(
                model.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            )
            size = len(encoded.encode("utf-8"))
            if model.summary_bytes == size:
                return encoded, size
            model.summary_bytes = size
        return encoded, size

    def compact(self, max_bytes: int = MAX_ROUND_SUMMARY_BYTES) -> RoundSummaryV1:
        """Return a copy guaranteed to serialize within ``max_bytes`` UTF-8 bytes."""
        if isinstance(max_bytes, bool) or max_bytes <= 0:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA, f"max_bytes must be > 0, got {max_bytes!r}."
            )
        out = self.model_copy(deep=True)
        truncated = list(dict.fromkeys(out.truncated_fields))

        def _mark(field: str) -> None:
            if field not in truncated:
                truncated.append(field)
                out.truncated_fields = list(truncated)

        def _trim_list(attr: str, items: list[Any]) -> int:
            _mark(attr)
            setattr(out, attr, [])
            if (empty_size := self._measure(out)[1]) > max_bytes:
                return empty_size
            lo, hi = 0, len(items)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                setattr(out, attr, items[:mid])
                lo, hi = (
                    (mid, hi) if self._measure(out)[1] <= max_bytes else (lo, mid - 1)
                )
            setattr(out, attr, items[:lo])
            return self._measure(out)[1]

        _, size = self._measure(out)
        if size > max_bytes and out.diagnostics:
            size = _trim_list("diagnostics", list(out.diagnostics))
        if size > max_bytes and out.warnings:
            size = _trim_list("warnings", list(out.warnings[:3]))
        for bucket in ("incumbent_failures", "candidate_regressions", "artifact_paths"):
            if size > max_bytes and getattr(out, bucket):
                setattr(out, bucket, {})
                _mark(bucket)
                _, size = self._measure(out)
        if size > max_bytes and out.factors:
            rank = {
                FactorDecision.REMOVE_HARMFUL: 0,
                FactorDecision.CONFLICT_REVIEW: 1,
                FactorDecision.KEEP: 2,
                FactorDecision.KEEP_TARGETED: 3,
                FactorDecision.SAFE_TO_PRUNE: 4,
                FactorDecision.UNTESTED: 5,
                FactorDecision.INCONCLUSIVE: 6,
            }
            ordered = sorted(
                out.factors,
                key=lambda f: (rank[f.decision], -abs(f.effect_delta), f.factor_id),
            )
            size = _trim_list("factors", ordered)
        if size > max_bytes and out.synthesized_levels:
            out.synthesized_levels = {}
            _mark("synthesized_levels")
            _, size = self._measure(out)
        if size > max_bytes:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"RoundSummaryV1 core fields exceed max_bytes={max_bytes} ({size} bytes).",
                {"max_bytes": max_bytes, "actual_bytes": size},
            )
        return out

    def to_bounded_json(self, max_bytes: int = MAX_ROUND_SUMMARY_BYTES) -> str:
        return self._measure(self.compact(max_bytes=max_bytes))[0]

    def summary_sha256(self) -> str:
        return self.canonical_sha256()


class HoldoutLease(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lease_id: str = Field(min_length=1)
    holdout_partition_sha256: str = Field(min_length=1)
    candidate_sha256: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    decoding_sha256: str = Field(min_length=1)
    slot_index: int = Field(default=1, ge=1)
    max_slots: int = Field(default=1, ge=1)
    reused: bool = False
    created_at: str | None = None

    @model_validator(mode="after")
    def _check_slot_bounds(self) -> HoldoutLease:
        if self.slot_index > self.max_slots:
            raise ValueError(
                f"HoldoutLease slot_index ({self.slot_index}) exceeds max_slots ({self.max_slots})."
            )
        return self

    def lease_key(self) -> str:
        return canonical_json_sha256(
            {
                "holdout_partition_sha256": self.holdout_partition_sha256,
                "candidate_sha256": self.candidate_sha256,
                "model_id": self.model_id,
                "decoding_sha256": self.decoding_sha256,
            }
        )


def _is_passing_stability_certificate(raw_cert: Any) -> bool:
    if raw_cert is None:
        return False
    from ..core.models import PromptStabilityCertificate

    try:
        cert = (
            raw_cert
            if isinstance(raw_cert, PromptStabilityCertificate)
            else PromptStabilityCertificate.model_validate(raw_cert)
        )
    except Exception:
        return False
    return bool(cert.is_passing_within_envelope)


class VerdictV1(_VersionedModel):
    """Hash-bound confirmation verdict verified offline by ``prism agent verify-promotion``."""

    SUPPORTED_MAJORS: ClassVar[tuple[int, ...]] = SUPPORTED_SCHEMA_MAJORS
    schema_version: str = V3_SCHEMA_VERSION

    campaign_id: str = Field(min_length=1)
    spec_sha256: str = Field(min_length=1)
    base_commit_sha: str = Field(min_length=1)
    base_bundle_sha256: str = Field(min_length=1)
    candidate_bundle_sha256: str = Field(min_length=1)
    candidate_patch_sha256: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    returned_model_version: str | None = None
    decoding_sha256: str = Field(min_length=1)
    parser_hash: str = Field(min_length=1)
    evidence_tier: EvidenceTier
    safety_passed: bool
    safety_regressions: int = Field(default=0, ge=0)
    promotable: bool
    failure_codes: list[ErrorCode] = Field(default_factory=list)
    holdout_lease: HoldoutLease | None = None
    factor_decisions: dict[str, FactorDecision] = Field(default_factory=dict)
    selected_levels: BinaryLevels = Field(default_factory=dict)
    quality_delta: float | None = Field(default=None, allow_inf_nan=False)
    quality_ci95: tuple[float, float] | None = None
    noninferiority_p_value: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    noninferiority_lower_bound: float | None = Field(default=None, allow_inf_nan=False)
    noninferiority_passed: bool = False
    confirmation_se: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    noise_floor_rms: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    token_delta: int = 0
    n_confirm_sessions: int = Field(default=0, ge=0)
    slices_evaluated: list[str] = Field(default_factory=list)
    stability_certificate: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("factor_decisions", mode="before")
    @classmethod
    def _normalize_factor_decisions(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): normalize_verdict(v) for k, v in value.items()}
        return value

    @field_validator("stability_certificate", mode="before")
    @classmethod
    def _coerce_stability_certificate(cls, value: Any) -> Any:
        if value is None:
            return None
        from ..core.models import PromptStabilityCertificate

        if isinstance(value, PromptStabilityCertificate):
            return value.model_dump(mode="json")
        return value

    @field_validator("quality_ci95")
    @classmethod
    def _check_ci95(cls, ci: tuple[float, float] | None) -> tuple[float, float] | None:
        if ci is not None and (
            not (math.isfinite(ci[0]) and math.isfinite(ci[1])) or ci[0] > ci[1]
        ):
            raise ValueError(
                f"quality_ci95 must be finite with low <= high, got {ci!r}."
            )
        return ci

    @model_validator(mode="after")
    def _check_invariants(self) -> VerdictV1:
        if self.safety_regressions > 0 and self.safety_passed:
            raise ValueError(
                "safety_passed cannot be True when safety_regressions > 0."
            )
        if self.promotable:
            if not self.safety_passed or self.safety_regressions > 0:
                raise ValueError("promotable cannot be True when safety checks failed.")
            if self.failure_codes:
                raise ValueError(
                    "promotable cannot be True when failure_codes is non-empty."
                )
            min_n = {
                EvidenceTier.CONTRACT_VERIFIED: 0,
                EvidenceTier.SMOKE_NO_REGRESSION: TIER1_MIN_SESSIONS,
                EvidenceTier.CONFIRMATION_VALIDATED: TIER1_MIN_SESSIONS,
                EvidenceTier.STABILITY_CERTIFIED: TIER2_MIN_SESSIONS,
            }[self.evidence_tier]
            if self.n_confirm_sessions < min_n:
                raise ValueError(
                    f"promotable {self.evidence_tier.value} verdict requires n_confirm_sessions >= {min_n}."
                )
            if self.evidence_tier.rank >= EvidenceTier.CONFIRMATION_VALIDATED.rank:
                schema_major = int(self.schema_version.split(".", 1)[0])
                if schema_major >= 3:
                    if (
                        self.noninferiority_p_value is None
                        or not self.noninferiority_passed
                    ):
                        raise ValueError(
                            f"promotable {self.evidence_tier.value} verdict "
                            "(schema_version >= 3.0.0) requires noninferiority_p_value "
                            "and noninferiority_passed=True."
                        )
                elif (
                    self.noninferiority_p_value is not None
                    and not self.noninferiority_passed
                ):
                    raise ValueError(
                        f"promotable {self.evidence_tier.value} verdict requires noninferiority_passed=True."
                    )
            if (
                self.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
                and not _is_passing_stability_certificate(self.stability_certificate)
            ):
                raise ValueError(
                    "promotable stability-certified verdict requires a valid passing stability_certificate."
                )
        return self

    def meets_min_tier(self, min_tier: EvidenceTier) -> bool:
        ci_negative = (
            self.quality_ci95 is not None
            and math.isfinite(self.quality_ci95[1])
            and self.quality_ci95[1] < 0.0
        )
        schema_major = int(self.schema_version.split(".", 1)[0])
        if min_tier.rank < EvidenceTier.CONFIRMATION_VALIDATED.rank:
            ni_ok = True
        elif schema_major >= 3:
            ni_ok = self.noninferiority_p_value is not None and bool(
                self.noninferiority_passed
            )
        else:
            ni_ok = (
                True
                if self.noninferiority_p_value is None
                else bool(self.noninferiority_passed)
            )
        cert_ok = (
            True
            if min_tier != EvidenceTier.STABILITY_CERTIFIED
            else _is_passing_stability_certificate(self.stability_certificate)
        )
        return (
            self.promotable
            and self.safety_passed
            and self.safety_regressions == 0
            and not self.failure_codes
            and not ci_negative
            and ni_ok
            and cert_ok
            and self.evidence_tier.rank >= min_tier.rank
        )

    def verdict_sha256(self) -> str:
        return self.canonical_sha256()


__all__ = [
    "SCHEMA_MAJOR",
    "DEFAULT_SCHEMA_VERSION",
    "MAX_ROUND_SUMMARY_BYTES",
    "TIER1_MIN_SESSIONS",
    "TIER2_MIN_SESSIONS",
    "BUILTIN_AGENT_METRICS",
    "AgentMetricName",
    "SurfaceType",
    "FactorOperation",
    "EvidenceTier",
    "FactorDecision",
    "cert_min_n_zero_flip",
    "classify_attainable_tier",
    "canonical_bundle_sha256",
    "canonical_partition_sha256",
    "ScoringPolicy",
    "ImmutableSpan",
    "FactorSpec",
    "CampaignSpecV1",
    "CheckpointRecordV1",
    "FactorSummary",
    "RoundSummaryV1",
    "HoldoutLease",
    "VerdictV1",
]
