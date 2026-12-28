"""Continual sleep-time epoch ledger, rolling holdout demotion, and alpha-spending manager."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..core.fs import atomic_write_text, exclusive_file_lock
from ..core.schema import canonical_json_sha256, validate_schema_version
from .errors import AgentHarnessError, ErrorCode
from .importers import split_screen_holdout, write_checkpoints_jsonl
from .models import (
    DEFAULT_SCHEMA_VERSION,
    SCHEMA_MAJOR,
    CheckpointRecordV1,
    canonical_partition_sha256,
)

_ALPHA_EPS = 1e-12


class AlphaSpendingPolicy(StrEnum):
    """Holdout reuse and family-wise Type-I error spending policy across epochs."""

    FRESH_ONLY = "fresh_only"
    BONFERRONI = "bonferroni"
    GEOMETRIC = "geometric"


class EpochRecordV1(BaseModel):
    """Persisted audit record for one continual sleep-time consolidation epoch."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = DEFAULT_SCHEMA_VERSION
    epoch_id: str = Field(min_length=1)
    epoch_index: int = Field(ge=1)
    created_at: str = Field(min_length=1)
    screen_partition_sha256: str = Field(min_length=1)
    holdout_partition_sha256: str = Field(min_length=1)
    screen_session_ids: list[str] = Field(default_factory=list)
    holdout_session_ids: list[str] = Field(default_factory=list)
    demoted_from_epoch_id: str | None = None
    effective_alpha: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)
    alpha_policy: AlphaSpendingPolicy = AlphaSpendingPolicy.FRESH_ONLY
    holdout_reused: bool = False
    reuse_slot_index: int = Field(default=0, ge=0)
    promoted: bool | None = None
    verdict_sha256: str | None = None

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        validate_schema_version(value, (SCHEMA_MAJOR,), cls.__name__)
        return value

    @field_validator("screen_session_ids", "holdout_session_ids")
    @classmethod
    def _normalize_session_ids(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for sid in value:
            if not isinstance(sid, str) or not sid.strip():
                raise ValueError("Session IDs must be non-empty strings.")
            cleaned.append(sid)
        return sorted(set(cleaned))

    @field_validator("verdict_sha256")
    @classmethod
    def _check_verdict_sha256(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("verdict_sha256 must be non-empty when provided.")
        return value

    @model_validator(mode="after")
    def _check_invariants(self) -> EpochRecordV1:
        if not self.holdout_session_ids:
            raise ValueError("holdout_session_ids must be non-empty.")
        overlap = set(self.screen_session_ids) & set(self.holdout_session_ids)
        if overlap:
            raise ValueError(
                f"screen_session_ids and holdout_session_ids must be disjoint; overlap={sorted(overlap)[:5]}."
            )
        return self

    def canonical_sha256(self) -> str:
        return canonical_json_sha256(self.model_dump(mode="json"))


class EpochPlan(BaseModel):
    """Materialized checkpoint splits and metadata returned by ``EpochHoldoutManager.prepare_epoch``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = DEFAULT_SCHEMA_VERSION
    epoch_record: EpochRecordV1
    screen_checkpoints: list[CheckpointRecordV1] = Field(default_factory=list)
    holdout_checkpoints: list[CheckpointRecordV1] = Field(default_factory=list)
    effective_alpha: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)
    new_session_count: int = Field(ge=0)
    demoted_session_count: int = Field(ge=0)
    screen_path: Path | None = None
    holdout_path: Path | None = None
    warnings: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        validate_schema_version(value, (SCHEMA_MAJOR,), cls.__name__)
        return value


class _PartitionUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uses: int = Field(default=0, ge=0)
    cumulative_alpha: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    origin_epoch_id: str | None = None
    origin_base_alpha: float | None = Field(
        default=None, gt=0.0, lt=0.5, allow_inf_nan=False
    )
    origin_alpha_policy: AlphaSpendingPolicy | None = None
    origin_max_reuse_budget: int | None = Field(default=None, ge=1)


class _EpochLedgerState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = DEFAULT_SCHEMA_VERSION
    epochs: list[EpochRecordV1] = Field(default_factory=list)
    seen_session_ids: list[str] = Field(default_factory=list)
    active_holdout_checkpoints: list[CheckpointRecordV1] = Field(default_factory=list)
    retired_holdout_checkpoints: list[CheckpointRecordV1] = Field(default_factory=list)
    retired_holdout_session_ids: list[str] = Field(default_factory=list)
    partition_usage: dict[str, _PartitionUsage] = Field(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        validate_schema_version(value, (SCHEMA_MAJOR,), cls.__name__)
        return value


def _validate_base_alpha(base_alpha: float) -> float:
    if (
        isinstance(base_alpha, bool)
        or not isinstance(base_alpha, (int, float))
        or not math.isfinite(base_alpha)
        or not (0.0 < float(base_alpha) < 0.5)
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"base_alpha must be a finite float in (0, 0.5), got {base_alpha!r}.",
        )
    return float(base_alpha)


def _validate_policy(policy: AlphaSpendingPolicy | str) -> AlphaSpendingPolicy:
    if isinstance(policy, AlphaSpendingPolicy):
        return policy
    if isinstance(policy, str):
        try:
            return AlphaSpendingPolicy(policy)
        except ValueError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid alpha_policy {policy!r}; expected one of {[p.value for p in AlphaSpendingPolicy]}.",
            ) from exc
    raise AgentHarnessError.from_code(
        ErrorCode.INVALID_SCHEMA,
        f"Invalid alpha_policy {policy!r}; expected AlphaSpendingPolicy.",
    )


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"{name} must be an int >= 0, got {value!r}.",
        )
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"{name} must be an int >= 1, got {value!r}.",
        )
    return value


def compute_effective_alpha(
    base_alpha: float,
    *,
    policy: AlphaSpendingPolicy,
    reuse_slot: int,
    max_reuse_budget: int,
) -> float:
    """Compute per-epoch effective alpha for holdout use index ``reuse_slot`` (0-based).

    - ``reuse_slot == 0`` is the initial fresh evaluation on a holdout partition;
      ``reuse_slot >= 1`` are subsequent low-traffic reuses of that same partition.
    - ``FRESH_ONLY``: returns ``base_alpha`` for ``reuse_slot == 0`` and raises
      ``AgentHarnessError(ErrorCode.HOLDOUT_BUDGET_EXHAUSTED)`` for any ``reuse_slot >= 1``.
    - ``BONFERRONI``: returns ``base_alpha / max_reuse_budget`` for ``0 <= reuse_slot < max_reuse_budget``.
    - ``GEOMETRIC``: returns ``base_alpha / 2^(reuse_slot + 1)`` for ``0 <= reuse_slot < max_reuse_budget``.
    """
    alpha = _validate_base_alpha(base_alpha)
    resolved_policy = _validate_policy(policy)
    slot = _validate_non_negative_int(reuse_slot, "reuse_slot")
    budget = _validate_positive_int(max_reuse_budget, "max_reuse_budget")

    if resolved_policy == AlphaSpendingPolicy.FRESH_ONLY:
        if slot > 0:
            raise AgentHarnessError.from_code(
                ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                "Holdout reuse is forbidden under alpha_policy='fresh_only'.",
                {
                    "alpha_policy": resolved_policy.value,
                    "reuse_slot": slot,
                    "max_reuse_budget": 1,
                },
            )
        return alpha

    if slot >= budget:
        raise AgentHarnessError.from_code(
            ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
            f"Holdout reuse budget exhausted (slot {slot + 1} exceeds max_reuse_budget={budget}).",
            {
                "alpha_policy": resolved_policy.value,
                "reuse_slot": slot,
                "max_reuse_budget": budget,
            },
        )

    if resolved_policy == AlphaSpendingPolicy.BONFERRONI:
        effective = alpha / float(budget)
    else:
        effective = math.ldexp(alpha, -(slot + 1))

    if not math.isfinite(effective) or effective <= 0.0:
        raise AgentHarnessError.from_code(
            ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
            f"Effective alpha underflowed to {effective!r} at reuse_slot={slot}.",
            {
                "alpha_policy": resolved_policy.value,
                "reuse_slot": slot,
                "max_reuse_budget": budget,
            },
        )
    return effective


def _check_no_duplicate_session_slice(
    checkpoints: Sequence[CheckpointRecordV1], label: str
) -> None:
    seen_pairs: set[tuple[str, str]] = set()
    for cp in checkpoints:
        pair = (cp.session_id, cp.slice_id)
        if pair in seen_pairs:
            raise AgentHarnessError.from_code(
                ErrorCode.SPLIT_LEAKAGE,
                f"Duplicate (session_id, slice_id)={pair!r} in {label}.",
                {"label": label, "session_id": cp.session_id, "slice_id": cp.slice_id},
            )
        seen_pairs.add(pair)


def _dedupe_session_slice_preserve_order(
    checkpoints: Sequence[CheckpointRecordV1],
) -> list[CheckpointRecordV1]:
    seen_pairs: set[tuple[str, str]] = set()
    out: list[CheckpointRecordV1] = []
    for cp in checkpoints:
        pair = (cp.session_id, cp.slice_id)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        out.append(cp)
    return out


def _select_replay_checkpoints(
    candidates: Sequence[CheckpointRecordV1],
    *,
    excluded_sessions: set[str],
    max_replay_sessions: int | None,
) -> tuple[list[CheckpointRecordV1], int]:
    """Select replay checkpoints newest-first, respecting ``max_replay_sessions``."""
    if max_replay_sessions == 0 or not candidates:
        return [], 0

    ordered_sessions: list[str] = []
    by_session: dict[str, list[CheckpointRecordV1]] = {}
    for cp in _dedupe_session_slice_preserve_order(candidates):
        if cp.session_id in excluded_sessions:
            continue
        if cp.session_id not in by_session:
            ordered_sessions.append(cp.session_id)
            by_session[cp.session_id] = []
        by_session[cp.session_id].append(cp)

    if max_replay_sessions is not None:
        ordered_sessions = ordered_sessions[:max_replay_sessions]

    selected = [cp for sid in ordered_sessions for cp in by_session[sid]]
    return selected, len(ordered_sessions)


class EpochHoldoutManager:
    """Atomic, file-locked rolling epoch and holdout partition manager.

    Enforces zero cross-epoch session leakage into holdout, demotes completed
    epochs' retired holdouts into subsequent screening sets to prevent
    catastrophic forgetting, and bounds low-traffic holdout reuse via explicit
    alpha-spending schedules.
    """

    def __init__(self, ledger_path: Path | str) -> None:
        self.ledger_path = Path(ledger_path)
        self._lock_path = self.ledger_path.with_suffix(".lock")

    def _load_state_unlocked(self) -> _EpochLedgerState:
        if not self.ledger_path.exists():
            return _EpochLedgerState()
        try:
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Epoch ledger root must be a JSON object.")
            return _EpochLedgerState.model_validate(raw)
        except Exception as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Corrupt epoch ledger {self.ledger_path}: {exc}",
            ) from exc

    def _save_state_unlocked(self, state: _EpochLedgerState) -> None:
        payload = state.model_dump(mode="json")
        atomic_write_text(
            self.ledger_path,
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            create_parents=True,
        )

    def load_epochs(self) -> list[EpochRecordV1]:
        """Return all persisted ``EpochRecordV1`` entries in chronological order."""
        with exclusive_file_lock(self._lock_path):
            return list(self._load_state_unlocked().epochs)

    def get_epoch(self, epoch_id: str) -> EpochRecordV1 | None:
        """Look up a single ``EpochRecordV1`` by ``epoch_id``."""
        with exclusive_file_lock(self._lock_path):
            for rec in self._load_state_unlocked().epochs:
                if rec.epoch_id == epoch_id:
                    return rec
        return None

    def latest_epoch(self) -> EpochRecordV1 | None:
        """Return the most recent ``EpochRecordV1``, or ``None`` if empty."""
        with exclusive_file_lock(self._lock_path):
            epochs = self._load_state_unlocked().epochs
            return epochs[-1] if epochs else None

    def seen_session_ids(self) -> set[str]:
        """Return all session IDs ever observed across persisted epochs."""
        with exclusive_file_lock(self._lock_path):
            state = self._load_state_unlocked()
            seen = set(state.seen_session_ids)
            for rec in state.epochs:
                seen.update(rec.screen_session_ids)
                seen.update(rec.holdout_session_ids)
            return seen

    def partition_spent_alpha(self, holdout_partition_sha256: str) -> float:
        """Return cumulative alpha spent on ``holdout_partition_sha256`` so far."""
        with exclusive_file_lock(self._lock_path):
            usage = self._load_state_unlocked().partition_usage.get(
                holdout_partition_sha256
            )
            return usage.cumulative_alpha if usage is not None else 0.0

    def partition_use_count(self, holdout_partition_sha256: str) -> int:
        """Return total evaluation uses recorded for ``holdout_partition_sha256``."""
        with exclusive_file_lock(self._lock_path):
            usage = self._load_state_unlocked().partition_usage.get(
                holdout_partition_sha256
            )
            return usage.uses if usage is not None else 0

    def prepare_epoch(
        self,
        incoming_checkpoints: Sequence[CheckpointRecordV1],
        *,
        base_alpha: float = 0.05,
        holdout_fraction: float = 0.5,
        min_holdout_sessions: int = 1,
        max_replay_sessions: int | None = None,
        alpha_policy: AlphaSpendingPolicy = AlphaSpendingPolicy.FRESH_ONLY,
        max_reuse_budget: int = 1,
        seed: int = 42,
        out_dir: Path | str | None = None,
        active_holdout_checkpoints: Sequence[CheckpointRecordV1] | None = None,
        previous_holdout_checkpoints: Sequence[CheckpointRecordV1] | None = None,
        commit: bool = True,
    ) -> EpochPlan:
        """Prepare the next epoch's disjoint screen/holdout splits and persist the ledger atomically."""
        alpha = _validate_base_alpha(base_alpha)
        resolved_policy = _validate_policy(alpha_policy)
        if (
            isinstance(holdout_fraction, bool)
            or not isinstance(holdout_fraction, (int, float))
            or not math.isfinite(holdout_fraction)
            or not (0.0 < float(holdout_fraction) < 1.0)
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"holdout_fraction must be finite in (0, 1), got {holdout_fraction!r}.",
            )
        min_holdout = _validate_positive_int(
            min_holdout_sessions, "min_holdout_sessions"
        )
        if max_replay_sessions is not None:
            max_replay: int | None = _validate_non_negative_int(
                max_replay_sessions, "max_replay_sessions"
            )
        else:
            max_replay = None
        budget = _validate_positive_int(max_reuse_budget, "max_reuse_budget")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"seed must be an int, got {seed!r}.",
            )

        with exclusive_file_lock(self._lock_path):
            state = self._load_state_unlocked()
            prev_epoch = state.epochs[-1] if state.epochs else None
            epoch_index = (prev_epoch.epoch_index + 1) if prev_epoch is not None else 1
            epoch_id = f"epoch_{epoch_index:04d}"

            prior_seen_sessions: set[str] = set(state.seen_session_ids)
            all_prior_screen_sessions: set[str] = set()
            all_retired_holdout_sessions: set[str] = set(
                state.retired_holdout_session_ids
            )
            active_sha = (
                prev_epoch.holdout_partition_sha256 if prev_epoch is not None else None
            )
            for rec in state.epochs:
                prior_seen_sessions.update(rec.screen_session_ids)
                prior_seen_sessions.update(rec.holdout_session_ids)
                all_prior_screen_sessions.update(rec.screen_session_ids)
                if rec.holdout_partition_sha256 != active_sha:
                    all_retired_holdout_sessions.update(rec.holdout_session_ids)

            warnings: list[str] = []

            # 1. Deduplicate incoming checkpoints against all previously seen sessions.
            fresh_incoming: list[CheckpointRecordV1] = []
            filtered_sessions: set[str] = set()
            filtered_cp_count = 0
            for cp in incoming_checkpoints:
                if cp.session_id in prior_seen_sessions:
                    filtered_sessions.add(cp.session_id)
                    filtered_cp_count += 1
                    continue
                fresh_incoming.append(cp)

            if filtered_cp_count > 0:
                warnings.append(
                    f"Filtered {len(filtered_sessions)} previously seen session(s) "
                    f"({filtered_cp_count} checkpoint(s)) from incoming batch to prevent holdout leakage."
                )

            _check_no_duplicate_session_slice(fresh_incoming, "incoming_checkpoints")
            new_session_ids = sorted({cp.session_id for cp in fresh_incoming})
            new_session_count = len(new_session_ids)

            # 2. Attempt session-disjoint split of brand-new sessions.
            split_screen: list[CheckpointRecordV1] = []
            split_holdout: list[CheckpointRecordV1] = []
            fresh_holdout_count = 0
            if new_session_count >= 2:
                split_res = split_screen_holdout(
                    fresh_incoming,
                    holdout_fraction=float(holdout_fraction),
                    seed=seed,
                    out_dir=None,
                )
                split_screen = list(split_res.screen)
                split_holdout = list(split_res.holdout)
                fresh_holdout_count = len(split_res.holdout_sessions)

            # 3. Fresh holdout path vs low-traffic holdout-reuse fallback.
            holdout_reused = False
            reuse_slot_index = 0
            demoted_from_epoch_id: str | None = None
            demoted_session_count = 0
            new_retired_bank = list(state.retired_holdout_checkpoints)
            new_retired_sessions = set(all_retired_holdout_sessions)

            if fresh_holdout_count >= min_holdout:
                holdout_checkpoints = split_holdout
                holdout_sha = canonical_partition_sha256(holdout_checkpoints)
                reuse_slot_index = 0
                effective_alpha = compute_effective_alpha(
                    alpha,
                    policy=resolved_policy,
                    reuse_slot=reuse_slot_index,
                    max_reuse_budget=budget,
                )

                # Retire previous epoch's active holdout into the replay bank.
                prev_active_cps = list(state.active_holdout_checkpoints)
                if prev_epoch is not None:
                    new_retired_sessions.update(prev_epoch.holdout_session_ids)
                if prev_active_cps:
                    new_retired_bank = _dedupe_session_slice_preserve_order(
                        [*prev_active_cps, *new_retired_bank]
                    )

                if previous_holdout_checkpoints is not None:
                    _check_no_duplicate_session_slice(
                        previous_holdout_checkpoints, "previous_holdout_checkpoints"
                    )
                    replay_candidates = list(previous_holdout_checkpoints)
                    if replay_candidates:
                        new_retired_bank = _dedupe_session_slice_preserve_order(
                            [*replay_candidates, *new_retired_bank]
                        )
                        new_retired_sessions.update(
                            cp.session_id for cp in replay_candidates
                        )
                else:
                    replay_candidates = list(new_retired_bank)

                # Do NOT exclude holdout sessions here so explicit leakage in
                # caller-supplied previous_holdout_checkpoints is caught below.
                demoted_checkpoints, demoted_session_count = _select_replay_checkpoints(
                    replay_candidates,
                    excluded_sessions=set(),
                    max_replay_sessions=max_replay,
                )
                if demoted_session_count > 0 and prev_epoch is not None:
                    demoted_from_epoch_id = prev_epoch.epoch_id

                screen_checkpoints = [*split_screen, *demoted_checkpoints]
                next_active_holdout = list(holdout_checkpoints)
            else:
                # Low-traffic fallback
                if resolved_policy == AlphaSpendingPolicy.FRESH_ONLY:
                    raise AgentHarnessError.from_code(
                        ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                        f"Insufficient fresh holdout sessions ({fresh_holdout_count} < {min_holdout}) "
                        f"under alpha_policy='fresh_only'.",
                        {
                            "fresh_holdout_sessions": fresh_holdout_count,
                            "min_holdout_sessions": min_holdout,
                            "new_session_count": new_session_count,
                            "alpha_policy": resolved_policy.value,
                        },
                    )

                candidate_active = (
                    list(active_holdout_checkpoints)
                    if active_holdout_checkpoints is not None
                    else list(state.active_holdout_checkpoints)
                )
                if not candidate_active:
                    raise AgentHarnessError.from_code(
                        ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                        f"Insufficient fresh holdout sessions ({fresh_holdout_count} < {min_holdout}) "
                        "and no active holdout checkpoints are available to reuse.",
                        {
                            "fresh_holdout_sessions": fresh_holdout_count,
                            "min_holdout_sessions": min_holdout,
                            "alpha_policy": resolved_policy.value,
                        },
                    )

                _check_no_duplicate_session_slice(
                    candidate_active, "active_holdout_checkpoints"
                )
                candidate_holdout_sids = {cp.session_id for cp in candidate_active}
                if prior_screen_leak := sorted(
                    candidate_holdout_sids & all_prior_screen_sessions
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPLIT_LEAKAGE,
                        f"Holdout leakage detected in {epoch_id}: session(s) already appeared in prior screen split: {prior_screen_leak[:5]}.",
                        {"epoch_id": epoch_id, "leaked_sessions": prior_screen_leak},
                    )
                if retired_leak := sorted(
                    candidate_holdout_sids & all_retired_holdout_sessions
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPLIT_LEAKAGE,
                        f"Holdout leakage detected in {epoch_id}: retired holdout session(s) cannot re-enter holdout: {retired_leak[:5]}.",
                        {"epoch_id": epoch_id, "leaked_sessions": retired_leak},
                    )
                holdout_checkpoints = candidate_active
                holdout_sha = canonical_partition_sha256(holdout_checkpoints)
                if (
                    prev_epoch is not None
                    and holdout_sha != prev_epoch.holdout_partition_sha256
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPLIT_LEAKAGE,
                        f"Active holdout mismatch in {epoch_id}: supplied active_holdout_checkpoints "
                        f"digest {holdout_sha[:12]} does not match active partition "
                        f"{prev_epoch.holdout_partition_sha256[:12]} from {prev_epoch.epoch_id}.",
                        {
                            "epoch_id": epoch_id,
                            "supplied_holdout_sha256": holdout_sha,
                            "expected_holdout_sha256": prev_epoch.holdout_partition_sha256,
                            "active_epoch_id": prev_epoch.epoch_id,
                        },
                    )
                existing_usage = state.partition_usage.get(holdout_sha)
                prior_uses = existing_usage.uses if existing_usage is not None else 0
                prior_spent = (
                    existing_usage.cumulative_alpha
                    if existing_usage is not None
                    else 0.0
                )

                # Fail closed if caller mutates origin base_alpha, policy, or reuse budget on an active partition.
                eff_budget_alpha = alpha
                if existing_usage is not None:
                    if (
                        existing_usage.origin_base_alpha is not None
                        and alpha > existing_usage.origin_base_alpha + _ALPHA_EPS
                    ):
                        raise AgentHarnessError.from_code(
                            ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                            f"Cannot raise base_alpha from origin {existing_usage.origin_base_alpha:.6g} "
                            f"to {alpha:.6g} on active holdout partition {holdout_sha[:12]}.",
                            {
                                "holdout_partition_sha256": holdout_sha,
                                "origin_base_alpha": existing_usage.origin_base_alpha,
                                "requested_base_alpha": alpha,
                            },
                        )
                    if existing_usage.origin_base_alpha is not None:
                        eff_budget_alpha = min(alpha, existing_usage.origin_base_alpha)
                    if (
                        existing_usage.origin_alpha_policy is not None
                        and resolved_policy != existing_usage.origin_alpha_policy
                    ):
                        raise AgentHarnessError.from_code(
                            ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                            f"Cannot switch alpha_policy from origin {existing_usage.origin_alpha_policy.value!r} "
                            f"to {resolved_policy.value!r} on active holdout partition {holdout_sha[:12]}.",
                            {
                                "holdout_partition_sha256": holdout_sha,
                                "origin_alpha_policy": existing_usage.origin_alpha_policy.value,
                                "requested_alpha_policy": resolved_policy.value,
                            },
                        )
                    if (
                        existing_usage.origin_max_reuse_budget is not None
                        and budget != existing_usage.origin_max_reuse_budget
                    ):
                        raise AgentHarnessError.from_code(
                            ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                            f"Cannot change max_reuse_budget from origin {existing_usage.origin_max_reuse_budget} "
                            f"to {budget} on active holdout partition {holdout_sha[:12]}.",
                            {
                                "holdout_partition_sha256": holdout_sha,
                                "origin_max_reuse_budget": existing_usage.origin_max_reuse_budget,
                                "requested_max_reuse_budget": budget,
                            },
                        )

                holdout_reused = True
                reuse_slot_index = prior_uses
                effective_alpha = compute_effective_alpha(
                    eff_budget_alpha,
                    policy=resolved_policy,
                    reuse_slot=reuse_slot_index,
                    max_reuse_budget=budget,
                )

                if prior_spent + effective_alpha > eff_budget_alpha + _ALPHA_EPS:
                    raise AgentHarnessError.from_code(
                        ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                        f"Cumulative alpha budget exhausted for holdout partition {holdout_sha[:12]} "
                        f"({prior_spent + effective_alpha:.6g} > base_alpha={eff_budget_alpha:.6g}).",
                        {
                            "holdout_partition_sha256": holdout_sha,
                            "prior_spent_alpha": prior_spent,
                            "requested_alpha": effective_alpha,
                            "base_alpha": eff_budget_alpha,
                            "prior_uses": prior_uses,
                            "max_reuse_budget": budget,
                            "alpha_policy": resolved_policy.value,
                        },
                    )

                holdout_sid_set = {cp.session_id for cp in holdout_checkpoints}
                demoted_checkpoints, demoted_session_count = _select_replay_checkpoints(
                    new_retired_bank,
                    excluded_sessions=holdout_sid_set,
                    max_replay_sessions=max_replay,
                )
                # Brand-new sessions insufficient for a fresh holdout still enrich screen_t.
                screen_checkpoints = [*fresh_incoming, *demoted_checkpoints]
                next_active_holdout = list(holdout_checkpoints)
                warnings.append(
                    f"Low-traffic fallback: reused active holdout partition {holdout_sha[:12]} "
                    f"(use {reuse_slot_index + 1}/{budget}, policy={resolved_policy.value}, "
                    f"effective_alpha={effective_alpha:.6g})."
                )

            # 4. Fail-closed strict disjointness & zero-leakage assertions.
            _check_no_duplicate_session_slice(screen_checkpoints, "screen_checkpoints")
            _check_no_duplicate_session_slice(
                holdout_checkpoints, "holdout_checkpoints"
            )
            screen_session_ids = sorted({cp.session_id for cp in screen_checkpoints})
            holdout_session_ids = sorted({cp.session_id for cp in holdout_checkpoints})
            screen_set = set(screen_session_ids)
            holdout_set = set(holdout_session_ids)

            if overlap := sorted(screen_set & holdout_set):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Screen/holdout session overlap detected in {epoch_id}: {overlap[:5]}.",
                    {"epoch_id": epoch_id, "overlap_sessions": overlap},
                )
            if prior_screen_leak := sorted(holdout_set & all_prior_screen_sessions):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Holdout leakage detected in {epoch_id}: session(s) already appeared in prior screen split: {prior_screen_leak[:5]}.",
                    {"epoch_id": epoch_id, "leaked_sessions": prior_screen_leak},
                )
            if retired_leak := sorted(holdout_set & all_retired_holdout_sessions):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Holdout leakage detected in {epoch_id}: retired holdout session(s) cannot re-enter holdout: {retired_leak[:5]}.",
                    {"epoch_id": epoch_id, "leaked_sessions": retired_leak},
                )
            if not holdout_reused:
                if prior_any_leak := sorted(holdout_set & prior_seen_sessions):
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPLIT_LEAKAGE,
                        f"Fresh holdout leakage detected in {epoch_id}: session(s) already seen in prior epoch(s): {prior_any_leak[:5]}.",
                        {"epoch_id": epoch_id, "leaked_sessions": prior_any_leak},
                    )

            screen_sha = canonical_partition_sha256(screen_checkpoints)
            holdout_sha = canonical_partition_sha256(holdout_checkpoints)
            record = EpochRecordV1(
                epoch_id=epoch_id,
                epoch_index=epoch_index,
                created_at=datetime.now(timezone.utc).isoformat(),
                screen_partition_sha256=screen_sha,
                holdout_partition_sha256=holdout_sha,
                screen_session_ids=screen_session_ids,
                holdout_session_ids=holdout_session_ids,
                demoted_from_epoch_id=demoted_from_epoch_id,
                effective_alpha=effective_alpha,
                alpha_policy=resolved_policy,
                holdout_reused=holdout_reused,
                reuse_slot_index=reuse_slot_index,
                promoted=None,
                verdict_sha256=None,
            )

            # 5. Optionally materialize JSONL files before committing ledger state.
            screen_path: Path | None = None
            holdout_path: Path | None = None
            if out_dir is not None:
                out_base = Path(out_dir)
                screen_path = write_checkpoints_jsonl(
                    out_base / "screen.jsonl", screen_checkpoints
                )
                holdout_path = write_checkpoints_jsonl(
                    out_base / "holdout.jsonl", holdout_checkpoints
                )

            # 6. Update ledger state and persist atomically (unless commit=False two-phase staging).
            if commit:
                existing_usage = state.partition_usage.get(holdout_sha)
                if existing_usage is None:
                    state.partition_usage[holdout_sha] = _PartitionUsage(
                        uses=1,
                        cumulative_alpha=effective_alpha,
                        origin_epoch_id=epoch_id,
                        origin_base_alpha=alpha,
                        origin_alpha_policy=resolved_policy,
                        origin_max_reuse_budget=budget,
                    )
                else:
                    state.partition_usage[holdout_sha] = _PartitionUsage(
                        uses=existing_usage.uses + 1,
                        cumulative_alpha=existing_usage.cumulative_alpha
                        + effective_alpha,
                        origin_epoch_id=existing_usage.origin_epoch_id or epoch_id,
                        origin_base_alpha=(
                            existing_usage.origin_base_alpha
                            if existing_usage.origin_base_alpha is not None
                            else alpha
                        ),
                        origin_alpha_policy=(
                            existing_usage.origin_alpha_policy
                            if existing_usage.origin_alpha_policy is not None
                            else resolved_policy
                        ),
                        origin_max_reuse_budget=(
                            existing_usage.origin_max_reuse_budget
                            if existing_usage.origin_max_reuse_budget is not None
                            else budget
                        ),
                    )

                all_seen = prior_seen_sessions | screen_set | holdout_set
                state.seen_session_ids = sorted(all_seen)
                state.epochs.append(record)
                state.active_holdout_checkpoints = next_active_holdout
                state.retired_holdout_checkpoints = new_retired_bank
                state.retired_holdout_session_ids = sorted(new_retired_sessions)
                self._save_state_unlocked(state)

            return EpochPlan(
                epoch_record=record,
                screen_checkpoints=screen_checkpoints,
                holdout_checkpoints=holdout_checkpoints,
                effective_alpha=effective_alpha,
                new_session_count=new_session_count,
                demoted_session_count=demoted_session_count,
                screen_path=screen_path,
                holdout_path=holdout_path,
                warnings=warnings,
            )

    def commit_epoch(
        self,
        plan: EpochPlan,
        *,
        base_alpha: float | None = None,
        max_reuse_budget: int | None = None,
        promoted: bool | None = None,
        verdict_sha256: str | None = None,
    ) -> EpochRecordV1:
        """Atomically commit a previously staged (``commit=False``) ``EpochPlan`` and optional outcome."""
        if promoted is not None and not isinstance(promoted, bool):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"promoted must be a bool or None, got {promoted!r}.",
            )
        if verdict_sha256 is not None and (
            not isinstance(verdict_sha256, str) or not verdict_sha256.strip()
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"verdict_sha256 must be a non-empty string or None, got {verdict_sha256!r}.",
            )
        eff_base_alpha = (
            _validate_base_alpha(base_alpha)
            if base_alpha is not None
            else None
        )
        eff_budget = (
            _validate_positive_int(max_reuse_budget, "max_reuse_budget")
            if max_reuse_budget is not None
            else None
        )

        rec = plan.epoch_record
        if promoted is not None or verdict_sha256 is not None:
            rec = rec.model_copy(
                update={
                    "promoted": promoted if promoted is not None else rec.promoted,
                    "verdict_sha256": (
                        verdict_sha256
                        if verdict_sha256 is not None
                        else rec.verdict_sha256
                    ),
                }
            )

        with exclusive_file_lock(self._lock_path):
            state = self._load_state_unlocked()
            # Idempotent update if this exact epoch_id was already committed.
            for idx, existing_rec in enumerate(state.epochs):
                if existing_rec.epoch_id == rec.epoch_id:
                    if (
                        existing_rec.holdout_partition_sha256
                        != rec.holdout_partition_sha256
                        or existing_rec.screen_partition_sha256
                        != rec.screen_partition_sha256
                    ):
                        raise AgentHarnessError.from_code(
                            ErrorCode.SPLIT_LEAKAGE,
                            f"Concurrent epoch conflict on {rec.epoch_id!r}: committed partition differs.",
                            {"epoch_id": rec.epoch_id},
                        )
                    updated = existing_rec.model_copy(
                        update={
                            "promoted": (
                                promoted
                                if promoted is not None
                                else existing_rec.promoted
                            ),
                            "verdict_sha256": (
                                verdict_sha256
                                if verdict_sha256 is not None
                                else existing_rec.verdict_sha256
                            ),
                        }
                    )
                    state.epochs[idx] = updated
                    self._save_state_unlocked(state)
                    return updated

            prev_epoch = state.epochs[-1] if state.epochs else None
            expected_index = (prev_epoch.epoch_index + 1) if prev_epoch is not None else 1
            if rec.epoch_index != expected_index:
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Staged epoch {rec.epoch_id!r} (index={rec.epoch_index}) is stale; "
                    f"ledger expects epoch_index={expected_index}.",
                    {
                        "staged_epoch_index": rec.epoch_index,
                        "expected_epoch_index": expected_index,
                    },
                )

            prior_seen: set[str] = set(state.seen_session_ids)
            all_prior_screen: set[str] = set()
            all_retired: set[str] = set(state.retired_holdout_session_ids)
            active_sha = (
                prev_epoch.holdout_partition_sha256 if prev_epoch is not None else None
            )
            for past in state.epochs:
                prior_seen.update(past.screen_session_ids)
                prior_seen.update(past.holdout_session_ids)
                all_prior_screen.update(past.screen_session_ids)
                if past.holdout_partition_sha256 != active_sha:
                    all_retired.update(past.holdout_session_ids)

            screen_set = set(rec.screen_session_ids)
            holdout_set = set(rec.holdout_session_ids)
            if prior_screen_leak := sorted(holdout_set & all_prior_screen):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Holdout leakage detected on commit of {rec.epoch_id}: {prior_screen_leak[:5]}.",
                )
            if retired_leak := sorted(holdout_set & all_retired):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Retired holdout leakage detected on commit of {rec.epoch_id}: {retired_leak[:5]}.",
                )
            if not rec.holdout_reused:
                if prior_any_leak := sorted(holdout_set & prior_seen):
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPLIT_LEAKAGE,
                        f"Fresh holdout leakage detected on commit of {rec.epoch_id}: {prior_any_leak[:5]}.",
                    )

            holdout_sha = rec.holdout_partition_sha256
            existing_usage = state.partition_usage.get(holdout_sha)
            if rec.holdout_reused:
                if (
                    prev_epoch is not None
                    and holdout_sha != prev_epoch.holdout_partition_sha256
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPLIT_LEAKAGE,
                        f"Active holdout changed before commit of {rec.epoch_id}.",
                    )
                prior_uses = existing_usage.uses if existing_usage is not None else 0
                prior_spent = (
                    existing_usage.cumulative_alpha if existing_usage is not None else 0.0
                )
                origin_alpha = (
                    existing_usage.origin_base_alpha
                    if existing_usage is not None
                    and existing_usage.origin_base_alpha is not None
                    else eff_base_alpha
                )
                if (
                    existing_usage is not None
                    and existing_usage.origin_alpha_policy is not None
                    and rec.alpha_policy != existing_usage.origin_alpha_policy
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                        f"Alpha policy mismatch on commit of {rec.epoch_id}.",
                    )
                if (
                    existing_usage is not None
                    and existing_usage.origin_max_reuse_budget is not None
                    and eff_budget is not None
                    and eff_budget != existing_usage.origin_max_reuse_budget
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                        f"Max reuse budget mismatch on commit of {rec.epoch_id}.",
                    )
                if (
                    origin_alpha is not None
                    and prior_spent + rec.effective_alpha > origin_alpha + _ALPHA_EPS
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                        f"Cumulative alpha budget exhausted on commit of {rec.epoch_id}.",
                    )
                if (
                    existing_usage is not None
                    and existing_usage.origin_max_reuse_budget is not None
                    and prior_uses >= existing_usage.origin_max_reuse_budget
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                        f"Holdout reuse budget exhausted on commit of {rec.epoch_id}.",
                    )

            new_retired_bank = list(state.retired_holdout_checkpoints)
            new_retired_sessions = set(all_retired)
            if not rec.holdout_reused:
                if prev_epoch is not None:
                    new_retired_sessions.update(prev_epoch.holdout_session_ids)
                if state.active_holdout_checkpoints:
                    new_retired_bank = _dedupe_session_slice_preserve_order(
                        [*state.active_holdout_checkpoints, *new_retired_bank]
                    )

            if existing_usage is None:
                state.partition_usage[holdout_sha] = _PartitionUsage(
                    uses=1,
                    cumulative_alpha=rec.effective_alpha,
                    origin_epoch_id=rec.epoch_id,
                    origin_base_alpha=eff_base_alpha,
                    origin_alpha_policy=rec.alpha_policy,
                    origin_max_reuse_budget=eff_budget,
                )
            else:
                state.partition_usage[holdout_sha] = _PartitionUsage(
                    uses=existing_usage.uses + 1,
                    cumulative_alpha=existing_usage.cumulative_alpha + rec.effective_alpha,
                    origin_epoch_id=existing_usage.origin_epoch_id or rec.epoch_id,
                    origin_base_alpha=(
                        existing_usage.origin_base_alpha
                        if existing_usage.origin_base_alpha is not None
                        else eff_base_alpha
                    ),
                    origin_alpha_policy=(
                        existing_usage.origin_alpha_policy
                        if existing_usage.origin_alpha_policy is not None
                        else rec.alpha_policy
                    ),
                    origin_max_reuse_budget=(
                        existing_usage.origin_max_reuse_budget
                        if existing_usage.origin_max_reuse_budget is not None
                        else eff_budget
                    ),
                )

            state.seen_session_ids = sorted(prior_seen | screen_set | holdout_set)
            state.epochs.append(rec)
            state.active_holdout_checkpoints = list(plan.holdout_checkpoints)
            state.retired_holdout_checkpoints = new_retired_bank
            state.retired_holdout_session_ids = sorted(new_retired_sessions)
            self._save_state_unlocked(state)
            return rec

    def record_epoch_outcome(
        self,
        epoch_id: str,
        *,
        promoted: bool,
        verdict_sha256: str | None = None,
    ) -> EpochRecordV1:
        """Atomically record promotion outcome and verdict digest for a persisted epoch."""
        if not isinstance(epoch_id, str) or not epoch_id.strip():
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"epoch_id must be a non-empty string, got {epoch_id!r}.",
            )
        if not isinstance(promoted, bool):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"promoted must be a bool, got {promoted!r}.",
            )
        if verdict_sha256 is not None and (
            not isinstance(verdict_sha256, str) or not verdict_sha256.strip()
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"verdict_sha256 must be a non-empty string or None, got {verdict_sha256!r}.",
            )

        with exclusive_file_lock(self._lock_path):
            state = self._load_state_unlocked()
            for idx, rec in enumerate(state.epochs):
                if rec.epoch_id == epoch_id:
                    updated = rec.model_copy(
                        update={
                            "promoted": promoted,
                            "verdict_sha256": verdict_sha256,
                        }
                    )
                    state.epochs[idx] = updated
                    self._save_state_unlocked(state)
                    return updated
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Unknown epoch_id {epoch_id!r} in ledger {self.ledger_path}.",
                {"epoch_id": epoch_id},
            )


__all__ = [
    "AlphaSpendingPolicy",
    "EpochRecordV1",
    "EpochPlan",
    "compute_effective_alpha",
    "EpochHoldoutManager",
]
