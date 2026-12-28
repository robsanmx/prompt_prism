"""Cached single-turn Mode-A replay runner, cost gate, and bounded tail retry for ``prompt_prism.agent``."""

from __future__ import annotations

import concurrent.futures
import contextlib
from contextvars import ContextVar
import importlib
import json
import math
import sqlite3
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence, cast

from pydantic import BaseModel, ConfigDict, Field

from ..core.llm import LLMClient, LLMResponse
from ..core.retry import RateLimitCoordinator, call_with_retry, is_retryable_response
from ..runner.cache import ResponseCache
from ..runner.client import (
    VALID_PROMPT_CACHE_MODES,
    LiteLLMClient,
    PromptCacheMode,
    is_anthropic_prompt_cache_active,
)
from .errors import AgentHarnessError, ErrorCode
from .models import CampaignSpecV1, CheckpointRecordV1

ArmPayloadBuilder = Callable[
    [CheckpointRecordV1, Mapping[str, int]],
    tuple[list[dict[str, Any]], list[dict[str, Any]] | None],
]
_CellSpec = tuple[
    int,
    "ReplayArm",
    CheckpointRecordV1,
    int,
    list[dict[str, Any]],
    list[dict[str, Any]] | None,
    dict[str, Any],
]

DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Gemini
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.7-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-3-flash": (0.50, 3.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    # Anthropic
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4": (1.00, 5.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-opus-4": (15.00, 75.00),
    # OpenAI
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
}
FALLBACK_PRICING_PER_1M: tuple[float, float] = (10.00, 40.00)
TAIL_RETRY_MAX_FRACTION: float = 0.05
DEFAULT_ANTHROPIC_PREFIX_CACHE_HIT_RATE: float = 0.80
DEFAULT_PREFIX_CACHE_READ_DISCOUNT: float = 0.90
MAX_PREFIX_CACHE_HIT_RATE: float = 0.95
_PREFIX_CACHE_WRITE_MULTIPLIER: float = 1.25

_ACTIVE_PROMPT_CACHE: ContextVar[PromptCacheMode] = ContextVar(
    "_ACTIVE_PROMPT_CACHE", default="off"
)


@contextlib.contextmanager
def prompt_cache_scope(mode: PromptCacheMode) -> Iterator[None]:
    """Bind a CLI/call-scoped ``prompt_cache`` mode for pre-flight budgeting & default clients."""
    if not isinstance(mode, str) or mode not in VALID_PROMPT_CACHE_MODES:
        raise ValueError(
            f"prompt_cache must be one of {VALID_PROMPT_CACHE_MODES}, got {mode!r}."
        )
    token = _ACTIVE_PROMPT_CACHE.set(mode)
    try:
        yield
    finally:
        _ACTIVE_PROMPT_CACHE.reset(token)


def _validate_prefix_cache_params(
    expected_prefix_cache_hit_rate: float,
    prefix_cache_read_discount: float,
) -> tuple[float, float]:
    if (
        isinstance(expected_prefix_cache_hit_rate, bool)
        or not isinstance(expected_prefix_cache_hit_rate, (int, float))
        or not math.isfinite(float(expected_prefix_cache_hit_rate))
        or not (0.0 <= float(expected_prefix_cache_hit_rate) <= MAX_PREFIX_CACHE_HIT_RATE)
    ):
        raise ValueError(
            f"expected_prefix_cache_hit_rate must be a finite float in "
            f"[0.0, {MAX_PREFIX_CACHE_HIT_RATE}], got {expected_prefix_cache_hit_rate!r}."
        )
    if (
        isinstance(prefix_cache_read_discount, bool)
        or not isinstance(prefix_cache_read_discount, (int, float))
        or not math.isfinite(float(prefix_cache_read_discount))
        or not (0.0 <= float(prefix_cache_read_discount) <= 1.0)
    ):
        raise ValueError(
            f"prefix_cache_read_discount must be a finite float in [0.0, 1.0], "
            f"got {prefix_cache_read_discount!r}."
        )
    return float(expected_prefix_cache_hit_rate), float(prefix_cache_read_discount)


def _resolve_effective_prompt_cache_mode(
    *,
    client: LLMClient | None = None,
    prompt_cache: PromptCacheMode | None = None,
) -> PromptCacheMode:
    if prompt_cache is not None:
        if (
            not isinstance(prompt_cache, str)
            or prompt_cache not in VALID_PROMPT_CACHE_MODES
        ):
            raise ValueError(
                f"prompt_cache must be one of {VALID_PROMPT_CACHE_MODES}, "
                f"got {prompt_cache!r}."
            )
        return prompt_cache
    if client is not None:
        raw = getattr(client, "prompt_cache", None)
        if isinstance(raw, str) and raw in VALID_PROMPT_CACHE_MODES:
            return cast(PromptCacheMode, raw)
    return _ACTIVE_PROMPT_CACHE.get()


def _resolve_effective_prefix_cache_hit_rate(
    model_id: str,
    explicit_hit_rate: float,
    *,
    client: LLMClient | None = None,
    prompt_cache: PromptCacheMode | None = None,
) -> float:
    if explicit_hit_rate > 0.0:
        return explicit_hit_rate
    eff_mode = _resolve_effective_prompt_cache_mode(
        client=client, prompt_cache=prompt_cache
    )
    if is_anthropic_prompt_cache_active(model_id, eff_mode):
        return DEFAULT_ANTHROPIC_PREFIX_CACHE_HIT_RATE
    return 0.0


class SpendTracker:
    """Thread-safe cumulative USD spend tracker with shared cancellation across replay phases."""

    def __init__(self, budget_usd: float) -> None:
        if (
            isinstance(budget_usd, bool)
            or not isinstance(budget_usd, (int, float))
            or not math.isfinite(float(budget_usd))
            or float(budget_usd) <= 0.0
        ):
            raise ValueError(
                f"budget_usd must be a finite number > 0, got {budget_usd!r}."
            )
        self.budget_usd: float = float(budget_usd)
        self.cancel_event: threading.Event = threading.Event()
        self._lock: threading.Lock = threading.Lock()
        self._spent_usd: float = 0.0
        self._charged_cells: int = 0

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return round(self._spent_usd, 8)

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            return max(0.0, self.budget_usd - self._spent_usd)

    @property
    def charged_cells(self) -> int:
        with self._lock:
            return self._charged_cells

    @property
    def exceeded(self) -> bool:
        with self._lock:
            return self._spent_usd >= self.budget_usd or self.cancel_event.is_set()

    def check_remaining(self, required_usd: float = 0.0) -> None:
        """Fail closed with ``COST_LIMIT_EXCEEDED`` if cumulative spend already exhausted the budget."""
        req = (
            float(required_usd)
            if math.isfinite(float(required_usd)) and float(required_usd) > 0.0
            else 0.0
        )
        with self._lock:
            if (
                self.cancel_event.is_set()
                or self._spent_usd >= self.budget_usd
                or (req > 0.0 and self._spent_usd + req > self.budget_usd)
            ):
                spent = round(self._spent_usd, 6)
                rem = round(max(0.0, self.budget_usd - self._spent_usd), 6)
                self.cancel_event.set()
                raise AgentHarnessError.from_code(
                    ErrorCode.COST_LIMIT_EXCEEDED,
                    f"Cumulative replay spend ${spent:.4f} + required ${req:.4f} "
                    f"exceeds budget_usd=${self.budget_usd:.4f} (remaining=${rem:.4f}).",
                    {
                        "spent_usd": spent,
                        "required_usd": round(req, 6),
                        "budget_usd": self.budget_usd,
                        "remaining_usd": rem,
                    },
                )

    def charge(self, delta_usd: float) -> float:
        """Charge actual cell cost in USD and abort with ``COST_LIMIT_EXCEEDED`` once ``spent_usd >= budget_usd``."""
        raw_cost = float(delta_usd)
        cost = raw_cost if math.isfinite(raw_cost) and raw_cost > 0.0 else 0.0
        with self._lock:
            self._spent_usd += cost
            self._charged_cells += 1
            total = round(self._spent_usd, 8)
            if self._spent_usd >= self.budget_usd:
                self.cancel_event.set()
                raise AgentHarnessError.from_code(
                    ErrorCode.COST_LIMIT_EXCEEDED,
                    f"Live cumulative replay spend ${total:.6f} reached or exceeded "
                    f"budget_usd=${self.budget_usd:.6f}; aborting pending cells.",
                    {
                        "spent_usd": round(total, 6),
                        "budget_usd": self.budget_usd,
                        "charged_cells": self._charged_cells,
                    },
                )
            return total


def env_id_incumbent_triage(
    campaign_id: str | None = None, round_id: str | None = None
) -> str:
    if campaign_id is None and round_id is None:
        return "incumbent_triage"
    return f"incumbent_triage:{campaign_id or ''}:{round_id or ''}"


def env_id_screen_control(campaign_id: str, round_id: str) -> str:
    return f"screen_control:{campaign_id}:{round_id}"


def env_id_holdout(lease_id: str) -> str:
    return f"holdout:{lease_id}"


def build_cache_params(
    *,
    model_id: str,
    decoding_config: Mapping[str, Any],
    env_id: str,
    repeat_idx: int = 0,
) -> dict[str, Any]:
    """Build canonical cache key params partitioned by semantic ``env_id`` and ``repeat_idx``."""
    return {
        "model_id": model_id,
        "decoding_config": dict(decoding_config),
        "env_id": env_id,
        "repeat_idx": int(repeat_idx),
    }


def open_replay_cache(db_path: Path | str | None) -> ResponseCache:
    """Open a fail-closed WAL ``ResponseCache(raise_on_error=True)``."""
    try:
        return ResponseCache(db_path=db_path, enabled=True, raise_on_error=True)
    except sqlite3.Error as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.CACHE_ERROR,
            f"Failed to open replay cache: {exc}",
            {"db_path": str(db_path) if db_path is not None else None},
        ) from exc


@contextlib.contextmanager
def _managed_cache(
    cache: ResponseCache | None, cache_path: Path | str | None
) -> Iterator[ResponseCache | None]:
    owned = cache is None and cache_path is not None
    eff = open_replay_cache(cache_path) if owned else cache
    try:
        yield eff
    finally:
        if owned and eff is not None:
            try:
                eff.close()
            except sqlite3.Error as exc:
                raise AgentHarnessError.from_code(
                    ErrorCode.CACHE_ERROR, f"Replay cache close failed: {exc}"
                ) from exc


class ReplayArm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arm_id: str = Field(min_length=1)
    levels: dict[str, int] = Field(default_factory=dict)


class CostEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    total_cells: int = Field(ge=0)
    cached_cells: int = Field(ge=0)
    uncached_cells: int = Field(ge=0)
    est_input_tokens: int = Field(ge=0)
    est_output_tokens: int = Field(ge=0)
    est_usd_low: float = Field(ge=0.0)
    est_usd: float = Field(ge=0.0)
    est_usd_high: float = Field(ge=0.0)
    max_spend_usd: float = Field(gt=0.0)
    within_budget: bool


class ReplayCellResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    arm_id: str
    checkpoint_id: str
    session_id: str
    slice_id: str
    repeat_idx: int
    levels: dict[str, int]
    response: LLMResponse
    cached: bool = False
    error: str | None = None


class ReplayRunResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    cells: list[ReplayCellResult] = Field(default_factory=list)
    cost_estimate: CostEstimate
    dropped_checkpoint_ids: list[str] = Field(default_factory=list)
    cached_count: int = 0
    live_count: int = 0
    tail_retried_count: int = 0
    truncated_count: int = 0
    actual_cost_usd: float = 0.0
    cache_hit_ratio: float = 0.0
    returned_model_versions: list[str] = Field(default_factory=list)


def _normalize_arms(
    arms: Sequence[ReplayArm] | Mapping[str, Mapping[str, int]],
) -> list[ReplayArm]:
    if isinstance(arms, Mapping):
        return [
            ReplayArm(arm_id=str(k), levels={str(fk): int(fv) for fk, fv in v.items()})
            for k, v in arms.items()
        ]
    return list(arms)


def _extract_name(obj: Any) -> str | None:
    if not isinstance(obj, Mapping):
        return None
    fn = obj.get("function")
    raw = fn.get("name") if isinstance(fn, Mapping) else obj.get("name")
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _schema_tool_names(tools: Sequence[Mapping[str, Any]] | None) -> set[str]:
    return {name for t in (tools or ()) if (name := _extract_name(t))}


def _message_tool_names(messages: Sequence[Mapping[str, Any]]) -> set[str]:
    names: set[str] = set()
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") in ("tool", "function") and (nm := _extract_name(msg)):
            names.add(nm)
        names.update(
            nm for tc in (msg.get("tool_calls") or ()) if (nm := _extract_name(tc))
        )
    return names


def filter_eligible_checkpoints(
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    disabled_tools: set[str] | Sequence[str] | None = None,
    arms: Sequence[ReplayArm] | Mapping[str, Mapping[str, int]] | None = None,
    arm_payload_builder: ArmPayloadBuilder | None = None,
    arm_tool_sets: Sequence[set[str]] | None = None,
) -> tuple[list[CheckpointRecordV1], list[str]]:
    """Symmetrically drop checkpoints referencing disabled/missing tools across all arms."""
    disabled = {str(t).strip() for t in (disabled_tools or ()) if str(t).strip()}
    norm_arms = _normalize_arms(arms) if arms is not None else []
    eligible: list[CheckpointRecordV1] = []
    dropped: list[str] = []
    for cp in checkpoints:
        hist_exp = _message_tool_names(cp.messages) | set(cp.expected_tools)
        if disabled and ((hist_exp | _schema_tool_names(cp.tools)) & disabled):
            dropped.append(cp.checkpoint_id)
            continue
        per_arm = list(arm_tool_sets) if arm_tool_sets is not None else []
        if not per_arm and norm_arms and arm_payload_builder is not None:
            raw_tools = [arm_payload_builder(cp, arm.levels)[1] for arm in norm_arms]
            if any(t is not None for t in raw_tools):
                per_arm = [_schema_tool_names(t) for t in raw_tools]
        if per_arm and hist_exp and not hist_exp.issubset(set.intersection(*per_arm)):
            dropped.append(cp.checkpoint_id)
            continue
        eligible.append(cp)
    return eligible, dropped


def _lookup_litellm_pricing(
    model_id: str, *, allow_import: bool
) -> tuple[float, float] | None:
    """Query ``litellm.model_cost`` dynamically for ``(input_usd_per_1m, output_usd_per_1m)``."""
    litellm_mod: Any = sys.modules.get("litellm")
    if litellm_mod is None and allow_import:
        try:
            litellm_mod = importlib.import_module("litellm")
        except Exception:
            return None
    if litellm_mod is None:
        return None
    model_cost = getattr(litellm_mod, "model_cost", None)
    if not isinstance(model_cost, Mapping):
        return None

    raw = model_id.strip()
    lowered = raw.lower()
    tail_raw = raw.split("/")[-1]
    tail_lower = lowered.split("/")[-1]
    candidates = list(dict.fromkeys([raw, lowered, tail_raw, tail_lower]))
    for key in candidates:
        entry = model_cost.get(key)
        if not isinstance(entry, Mapping):
            continue
        in_per_tok = entry.get("input_cost_per_token")
        out_per_tok = entry.get("output_cost_per_token")
        if (
            not isinstance(in_per_tok, bool)
            and not isinstance(out_per_tok, bool)
            and isinstance(in_per_tok, (int, float))
            and isinstance(out_per_tok, (int, float))
            and math.isfinite(float(in_per_tok))
            and math.isfinite(float(out_per_tok))
            and float(in_per_tok) >= 0.0
            and float(out_per_tok) >= 0.0
        ):
            return (
                round(float(in_per_tok) * 1_000_000.0, 6),
                round(float(out_per_tok) * 1_000_000.0, 6),
            )
    return None


def _resolve_pricing(
    model_id: str, pricing_override: tuple[float, float] | None = None
) -> tuple[float, float]:
    if pricing_override is not None:
        in_r, out_r = float(pricing_override[0]), float(pricing_override[1])
        if not (
            math.isfinite(in_r)
            and math.isfinite(out_r)
            and in_r >= 0.0
            and out_r >= 0.0
        ):
            raise ValueError(
                f"pricing_override must contain non-negative finite floats, got {pricing_override!r}."
            )
        return in_r, out_r

    # 1. If litellm is already loaded (or monkeypatched in tests), consult litellm.model_cost first.
    loaded_rate = _lookup_litellm_pricing(model_id, allow_import=False)
    if loaded_rate is not None:
        return loaded_rate

    # 2. Fast zero-import table lookup for current Gemini / Anthropic / OpenAI models.
    norm = model_id.strip().lower().split("/")[-1]
    for prefix in sorted(DEFAULT_MODEL_PRICING_PER_1M, key=len, reverse=True):
        if norm.startswith(prefix) or prefix in norm:
            return DEFAULT_MODEL_PRICING_PER_1M[prefix]

    # 3. Lazy import litellm for unlisted models before falling back conservatively.
    dynamic_rate = _lookup_litellm_pricing(model_id, allow_import=True)
    if dynamic_rate is not None:
        return dynamic_rate

    warnings.warn(
        f"No pricing entry found for model {model_id!r} in litellm.model_cost or "
        f"DEFAULT_MODEL_PRICING_PER_1M; falling back to conservative "
        f"FALLBACK_PRICING_PER_1M={FALLBACK_PRICING_PER_1M} USD/1M tokens. "
        "Pass pricing_override=(input_per_1m, output_per_1m) to customize.",
        UserWarning,
        stacklevel=2,
    )
    return FALLBACK_PRICING_PER_1M


def _compute_cell_cost_usd(
    resp: LLMResponse,
    model_id: str,
    in_rate: float,
    out_rate: float,
    *,
    pricing_override: tuple[float, float] | None = None,
) -> float:
    """Compute actual single-cell USD cost via ``litellm.completion_cost`` or resolved token rates."""
    if pricing_override is None and resp.raw is not None:
        litellm_mod: Any = sys.modules.get("litellm")
        if litellm_mod is None:
            try:
                litellm_mod = importlib.import_module("litellm")
            except Exception:
                litellm_mod = None
        completion_cost_fn = (
            getattr(litellm_mod, "completion_cost", None)
            if litellm_mod is not None
            else None
        )
        if callable(completion_cost_fn):
            try:
                raw_cost = completion_cost_fn(
                    completion_response=resp.raw, model=model_id
                )
                if (
                    not isinstance(raw_cost, bool)
                    and isinstance(raw_cost, (int, float))
                    and math.isfinite(float(raw_cost))
                    and float(raw_cost) >= 0.0
                ):
                    return float(raw_cost)
            except Exception:
                pass
    prompt_tokens = int(resp.token_usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(resp.token_usage.get("completion_tokens", 0) or 0)
    cache_read = max(0, int(resp.token_usage.get("cache_read_tokens", 0) or 0))
    cache_create = max(0, int(resp.token_usage.get("cache_creation_tokens", 0) or 0))
    if cache_read > 0 or cache_create > 0:
        uncached_prompt = (
            prompt_tokens - cache_read - cache_create
            if cache_read + cache_create <= prompt_tokens
            else prompt_tokens
        )
        is_anthropic = is_anthropic_prompt_cache_active(model_id, "auto")
        read_mult = (
            1.0 - DEFAULT_PREFIX_CACHE_READ_DISCOUNT if is_anthropic else 0.50
        )
        write_mult = _PREFIX_CACHE_WRITE_MULTIPLIER if is_anthropic else 1.0
        eff_prompt = (
            float(uncached_prompt)
            + write_mult * float(cache_create)
            + read_mult * float(cache_read)
        )
        return (eff_prompt * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0


def _read_repo_file_safe(repo_root: Path, rel_path: str) -> tuple[str, str]:
    from pathlib import PurePosixPath, PureWindowsPath

    norm = rel_path.strip().replace("\\", "/")
    if (
        not norm
        or PurePosixPath(norm).is_absolute()
        or PureWindowsPath(rel_path.strip()).is_absolute()
        or ".." in PurePosixPath(norm).parts
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Unsafe artifact path: {rel_path!r}."
        )
    root = Path(repo_root).resolve()
    target = (root / norm).resolve()
    if not target.is_relative_to(root):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Artifact escapes repo_root: {rel_path!r}."
        )
    if not target.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND, f"Artifact file not found: {norm!r}."
        )
    return norm, target.read_text(encoding="utf-8")


def make_default_payload_builder(
    campaign: CampaignSpecV1, repo_root: Path | None
) -> ArmPayloadBuilder:
    if repo_root is None:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "repo_root is required when arm_payload_builder is not supplied.",
        )
    from .workspace import (  # Lazy decouple from Task 5
        build_arm_payload,
        splice_campaign,
    )

    _ws = sys.modules.get(f"{__package__}.workspace")
    read_repo_file = (
        getattr(_ws, "read_repo_file", None)
        or getattr(_ws, "_read_repo_file", None)
        or _read_repo_file_safe
    )

    base_files = {
        rel: read_repo_file(repo_root, rel)[1] for rel in campaign.artifact_paths
    }
    spliced: dict[tuple[tuple[str, int], ...], dict[str, str]] = {}

    def _build(
        cp: CheckpointRecordV1, levels: Mapping[str, int]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        key = tuple(sorted((str(k), int(v)) for k, v in levels.items()))
        if key not in spliced:
            spliced[key] = splice_campaign(campaign, repo_root, levels)
        return build_arm_payload(campaign, cp, spliced[key], base_files=base_files)

    return _build


_make_default_payload_builder = make_default_payload_builder


def _cache_io(op: str, fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except sqlite3.Error as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.CACHE_ERROR, f"Replay cache {op} failed: {exc}"
        ) from exc


def _build_cell_specs(
    campaign: CampaignSpecV1,
    arms: Sequence[ReplayArm],
    checkpoints: Sequence[CheckpointRecordV1],
    repeats: int,
    env_id: str,
    builder: ArmPayloadBuilder,
) -> list[_CellSpec]:
    if isinstance(repeats, bool) or repeats < 1:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"repeats must be >= 1, got {repeats!r}."
        )
    specs: list[_CellSpec] = []
    for arm in arms:
        for cp in checkpoints:
            messages, tools = builder(cp, arm.levels)
            for r_idx in range(repeats):
                params = build_cache_params(
                    model_id=campaign.model_id,
                    decoding_config=campaign.decoding_config,
                    env_id=env_id,
                    repeat_idx=r_idx,
                )
                specs.append((len(specs), arm, cp, r_idx, messages, tools, params))
    return specs


def _estimate_from_specs(
    campaign: CampaignSpecV1,
    specs: Sequence[_CellSpec],
    cache: ResponseCache | None,
    *,
    max_spend_usd: float | None,
    pricing_override: tuple[float, float] | None,
    enforce_budget: bool,
    spend_tracker: SpendTracker | None = None,
    expected_prefix_cache_hit_rate: float = 0.0,
    prefix_cache_read_discount: float = DEFAULT_PREFIX_CACHE_READ_DISCOUNT,
) -> CostEstimate:
    eff_hit_rate, eff_read_discount = _validate_prefix_cache_params(
        expected_prefix_cache_hit_rate, prefix_cache_read_discount
    )
    in_rate, out_rate = _resolve_pricing(campaign.model_id, pricing_override)
    base_budget = float(
        campaign.max_spend_usd if max_spend_usd is None else max_spend_usd
    )
    if spend_tracker is not None:
        if enforce_budget and spend_tracker.exceeded:
            spend_tracker.check_remaining(0.0)
        rem = spend_tracker.remaining_usd
        effective_budget = min(base_budget, rem) if max_spend_usd is not None else rem
    else:
        effective_budget = base_budget
    est_budget_field = effective_budget if effective_budget > 0.0 else 1e-9
    max_out = int(
        campaign.decoding_config.get("max_tokens")
        or campaign.decoding_config.get("max_output_tokens")
        or 1024
    )
    cached = uncached = est_in = 0
    eff_billable_in = 0.0
    seen_uncached_arms: set[str] = set()
    for _, arm, cp, _, msgs, tools, params in specs:

        def _probe_cache(
            m: list[dict[str, Any]] = msgs,
            p: dict[str, Any] = params,
            t: list[dict[str, Any]] | None = tools,
            tc: Any = cp.tool_choice,
        ) -> Any:
            if cache is None:
                return None
            return cache.get(m, params=p, prompt_format="chat", tools=t, tool_choice=tc)

        if cache is not None and _cache_io("read", _probe_cache) is not None:
            cached += 1
        else:
            uncached += 1
            chars = len(json.dumps(msgs, ensure_ascii=True)) + (
                len(json.dumps(tools, ensure_ascii=True)) if tools else 0
            )
            cell_in = max(1, (chars + 3) // 4)
            est_in += cell_in
            if eff_hit_rate > 0.0:
                if arm.arm_id not in seen_uncached_arms:
                    seen_uncached_arms.add(arm.arm_id)
                    eff_billable_in += cell_in * (
                        (1.0 - eff_hit_rate)
                        + _PREFIX_CACHE_WRITE_MULTIPLIER * eff_hit_rate
                    )
                else:
                    eff_billable_in += cell_in * (
                        (1.0 - eff_hit_rate)
                        + (1.0 - eff_read_discount) * eff_hit_rate
                    )
            else:
                eff_billable_in += float(cell_in)
    out_mid = uncached * min(max_out, 256)
    est_low = (
        eff_billable_in * in_rate + uncached * min(max_out, 64) * out_rate
    ) / 1_000_000.0
    est_mid = (eff_billable_in * in_rate + out_mid * out_rate) / 1_000_000.0
    est_high = (
        eff_billable_in * in_rate + uncached * max_out * out_rate
    ) / 1_000_000.0
    budget_bound = getattr(campaign, "budget_bound", "high")
    gated_usd = est_high if budget_bound == "high" else est_mid
    within_budget = (
        gated_usd <= effective_budget
        if uncached > 0
        else (spend_tracker is None or not spend_tracker.exceeded)
    )
    estimate = CostEstimate(
        model_id=campaign.model_id,
        total_cells=len(specs),
        cached_cells=cached,
        uncached_cells=uncached,
        est_input_tokens=est_in,
        est_output_tokens=out_mid,
        est_usd_low=round(est_low, 6),
        est_usd=round(est_mid, 6),
        est_usd_high=round(est_high, 6),
        max_spend_usd=est_budget_field,
        within_budget=within_budget,
    )
    if enforce_budget and not estimate.within_budget:
        bound_label = "est_usd_high" if budget_bound == "high" else "est_usd"
        raise AgentHarnessError.from_code(
            ErrorCode.COST_LIMIT_EXCEEDED,
            f"Estimated replay cost ({bound_label}=${gated_usd:.4f}) exceeds remaining "
            f"max_spend_usd=${effective_budget:.4f}.",
            {
                **estimate.model_dump(mode="json"),
                "budget_bound": budget_bound,
                "gated_usd": round(gated_usd, 6),
                "effective_budget_usd": round(effective_budget, 6),
            },
        )
    return estimate


def estimate_run_cost(
    campaign: CampaignSpecV1,
    arms: Sequence[ReplayArm] | Mapping[str, Mapping[str, int]],
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    repeats: int = 1,
    env_id: str = "incumbent_triage",
    cache: ResponseCache | None = None,
    cache_path: Path | str | None = None,
    repo_root: Path | None = None,
    arm_payload_builder: ArmPayloadBuilder | None = None,
    max_spend_usd: float | None = None,
    pricing_override: tuple[float, float] | None = None,
    enforce_budget: bool = False,
    spend_tracker: SpendTracker | None = None,
    expected_prefix_cache_hit_rate: float = 0.0,
    prefix_cache_read_discount: float = DEFAULT_PREFIX_CACHE_READ_DISCOUNT,
) -> CostEstimate:
    """Probe WAL ``ResponseCache`` read-only and compute cache-aware USD cost bounds."""
    validated_hit_rate, validated_discount = _validate_prefix_cache_params(
        expected_prefix_cache_hit_rate, prefix_cache_read_discount
    )
    eff_hit_rate = _resolve_effective_prefix_cache_hit_rate(
        campaign.model_id, validated_hit_rate
    )
    builder = arm_payload_builder or make_default_payload_builder(campaign, repo_root)
    specs = _build_cell_specs(
        campaign, _normalize_arms(arms), checkpoints, repeats, env_id, builder
    )
    with _managed_cache(cache, cache_path) as eff_cache:
        return _estimate_from_specs(
            campaign,
            specs,
            eff_cache,
            max_spend_usd=max_spend_usd,
            pricing_override=pricing_override,
            enforce_budget=enforce_budget,
            spend_tracker=spend_tracker,
            expected_prefix_cache_hit_rate=eff_hit_rate,
            prefix_cache_read_discount=validated_discount,
        )


def _invoke_cell(
    client: LLMClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
    decoding_config: Mapping[str, Any],
    *,
    retry_limit: int,
    retry_base_delay: float,
    retry_max_delay: float,
    retry_jitter: bool,
    rate_limiter: RateLimitCoordinator | None = None,
) -> LLMResponse:
    kw = dict(decoding_config)
    if tools is not None:
        kw["tools"] = tools
    if tool_choice is not None:
        kw["tool_choice"] = tool_choice

    def _once() -> LLMResponse:
        resp = client.generate(messages, **kw)
        return (
            resp
            if isinstance(resp, LLMResponse)
            else LLMResponse(content="" if resp is None else str(resp), raw=resp)
        )

    try:
        return call_with_retry(
            _once,
            max_retries=retry_limit,
            base_delay=retry_base_delay,
            max_delay=retry_max_delay,
            jitter=retry_jitter,
            retry_if_result=is_retryable_response,
            rate_limiter=rate_limiter,
        )
    except (ImportError, AgentHarnessError):
        raise
    except Exception as exc:
        return LLMResponse(content="", error=str(exc))


def _raise_provider_grid_error(
    failed_idx: Sequence[int], cells: Sequence[ReplayCellResult], msg: str
) -> None:
    raise AgentHarnessError.from_code(
        ErrorCode.PROVIDER_ERROR,
        msg,
        {
            "failed_count": len(failed_idx),
            "total_cells": len(cells),
            "sample_errors": [cells[i].error for i in failed_idx[:5]],
        },
    )


def build_default_litellm_client(
    campaign: CampaignSpecV1,
    *,
    prompt_cache: PromptCacheMode | None = None,
) -> LiteLLMClient:
    """Build a default ``LiteLLMClient`` from ``campaign``, preserving omitted ``temperature``."""
    dec = dict(campaign.decoding_config)
    raw_temp = dec.pop("temperature", None)
    temp = None if raw_temp is None else float(raw_temp)
    max_tok = dec.pop("max_tokens", dec.pop("max_output_tokens", None))
    eff_cache = _resolve_effective_prompt_cache_mode(prompt_cache=prompt_cache)
    return LiteLLMClient(
        model=campaign.model_id,
        temperature=temp,
        max_tokens=int(max_tok) if max_tok is not None else None,
        prompt_cache=eff_cache,
        extra_kwargs=dec,
    )


def _exec_pool(
    specs: Sequence[_CellSpec],
    workers: int,
    fn: Callable[[_CellSpec], ReplayCellResult],
    *,
    cancel_event: threading.Event | None = None,
) -> list[ReplayCellResult]:
    if workers == 1:
        return [fn(spec) for spec in specs]
    results: list[ReplayCellResult | None] = [None] * len(specs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fn, spec): spec[0] for spec in specs}
        try:
            for fut in concurrent.futures.as_completed(futs):
                results[futs[fut]] = fut.result()
        except BaseException:
            if cancel_event is not None:
                cancel_event.set()
            for p in futs:
                p.cancel()
            raise
    return [r for r in results if r is not None]


def run_replay_matrix(
    campaign: CampaignSpecV1,
    arms: Sequence[ReplayArm] | Mapping[str, Mapping[str, int]],
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    repeats: int = 1,
    env_id: str = "incumbent_triage",
    client: LLMClient | None = None,
    cache: ResponseCache | None = None,
    cache_path: Path | str | None = None,
    repo_root: Path | None = None,
    arm_payload_builder: ArmPayloadBuilder | None = None,
    disabled_tools: set[str] | Sequence[str] | None = None,
    max_spend_usd: float | None = None,
    pricing_override: tuple[float, float] | None = None,
    enforce_cost_gate: bool = True,
    max_workers: int | None = None,
    retry_limit: int = 2,
    retry_base_delay: float = 0.05,
    retry_max_delay: float = 10.0,
    retry_jitter: bool = True,
    tail_retry_max_fraction: float = TAIL_RETRY_MAX_FRACTION,
    on_cell_complete: Callable[[ReplayCellResult], None] | None = None,
    rate_limiter: RateLimitCoordinator | None = None,
    spend_tracker: SpendTracker | None = None,
    fail_on_truncation: bool = False,
    expected_prefix_cache_hit_rate: float = 0.0,
    prefix_cache_read_discount: float = DEFAULT_PREFIX_CACHE_READ_DISCOUNT,
    prompt_cache: PromptCacheMode | None = None,
) -> ReplayRunResult:
    """Execute a balanced Mode-A replay grid with WAL crash-resume, cost gate, and bounded tail retry."""
    validated_hit_rate, validated_discount = _validate_prefix_cache_params(
        expected_prefix_cache_hit_rate, prefix_cache_read_discount
    )
    eff_hit_rate = _resolve_effective_prefix_cache_hit_rate(
        campaign.model_id,
        validated_hit_rate,
        client=client,
        prompt_cache=prompt_cache,
    )
    norm_arms = _normalize_arms(arms)
    builder = arm_payload_builder or make_default_payload_builder(campaign, repo_root)
    eligible, dropped = filter_eligible_checkpoints(
        checkpoints,
        disabled_tools=disabled_tools,
        arms=norm_arms,
        arm_payload_builder=builder,
    )
    specs = _build_cell_specs(campaign, norm_arms, eligible, repeats, env_id, builder)

    with _managed_cache(cache, cache_path) as eff_cache:
        estimate = _estimate_from_specs(
            campaign,
            specs,
            eff_cache,
            max_spend_usd=max_spend_usd,
            pricing_override=pricing_override,
            enforce_budget=enforce_cost_gate,
            spend_tracker=spend_tracker,
            expected_prefix_cache_hit_rate=eff_hit_rate,
            prefix_cache_read_discount=validated_discount,
        )
        if not specs:
            return ReplayRunResult(
                cost_estimate=estimate, dropped_checkpoint_ids=dropped
            )

        in_rate, out_rate = _resolve_pricing(campaign.model_id, pricing_override)
        eff_budget = float(
            campaign.max_spend_usd if max_spend_usd is None else max_spend_usd
        )
        eff_tracker: SpendTracker | None = (
            spend_tracker
            if spend_tracker is not None
            else (SpendTracker(eff_budget) if enforce_cost_gate else None)
        )
        callback_lock = threading.Lock()
        cost_by_cell: dict[int, float] = {}
        cost_lock = threading.Lock()

        eff_client = client
        if eff_client is None and estimate.uncached_cells > 0:
            eff_client = build_default_litellm_client(
                campaign, prompt_cache=prompt_cache
            )

        def _exec_cell(
            spec: _CellSpec, *, force_live: bool = False
        ) -> ReplayCellResult:
            idx, arm, cp, r_idx, msgs, tools, params = spec
            hit = (
                None
                if (force_live or eff_cache is None)
                else _cache_io(
                    "read",
                    lambda: eff_cache.get(
                        msgs,
                        params=params,
                        prompt_format="chat",
                        tools=tools,
                        tool_choice=cp.tool_choice,
                    ),
                )
            )
            cell_cost = 0.0
            if hit is not None:
                resp, cached = hit, True
            else:
                if eff_tracker is not None and eff_tracker.cancel_event.is_set():
                    eff_tracker.check_remaining(0.0)
                if eff_client is None:
                    raise AgentHarnessError.from_code(
                        ErrorCode.PROVIDER_ERROR,
                        "No LLM client configured for uncached replay cell.",
                    )
                resp = _invoke_cell(
                    eff_client,
                    msgs,
                    tools,
                    cp.tool_choice,
                    campaign.decoding_config,
                    retry_limit=retry_limit,
                    retry_base_delay=retry_base_delay,
                    retry_max_delay=retry_max_delay,
                    retry_jitter=retry_jitter,
                    rate_limiter=rate_limiter,
                )
                if not resp.error and eff_cache is not None:
                    _cache_io(
                        "write",
                        lambda: eff_cache.set(
                            msgs,
                            resp,
                            params=params,
                            prompt_format="chat",
                            tools=tools,
                            tool_choice=cp.tool_choice,
                        ),
                    )
                cached = False
                cell_cost = _compute_cell_cost_usd(
                    resp,
                    campaign.model_id,
                    in_rate,
                    out_rate,
                    pricing_override=pricing_override,
                )
                with cost_lock:
                    cost_by_cell[idx] = cost_by_cell.get(idx, 0.0) + cell_cost

            res = ReplayCellResult(
                arm_id=arm.arm_id,
                checkpoint_id=cp.checkpoint_id,
                session_id=cp.session_id,
                slice_id=cp.slice_id,
                repeat_idx=r_idx,
                levels=dict(arm.levels),
                response=resp,
                cached=cached,
                error=resp.error,
            )
            if on_cell_complete is not None:
                with callback_lock:
                    on_cell_complete(res)
            if not cached and eff_tracker is not None:
                eff_tracker.charge(cell_cost)
            return res

        workers = max(
            1, int(campaign.max_workers if max_workers is None else max_workers)
        )
        final_cells = _exec_pool(
            specs,
            workers,
            _exec_cell,
            cancel_event=eff_tracker.cancel_event if eff_tracker is not None else None,
        )
        failed_idx = [i for i, r in enumerate(final_cells) if r.error is not None]
        tail_retried = 0
        if failed_idx:
            fail_rate = len(failed_idx) / len(final_cells)
            if fail_rate >= tail_retry_max_fraction:
                _raise_provider_grid_error(
                    failed_idx,
                    final_cells,
                    f"Replay matrix failed {len(failed_idx)}/{len(final_cells)} cells ({fail_rate:.1%} >= {tail_retry_max_fraction:.1%}); aborting.",
                )
            for idx in failed_idx:
                tail_retried += 1
                final_cells[idx] = _exec_cell(specs[idx], force_live=True)
            if still := [i for i in failed_idx if final_cells[i].error is not None]:
                _raise_provider_grid_error(
                    still,
                    final_cells,
                    f"Replay matrix still has {len(still)}/{len(final_cells)} failed cell(s) after tail retry; grid must stay 100% balanced.",
                )

        cached_count = sum(1 for c in final_cells if c.cached)
        truncated_count = sum(
            1
            for c in final_cells
            if isinstance(c.response.metadata, Mapping)
            and str(c.response.metadata.get("finish_reason") or "").lower() == "length"
        )
        if fail_on_truncation and truncated_count > 0:
            raise AgentHarnessError.from_code(
                ErrorCode.PROVIDER_ERROR,
                f"Replay matrix had {truncated_count}/{len(final_cells)} truncated response(s) "
                f"(finish_reason='length'); increase decoding_config['max_tokens'].",
                {
                    "truncated_count": truncated_count,
                    "total_cells": len(final_cells),
                },
            )
        actual_usd = sum(cost_by_cell.values())
        return ReplayRunResult(
            cells=final_cells,
            cost_estimate=estimate,
            dropped_checkpoint_ids=dropped,
            cached_count=cached_count,
            live_count=len(final_cells) - cached_count,
            tail_retried_count=tail_retried,
            truncated_count=truncated_count,
            actual_cost_usd=round(actual_usd, 6),
            cache_hit_ratio=cached_count / len(final_cells),
            returned_model_versions=sorted(
                {
                    c.response.returned_model_version
                    for c in final_cells
                    if c.response.returned_model_version
                }
            ),
        )


__all__ = [
    "ArmPayloadBuilder",
    "DEFAULT_ANTHROPIC_PREFIX_CACHE_HIT_RATE",
    "DEFAULT_MODEL_PRICING_PER_1M",
    "DEFAULT_PREFIX_CACHE_READ_DISCOUNT",
    "FALLBACK_PRICING_PER_1M",
    "MAX_PREFIX_CACHE_HIT_RATE",
    "TAIL_RETRY_MAX_FRACTION",
    "SpendTracker",
    "prompt_cache_scope",
    "build_default_litellm_client",
    "env_id_incumbent_triage",
    "env_id_screen_control",
    "env_id_holdout",
    "build_cache_params",
    "open_replay_cache",
    "ReplayArm",
    "CostEstimate",
    "ReplayCellResult",
    "ReplayRunResult",
    "filter_eligible_checkpoints",
    "make_default_payload_builder",
    "estimate_run_cost",
    "run_replay_matrix",
]
