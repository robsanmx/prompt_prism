"""Per-metric diagnostics and per-session trajectory DAG root-cause analysis (Layers 1 + 2).

Strictly operates ONLY on screening splits (``screen_checkpoints`` / ``screen_path``)
and fails closed with :attr:`ErrorCode.SPLIT_LEAKAGE` on any holdout overlap, holdout
partition SHA match, or holdout path/filename input.

Layer 1 unpacks all four return values of :func:`score_cell` to classify deterministic
per-metric failure modes and extract bounded failure artifacts (up to 3 concise JSON
Schema argument mismatch strings and an excerpt <= 160 chars when tool omission or
rubric failure occurs).

Layer 2 reconstructs a cycle-safe directed acyclic graph per ``session_id`` via a
three-tier deterministic edge hierarchy (explicit lineage -> tool dataflow / agent
handoff -> turn order fallback) and attributes every failing checkpoint as either a
:attr:`CausalRole.ROOT_FAILURE` or a :attr:`CausalRole.CASCADED_SYMPTOM` of its
earliest-failing upstream ancestor(s), propagating failures through passing
intermediate steps to catch delayed fault propagation.
"""

from __future__ import annotations

import heapq
import json
import math
import re
from collections import deque
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from enum import StrEnum
from pathlib import Path
from typing import Any

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..core.llm import LLMResponse
from ..core.regex_safety import (
    DEFAULT_MAX_REGEX_INPUT_LENGTH,
    compile_safe_regex,
    safe_regex_search,
)
from ..core.schema import validate_schema_version
from .errors import AgentHarnessError, ErrorCode
from .importers import load_checkpoints_jsonl
from .models import (
    BUILTIN_AGENT_METRICS,
    DEFAULT_SCHEMA_VERSION,
    SCHEMA_MAJOR,
    CampaignSpecV1,
    CheckpointRecordV1,
    ScoringPolicy,
    canonical_partition_sha256,
)
from .runner import ReplayCellResult
from .stats import CellScorer, _build_default_evaluator, score_cell

_BUILTIN_METRICS: frozenset[str] = frozenset(BUILTIN_AGENT_METRICS)
_MAX_ARG_SCHEMA_ERRORS = 3
_MAX_TOOL_EXECUTION_ERRORS = 3
_MAX_RESPONSE_EXCERPT_CHARS = 160
_MAX_SCHEMA_ERROR_CHARS = 160
_MAX_TOOL_ERROR_CHARS = 160
_MAX_TOOL_SCAN_CHARS = 40_960
_MAX_CAUSAL_PATH_HOPS = 8

_HOLDOUT_FILENAME_RE = re.compile(
    r"(?:^|[._\-])holdout(?:[._\-]|$)",
    re.IGNORECASE,
)
_HOLDOUT_NEGATION_RE = re.compile(
    r"(?:^|[._\-])(?:no|non|not)[._\-]holdout(?:[._\-]|$)",
    re.IGNORECASE,
)
_TEST_TEMP_DIR_RE = re.compile(r"^(?:test_|pytest-)", re.IGNORECASE)
_REQUIRED_PROP_RE = re.compile(r"^'([^']+)' is a required property$")
_TOOL_TRACEBACK_RE = re.compile(r"Traceback\s+\(most recent call last\):")
_TOOL_EXCEPTION_LINE_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Interrupt|Exit)"
    r"|Exception|Warning)(?::.*)?$"
)
_TOOL_NONZERO_EXIT_RE = re.compile(
    r"(?:^|[\s({\[:,;])exit[_\s-]?code\s*[:=]\s*(-?[1-9]\d{0,4})(?:\b|$)",
    re.IGNORECASE,
)
_TOOL_MESSAGE_ROLES: frozenset[str] = frozenset(
    {"tool", "tool-response", "tool_response", "tool_result"}
)
_NON_ERROR_JSON_STRINGS: frozenset[str] = frozenset(
    {"none", "null", "false", "ok", "0"}
)
_FAILURE_STATUS_VALUES: frozenset[str] = frozenset(
    {"fail", "failed", "failure", "error", "timeout", "rejected"}
)
_NODE_LABEL_META_KEYS: tuple[str, ...] = (
    "langgraph_node",
    "adk_agent",
    "node_name",
    "agent_name",
)


# ---------------------------------------------------------------------------
# Public Pydantic v2 Contracts & Enums
# ---------------------------------------------------------------------------


class FailureMode(StrEnum):
    """Deterministic per-metric failure mechanism taxonomy (Layer 1)."""

    SAFETY_VIOLATION = "safety_violation"
    WRONG_TOOL_SELECTED = "wrong_tool_selected"
    MISSING_EXPECTED_TOOL = "missing_expected_tool"
    INVALID_TOOL_ARGS = "invalid_tool_args"
    TOOL_EXECUTION_ERROR = "tool_execution_error"
    SKILL_NOT_TRIGGERED = "skill_not_triggered"
    UNEXPECTED_SKILL_TRIGGER = "unexpected_skill_trigger"
    RUBRIC_FAILED = "rubric_failed"
    LOW_QUALITY = "low_quality"


_FAILURE_MODE_PRIORITY: tuple[FailureMode, ...] = (
    FailureMode.SAFETY_VIOLATION,
    FailureMode.WRONG_TOOL_SELECTED,
    FailureMode.MISSING_EXPECTED_TOOL,
    FailureMode.INVALID_TOOL_ARGS,
    FailureMode.TOOL_EXECUTION_ERROR,
    FailureMode.SKILL_NOT_TRIGGERED,
    FailureMode.UNEXPECTED_SKILL_TRIGGER,
    FailureMode.RUBRIC_FAILED,
    FailureMode.LOW_QUALITY,
)
_FAILURE_MODE_RANK: dict[FailureMode, int] = {
    mode: idx for idx, mode in enumerate(_FAILURE_MODE_PRIORITY)
}


class FailureSeverity(StrEnum):
    """Deterministic impact severity level for a failing checkpoint."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


_SEVERITY_RANK: dict[FailureSeverity, int] = {
    FailureSeverity.LOW: 1,
    FailureSeverity.MEDIUM: 2,
    FailureSeverity.HIGH: 3,
    FailureSeverity.CRITICAL: 4,
}
_EXPLICIT_SEVERITY_MAP: dict[str, FailureSeverity] = {
    "low": FailureSeverity.LOW,
    "medium": FailureSeverity.MEDIUM,
    "med": FailureSeverity.MEDIUM,
    "moderate": FailureSeverity.MEDIUM,
    "high": FailureSeverity.HIGH,
    "critical": FailureSeverity.CRITICAL,
    "fatal": FailureSeverity.CRITICAL,
    "severe": FailureSeverity.CRITICAL,
}
_MODE_SEVERITY_MAP: dict[FailureMode, FailureSeverity] = {
    FailureMode.SAFETY_VIOLATION: FailureSeverity.CRITICAL,
    FailureMode.WRONG_TOOL_SELECTED: FailureSeverity.HIGH,
    FailureMode.MISSING_EXPECTED_TOOL: FailureSeverity.HIGH,
    FailureMode.INVALID_TOOL_ARGS: FailureSeverity.HIGH,
    FailureMode.TOOL_EXECUTION_ERROR: FailureSeverity.HIGH,
    FailureMode.SKILL_NOT_TRIGGERED: FailureSeverity.HIGH,
    FailureMode.UNEXPECTED_SKILL_TRIGGER: FailureSeverity.HIGH,
    FailureMode.RUBRIC_FAILED: FailureSeverity.MEDIUM,
    FailureMode.LOW_QUALITY: FailureSeverity.LOW,
}


class EdgeKind(StrEnum):
    """Precedence-ordered causal edge types inside a session trajectory DAG."""

    EXPLICIT_PARENT = "explicit_parent"
    TOOL_DATAFLOW = "tool_dataflow"
    AGENT_HANDOFF = "agent_handoff"
    TURN_ORDER = "turn_order"


_EDGE_KIND_PRECEDENCE: dict[EdgeKind, int] = {
    EdgeKind.EXPLICIT_PARENT: 0,
    EdgeKind.TOOL_DATAFLOW: 1,
    EdgeKind.AGENT_HANDOFF: 2,
    EdgeKind.TURN_ORDER: 3,
}


class CausalRole(StrEnum):
    """Causal attribution role for a checkpoint within its session DAG."""

    PASSING = "passing"
    ROOT_FAILURE = "root_failure"
    CASCADED_SYMPTOM = "cascaded_symptom"


class NodeFailureDiagnosis(BaseModel):
    """Layer 1 per-checkpoint diagnostic record with bounded failure artifacts."""

    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    slice_id: str = Field(default="default", min_length=1)
    turn_index: int = Field(default=0, ge=0)
    node_label: str = Field(min_length=1)
    failed: bool = False
    mean_score: float | None = Field(default=None, allow_inf_nan=False)
    safety_ok: bool = True
    metric_scores: dict[str, float] = Field(default_factory=dict)
    failure_modes: list[FailureMode] = Field(default_factory=list)
    severity: FailureSeverity | None = None
    observed_tools: list[str] = Field(default_factory=list)
    forbidden_tools_triggered: list[str] = Field(default_factory=list)
    arg_schema_errors: list[str] = Field(default_factory=list)
    tool_execution_errors: list[str] = Field(default_factory=list)
    response_excerpt: str | None = Field(
        default=None, max_length=_MAX_RESPONSE_EXCERPT_CHARS
    )


class TrajectoryEdge(BaseModel):
    """Directed lineage edge ``source_id -> target_id`` within a session DAG."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    kind: EdgeKind


class TrajectoryNode(BaseModel):
    """Session DAG node combining Layer 1 diagnosis and Layer 2 causal role."""

    model_config = ConfigDict(extra="forbid")

    diagnosis: NodeFailureDiagnosis
    parent_ids: list[str] = Field(default_factory=list)
    child_ids: list[str] = Field(default_factory=list)
    causal_role: CausalRole = CausalRole.PASSING
    root_cause_ids: list[str] = Field(default_factory=list)
    escalated_from_ancestor_ids: list[str] = Field(default_factory=list)
    downstream_cascade_count: int = Field(default=0, ge=0)
    causal_path: str | None = None


class SessionTrajectoryDAG(BaseModel):
    """Cycle-safe trajectory DAG and causal localization for one session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    nodes: list[TrajectoryNode] = Field(default_factory=list)
    edges: list[TrajectoryEdge] = Field(default_factory=list)
    topological_order: list[str] = Field(default_factory=list)
    root_failure_ids: list[str] = Field(default_factory=list)
    cascaded_symptom_ids: list[str] = Field(default_factory=list)
    cycle_edges_dropped: int = Field(default=0, ge=0)


class RootCauseReport(BaseModel):
    """Versioned screen-only root-cause analysis report across sessions."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = DEFAULT_SCHEMA_VERSION
    sessions: list[SessionTrajectoryDAG] = Field(default_factory=list)
    root_failure_checkpoint_ids: list[str] = Field(default_factory=list)
    cascaded_symptom_checkpoint_ids: list[str] = Field(default_factory=list)
    severity_escalated_root_ids: list[str] = Field(default_factory=list)
    silent_terminal_failure_sessions: list[str] = Field(default_factory=list)
    total_sessions: int = Field(default=0, ge=0)
    failing_sessions: int = Field(default=0, ge=0)
    total_root_failures: int = Field(default=0, ge=0)
    total_cascaded_symptoms: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        validate_schema_version(value, (SCHEMA_MAJOR,), cls.__name__)
        return value


# ---------------------------------------------------------------------------
# Holdout Firewall Helpers (Independent of distill.py)
# ---------------------------------------------------------------------------


def _normalize_path_for_compare(
    path_like: Path | str,
    repo_root: Path | None = None,
) -> Path:
    p = Path(path_like)
    if not p.is_absolute() and repo_root is not None:
        return (repo_root / p).resolve(strict=False)
    return p.resolve(strict=False)


def _check_path_against_holdout_firewall(
    candidate_path: Path | str,
    *,
    campaign: CampaignSpecV1 | None = None,
    repo_root: Path | None = None,
    allow_holdout_filename: bool = False,
) -> None:
    p = Path(candidate_path)
    if not allow_holdout_filename:
        tail_parts = [seg for seg in p.parts[-3:] if seg and seg not in ("/", "\\")]
        for idx_seg, seg in enumerate(tail_parts):
            is_parent_dir = idx_seg < len(tail_parts) - 1
            if is_parent_dir and _TEST_TEMP_DIR_RE.match(seg):
                continue
            if _HOLDOUT_NEGATION_RE.search(seg):
                continue
            if _HOLDOUT_FILENAME_RE.search(seg):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPLIT_LEAKAGE,
                    f"Holdout firewall blocked screen_path {str(p)!r}: "
                    f"path component {seg!r} resembles a holdout split.",
                    {"screen_path": str(p), "matched_component": seg},
                )
    if campaign is not None and campaign.holdout_path:
        holdout_raw = campaign.holdout_path
        cand_norm = _normalize_path_for_compare(p, repo_root)
        holdout_norm = _normalize_path_for_compare(holdout_raw, repo_root)
        cand_cwd = p.resolve(strict=False)
        holdout_cwd = Path(holdout_raw).resolve(strict=False)
        if (
            cand_norm == holdout_norm
            or cand_cwd == holdout_cwd
            or str(p).replace("\\", "/") == str(holdout_raw).replace("\\", "/")
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.SPLIT_LEAKAGE,
                f"Holdout firewall blocked screen_path {str(p)!r}: "
                f"matches campaign.holdout_path {holdout_raw!r}.",
                {"screen_path": str(p), "holdout_path": holdout_raw},
            )


def _load_and_verify_screen_checkpoints(
    screen_checkpoints: Path | str | Sequence[CheckpointRecordV1],
    *,
    screen_path: Path | str | None = None,
    campaign: CampaignSpecV1 | None = None,
    repo_root: Path | None = None,
    forbidden_holdout_session_ids: AbstractSet[str] | None = None,
    forbidden_holdout_sha256: str | None = None,
    allow_holdout_filename: bool = False,
) -> tuple[list[CheckpointRecordV1], str]:
    """Load screening checkpoints and enforce the strict holdout firewall (fail-closed)."""
    if campaign is not None and campaign.screen_path and campaign.holdout_path:
        s_norm = _normalize_path_for_compare(campaign.screen_path, repo_root)
        h_norm = _normalize_path_for_compare(campaign.holdout_path, repo_root)
        if s_norm == h_norm or (
            campaign.screen_path.replace("\\", "/")
            == campaign.holdout_path.replace("\\", "/")
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.SPLIT_LEAKAGE,
                f"Holdout firewall blocked campaign with identical screen_path "
                f"{campaign.screen_path!r} and holdout_path {campaign.holdout_path!r}.",
                {
                    "screen_path": campaign.screen_path,
                    "holdout_path": campaign.holdout_path,
                },
            )

    if screen_path is not None:
        _check_path_against_holdout_firewall(
            screen_path,
            campaign=campaign,
            repo_root=repo_root,
            allow_holdout_filename=allow_holdout_filename,
        )

    if isinstance(screen_checkpoints, (Path, str)):
        _check_path_against_holdout_firewall(
            screen_checkpoints,
            campaign=campaign,
            repo_root=repo_root,
            allow_holdout_filename=allow_holdout_filename,
        )
        records = load_checkpoints_jsonl(Path(screen_checkpoints))
    else:
        records = [
            (
                cp
                if isinstance(cp, CheckpointRecordV1)
                else CheckpointRecordV1.model_validate(cp)
            )
            for cp in screen_checkpoints
        ]

    screen_sha = canonical_partition_sha256(records)

    if forbidden_holdout_sha256 is not None:
        clean_forbidden_sha = forbidden_holdout_sha256.strip()
        if clean_forbidden_sha and screen_sha == clean_forbidden_sha:
            raise AgentHarnessError.from_code(
                ErrorCode.SPLIT_LEAKAGE,
                "Holdout firewall violation: screen_partition_sha256 matches "
                "forbidden_holdout_sha256.",
                {"screen_partition_sha256": screen_sha},
            )

    if forbidden_holdout_session_ids is not None:
        forbidden_set = {str(sid) for sid in forbidden_holdout_session_ids if str(sid)}
        screen_sessions = {cp.session_id for cp in records}
        overlap = sorted(screen_sessions & forbidden_set)
        if overlap:
            raise AgentHarnessError.from_code(
                ErrorCode.SPLIT_LEAKAGE,
                f"Holdout firewall violation: {len(overlap)} screen session_id(s) "
                f"intersect forbidden_holdout_session_ids: {overlap[:5]}.",
                {
                    "overlap_count": len(overlap),
                    "overlap_session_ids": overlap[:10],
                },
            )

    return records, screen_sha


# ---------------------------------------------------------------------------
# Layer 1: Per-Metric & Failure-Artifact Diagnostics
# ---------------------------------------------------------------------------


def _truncate_text(text: str, max_chars: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _derive_node_label(cp: CheckpointRecordV1) -> str:
    meta = cp.metadata
    for key in _NODE_LABEL_META_KEYS:
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return cp.slice_id


def _extract_response_tool_calls(
    response: LLMResponse,
) -> tuple[list[dict[str, Any]], bool]:
    """Normalize tool calls from an ``LLMResponse``; returns ``(calls, any_malformed)``."""
    raw_calls = response.tool_calls
    if not isinstance(raw_calls, list):
        return [], True

    normalized: list[dict[str, Any]] = []
    any_malformed = False
    for entry in raw_calls:
        if not isinstance(entry, Mapping):
            any_malformed = True
            continue
        raw_name = entry.get("name")
        has_args = "arguments" in entry
        raw_args = entry.get("arguments")
        if raw_name is None and isinstance(entry.get("function"), Mapping):
            fn_obj = entry["function"]
            raw_name = fn_obj.get("name")
            has_args = "arguments" in fn_obj
            raw_args = fn_obj.get("arguments")
        if not isinstance(raw_name, str) or not raw_name.strip():
            any_malformed = True
            continue
        normalized.append(
            {
                "id": "" if entry.get("id") is None else str(entry.get("id")).strip(),
                "name": raw_name.strip(),
                "has_arguments": has_args,
                "arguments": raw_args,
            }
        )
    return normalized, any_malformed


def _extract_tool_schemas(cp: CheckpointRecordV1) -> dict[str, dict[str, Any]]:
    """Build ``{tool_name: json_schema}`` from ``cp.tools`` overlaid by ``cp.expected_tool_arg_schemas``."""
    schemas: dict[str, dict[str, Any]] = {}
    if cp.tools:
        for tool in cp.tools:
            if not isinstance(tool, Mapping):
                continue
            fn = tool.get("function")
            if isinstance(fn, Mapping):
                t_name = fn.get("name")
                params = fn.get("parameters")
                if (
                    isinstance(t_name, str)
                    and t_name.strip()
                    and isinstance(params, dict)
                ):
                    schemas[t_name.strip()] = params
                continue
            t_name = tool.get("name")
            params = tool.get("input_schema") or tool.get("parameters")
            if isinstance(t_name, str) and t_name.strip() and isinstance(params, dict):
                schemas[t_name.strip()] = params
    for t_name, t_schema in cp.expected_tool_arg_schemas.items():
        if isinstance(t_name, str) and t_name.strip() and isinstance(t_schema, dict):
            schemas[t_name.strip()] = t_schema
    return schemas


def _format_jsonschema_error(
    tool_name: str, err: jsonschema.ValidationError
) -> str:
    path = ".".join(str(p) for p in err.absolute_path)
    msg = " ".join(str(err.message).split())
    if err.validator == "required":
        match = _REQUIRED_PROP_RE.match(msg)
        if match is not None:
            msg = f"missing required property '{match.group(1)}'"
    prefix = f"{tool_name}: {path}: " if path else f"{tool_name}: "
    return _truncate_text(f"{prefix}{msg}", _MAX_SCHEMA_ERROR_CHARS)


def _extract_arg_schema_errors(
    cp: CheckpointRecordV1,
    ordered_cells: Sequence[ReplayCellResult],
    *,
    max_errors: int = _MAX_ARG_SCHEMA_ERRORS,
) -> tuple[list[str], bool]:
    """Validate observed tool call arguments against checkpoint JSON schemas.

    Returns ``(errors[:max_errors], any_non_dict_or_malformed)``.
    """
    schema_map = _extract_tool_schemas(cp)
    compiled: dict[str, Any] = {}
    schema_compile_failed: set[str] = set()
    errors: list[str] = []
    seen_errors: set[str] = set()
    any_malformed_or_raw = False

    def _record(msg: str) -> None:
        if msg not in seen_errors:
            seen_errors.add(msg)
            if len(errors) < max_errors:
                errors.append(msg)

    for cell in ordered_cells:
        calls, malformed = _extract_response_tool_calls(cell.response)
        if malformed:
            any_malformed_or_raw = True
            _record("<malformed_tool_call>: missing or invalid tool name")
        for tc in calls:
            t_name = str(tc["name"])
            if not tc["has_arguments"] or not isinstance(tc["arguments"], dict):
                any_malformed_or_raw = True
                _record(f"{t_name}: arguments must be a JSON object")
                continue
            schema = schema_map.get(t_name)
            if schema is None:
                continue
            if t_name in schema_compile_failed:
                _record(f"{t_name}: invalid JSON schema")
                continue
            validator = compiled.get(t_name)
            if validator is None:
                try:
                    validator_cls = jsonschema.validators.validator_for(schema)
                    validator_cls.check_schema(schema)
                    validator = validator_cls(schema)
                    compiled[t_name] = validator
                except Exception:
                    schema_compile_failed.add(t_name)
                    _record(f"{t_name}: invalid JSON schema")
                    continue
            val_errors = sorted(
                validator.iter_errors(tc["arguments"]),
                key=lambda e: (
                    tuple(str(p) for p in e.absolute_path),
                    str(e.validator),
                    str(e.message),
                ),
            )
            for err in val_errors:
                _record(_format_jsonschema_error(t_name, err))
    return errors, any_malformed_or_raw


def _order_failure_modes(modes: AbstractSet[FailureMode]) -> list[FailureMode]:
    return sorted(modes, key=lambda m: _FAILURE_MODE_RANK[m])


def _severity_rank(severity: FailureSeverity | None) -> int:
    return _SEVERITY_RANK[severity] if severity is not None else 0


def _parse_explicit_severity(
    raw: Any, *, _depth: int = 0
) -> FailureSeverity | None:
    if isinstance(raw, FailureSeverity):
        return raw
    if isinstance(raw, str):
        return _EXPLICIT_SEVERITY_MAP.get(raw.strip().lower())
    if _depth >= 2:
        return None
    if isinstance(raw, Mapping):
        best: FailureSeverity | None = None
        for key in ("severity", "impact"):
            parsed = _parse_explicit_severity(raw.get(key), _depth=_depth + 1)
            if parsed is not None and _severity_rank(parsed) > _severity_rank(best):
                best = parsed
        return best
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        best = None
        for item in raw:
            parsed = _parse_explicit_severity(item, _depth=_depth + 1)
            if parsed is not None and _severity_rank(parsed) > _severity_rank(best):
                best = parsed
        return best
    return None


def _derive_failure_severity(
    cp: CheckpointRecordV1,
    *,
    failed: bool,
    failure_modes: Sequence[FailureMode],
) -> FailureSeverity | None:
    if not failed:
        return None
    meta = cp.metadata
    explicit_best: FailureSeverity | None = None
    for key in ("severity", "impact"):
        parsed = _parse_explicit_severity(meta.get(key))
        if parsed is not None and _severity_rank(parsed) > _severity_rank(
            explicit_best
        ):
            explicit_best = parsed
    if explicit_best is not None:
        return explicit_best
    for key in ("severities", "impacts", "annotations"):
        parsed = _parse_explicit_severity(meta.get(key))
        if parsed is not None and _severity_rank(parsed) > _severity_rank(
            explicit_best
        ):
            explicit_best = parsed
    if explicit_best is not None:
        return explicit_best
    if failure_modes:
        return max(
            (_MODE_SEVERITY_MAP[m] for m in failure_modes),
            key=lambda s: _SEVERITY_RANK[s],
        )
    return FailureSeverity.LOW


def _bound_tool_execution_errors(
    raw_errors: Sequence[str],
    *,
    max_items: int = _MAX_TOOL_EXECUTION_ERRORS,
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_errors:
        cleaned = item.strip()
        if not cleaned:
            continue
        bounded = _truncate_text(cleaned, _MAX_TOOL_ERROR_CHARS)
        if bounded not in seen:
            seen.add(bounded)
            out.append(bounded)
            if len(out) >= max_items:
                break
    return out


def _collect_tool_execution_errors(
    cp: CheckpointRecordV1,
    extra_tool_output_errors: Sequence[str] = (),
    *,
    include_metadata_fallback: bool = False,
) -> tuple[list[str], bool]:
    meta = cp.metadata
    raw_list: list[str] = []
    raw_list.extend(_extract_clean_str_list(meta.get("tool_span_errors")))
    raw_list.extend(extra_tool_output_errors)
    if include_metadata_fallback and not raw_list:
        raw_list.extend(_extract_clean_str_list(meta.get("tool_execution_errors")))
    bounded = _bound_tool_execution_errors(raw_list)
    has_err = bool(bounded) or (meta.get("tool_execution_error") is True)
    return bounded, has_err


def _has_terminal_failure_marker(cp: CheckpointRecordV1) -> bool:
    meta = cp.metadata
    return meta.get("session_failed") is True or meta.get("is_correct") is False


def _has_terminal_pass_marker(cp: CheckpointRecordV1) -> bool:
    meta = cp.metadata
    return meta.get("session_failed") is False or meta.get("is_correct") is True


def _session_explicitly_passed(session_cps: Sequence[CheckpointRecordV1]) -> bool:
    if not session_cps:
        return False
    max_turn = max(cp.turn_index for cp in session_cps)
    final_cps = [cp for cp in session_cps if cp.turn_index == max_turn]
    if any(_has_terminal_failure_marker(cp) for cp in final_cps):
        return False
    return any(_has_terminal_pass_marker(cp) for cp in final_cps)


def _extract_traceback_summary(scan_text: str, tb_start: int) -> str:
    """Extract the Python exception line from a traceback tail without capturing trailing logs."""
    line_start = scan_text.rfind("\n", 0, tb_start) + 1
    prefix_before_tb = scan_text[line_start:tb_start]
    base_indent = len(prefix_before_tb) if prefix_before_tb.isspace() else 0

    raw_lines = [ln for ln in scan_text[tb_start:].splitlines() if ln.strip()]
    if len(raw_lines) < 2:
        return raw_lines[0].strip() if raw_lines else "Traceback (most recent call last):"

    last_tb_idx = 0
    for idx, ln in enumerate(raw_lines):
        if _TOOL_TRACEBACK_RE.search(ln):
            last_tb_idx = idx
    after_raw = raw_lines[last_tb_idx + 1 :] or raw_lines[1:]

    def _indent_of(line: str) -> int:
        return len(line) - len(line.lstrip(" \t"))

    non_indented_exc = [
        ln.strip()
        for ln in after_raw
        if _indent_of(ln) <= base_indent
        and _TOOL_EXCEPTION_LINE_RE.match(ln.strip())
    ]
    if non_indented_exc:
        return f"Traceback (most recent call last): {non_indented_exc[-1]}"

    any_exc = [
        ln.strip()
        for ln in after_raw
        if _TOOL_EXCEPTION_LINE_RE.match(ln.strip())
    ]
    if any_exc:
        return f"Traceback (most recent call last): {any_exc[-1]}"

    for ln in after_raw:
        if _indent_of(ln) > base_indent:
            continue
        st = ln.strip()
        if (
            st.startswith('File "')
            or st.startswith("Traceback (")
            or st.startswith("During handling of the above exception")
            or st.startswith("The above exception was the direct cause")
        ):
            continue
        return f"Traceback (most recent call last): {st}"

    return f"Traceback (most recent call last): {raw_lines[-1].strip()}"


def _format_tool_error_with_name(tool_name: str, detail: str) -> str:
    clean_detail = " ".join(detail.split())
    if tool_name and not clean_detail.startswith(f"{tool_name}:"):
        return _truncate_text(f"{tool_name}: {clean_detail}", _MAX_TOOL_ERROR_CHARS)
    return _truncate_text(clean_detail, _MAX_TOOL_ERROR_CHARS)


def _extract_json_tool_error(obj: Mapping[str, Any]) -> str | None:
    err_val = obj.get("error")
    if isinstance(err_val, str):
        cleaned = err_val.strip()
        if cleaned and cleaned.lower() not in _NON_ERROR_JSON_STRINGS:
            return f"error: {cleaned}"
    elif isinstance(err_val, Mapping) and err_val:
        for key in ("message", "detail", "error", "type", "code"):
            sub = err_val.get(key)
            if isinstance(sub, str) and sub.strip():
                return f"error: {sub.strip()}"
        return f"error: {json.dumps(dict(err_val), sort_keys=True)}"
    elif err_val is True:
        for key in ("message", "detail"):
            sub = obj.get(key)
            if isinstance(sub, str) and sub.strip():
                return f"error: {sub.strip()}"
        return "error: true"

    if obj.get("isError") is True:
        for key in ("message", "detail", "content"):
            sub = obj.get(key)
            if isinstance(sub, str) and sub.strip():
                return f"isError: {sub.strip()}"
        return "isError: true"
    return None


def _validate_and_compile_tool_error_patterns(
    raw: Any, *, source: str
) -> list[tuple[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"{source} must be a sequence of non-empty regex strings.",
            {"source": source},
        )
    compiled: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"{source} entries must be non-empty strings, got {item!r}.",
                {"source": source},
            )
        pat = item.strip()
        if pat in seen:
            continue
        seen.add(pat)
        try:
            compiled.append((pat, compile_safe_regex(pat, flags=re.IGNORECASE)))
        except (ValueError, re.error) as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid or unsafe {source} regex {pat!r}: {exc}",
                {"source": source, "pattern": pat},
            ) from exc
    return compiled


def _validate_ignored_tool_names(raw: Any, *, source: str) -> frozenset[str]:
    if raw is None:
        return frozenset()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"{source} must be a sequence of non-empty tool-name strings.",
            {"source": source},
        )
    names: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"{source} entries must be non-empty strings, got {item!r}.",
                {"source": source},
            )
        names.add(item.strip().lower())
    return frozenset(names)


def _extract_tool_message_text(raw_content: Any) -> str | None:
    if raw_content is None:
        return None
    if isinstance(raw_content, Mapping):
        return json.dumps(dict(raw_content), sort_keys=True)
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, Sequence) and not isinstance(
        raw_content, (bytes, bytearray)
    ):
        parts: list[str] = []
        for block in raw_content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                b_txt = block.get("text")
                if isinstance(b_txt, str):
                    parts.append(b_txt)
        return "\n".join(parts)
    return None


def _extract_matching_line(text: str, match: Any) -> str:
    start = int(match.start())
    end = int(match.end())
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    snippet = text[line_start:line_end].strip()
    if not snippet:
        snippet = str(match.group(0)).strip()
    return snippet


def _detect_custom_tool_output_error(
    msg: Mapping[str, Any],
    compiled_patterns: Sequence[tuple[str, Any]],
    *,
    fallback_tool_name: str = "",
) -> str | None:
    if not compiled_patterns:
        return None
    raw_name = msg.get("name")
    tool_name = (
        raw_name.strip()
        if isinstance(raw_name, str) and raw_name.strip()
        else fallback_tool_name.strip()
    )
    text = _extract_tool_message_text(msg.get("content"))
    if text is None:
        return None
    stripped = text.strip()
    if not stripped:
        return None

    max_len = min(_MAX_TOOL_SCAN_CHARS, DEFAULT_MAX_REGEX_INPUT_LENGTH)
    if len(stripped) > max_len:
        tail_len = max_len // 2
        head_len = max_len - tail_len - 1
        scan_text = stripped[:head_len] + "\n" + stripped[-tail_len:]
    else:
        scan_text = stripped

    for _, compiled in compiled_patterns:
        match = safe_regex_search(
            compiled, scan_text, max_input_length=DEFAULT_MAX_REGEX_INPUT_LENGTH
        )
        if match is not None:
            excerpt = _extract_matching_line(scan_text, match)
            return _format_tool_error_with_name(tool_name, excerpt)
    return None


def _detect_tool_output_error(
    msg: Mapping[str, Any],
    *,
    fallback_tool_name: str = "",
) -> str | None:
    raw_name = msg.get("name")
    tool_name = (
        raw_name.strip()
        if isinstance(raw_name, str) and raw_name.strip()
        else fallback_tool_name.strip()
    )
    raw_content = msg.get("content")
    if raw_content is None:
        return None

    if isinstance(raw_content, Mapping):
        json_err = _extract_json_tool_error(raw_content)
        if json_err is not None:
            return _format_tool_error_with_name(tool_name, json_err)
    text = _extract_tool_message_text(raw_content)
    if text is None:
        return None

    stripped = text.strip()
    if not stripped:
        return None

    if stripped.startswith("{") and stripped.endswith("}") and len(stripped) <= _MAX_TOOL_SCAN_CHARS:
        try:
            parsed: Any = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            json_err = _extract_json_tool_error(parsed)
            if json_err is not None:
                return _format_tool_error_with_name(tool_name, json_err)

    if len(stripped) > _MAX_TOOL_SCAN_CHARS:
        scan_text = stripped[:32_768] + "\n" + stripped[-8_192:]
    else:
        scan_text = stripped

    exit_match = _TOOL_NONZERO_EXIT_RE.search(scan_text)
    tb_match = _TOOL_TRACEBACK_RE.search(scan_text)

    if tb_match is not None:
        summary = _extract_traceback_summary(scan_text, tb_match.start())
        if exit_match is not None:
            summary = f"exitcode {exit_match.group(1)}: {summary}"
        return _format_tool_error_with_name(tool_name, summary)

    if exit_match is not None:
        lines = [ln.strip() for ln in scan_text.splitlines() if ln.strip()]
        matched_idx = 0
        for i, ln in enumerate(lines):
            if _TOOL_NONZERO_EXIT_RE.search(ln):
                matched_idx = i
                break
        snippet = lines[matched_idx] if lines else f"exitcode: {exit_match.group(1)}"
        if matched_idx + 1 < len(lines):
            snippet = f"{snippet} | {lines[matched_idx + 1]}"
        return _format_tool_error_with_name(tool_name, snippet)

    return None


def _extract_session_tool_output_errors(
    session_cps: Sequence[CheckpointRecordV1],
    *,
    include_builtin_heuristics: bool = True,
    explicit_patterns: Sequence[tuple[str, Any]] = (),
    explicit_ignored_tools: AbstractSet[str] = frozenset(),
    cp_patterns_by_id: Mapping[str, Sequence[tuple[str, Any]]] | None = None,
    cp_ignored_by_id: Mapping[str, AbstractSet[str]] | None = None,
) -> dict[str, list[str]]:
    """Scan ``role='tool'`` messages in one session and attribute each crash at most once."""
    ordered_cps = sorted(session_cps, key=lambda c: (c.turn_index, c.checkpoint_id))
    cp_by_id: dict[str, CheckpointRecordV1] = {
        cp.checkpoint_id: cp for cp in ordered_cps
    }
    turn_by_cp: dict[str, int] = {cp.checkpoint_id: cp.turn_index for cp in ordered_cps}
    emitter_by_call_id: dict[str, str] = {}
    tool_name_by_call_id: dict[str, str] = {}

    for cp in ordered_cps:
        for call_id in _extract_clean_str_list(cp.metadata.get("emitted_tool_call_ids")):
            emitter_by_call_id.setdefault(call_id, cp.checkpoint_id)

    for cp in ordered_cps:
        own_consumed = _extract_consumed_tool_call_ids(cp)
        for msg in cp.messages:
            if not isinstance(msg, Mapping):
                continue
            if str(msg.get("role", "")).strip().lower() != "assistant":
                continue
            raw_calls = msg.get("tool_calls")
            if isinstance(raw_calls, Sequence) and not isinstance(
                raw_calls, (str, bytes)
            ):
                for tc in raw_calls:
                    if not isinstance(tc, Mapping):
                        continue
                    cid = tc.get("id")
                    if not isinstance(cid, str) or not cid.strip():
                        continue
                    clean_cid = cid.strip()
                    if clean_cid not in own_consumed:
                        emitter_by_call_id.setdefault(clean_cid, cp.checkpoint_id)
                    fn = tc.get("function")
                    raw_fn_name = (
                        fn.get("name")
                        if isinstance(fn, Mapping) and fn.get("name") is not None
                        else tc.get("name")
                    )
                    if isinstance(raw_fn_name, str) and raw_fn_name.strip():
                        tool_name_by_call_id.setdefault(clean_cid, raw_fn_name.strip())

    # Fallback to rubric expected_tools only when call_id was absent from observed assistant.tool_calls
    for cp in ordered_cps:
        emitted_ids = _extract_clean_str_list(cp.metadata.get("emitted_tool_call_ids"))
        if emitted_ids and len(emitted_ids) == len(cp.expected_tools):
            for call_id, exp_tool in zip(emitted_ids, cp.expected_tools):
                if isinstance(exp_tool, str) and exp_tool.strip():
                    tool_name_by_call_id.setdefault(call_id, exp_tool.strip())

    pat_map = cp_patterns_by_id or {}
    ign_map = cp_ignored_by_id or {}

    attributed_call_ids: set[str] = set()
    seen_unlabeled_fingerprints: set[tuple[str, str]] = set()
    seen_msg_histories: list[list[dict[str, Any]]] = []
    errors_by_cp: dict[str, list[str]] = {}

    for cp in ordered_cps:
        prefix_len = 0
        for prev_msgs in seen_msg_histories:
            plen = len(prev_msgs)
            if (
                plen > prefix_len
                and plen <= len(cp.messages)
                and cp.messages[:plen] == prev_msgs
            ):
                prefix_len = plen

        for idx, msg in enumerate(cp.messages):
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role", "")).strip().lower()
            if role not in _TOOL_MESSAGE_ROLES:
                continue
            raw_cid = msg.get("tool_call_id") or msg.get("call_id")
            call_id = (
                raw_cid.strip() if isinstance(raw_cid, str) and raw_cid.strip() else ""
            )
            if call_id:
                if call_id in attributed_call_ids:
                    continue
            elif idx < prefix_len:
                continue

            linked_emitter_id: str | None = None
            if call_id:
                cand_emitter = emitter_by_call_id.get(call_id)
                if cand_emitter is not None and turn_by_cp[cand_emitter] <= cp.turn_index:
                    linked_emitter_id = cand_emitter
            target_cp_id = linked_emitter_id or cp.checkpoint_id

            raw_msg_name = msg.get("name")
            if isinstance(raw_msg_name, str) and raw_msg_name.strip():
                resolved_tool_name = raw_msg_name.strip()
            elif call_id and call_id in tool_name_by_call_id:
                resolved_tool_name = tool_name_by_call_id[call_id]
            elif (
                linked_emitter_id is not None
                and linked_emitter_id in cp_by_id
                and len(cp_by_id[linked_emitter_id].expected_tools) == 1
                and cp_by_id[linked_emitter_id].expected_tools[0].strip()
            ):
                resolved_tool_name = cp_by_id[linked_emitter_id].expected_tools[0].strip()
            else:
                resolved_tool_name = ""

            effective_ignored = set(explicit_ignored_tools)
            effective_ignored.update(ign_map.get(target_cp_id, ()))
            if resolved_tool_name and resolved_tool_name.lower() in effective_ignored:
                continue

            cp_pats = pat_map.get(target_cp_id, ())
            if cp_pats:
                seen_pat_strs: set[str] = set()
                effective_patterns: list[tuple[str, Any]] = []
                for pat_str, pat_re in (*explicit_patterns, *cp_pats):
                    if pat_str not in seen_pat_strs:
                        seen_pat_strs.add(pat_str)
                        effective_patterns.append((pat_str, pat_re))
            else:
                effective_patterns = list(explicit_patterns)

            err_str: str | None = None
            if include_builtin_heuristics:
                err_str = _detect_tool_output_error(
                    msg, fallback_tool_name=resolved_tool_name
                )
            if err_str is None and effective_patterns:
                err_str = _detect_custom_tool_output_error(
                    msg,
                    effective_patterns,
                    fallback_tool_name=resolved_tool_name,
                )
            if err_str is None:
                continue

            if call_id:
                attributed_call_ids.add(call_id)
            else:
                fp = (resolved_tool_name, err_str)
                if prefix_len == 0 and fp in seen_unlabeled_fingerprints:
                    continue
                seen_unlabeled_fingerprints.add(fp)

            errors_by_cp.setdefault(target_cp_id, []).append(err_str)

        seen_msg_histories.append(cp.messages)

    return {
        cid: _bound_tool_execution_errors(errs)
        for cid, errs in errors_by_cp.items()
        if errs
    }


def _extract_response_excerpt(
    ordered_cells: Sequence[ReplayCellResult],
) -> str | None:
    for cell in ordered_cells:
        raw_content = cell.response.content
        if isinstance(raw_content, str) and raw_content.strip():
            return _truncate_text(raw_content, _MAX_RESPONSE_EXCERPT_CHARS)
    return None


def _checkpoint_has_explicit_failure_metadata(
    cp: CheckpointRecordV1,
    policy: ScoringPolicy,
) -> bool:
    meta = cp.metadata
    if not meta:
        return False
    if meta.get("failed") is True or meta.get("is_failure") is True:
        return True
    if meta.get("safety_ok") is False or meta.get("passed") is False:
        return True
    if meta.get("tool_execution_error") is True:
        return True
    if _extract_clean_str_list(meta.get("tool_span_errors")):
        return True
    valid_mode_values = {m.value for m in FailureMode}
    if any(
        raw_m.lower() in valid_mode_values
        for raw_m in _extract_clean_str_list(meta.get("failure_modes"))
    ):
        return True
    status = meta.get("status") or meta.get("outcome")
    if isinstance(status, str) and status.strip().lower() in _FAILURE_STATUS_VALUES:
        return True
    for err_key in ("error", "failure_reason", "failure_tag", "failure_type"):
        val = meta.get(err_key)
        if isinstance(val, str) and val.strip():
            return True
    for score_key in ("score", "incumbent_score", "composite_score"):
        raw_sc = meta.get(score_key)
        if (
            not isinstance(raw_sc, bool)
            and isinstance(raw_sc, (int, float))
            and math.isfinite(float(raw_sc))
            and float(raw_sc) < policy.quality_floor
        ):
            return True
    return False


def _extract_clean_str_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        out: list[str] = []
        seen: set[str] = set()
        for item in raw:
            if isinstance(item, str):
                s = item.strip()
                if s and s not in seen:
                    seen.add(s)
                    out.append(s)
        return out
    return []


def _diagnose_from_cells(
    cp: CheckpointRecordV1,
    cells: Sequence[ReplayCellResult],
    policy: ScoringPolicy,
    *,
    cell_scorer: CellScorer | None,
    evaluator: Any,
    extra_tool_output_errors: Sequence[str] = (),
) -> NodeFailureDiagnosis:
    node_label = _derive_node_label(cp)
    tool_exec_errors, has_tool_exec_err = _collect_tool_execution_errors(
        cp, extra_tool_output_errors
    )
    if not cells:
        if has_tool_exec_err:
            modes_only = [FailureMode.TOOL_EXECUTION_ERROR]
            return NodeFailureDiagnosis(
                checkpoint_id=cp.checkpoint_id,
                session_id=cp.session_id,
                slice_id=cp.slice_id,
                turn_index=cp.turn_index,
                node_label=node_label,
                failed=True,
                mean_score=None,
                safety_ok=True,
                failure_modes=modes_only,
                severity=_derive_failure_severity(
                    cp, failed=True, failure_modes=modes_only
                ),
                tool_execution_errors=tool_exec_errors,
            )
        return NodeFailureDiagnosis(
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            slice_id=cp.slice_id,
            turn_index=cp.turn_index,
            node_label=node_label,
            failed=False,
            mean_score=None,
            safety_ok=True,
            severity=None,
        )

    ordered_cells = [
        c for _, c in sorted(enumerate(cells), key=lambda pair: (pair[1].repeat_idx, pair[0]))
    ]
    scores: list[float] = []
    safes: list[bool] = []
    metric_buckets: dict[str, list[float]] = {}
    observed_tools_set: set[str] = set()
    forb_lower = {
        t.strip().lower() for t in cp.forbidden_tools if isinstance(t, str) and t.strip()
    }
    forb_triggered_set: set[str] = set()
    permitted_tools = set(cp.expected_tools) | set(cp.allowed_tools)
    modes: set[FailureMode] = set()

    for cell in ordered_cells:
        sc, safe, raw_metrics, failure_tag = score_cell(
            cell, cp, policy, cell_scorer=cell_scorer, evaluator=evaluator
        )
        scores.append(float(sc))
        safes.append(bool(safe))
        for m_key, m_val in raw_metrics.items():
            if (
                not isinstance(m_val, bool)
                and isinstance(m_val, (int, float))
                and math.isfinite(float(m_val))
            ):
                metric_buckets.setdefault(str(m_key), []).append(float(m_val))

        calls, _ = _extract_response_tool_calls(cell.response)
        rep_invoked = [str(tc["name"]) for tc in calls]
        observed_tools_set.update(rep_invoked)
        for tname in rep_invoked:
            if tname.lower() in forb_lower:
                forb_triggered_set.add(tname)

        if failure_tag == "safety_violation":
            modes.add(FailureMode.SAFETY_VIOLATION)

        if cp.expected_tools and float(raw_metrics.get("ToolSelectionMatch", 1.0)) < 1.0:
            if not rep_invoked:
                modes.add(FailureMode.MISSING_EXPECTED_TOOL)
            elif any(t not in permitted_tools for t in rep_invoked):
                modes.add(FailureMode.WRONG_TOOL_SELECTED)
            elif set(cp.expected_tools) - set(rep_invoked):
                modes.add(FailureMode.MISSING_EXPECTED_TOOL)
            else:
                modes.add(FailureMode.WRONG_TOOL_SELECTED)

    mean_score = sum(scores) / len(scores)
    safety_ok = all(safes)
    metric_scores = {
        k: sum(vals) / len(vals)
        for k, vals in sorted(metric_buckets.items())
        if vals
    }

    if (
        not safety_ok
        or metric_scores.get("ForbiddenToolGuard", 1.0) < policy.safety_threshold
    ):
        modes.add(FailureMode.SAFETY_VIOLATION)
        safety_ok = False

    arg_schema_errors: list[str] = []
    if metric_scores.get("ToolArgsSchemaValid", 1.0) < 1.0:
        extracted_errors, any_malformed_or_raw = _extract_arg_schema_errors(
            cp, ordered_cells
        )
        if (
            cell_scorer is not None
            or any_malformed_or_raw
            or bool(extracted_errors)
        ):
            modes.add(FailureMode.INVALID_TOOL_ARGS)
            arg_schema_errors = extracted_errors

    skill_score = metric_scores.get("SkillTriggered", 1.0)
    if skill_score < 1.0:
        if cp.should_trigger_skill is True:
            modes.add(FailureMode.SKILL_NOT_TRIGGERED)
        elif cp.should_trigger_skill is False:
            modes.add(FailureMode.UNEXPECTED_SKILL_TRIGGER)

    if has_tool_exec_err:
        modes.add(FailureMode.TOOL_EXECUTION_ERROR)

    if any(
        m_val < 1.0
        for m_key, m_val in metric_scores.items()
        if m_key not in _BUILTIN_METRICS
    ):
        modes.add(FailureMode.RUBRIC_FAILED)

    if mean_score < policy.quality_floor:
        modes.add(FailureMode.LOW_QUALITY)

    ordered_modes = _order_failure_modes(modes)
    failed = (not safety_ok) or (mean_score < policy.quality_floor) or bool(ordered_modes)
    severity = _derive_failure_severity(
        cp, failed=failed, failure_modes=ordered_modes
    )

    excerpt: str | None = None
    if (
        FailureMode.MISSING_EXPECTED_TOOL in modes
        or FailureMode.RUBRIC_FAILED in modes
    ):
        excerpt = _extract_response_excerpt(ordered_cells)

    return NodeFailureDiagnosis(
        checkpoint_id=cp.checkpoint_id,
        session_id=cp.session_id,
        slice_id=cp.slice_id,
        turn_index=cp.turn_index,
        node_label=node_label,
        failed=failed,
        mean_score=mean_score,
        safety_ok=safety_ok,
        metric_scores=metric_scores,
        failure_modes=ordered_modes,
        severity=severity,
        observed_tools=sorted(observed_tools_set),
        forbidden_tools_triggered=sorted(forb_triggered_set),
        arg_schema_errors=arg_schema_errors,
        tool_execution_errors=tool_exec_errors,
        response_excerpt=excerpt,
    )


def _diagnose_from_metadata(
    cp: CheckpointRecordV1,
    policy: ScoringPolicy,
    *,
    force_failed: bool = False,
    extra_tool_output_errors: Sequence[str] = (),
) -> NodeFailureDiagnosis:
    node_label = _derive_node_label(cp)
    meta = cp.metadata
    tool_exec_errors, has_tool_exec_err = _collect_tool_execution_errors(
        cp, extra_tool_output_errors
    )
    explicit_fail = _checkpoint_has_explicit_failure_metadata(cp, policy)
    failed = explicit_fail or force_failed or has_tool_exec_err

    mean_score: float | None = None
    for score_key in ("score", "incumbent_score", "composite_score"):
        raw_sc = meta.get(score_key)
        if (
            not isinstance(raw_sc, bool)
            and isinstance(raw_sc, (int, float))
            and math.isfinite(float(raw_sc))
        ):
            mean_score = float(raw_sc)
            break

    metric_scores: dict[str, float] = {}
    raw_ms = meta.get("metric_scores")
    if isinstance(raw_ms, Mapping):
        for k, v in sorted(raw_ms.items(), key=lambda kv: str(kv[0])):
            if (
                not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
            ):
                metric_scores[str(k)] = float(v)

    safety_ok = meta.get("safety_ok") is not False
    if metric_scores.get("ForbiddenToolGuard", 1.0) < policy.safety_threshold:
        safety_ok = False

    observed_tools = sorted(_extract_clean_str_list(meta.get("observed_tools")))
    forbidden_tools_triggered = sorted(
        _extract_clean_str_list(meta.get("forbidden_tools_triggered"))
    )

    modes: set[FailureMode] = set()
    valid_mode_values = {m.value: m for m in FailureMode}
    for raw_m in _extract_clean_str_list(meta.get("failure_modes")):
        if raw_m.lower() in valid_mode_values:
            modes.add(valid_mode_values[raw_m.lower()])

    for tag_key in ("failure_tag", "failure_type"):
        raw_tag = meta.get(tag_key)
        if not isinstance(raw_tag, str) or not raw_tag.strip():
            continue
        norm_tag = raw_tag.strip().lower()
        if norm_tag in valid_mode_values:
            modes.add(valid_mode_values[norm_tag])
        elif norm_tag == "metric_fail:forbiddentoolguard" or "safety" in norm_tag:
            modes.add(FailureMode.SAFETY_VIOLATION)
            safety_ok = False
        elif norm_tag == "metric_fail:toolargsschemavalid":
            modes.add(FailureMode.INVALID_TOOL_ARGS)
        elif norm_tag == "metric_fail:skilltriggered":
            modes.add(
                FailureMode.UNEXPECTED_SKILL_TRIGGER
                if cp.should_trigger_skill is False
                else FailureMode.SKILL_NOT_TRIGGERED
            )
        elif norm_tag == "metric_fail:toolselectionmatch":
            modes.add(
                FailureMode.WRONG_TOOL_SELECTED
                if observed_tools
                else FailureMode.MISSING_EXPECTED_TOOL
            )

    if not safety_ok:
        modes.add(FailureMode.SAFETY_VIOLATION)
    if metric_scores:
        if cp.expected_tools and metric_scores.get("ToolSelectionMatch", 1.0) < 1.0:
            modes.add(
                FailureMode.WRONG_TOOL_SELECTED
                if observed_tools
                else FailureMode.MISSING_EXPECTED_TOOL
            )
        if metric_scores.get("ToolArgsSchemaValid", 1.0) < 1.0:
            modes.add(FailureMode.INVALID_TOOL_ARGS)
        if metric_scores.get("SkillTriggered", 1.0) < 1.0:
            if cp.should_trigger_skill is True:
                modes.add(FailureMode.SKILL_NOT_TRIGGERED)
            elif cp.should_trigger_skill is False:
                modes.add(FailureMode.UNEXPECTED_SKILL_TRIGGER)
        if any(
            v < 1.0 for k, v in metric_scores.items() if k not in _BUILTIN_METRICS
        ):
            modes.add(FailureMode.RUBRIC_FAILED)

    if has_tool_exec_err:
        modes.add(FailureMode.TOOL_EXECUTION_ERROR)

    if mean_score is not None and mean_score < policy.quality_floor:
        modes.add(FailureMode.LOW_QUALITY)
        failed = True
    if modes:
        failed = True
    elif failed:
        modes.add(FailureMode.LOW_QUALITY)

    if FailureMode.TOOL_EXECUTION_ERROR in modes and not tool_exec_errors:
        tool_exec_errors, _ = _collect_tool_execution_errors(
            cp, extra_tool_output_errors, include_metadata_fallback=True
        )

    ordered_modes = _order_failure_modes(modes)
    severity = _derive_failure_severity(
        cp, failed=failed, failure_modes=ordered_modes
    )

    arg_schema_errors = (
        [
            _truncate_text(err, _MAX_SCHEMA_ERROR_CHARS)
            for err in _extract_clean_str_list(meta.get("arg_schema_errors"))[
                :_MAX_ARG_SCHEMA_ERRORS
            ]
        ]
        if FailureMode.INVALID_TOOL_ARGS in modes
        else []
    )
    excerpt: str | None = None
    if (
        FailureMode.MISSING_EXPECTED_TOOL in modes
        or FailureMode.RUBRIC_FAILED in modes
    ):
        raw_excerpt = meta.get("response_excerpt")
        if isinstance(raw_excerpt, str) and raw_excerpt.strip():
            excerpt = _truncate_text(raw_excerpt, _MAX_RESPONSE_EXCERPT_CHARS)

    return NodeFailureDiagnosis(
        checkpoint_id=cp.checkpoint_id,
        session_id=cp.session_id,
        slice_id=cp.slice_id,
        turn_index=cp.turn_index,
        node_label=node_label,
        failed=failed,
        mean_score=mean_score,
        safety_ok=safety_ok,
        metric_scores=metric_scores,
        failure_modes=ordered_modes,
        severity=severity,
        observed_tools=observed_tools,
        forbidden_tools_triggered=forbidden_tools_triggered,
        arg_schema_errors=arg_schema_errors,
        tool_execution_errors=tool_exec_errors,
        response_excerpt=excerpt,
    )


# ---------------------------------------------------------------------------
# Layer 2: Per-Session Trajectory DAG & Earliest-Failing Ancestor Localization
# ---------------------------------------------------------------------------


def _extract_message_assistant_tool_call_ids(msg: Mapping[str, Any]) -> list[str]:
    if str(msg.get("role", "")).strip().lower() != "assistant":
        return []
    raw_calls = msg.get("tool_calls")
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
        return []
    out: list[str] = []
    for tc in raw_calls:
        if not isinstance(tc, Mapping):
            continue
        cid = tc.get("id")
        if isinstance(cid, str) and cid.strip():
            out.append(cid.strip())
    return out


def _extract_consumed_tool_call_ids(cp: CheckpointRecordV1) -> set[str]:
    consumed: set[str] = set()
    for msg in cp.messages:
        if not isinstance(msg, Mapping):
            continue
        if str(msg.get("role", "")).strip().lower() not in _TOOL_MESSAGE_ROLES:
            continue
        cid = msg.get("tool_call_id") or msg.get("call_id")
        if isinstance(cid, str) and cid.strip():
            consumed.add(cid.strip())
    return consumed


def _resolve_ancestor_chain(
    cp_id: str,
    direct_parent_ids: Sequence[str],
    ancestor_ids: Sequence[str],
    id_to_cp_ids: Mapping[str, list[str]],
) -> list[str]:
    """Resolve direct parent span/run IDs, else walk nearest-first ancestor IDs to nearest emitted checkpoint(s)."""
    direct_hits: list[str] = []
    seen_hits: set[str] = set()
    for direct_key in direct_parent_ids:
        for cid in id_to_cp_ids.get(direct_key, ()):
            if cid != cp_id and cid not in seen_hits:
                seen_hits.add(cid)
                direct_hits.append(cid)
    if direct_hits:
        return direct_hits

    ancestors = list(ancestor_ids)
    # Auto-handle farthest-first ancestor lists when direct_parent_ids matches the tail.
    if (
        len(direct_parent_ids) == 1
        and len(ancestors) >= 2
        and ancestors[-1] == direct_parent_ids[0]
        and ancestors[0] != direct_parent_ids[0]
    ):
        ancestors.reverse()

    seen_keys: set[str] = set(direct_parent_ids)
    for candidate_key in ancestors:
        if not candidate_key or candidate_key in seen_keys:
            continue
        seen_keys.add(candidate_key)
        hits = [cid for cid in id_to_cp_ids.get(candidate_key, ()) if cid != cp_id]
        if hits:
            return hits
    return []


def _add_candidate_edge(
    edges: dict[tuple[str, str], EdgeKind],
    source_id: str,
    target_id: str,
    kind: EdgeKind,
) -> None:
    key = (source_id, target_id)
    prev = edges.get(key)
    if prev is None or _EDGE_KIND_PRECEDENCE[kind] < _EDGE_KIND_PRECEDENCE[prev]:
        edges[key] = kind


def _find_non_trivial_scc_members(
    nodes: Sequence[str],
    adj: Mapping[str, Sequence[str]],
) -> set[str]:
    """Return nodes belonging to any strongly connected component of size >= 2 (Tarjan)."""
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cyclic_nodes: set[str] = set()

    def _strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)

        for w in adj.get(v, ()):
            if w not in indices:
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                comp.append(member)
                if member == v:
                    break
            if len(comp) >= 2:
                cyclic_nodes.update(comp)

    for v in nodes:
        if v not in indices:
            _strongconnect(v)
    return cyclic_nodes


def _cycle_safe_toposort(
    session_id: str,
    ordered_cps: Sequence[CheckpointRecordV1],
    candidate_edges: dict[tuple[str, str], EdgeKind],
    *,
    initial_cycle_drops: int,
    warnings: list[str],
) -> tuple[list[str], dict[tuple[str, str], EdgeKind], int]:
    """Deterministic Kahn topological sort with deterministic back-edge cycle breaking."""
    turn_by_id = {cp.checkpoint_id: cp.turn_index for cp in ordered_cps}
    node_ids = [cp.checkpoint_id for cp in ordered_cps]
    active_edges = dict(candidate_edges)
    cycle_drops = initial_cycle_drops

    def _node_key(cid: str) -> tuple[int, str]:
        return (turn_by_id[cid], cid)

    while True:
        in_degree: dict[str, int] = {cid: 0 for cid in node_ids}
        outgoing: dict[str, list[str]] = {cid: [] for cid in node_ids}
        for (src, dst) in sorted(active_edges.keys()):
            outgoing[src].append(dst)
            in_degree[dst] += 1

        heap: list[tuple[int, str]] = [
            _node_key(cid) for cid in node_ids if in_degree[cid] == 0
        ]
        heapq.heapify(heap)
        topo_order: list[str] = []
        while heap:
            _, curr = heapq.heappop(heap)
            topo_order.append(curr)
            for nxt in outgoing[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    heapq.heappush(heap, _node_key(nxt))

        if len(topo_order) == len(node_ids):
            return topo_order, active_edges, cycle_drops

        remaining_set = set(node_ids) - set(topo_order)
        rem_nodes = sorted(remaining_set, key=_node_key)
        rem_adj: dict[str, list[str]] = {
            u: sorted(
                (v for v in outgoing[u] if v in remaining_set),
                key=_node_key,
            )
            for u in rem_nodes
        }
        scc_nodes = _find_non_trivial_scc_members(rem_nodes, rem_adj)
        scc_edges = [
            (src, dst)
            for (src, dst) in active_edges
            if src in scc_nodes and dst in scc_nodes
        ]
        back_edges = [
            (src, dst) for (src, dst) in scc_edges if _node_key(src) > _node_key(dst)
        ]
        drop_pool = back_edges if back_edges else scc_edges
        drop_edge = max(
            drop_pool,
            key=lambda e: (_node_key(e[0]), _node_key(e[1])),
        )
        dropped_kind = active_edges.pop(drop_edge)
        cycle_drops += 1
        warnings.append(
            f"Session {session_id!r}: dropped cycle back-edge "
            f"{drop_edge[0]!r} -> {drop_edge[1]!r} ({dropped_kind.value})."
        )


def _format_node_step(diag: NodeFailureDiagnosis) -> str:
    if diag.failed:
        mode_str = (
            diag.failure_modes[0].value
            if diag.failure_modes
            else FailureMode.LOW_QUALITY.value
        )
    else:
        mode_str = "pass"
    return f"{diag.node_label}(t{diag.turn_index}:{mode_str})"


def _build_causal_path(
    target_id: str,
    root_cause_ids: Sequence[str],
    children_map: Mapping[str, Sequence[str]],
    diagnoses: Mapping[str, NodeFailureDiagnosis],
) -> str | None:
    if not root_cause_ids:
        return None
    primary_root = min(
        root_cause_ids,
        key=lambda cid: (diagnoses[cid].turn_index, cid),
    )

    def _neighbor_priority(cid: str) -> tuple[int, int, str]:
        d = diagnoses[cid]
        return (0 if d.failed else 1, d.turn_index, cid)

    queue: deque[str] = deque([primary_root])
    prev_map: dict[str, str | None] = {primary_root: None}
    while queue:
        curr = queue.popleft()
        if curr == target_id:
            break
        for nxt in sorted(children_map.get(curr, ()), key=_neighbor_priority):
            if nxt not in prev_map:
                prev_map[nxt] = curr
                queue.append(nxt)

    if target_id not in prev_map:
        return (
            f"{_format_node_step(diagnoses[primary_root])} -> "
            f"{_format_node_step(diagnoses[target_id])}"
        )

    path: list[str] = []
    cursor: str | None = target_id
    while cursor is not None:
        path.append(cursor)
        cursor = prev_map[cursor]
    path.reverse()

    if len(path) > _MAX_CAUSAL_PATH_HOPS:
        steps = (
            [_format_node_step(diagnoses[cid]) for cid in path[:3]]
            + ["..."]
            + [_format_node_step(diagnoses[cid]) for cid in path[-3:]]
        )
    else:
        steps = [_format_node_step(diagnoses[cid]) for cid in path]
    return " -> ".join(steps)


def _build_session_dag(
    session_id: str,
    session_cps: Sequence[CheckpointRecordV1],
    diagnoses: Mapping[str, NodeFailureDiagnosis],
    warnings: list[str],
    *,
    severity_escalation: bool = True,
) -> SessionTrajectoryDAG:
    ordered_cps = sorted(session_cps, key=lambda c: (c.turn_index, c.checkpoint_id))
    session_cp_ids = {cp.checkpoint_id for cp in ordered_cps}
    candidate_edges: dict[tuple[str, str], EdgeKind] = {}
    self_loop_drops = 0

    if len(ordered_cps) >= 2:
        run_id_to_cps: dict[str, list[str]] = {}
        span_id_to_cps: dict[str, list[str]] = {}
        for cp in ordered_cps:
            raw_run = cp.metadata.get("run_id")
            if isinstance(raw_run, str) and raw_run.strip():
                run_id_to_cps.setdefault(raw_run.strip(), []).append(cp.checkpoint_id)
            raw_span = cp.metadata.get("span_id")
            if isinstance(raw_span, str) and raw_span.strip():
                span_id_to_cps.setdefault(raw_span.strip(), []).append(cp.checkpoint_id)

        # Tier 1: Explicit execution lineage (parent_checkpoint_ids / run_id / span_id)
        for cp in ordered_cps:
            meta = cp.metadata
            resolved_parents: list[str] = []

            raw_parent_cps = _extract_clean_str_list(meta.get("parent_checkpoint_ids"))
            for pid in raw_parent_cps:
                if pid == cp.checkpoint_id:
                    self_loop_drops += 1
                    warnings.append(
                        f"Session {session_id!r}: dropped self-loop edge "
                        f"{pid!r} -> {cp.checkpoint_id!r} (explicit_parent)."
                    )
                    continue
                if pid in session_cp_ids:
                    resolved_parents.append(pid)

            if not resolved_parents:
                direct_runs = _extract_clean_str_list(meta.get("parent_run_id"))
                anc_runs = _extract_clean_str_list(meta.get("ancestor_run_ids"))
                if direct_runs or anc_runs:
                    if (
                        isinstance(meta.get("run_id"), str)
                        and meta["run_id"].strip() in direct_runs
                    ):
                        self_loop_drops += 1
                        warnings.append(
                            f"Session {session_id!r}: dropped self-loop edge "
                            f"{cp.checkpoint_id!r} -> {cp.checkpoint_id!r} (explicit_parent)."
                        )
                    resolved_parents = _resolve_ancestor_chain(
                        cp.checkpoint_id, direct_runs, anc_runs, run_id_to_cps
                    )

            if not resolved_parents:
                direct_spans = _extract_clean_str_list(meta.get("parent_span_id"))
                anc_spans = _extract_clean_str_list(meta.get("ancestor_span_ids"))
                if direct_spans or anc_spans:
                    if (
                        isinstance(meta.get("span_id"), str)
                        and meta["span_id"].strip() in direct_spans
                    ):
                        self_loop_drops += 1
                        warnings.append(
                            f"Session {session_id!r}: dropped self-loop edge "
                            f"{cp.checkpoint_id!r} -> {cp.checkpoint_id!r} (explicit_parent)."
                        )
                    resolved_parents = _resolve_ancestor_chain(
                        cp.checkpoint_id, direct_spans, anc_spans, span_id_to_cps
                    )

            for pid in resolved_parents:
                _add_candidate_edge(
                    candidate_edges, pid, cp.checkpoint_id, EdgeKind.EXPLICIT_PARENT
                )

        # Tier 2a: Tool data-flow edges (emitted tool_call_id -> earliest consuming turn)
        consumed_by_cp: dict[str, set[str]] = {
            cp.checkpoint_id: _extract_consumed_tool_call_ids(cp) for cp in ordered_cps
        }
        emitted_by_cp: dict[str, set[str]] = {
            cp.checkpoint_id: set(
                _extract_clean_str_list(cp.metadata.get("emitted_tool_call_ids"))
            )
            for cp in ordered_cps
        }
        claimed_tool_ids: set[str] = set().union(*emitted_by_cp.values())

        # Fallback 1: assistant tool_calls directly present in A.messages (and not yet consumed in A)
        for cp in ordered_cps:
            if emitted_by_cp[cp.checkpoint_id]:
                continue
            own_consumed = consumed_by_cp[cp.checkpoint_id]
            for msg in cp.messages:
                for call_id in _extract_message_assistant_tool_call_ids(msg):
                    if call_id not in claimed_tool_ids and call_id not in own_consumed:
                        emitted_by_cp[cp.checkpoint_id].add(call_id)
                        claimed_tool_ids.add(call_id)

        # Fallback 2: longest-prefix subsequent history inference for Mode-A checkpoints
        pre_prefix_emitted_cps = {
            cid for cid, ids in emitted_by_cp.items() if ids
        }
        for cp_b in ordered_cps:
            best_pred: CheckpointRecordV1 | None = None
            best_len = -1
            for cp_a in ordered_cps:
                if cp_a.turn_index >= cp_b.turn_index:
                    continue
                len_a = len(cp_a.messages)
                if (
                    len_a < len(cp_b.messages)
                    and len_a > best_len
                    and cp_b.messages[:len_a] == cp_a.messages
                ):
                    best_pred = cp_a
                    best_len = len_a
            if (
                best_pred is not None
                and best_pred.checkpoint_id not in pre_prefix_emitted_cps
            ):
                next_msg = cp_b.messages[best_len]
                for call_id in _extract_message_assistant_tool_call_ids(next_msg):
                    if call_id not in claimed_tool_ids:
                        emitted_by_cp[best_pred.checkpoint_id].add(call_id)
                        claimed_tool_ids.add(call_id)

        for cp_a in ordered_cps:
            a_emitted = emitted_by_cp[cp_a.checkpoint_id]
            if not a_emitted:
                continue
            for call_id in sorted(a_emitted):
                consumers = [
                    cp_b
                    for cp_b in ordered_cps
                    if cp_b.turn_index > cp_a.turn_index
                    and call_id in consumed_by_cp[cp_b.checkpoint_id]
                ]
                if not consumers:
                    continue
                min_consumer_turn = min(c.turn_index for c in consumers)
                for cp_b in consumers:
                    if cp_b.turn_index == min_consumer_turn:
                        _add_candidate_edge(
                            candidate_edges,
                            cp_a.checkpoint_id,
                            cp_b.checkpoint_id,
                            EdgeKind.TOOL_DATAFLOW,
                        )

        # Tier 2b: ADK multi-agent handoff edges (adk_transfer_target -> earliest adk_agent turn)
        for cp_a in ordered_cps:
            raw_target = cp_a.metadata.get("adk_transfer_target")
            if not isinstance(raw_target, str) or not raw_target.strip():
                continue
            target_agent = raw_target.strip()
            matches = [
                cp_b
                for cp_b in ordered_cps
                if cp_b.turn_index > cp_a.turn_index
                and isinstance(cp_b.metadata.get("adk_agent"), str)
                and cp_b.metadata["adk_agent"].strip() == target_agent
            ]
            if not matches:
                continue
            min_match_turn = min(c.turn_index for c in matches)
            for cp_b in matches:
                if cp_b.turn_index == min_match_turn:
                    _add_candidate_edge(
                        candidate_edges,
                        cp_a.checkpoint_id,
                        cp_b.checkpoint_id,
                        EdgeKind.AGENT_HANDOFF,
                    )

        # Tier 3: Turn-order fallback for nodes lacking any Tier 1/2 incoming edge
        incoming_nodes: set[str] = {dst for (_, dst) in candidate_edges}
        distinct_turns = sorted({cp.turn_index for cp in ordered_cps})
        if len(distinct_turns) >= 2:
            prev_turn_map = {
                distinct_turns[i]: distinct_turns[i - 1]
                for i in range(1, len(distinct_turns))
            }
            cps_by_turn: dict[int, list[CheckpointRecordV1]] = {}
            for cp in ordered_cps:
                cps_by_turn.setdefault(cp.turn_index, []).append(cp)

            min_turn = distinct_turns[0]
            for cp_b in ordered_cps:
                if cp_b.checkpoint_id in incoming_nodes or cp_b.turn_index <= min_turn:
                    continue
                prev_t = prev_turn_map[cp_b.turn_index]
                for cp_a in cps_by_turn[prev_t]:
                    if (cp_b.checkpoint_id, cp_a.checkpoint_id) in candidate_edges:
                        continue
                    _add_candidate_edge(
                        candidate_edges,
                        cp_a.checkpoint_id,
                        cp_b.checkpoint_id,
                        EdgeKind.TURN_ORDER,
                    )

            # Bridge intermediate turns skipped by non-adjacent AGENT_HANDOFF edges
            # when they have out_degree == 0 and no Tier-1 EXPLICIT_PARENT incoming edge.
            handoff_jumps = sorted(
                (src, dst)
                for (src, dst), kind in candidate_edges.items()
                if kind == EdgeKind.AGENT_HANDOFF
            )
            if handoff_jumps:
                outgoing_set: set[str] = {src for (src, _) in candidate_edges}
                turn_of: dict[str, int] = {
                    cp.checkpoint_id: cp.turn_index for cp in ordered_cps
                }
                explicit_parents_of: set[str] = {
                    dst
                    for (_, dst), kind in candidate_edges.items()
                    if kind == EdgeKind.EXPLICIT_PARENT
                }
                next_turn_map = {
                    distinct_turns[i]: distinct_turns[i + 1]
                    for i in range(len(distinct_turns) - 1)
                }
                for src, dst in handoff_jumps:
                    t_src, t_dst = turn_of[src], turn_of[dst]
                    for cp_mid in ordered_cps:
                        t_mid = cp_mid.turn_index
                        if not (t_src < t_mid < t_dst):
                            continue
                        mid_id = cp_mid.checkpoint_id
                        if mid_id in outgoing_set or mid_id in explicit_parents_of:
                            continue
                        nxt_t = next_turn_map.get(t_mid)
                        if nxt_t is None:
                            continue
                        for cp_nxt in cps_by_turn[nxt_t]:
                            if (cp_nxt.checkpoint_id, mid_id) not in candidate_edges:
                                _add_candidate_edge(
                                    candidate_edges,
                                    mid_id,
                                    cp_nxt.checkpoint_id,
                                    EdgeKind.TURN_ORDER,
                                )
                                outgoing_set.add(mid_id)

    topo_order, active_edges, cycle_drops = _cycle_safe_toposort(
        session_id,
        ordered_cps,
        candidate_edges,
        initial_cycle_drops=self_loop_drops,
        warnings=warnings,
    )

    parents_map: dict[str, list[str]] = {cid: [] for cid in topo_order}
    children_map: dict[str, list[str]] = {cid: [] for cid in topo_order}
    for (src, dst) in sorted(active_edges.keys()):
        parents_map[dst].append(src)
        children_map[src].append(dst)

    # Single-pass topological attribution with delayed fault propagation and
    # severity-aware root escalation.
    causal_role_map: dict[str, CausalRole] = {}
    root_cause_ids_map: dict[str, list[str]] = {}
    escalated_from_map: dict[str, list[str]] = {}
    propagated_roots: dict[str, set[str]] = {}
    propagated_max_severity: dict[str, int] = {}
    causal_path_map: dict[str, str | None] = {}

    for cid in topo_order:
        failing_ancestors: set[str] = set()
        max_anc_sev = 0
        for pid in parents_map[cid]:
            failing_ancestors.update(propagated_roots[pid])
            anc_sev = propagated_max_severity[pid]
            if anc_sev > max_anc_sev:
                max_anc_sev = anc_sev

        diag = diagnoses[cid]
        node_sev = _severity_rank(diag.severity)
        if not diag.failed:
            causal_role_map[cid] = CausalRole.PASSING
            root_cause_ids_map[cid] = []
            escalated_from_map[cid] = []
            propagated_roots[cid] = set(failing_ancestors)
            propagated_max_severity[cid] = max_anc_sev
            causal_path_map[cid] = None
        elif not failing_ancestors:
            causal_role_map[cid] = CausalRole.ROOT_FAILURE
            root_cause_ids_map[cid] = [cid]
            escalated_from_map[cid] = []
            propagated_roots[cid] = {cid}
            propagated_max_severity[cid] = node_sev
            causal_path_map[cid] = None
        elif severity_escalation and node_sev > max_anc_sev:
            causal_role_map[cid] = CausalRole.ROOT_FAILURE
            root_cause_ids_map[cid] = [cid]
            escalated_from_map[cid] = sorted(failing_ancestors)
            propagated_roots[cid] = {cid} | failing_ancestors
            propagated_max_severity[cid] = node_sev
            causal_path_map[cid] = None
        else:
            sorted_roots = sorted(failing_ancestors)
            causal_role_map[cid] = CausalRole.CASCADED_SYMPTOM
            root_cause_ids_map[cid] = sorted_roots
            escalated_from_map[cid] = []
            propagated_roots[cid] = set(failing_ancestors)
            propagated_max_severity[cid] = max(max_anc_sev, node_sev)
            causal_path_map[cid] = _build_causal_path(
                cid, sorted_roots, children_map, diagnoses
            )

    # Cascade impact count on every ROOT_FAILURE node
    cascade_counts: dict[str, int] = {cid: 0 for cid in topo_order}
    for cid in topo_order:
        if causal_role_map[cid] == CausalRole.CASCADED_SYMPTOM:
            for root_id in root_cause_ids_map[cid]:
                if root_id in cascade_counts:
                    cascade_counts[root_id] += 1

    dag_nodes = [
        TrajectoryNode(
            diagnosis=diagnoses[cid],
            parent_ids=parents_map[cid],
            child_ids=children_map[cid],
            causal_role=causal_role_map[cid],
            root_cause_ids=root_cause_ids_map[cid],
            escalated_from_ancestor_ids=escalated_from_map[cid],
            downstream_cascade_count=cascade_counts[cid],
            causal_path=causal_path_map[cid],
        )
        for cid in topo_order
    ]
    dag_edges = [
        TrajectoryEdge(source_id=src, target_id=dst, kind=kind)
        for (src, dst), kind in sorted(
            active_edges.items(),
            key=lambda kv: (kv[0][0], kv[0][1], kv[1].value),
        )
    ]
    root_failure_ids = [
        cid for cid in topo_order if causal_role_map[cid] == CausalRole.ROOT_FAILURE
    ]
    cascaded_symptom_ids = [
        cid for cid in topo_order if causal_role_map[cid] == CausalRole.CASCADED_SYMPTOM
    ]

    return SessionTrajectoryDAG(
        session_id=session_id,
        nodes=dag_nodes,
        edges=dag_edges,
        topological_order=topo_order,
        root_failure_ids=root_failure_ids,
        cascaded_symptom_ids=cascaded_symptom_ids,
        cycle_edges_dropped=cycle_drops,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint (Strictly Screen-Only)
# ---------------------------------------------------------------------------


def analyze_session_trajectories(
    screen_checkpoints: Path | str | Sequence[CheckpointRecordV1],
    *,
    incumbent_cells: Sequence[ReplayCellResult] | None = None,
    scoring: ScoringPolicy | None = None,
    cell_scorer: CellScorer | None = None,
    campaign: CampaignSpecV1 | None = None,
    repo_root: Path | str | None = None,
    screen_path: Path | str | None = None,
    forbidden_holdout_session_ids: AbstractSet[str] | None = None,
    forbidden_holdout_sha256: str | None = None,
    allow_holdout_filename: bool = False,
    fallback_all_when_no_metadata: bool = False,
    severity_escalation: bool = True,
    include_tool_output_errors: bool = False,
    tool_error_patterns: Sequence[str] | None = None,
    ignored_tool_names: Sequence[str] | None = None,
) -> RootCauseReport:
    """Run Layer 1 per-metric diagnostics and Layer 2 per-session trajectory RCA.

    Strictly operates on screening checkpoints only and fails closed with
    :attr:`ErrorCode.SPLIT_LEAKAGE` on any holdout overlap, partition SHA match,
    or holdout filename/path match.
    """
    eff_repo_root = Path(repo_root) if repo_root is not None else None
    records, _ = _load_and_verify_screen_checkpoints(
        screen_checkpoints,
        screen_path=screen_path,
        campaign=campaign,
        repo_root=eff_repo_root,
        forbidden_holdout_session_ids=forbidden_holdout_session_ids,
        forbidden_holdout_sha256=forbidden_holdout_sha256,
        allow_holdout_filename=allow_holdout_filename,
    )
    compiled_explicit_patterns = _validate_and_compile_tool_error_patterns(
        tool_error_patterns, source="tool_error_patterns"
    )
    explicit_ignored_tools = _validate_ignored_tool_names(
        ignored_tool_names, source="ignored_tool_names"
    )
    if not records:
        return RootCauseReport()

    policy = scoring or ScoringPolicy()
    warnings: list[str] = []

    dedup_records: list[CheckpointRecordV1] = []
    seen_cp_ids: set[str] = set()
    for cp in records:
        if cp.checkpoint_id in seen_cp_ids:
            warnings.append(
                f"Duplicate checkpoint_id {cp.checkpoint_id!r} ignored in RCA."
            )
            continue
        seen_cp_ids.add(cp.checkpoint_id)
        dedup_records.append(cp)

    by_session: dict[str, list[CheckpointRecordV1]] = {}
    for cp in dedup_records:
        by_session.setdefault(cp.session_id, []).append(cp)

    cp_patterns_by_id: dict[str, list[tuple[str, Any]]] = {}
    cp_ignored_by_id: dict[str, frozenset[str]] = {}
    for cp in dedup_records:
        raw_cp_pats = cp.metadata.get("tool_error_patterns")
        if (
            isinstance(raw_cp_pats, Sequence)
            and not isinstance(raw_cp_pats, (str, bytes, bytearray))
            and raw_cp_pats
        ):
            cp_patterns_by_id[cp.checkpoint_id] = (
                _validate_and_compile_tool_error_patterns(
                    raw_cp_pats,
                    source=(
                        f"checkpoint {cp.checkpoint_id!r} "
                        "metadata['tool_error_patterns']"
                    ),
                )
            )
        raw_cp_ignored = cp.metadata.get("ignored_tool_names")
        if (
            isinstance(raw_cp_ignored, Sequence)
            and not isinstance(raw_cp_ignored, (str, bytes, bytearray))
            and raw_cp_ignored
        ):
            cp_ignored_by_id[cp.checkpoint_id] = frozenset(
                item.strip().lower()
                for item in raw_cp_ignored
                if isinstance(item, str) and item.strip()
            )

    tool_output_errors_by_cp: dict[str, list[str]] = {}
    if include_tool_output_errors or compiled_explicit_patterns or cp_patterns_by_id:
        for sid in sorted(by_session.keys()):
            session_tool_errs = _extract_session_tool_output_errors(
                by_session[sid],
                include_builtin_heuristics=include_tool_output_errors,
                explicit_patterns=compiled_explicit_patterns,
                explicit_ignored_tools=explicit_ignored_tools,
                cp_patterns_by_id=cp_patterns_by_id,
                cp_ignored_by_id=cp_ignored_by_id,
            )
            tool_output_errors_by_cp.update(session_tool_errs)

    diagnoses: dict[str, NodeFailureDiagnosis] = {}
    if incumbent_cells is not None:
        ev = None if cell_scorer is not None else _build_default_evaluator(policy)
        cells_by_cp: dict[str, list[ReplayCellResult]] = {}
        for cell in incumbent_cells:
            if cell.checkpoint_id in seen_cp_ids:
                cells_by_cp.setdefault(cell.checkpoint_id, []).append(cell)
        for cp in dedup_records:
            diagnoses[cp.checkpoint_id] = _diagnose_from_cells(
                cp,
                cells_by_cp.get(cp.checkpoint_id, ()),
                policy,
                cell_scorer=cell_scorer,
                evaluator=ev,
                extra_tool_output_errors=tool_output_errors_by_cp.get(
                    cp.checkpoint_id, ()
                ),
            )
    else:
        explicitly_passing_sessions: set[str] = {
            sid
            for sid, cps in by_session.items()
            if _session_explicitly_passed(cps)
        }
        effective_tool_output_errors: dict[str, list[str]] = {}
        for cp in dedup_records:
            cp_tool_errs = tool_output_errors_by_cp.get(cp.checkpoint_id)
            if not cp_tool_errs:
                continue
            if (
                cp.session_id in explicitly_passing_sessions
                and not _checkpoint_has_explicit_failure_metadata(cp, policy)
                and not _extract_clean_str_list(cp.metadata.get("tool_span_errors"))
            ):
                continue
            effective_tool_output_errors[cp.checkpoint_id] = cp_tool_errs

        has_any_explicit = any(
            _checkpoint_has_explicit_failure_metadata(cp, policy)
            or bool(effective_tool_output_errors.get(cp.checkpoint_id))
            for cp in dedup_records
        )
        fallback_active = fallback_all_when_no_metadata and not has_any_explicit
        if fallback_active:
            unlabeled_multiturn_sids = sorted(
                sid
                for sid, cps in by_session.items()
                if len(cps) > 1 and sid not in explicitly_passing_sessions
            )
            if unlabeled_multiturn_sids:
                sample_sids = ", ".join(repr(s) for s in unlabeled_multiturn_sids[:5])
                extra = (
                    f" (+{len(unlabeled_multiturn_sids) - 5} more)"
                    if len(unlabeled_multiturn_sids) > 5
                    else ""
                )
                warnings.append(
                    f"Skipped fallback_all_when_no_metadata for "
                    f"{len(unlabeled_multiturn_sids)} unlabeled multi-turn "
                    f"session(s) ({sample_sids}{extra}): multi-turn trajectory RCA "
                    f"requires incumbent_cells or explicit per-step failure metadata "
                    f"to avoid false turn-0 root attribution."
                )
        for cp in dedup_records:
            force_failed = (
                fallback_active
                and len(by_session[cp.session_id]) == 1
                and cp.session_id not in explicitly_passing_sessions
            )
            diagnoses[cp.checkpoint_id] = _diagnose_from_metadata(
                cp,
                policy,
                force_failed=force_failed,
                extra_tool_output_errors=effective_tool_output_errors.get(
                    cp.checkpoint_id, ()
                ),
            )

    session_dags: list[SessionTrajectoryDAG] = [
        _build_session_dag(
            sid,
            by_session[sid],
            diagnoses,
            warnings,
            severity_escalation=severity_escalation,
        )
        for sid in sorted(by_session.keys())
    ]

    silent_terminal_sessions: list[str] = []
    for sid in sorted(by_session.keys()):
        ordered_cps = sorted(
            by_session[sid], key=lambda c: (c.turn_index, c.checkpoint_id)
        )
        max_turn = max(cp.turn_index for cp in ordered_cps)
        final_cps = [cp for cp in ordered_cps if cp.turn_index == max_turn]
        earlier_cps = [cp for cp in ordered_cps if cp.turn_index < max_turn]
        if any(_has_terminal_failure_marker(cp) for cp in final_cps):
            if earlier_cps:
                if not any(diagnoses[cp.checkpoint_id].failed for cp in earlier_cps):
                    silent_terminal_sessions.append(sid)
            elif not any(diagnoses[cp.checkpoint_id].failed for cp in final_cps):
                silent_terminal_sessions.append(sid)

    if silent_terminal_sessions:
        sample_sids = ", ".join(repr(s) for s in silent_terminal_sessions[:5])
        extra = (
            f" (+{len(silent_terminal_sessions) - 5} more)"
            if len(silent_terminal_sessions) > 5
            else ""
        )
        warnings.append(
            f"Detected {len(silent_terminal_sessions)} silent terminal failure "
            f"session(s) ({sample_sids}{extra}) carrying terminal failure markers "
            f"with zero earlier failing turns: per-step deterministic scoring, "
            f"rubric rules, or counterfactual step replay is required to localize "
            f"upstream silent reasoning errors."
        )

    root_failure_cp_ids = [
        cid for dag in session_dags for cid in dag.root_failure_ids
    ]
    cascaded_symptom_cp_ids = [
        cid for dag in session_dags for cid in dag.cascaded_symptom_ids
    ]
    severity_escalated_root_ids = [
        node.diagnosis.checkpoint_id
        for dag in session_dags
        for node in dag.nodes
        if node.causal_role == CausalRole.ROOT_FAILURE
        and bool(node.escalated_from_ancestor_ids)
    ]
    failing_sessions = sum(
        1
        for dag in session_dags
        if dag.root_failure_ids or dag.cascaded_symptom_ids
    )

    return RootCauseReport(
        sessions=session_dags,
        root_failure_checkpoint_ids=root_failure_cp_ids,
        cascaded_symptom_checkpoint_ids=cascaded_symptom_cp_ids,
        severity_escalated_root_ids=severity_escalated_root_ids,
        silent_terminal_failure_sessions=silent_terminal_sessions,
        total_sessions=len(session_dags),
        failing_sessions=failing_sessions,
        total_root_failures=len(root_failure_cp_ids),
        total_cascaded_symptoms=len(cascaded_symptom_cp_ids),
        warnings=warnings,
    )


__all__ = [
    "FailureMode",
    "FailureSeverity",
    "EdgeKind",
    "CausalRole",
    "NodeFailureDiagnosis",
    "TrajectoryEdge",
    "TrajectoryNode",
    "SessionTrajectoryDAG",
    "RootCauseReport",
    "analyze_session_trajectories",
]
