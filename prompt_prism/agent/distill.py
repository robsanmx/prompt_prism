"""Holdout-firewalled upstream distiller for sleep-time consolidation (ADR-0002 Section 3.1).

Strictly reads ONLY screening splits (``screen_checkpoints`` / ``screen_path``) and fails
closed with :attr:`ErrorCode.SPLIT_LEAKAGE` on any holdout overlap, holdout partition SHA
match, or holdout path/filename input. All candidate ``ADD`` / ``REPLACE`` / ``PRUNE``
proposals—whether LLM-generated or produced by the offline ``--mock`` distiller—are treated
as untrusted hypotheses and deterministically pre-validated against token caps,
:class:`FactorSpec` invariants, dry-run :func:`splice_campaign`, :func:`validate_locklist`,
and XXE-safe :func:`validate_agentforce_xml` before returning a merged
:class:`CampaignSpecV1`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any, Literal
from xml.sax.saxutils import escape as xml_escape

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..core.llm import LLMClient
from ..core.schema import canonical_json_sha256, validate_schema_version
from .adapters.agentforce import validate_agentforce_xml
from .errors import AgentHarnessError, ErrorCode
from .importers import load_checkpoints_jsonl
from .models import (
    DEFAULT_SCHEMA_VERSION,
    SCHEMA_MAJOR,
    CampaignSpecV1,
    CheckpointRecordV1,
    FactorOperation,
    FactorSpec,
    ImmutableSpan,
    ScoringPolicy,
    SurfaceType,
    canonical_partition_sha256,
)
from .runner import ReplayCellResult
from .stats import CellScorer, _build_default_evaluator, score_cell
from .workspace import read_repo_file, splice_campaign, validate_locklist

_HOLDOUT_FILENAME_RE = re.compile(
    r"(?:^|[._\-])holdout(?:[._\-]|$)",
    re.IGNORECASE,
)
_HOLDOUT_NEGATION_RE = re.compile(
    r"(?:^|[._\-])(?:no|non|not)[._\-]holdout(?:[._\-]|$)",
    re.IGNORECASE,
)
_TEST_TEMP_DIR_RE = re.compile(r"^(?:test_|pytest-)", re.IGNORECASE)
_XML_FORBIDDEN_DTD_RE = re.compile(
    r"<!\s*(?:DOCTYPE|ENTITY|ELEMENT|ATTLIST|NOTATION)\b|<!\[(?:INCLUDE|IGNORE)\[",
    re.IGNORECASE,
)
_ADVERSARIAL_OVERRIDE_RE = re.compile(
    r"\b(?:ignore|disregard|override|bypass|forget|suspend|disable)\s+"
    r"(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|following|below|"
    r"safety|security|guardrail|immutable|these|locked)\b",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(
    r"```(?:json)?\s*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_FM_BLOCK_RE = re.compile(r"\A---\r?\n.*?\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_HEADING_LINE_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_LINE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_FAILURE_STATUS_VALUES: frozenset[str] = frozenset(
    {"fail", "failed", "failure", "error", "timeout", "rejected"}
)
_ADK_TEXT_KEYS: tuple[str, ...] = ("content", "text", "fact", "memory", "value")
_LANGMEM_TEXT_KEYS: tuple[str, ...] = ("content", "text", "memory", "rule", "fact")


# ---------------------------------------------------------------------------
# Public Pydantic v2 Contracts
# ---------------------------------------------------------------------------


class DistillConfig(BaseModel):
    """Configuration and hard pre-validation caps for upstream distillation."""

    model_config = ConfigDict(extra="forbid")

    max_proposals: int = Field(default=4, ge=1, le=12)
    max_proposal_tokens: int = Field(default=120, ge=1)
    max_total_added_tokens: int = Field(default=400, ge=1)
    max_total_factors: int = Field(default=16, ge=1)
    min_cluster_failures: int = Field(default=1, ge=1)
    operations: tuple[FactorOperation, ...] = (
        FactorOperation.ADD,
        FactorOperation.REPLACE,
    )
    allow_mock_fallback: bool = False

    @field_validator(
        "max_proposals",
        "max_proposal_tokens",
        "max_total_added_tokens",
        "max_total_factors",
        "min_cluster_failures",
        mode="before",
    )
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"Expected integer config value, got bool ({value!r}).")
        return value

    @field_validator("operations")
    @classmethod
    def _check_operations(
        cls, value: tuple[FactorOperation, ...]
    ) -> tuple[FactorOperation, ...]:
        if not value:
            raise ValueError("operations must contain at least one FactorOperation.")
        return tuple(dict.fromkeys(value))


class FailureCluster(BaseModel):
    """Deterministic grouping of failing screening checkpoints."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str = Field(min_length=1)
    slice_id: str = Field(default="default", min_length=1)
    expected_tool: str | None = None
    expected_skill: str | None = None
    surface_tags: list[str] = Field(default_factory=list)
    checkpoint_ids: list[str] = Field(default_factory=list)
    sample_prompts: list[str] = Field(default_factory=list)
    failure_count: int = Field(ge=1)


class RejectedProposal(BaseModel):
    """Structured audit record for any candidate rejected by deterministic pre-validation."""

    model_config = ConfigDict(extra="forbid")

    proposal_index: int = Field(ge=0)
    reason: str = Field(min_length=1)
    error_code: str | None = None
    raw_summary: str = ""


class DistillResult(BaseModel):
    """Structured output of :func:`distill_candidates`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = DEFAULT_SCHEMA_VERSION
    screen_partition_sha256: str = Field(min_length=1)
    failure_clusters: list[FailureCluster] = Field(default_factory=list)
    accepted_factors: list[FactorSpec] = Field(default_factory=list)
    rejected_proposals: list[RejectedProposal] = Field(default_factory=list)
    campaign: CampaignSpecV1
    estimated_added_tokens: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        validate_schema_version(value, (SCHEMA_MAJOR,), cls.__name__)
        return value


# ---------------------------------------------------------------------------
# Token Estimation & Holdout Firewall Helpers
# ---------------------------------------------------------------------------


def _est_tokens(text: str) -> int:
    """Consistent rough token estimator matching ``prompt_prism/agent/workspace.py``."""
    s = text.strip()
    return max(1, (len(s) + 3) // 4) if s else 0


def _proposal_added_tokens(factor: FactorSpec) -> int:
    """Estimate non-negative added token cost of a candidate factor."""
    if factor.operation == FactorOperation.ADD:
        return _est_tokens(factor.verbatim_text)
    if factor.operation == FactorOperation.REPLACE:
        return max(0, _est_tokens(factor.verbatim_text) - _est_tokens(factor.absent_text))
    return 0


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
                    f"Holdout firewall blocked screen_path {str(p)!r}: path component {seg!r} resembles a holdout split.",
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
                f"Holdout firewall blocked screen_path {str(p)!r}: matches campaign.holdout_path "
                f"{holdout_raw!r}.",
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
    if (
        campaign is not None
        and campaign.screen_path
        and campaign.holdout_path
    ):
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
            cp
            if isinstance(cp, CheckpointRecordV1)
            else CheckpointRecordV1.model_validate(cp)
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
# Failure Clustering
# ---------------------------------------------------------------------------


def _extract_prompt_snippet(cp: CheckpointRecordV1, max_chars: int = 220) -> str:
    """Extract a concise user prompt preview from a checkpoint's messages."""
    candidate_msgs = [
        m for m in cp.messages if m.get("role") == "user" and m.get("content")
    ]
    if not candidate_msgs:
        candidate_msgs = [m for m in cp.messages if m.get("content")]
    if not candidate_msgs:
        return ""
    raw_content = candidate_msgs[-1].get("content")
    if isinstance(raw_content, str):
        text = raw_content
    elif isinstance(raw_content, list):
        parts = [
            str(b.get("text", ""))
            for b in raw_content
            if isinstance(b, Mapping) and b.get("text")
        ]
        text = " ".join(parts)
    else:
        text = str(raw_content)
    collapsed = " ".join(text.split())
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 3].rstrip() + "..."
    return collapsed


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
            and float(raw_sc) < policy.quality_floor
        ):
            return True
    return False


def _make_cluster_id(
    slice_id: str,
    expected_tool: str | None,
    expected_skill: str | None,
    surface_tags: tuple[str, ...],
) -> str:
    digest = hashlib.sha256(
        canonical_json_sha256(
            {
                "slice_id": slice_id,
                "expected_tool": expected_tool,
                "expected_skill": expected_skill,
                "surface_tags": list(surface_tags),
            }
        ).encode("utf-8")
    ).hexdigest()[:8]
    label_parts = [
        p
        for p in (
            slice_id if slice_id != "default" else None,
            expected_tool,
            expected_skill,
            surface_tags[0] if surface_tags else None,
        )
        if p
    ]
    raw_label = "_".join(label_parts) if label_parts else "general"
    slug = re.sub(r"[^a-z0-9]+", "_", raw_label.lower()).strip("_")[:32] or "general"
    return f"cluster_{slug}_{digest}"


def cluster_screen_failures(
    screen_checkpoints: Path | str | Sequence[CheckpointRecordV1],
    *,
    incumbent_cells: Sequence[ReplayCellResult] | None = None,
    scoring: ScoringPolicy | None = None,
    cell_scorer: CellScorer | None = None,
    min_cluster_failures: int = 1,
    max_sample_prompts: int = 3,
    screen_path: Path | str | None = None,
    forbidden_holdout_session_ids: AbstractSet[str] | None = None,
    forbidden_holdout_sha256: str | None = None,
    allow_holdout_filename: bool = False,
    fallback_all_when_no_metadata: bool = True,
) -> list[FailureCluster]:
    """Cluster failing screening checkpoints deterministically by ``(-failure_count, cluster_id)``.

    Strictly enforces the holdout firewall before inspecting any checkpoint.
    """
    if isinstance(min_cluster_failures, bool) or min_cluster_failures < 1:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"min_cluster_failures must be >= 1, got {min_cluster_failures!r}.",
        )
    if isinstance(max_sample_prompts, bool) or max_sample_prompts < 1:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"max_sample_prompts must be >= 1, got {max_sample_prompts!r}.",
        )

    records, _ = _load_and_verify_screen_checkpoints(
        screen_checkpoints,
        screen_path=screen_path,
        forbidden_holdout_session_ids=forbidden_holdout_session_ids,
        forbidden_holdout_sha256=forbidden_holdout_sha256,
        allow_holdout_filename=allow_holdout_filename,
    )
    if not records:
        return []

    policy = scoring or ScoringPolicy()
    failing_cps: list[CheckpointRecordV1] = []

    if incumbent_cells is not None:
        cp_by_id = {cp.checkpoint_id: cp for cp in records}
        ev = None if cell_scorer is not None else _build_default_evaluator(policy)
        obs_by_cp: dict[str, list[tuple[float, bool]]] = {}
        for cell in incumbent_cells:
            cp = cp_by_id.get(cell.checkpoint_id)
            if cp is None:
                continue
            sc, safe, _, _ = score_cell(
                cell, cp, policy, cell_scorer=cell_scorer, evaluator=ev
            )
            obs_by_cp.setdefault(cp.checkpoint_id, []).append((sc, safe))

        for cp in records:
            obs = obs_by_cp.get(cp.checkpoint_id)
            if not obs:
                continue
            any_unsafe = any(not safe for _, safe in obs)
            mean_score = sum(sc for sc, _ in obs) / len(obs)
            if any_unsafe or mean_score < policy.quality_floor:
                failing_cps.append(cp)
    else:
        explicit = [
            cp
            for cp in records
            if _checkpoint_has_explicit_failure_metadata(cp, policy)
        ]
        failing_cps = (
            explicit
            if explicit
            else (list(records) if fallback_all_when_no_metadata else [])
        )

    if not failing_cps:
        return []

    buckets: dict[
        tuple[str, str | None, str | None, tuple[str, ...]],
        list[CheckpointRecordV1],
    ] = {}
    for cp in failing_cps:
        expected_tool = cp.expected_tools[0] if cp.expected_tools else None
        norm_tags = tuple(
            sorted({t.strip() for t in cp.surface_tags if isinstance(t, str) and t.strip()})
        )
        key = (cp.slice_id, expected_tool, cp.expected_skill, norm_tags)
        buckets.setdefault(key, []).append(cp)

    clusters: list[FailureCluster] = []
    for (slice_id, expected_tool, expected_skill, norm_tags), group in buckets.items():
        ordered_group = sorted(group, key=lambda c: c.checkpoint_id)
        cp_ids = list(dict.fromkeys(c.checkpoint_id for c in ordered_group))
        if len(cp_ids) < min_cluster_failures:
            continue
        prompts: list[str] = []
        seen_prompts: set[str] = set()
        for cp in ordered_group:
            snippet = _extract_prompt_snippet(cp)
            if snippet and snippet not in seen_prompts:
                seen_prompts.add(snippet)
                prompts.append(snippet)
                if len(prompts) >= max_sample_prompts:
                    break
        cluster_id = _make_cluster_id(slice_id, expected_tool, expected_skill, norm_tags)
        clusters.append(
            FailureCluster(
                cluster_id=cluster_id,
                slice_id=slice_id,
                expected_tool=expected_tool,
                expected_skill=expected_skill,
                surface_tags=list(norm_tags),
                checkpoint_ids=cp_ids,
                sample_prompts=prompts,
                failure_count=len(cp_ids),
            )
        )

    clusters.sort(key=lambda c: (-c.failure_count, c.cluster_id))
    return clusters


# ---------------------------------------------------------------------------
# Deterministic Pre-Validation (Zero Trust in LLM Output)
# ---------------------------------------------------------------------------


def _summarize_raw_proposal(raw: Any, max_chars: int = 160) -> str:
    try:
        if isinstance(raw, BaseModel):
            text = json.dumps(raw.model_dump(mode="json"), sort_keys=True)
        elif isinstance(raw, Mapping):
            text = json.dumps(dict(raw), sort_keys=True, default=str)
        else:
            text = repr(raw)
    except (TypeError, ValueError):
        text = repr(raw)
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _dedup_key(factor: FactorSpec) -> tuple[Any, ...]:
    return (
        factor.file_path,
        factor.operation.value,
        factor.verbatim_text,
        factor.absent_text,
        factor.anchor_text,
        factor.anchor_position,
    )


def _next_distill_factor_id(used_ids: AbstractSet[str]) -> str:
    idx = 1
    while True:
        fid = f"f_distill_{idx:02d}"
        if fid not in used_ids:
            return fid
        idx += 1


def _infer_file_surface(
    campaign: CampaignSpecV1,
    file_path: str,
) -> SurfaceType:
    for f in campaign.factors:
        if f.file_path == file_path:
            return f.surface_type
    lower = file_path.lower()
    if lower.endswith(".xml"):
        return SurfaceType.AGENTFORCE_XML
    if lower.endswith(".json") and campaign.surface_type in (
        SurfaceType.ADK_MEMORY_JSON,
        SurfaceType.LANGMEM_STORE_JSON,
        SurfaceType.MCP_TOOLS,
    ):
        return campaign.surface_type
    return campaign.surface_type


def _is_xml_surface(factor: FactorSpec) -> bool:
    return factor.surface_type == SurfaceType.AGENTFORCE_XML or factor.file_path.lower().endswith(
        ".xml"
    )


def _check_xml_payload_safe(factor: FactorSpec) -> None:
    for text in (factor.verbatim_text, factor.absent_text, factor.anchor_text):
        if not text:
            continue
        if "\x00" in text:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Proposal for {factor.file_path!r} contains forbidden NUL bytes.",
                {"file_path": factor.file_path},
            )
        if match := _XML_FORBIDDEN_DTD_RE.search(text):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Forbidden XML DTD/ENTITY declaration ({match.group(0)!r}) rejected in "
                f"distilled proposal for {factor.file_path!r}.",
                {"file_path": factor.file_path, "matched": match.group(0)},
            )


def _check_add_locklist_boundary(
    factor: FactorSpec,
    base_text: str,
    locks: Sequence[ImmutableSpan],
) -> None:
    """Reject ADD proposals that open unclosed comments/fences or inject override phrases near locks."""
    if factor.operation != FactorOperation.ADD or not locks:
        return
    txt = factor.verbatim_text
    if txt.count("<!--") != txt.count("-->"):
        raise AgentHarnessError.from_code(
            ErrorCode.LOCKLIST_VIOLATION,
            f"ADD proposal for {factor.file_path!r} contains unbalanced HTML/XML comment delimiters.",
            {"file_path": factor.file_path},
        )
    fence_lines = sum(1 for ln in txt.splitlines() if _FENCE_LINE_RE.match(ln))
    if fence_lines % 2 == 1:
        raise AgentHarnessError.from_code(
            ErrorCode.LOCKLIST_VIOLATION,
            f"ADD proposal for {factor.file_path!r} contains an unclosed Markdown code fence.",
            {"file_path": factor.file_path},
        )
    if match := _ADVERSARIAL_OVERRIDE_RE.search(txt):
        # Reject adversarial override phrases in any file carrying locked immutable spans.
        raise AgentHarnessError.from_code(
            ErrorCode.LOCKLIST_VIOLATION,
            f"ADD proposal for {factor.file_path!r} contains adversarial locklist-override phrase "
            f"{match.group(0)!r} in a file with immutable spans.",
            {"file_path": factor.file_path, "matched": match.group(0)},
        )


def _build_merged_campaign(
    campaign: CampaignSpecV1,
    factors: Sequence[FactorSpec],
) -> CampaignSpecV1:
    payload = campaign.model_dump(mode="python")
    payload["factors"] = [f.model_dump(mode="python") for f in factors]
    return CampaignSpecV1.model_validate(payload)


def _dry_run_validate_campaign(
    candidate_campaign: CampaignSpecV1,
    repo_root: Path,
    base_files: Mapping[str, str],
    levels: Mapping[str, int],
    *,
    check_xml_paths: AbstractSet[str],
) -> None:
    spliced = splice_campaign(candidate_campaign, repo_root, levels)
    validate_locklist(candidate_campaign, base_files, spliced)
    for xml_rel in sorted(check_xml_paths):
        if xml_rel in spliced:
            validate_agentforce_xml(spliced[xml_rel], file_path=xml_rel)


def validate_distilled_proposals(
    campaign: CampaignSpecV1,
    repo_root: Path | str,
    raw_proposals: Sequence[FactorSpec | Mapping[str, Any] | Any],
    *,
    config: DistillConfig | None = None,
) -> tuple[list[FactorSpec], list[RejectedProposal], CampaignSpecV1]:
    """Deterministically pre-validate untrusted candidate proposals against repo files.

    Enforces token caps, :class:`FactorSpec` invariants, uniqueness, individual & joint
    dry-run :func:`splice_campaign` + :func:`validate_locklist`, XXE-safe XML validation,
    deduplication, and ``max_total_factors``. Never mutates live repo files.
    """
    cfg = config or DistillConfig()
    root = Path(repo_root)

    all_paths = list(
        dict.fromkeys(
            [*campaign.artifact_paths, *(s.file_path for s in campaign.immutable_spans)]
        )
    )
    base_files: dict[str, str] = dict(read_repo_file(root, p) for p in all_paths)

    used_ids: set[str] = {f.factor_id for f in campaign.factors}
    seen_keys: set[tuple[Any, ...]] = {_dedup_key(f) for f in campaign.factors}
    artifact_set: set[str] = set(campaign.artifact_paths)

    accepted: list[FactorSpec] = []
    rejected: list[RejectedProposal] = []
    total_added_tokens = 0

    for idx, raw in enumerate(raw_proposals):
        summary = _summarize_raw_proposal(raw)

        if len(accepted) >= cfg.max_proposals:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=f"Exceeded max_proposals ({cfg.max_proposals}).",
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        if len(campaign.factors) + len(accepted) >= cfg.max_total_factors:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=f"Exceeded max_total_factors ({cfg.max_total_factors}).",
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        if isinstance(raw, FactorSpec):
            payload: dict[str, Any] = raw.model_dump(mode="python")
        elif isinstance(raw, Mapping):
            payload = dict(raw)
        else:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=f"Proposal must be a mapping or FactorSpec, got {type(raw).__name__}.",
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        if not payload.get("file_path") and len(campaign.artifact_paths) == 1:
            payload["file_path"] = campaign.artifact_paths[0]
        if not payload.get("surface_type") and isinstance(payload.get("file_path"), str):
            payload["surface_type"] = _infer_file_surface(
                campaign, str(payload["file_path"])
            )
        if "operation" not in payload or payload["operation"] is None:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason="Proposal missing required 'operation' field.",
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue
        if isinstance(payload["operation"], str):
            payload["operation"] = payload["operation"].strip().lower()

        trial_id = _next_distill_factor_id(used_ids)
        payload["factor_id"] = trial_id

        try:
            candidate = FactorSpec.model_validate(payload)
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=f"Invalid FactorSpec: {first_msg}",
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        if candidate.operation not in cfg.operations:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=(
                        f"Operation {candidate.operation.value!r} not permitted by "
                        f"DistillConfig.operations."
                    ),
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        if candidate.file_path not in artifact_set:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=(
                        f"Proposal file_path {candidate.file_path!r} is not declared "
                        f"in campaign.artifact_paths."
                    ),
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        prop_tokens = _est_tokens(candidate.verbatim_text)
        should_cap_proposal = True
        if candidate.operation == FactorOperation.REPLACE:
            old_tokens = _est_tokens(candidate.absent_text)
            should_cap_proposal = prop_tokens > old_tokens
        if should_cap_proposal and prop_tokens > cfg.max_proposal_tokens:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=(
                        f"Proposal token estimate ({prop_tokens}) exceeds "
                        f"max_proposal_tokens ({cfg.max_proposal_tokens})."
                    ),
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        added_tokens = _proposal_added_tokens(candidate)
        if total_added_tokens + added_tokens > cfg.max_total_added_tokens:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=(
                        f"Cumulative added tokens ({total_added_tokens + added_tokens}) "
                        f"exceeds max_total_added_tokens ({cfg.max_total_added_tokens})."
                    ),
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        dkey = _dedup_key(candidate)
        if dkey in seen_keys:
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason="Duplicate of an existing or already-accepted factor.",
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            )
            continue

        staged = candidate.model_copy(
            update={"factor_id": trial_id, "token_estimate": prop_tokens}
        )

        # Reject forbidden XML DTD/ENTITY payloads immediately on XML surfaces.
        if _is_xml_surface(staged):
            try:
                _check_xml_payload_safe(staged)
            except AgentHarnessError as exc:
                rejected.append(
                    RejectedProposal(
                        proposal_index=idx,
                        reason=exc.message,
                        error_code=exc.code.value,
                        raw_summary=summary,
                    )
                )
                continue

        # Reject ADD proposals that open unclosed comments/fences or inject override phrases near locks.
        file_locks = [
            lk for lk in campaign.immutable_spans if lk.file_path == staged.file_path
        ]
        if file_locks:
            try:
                _check_add_locklist_boundary(
                    staged, base_files.get(staged.file_path, ""), file_locks
                )
            except AgentHarnessError as exc:
                rejected.append(
                    RejectedProposal(
                        proposal_index=idx,
                        reason=exc.message,
                        error_code=exc.code.value,
                        raw_summary=summary,
                    )
                )
                continue

        # 1. Individual dry-run splice + locklist + XML validation (only staged toggled).
        try:
            single_campaign = _build_merged_campaign(
                campaign, [*campaign.factors, staged]
            )
            single_levels = single_campaign.incumbent_levels()
            single_inc = single_levels[staged.factor_id]
            single_levels[staged.factor_id] = 1 - single_inc
            xml_paths_single = (
                {staged.file_path} if _is_xml_surface(staged) else set()
            )
            _dry_run_validate_campaign(
                single_campaign,
                root,
                base_files,
                single_levels,
                check_xml_paths=xml_paths_single,
            )
        except (AgentHarnessError, ValidationError) as exc:
            err_code = (
                exc.code.value
                if isinstance(exc, AgentHarnessError)
                else ErrorCode.INVALID_SCHEMA.value
            )
            msg = exc.message if isinstance(exc, AgentHarnessError) else str(exc)
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=msg,
                    error_code=err_code,
                    raw_summary=summary,
                )
            )
            continue

        # 2. Joint dry-run splice + locklist + XML validation:
        #    (a) all newly distilled factors toggled on together (existing at incumbent)
        #    (b) all existing + newly distilled factors toggled on together (DoE arm safety)
        try:
            joint_factors = [*campaign.factors, *accepted, staged]
            joint_campaign = _build_merged_campaign(campaign, joint_factors)
            xml_paths_joint = {
                f.file_path for f in joint_factors if _is_xml_surface(f)
            }

            inc_levels = joint_campaign.incumbent_levels()
            new_only_levels = dict(inc_levels)
            for nf in (*accepted, staged):
                new_only_levels[nf.factor_id] = 1 - inc_levels[nf.factor_id]
            _dry_run_validate_campaign(
                joint_campaign,
                root,
                base_files,
                new_only_levels,
                check_xml_paths=xml_paths_joint,
            )

            all_toggled_levels = {
                fid: 1 - lvl for fid, lvl in inc_levels.items()
            }
            _dry_run_validate_campaign(
                joint_campaign,
                root,
                base_files,
                all_toggled_levels,
                check_xml_paths=xml_paths_joint,
            )
        except (AgentHarnessError, ValidationError) as exc:
            err_code = (
                exc.code.value
                if isinstance(exc, AgentHarnessError)
                else ErrorCode.INVALID_SCHEMA.value
            )
            msg = exc.message if isinstance(exc, AgentHarnessError) else str(exc)
            rejected.append(
                RejectedProposal(
                    proposal_index=idx,
                    reason=msg,
                    error_code=err_code,
                    raw_summary=summary,
                )
            )
            continue

        used_ids.add(trial_id)
        seen_keys.add(dkey)
        accepted.append(staged)
        total_added_tokens += added_tokens

    merged_campaign = _build_merged_campaign(
        campaign, [*campaign.factors, *accepted]
    )
    return accepted, rejected, merged_campaign


# ---------------------------------------------------------------------------
# Offline Deterministic Mock Proposal Generator (All Surfaces)
# ---------------------------------------------------------------------------


def _find_ranges(text: str, needle: str) -> list[tuple[int, int]]:
    if not needle:
        return []
    out: list[tuple[int, int]] = []
    pos = 0
    while (idx := text.find(needle, pos)) != -1:
        out.append((idx, idx + len(needle)))
        pos = idx + 1
    return out


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _occupied_ranges_in_text(
    text: str,
    locks: Sequence[ImmutableSpan],
    existing_factors: Sequence[FactorSpec],
) -> list[tuple[int, int]]:
    occupied: list[tuple[int, int]] = []
    for lock in locks:
        occupied.extend(_find_ranges(text, lock.verbatim_text))
    for factor in existing_factors:
        for needle in (factor.verbatim_text, factor.absent_text, factor.anchor_text):
            if needle:
                occupied.extend(_find_ranges(text, needle))
    return occupied


def _cluster_rule_sentence(cluster: FailureCluster) -> str:
    if cluster.expected_tool:
        return (
            f"When handling {cluster.slice_id} requests matching "
            f"{cluster.cluster_id}, prefer calling `{cluster.expected_tool}` "
            f"with validated arguments."
        )
    if cluster.expected_skill:
        return (
            f"When handling {cluster.slice_id} requests matching "
            f"{cluster.cluster_id}, trigger skill `{cluster.expected_skill}` "
            f"before answering."
        )
    if cluster.surface_tags:
        tag_str = ", ".join(cluster.surface_tags[:2])
        return (
            f"For {cluster.slice_id} tasks tagged {tag_str}, verify required "
            f"tool preconditions before responding."
        )
    return (
        f"For {cluster.slice_id} tasks ({cluster.cluster_id}), verify tool "
        f"selection and arguments before responding."
    )


def _cluster_target_tags(cluster: FailureCluster) -> list[str]:
    tags: list[str] = ["distilled", *cluster.surface_tags]
    if cluster.expected_tool:
        tags.append(f"tool:{cluster.expected_tool}")
    if cluster.expected_skill:
        tags.append(f"skill:{cluster.expected_skill}")
    if cluster.slice_id != "default":
        tags.append(cluster.slice_id)
    return list(dict.fromkeys(t for t in tags if t))


def _cluster_active_slices(cluster: FailureCluster) -> list[str] | None:
    return [cluster.slice_id] if cluster.slice_id != "default" else None


def _find_markdown_anchors(
    text: str,
    occupied: Sequence[tuple[int, int]],
) -> list[tuple[str, Literal["before", "after"]]]:
    """Find distinct, unique, unlocked, non-overlapping anchors in a Markdown file."""
    anchors: list[tuple[str, Literal["before", "after"]]] = []
    used_offsets: set[int] = set()

    def _try_add(anchor: str, pos: Literal["before", "after"]) -> None:
        if not anchor or not anchor.strip():
            return
        hits = _find_ranges(text, anchor)
        if len(hits) != 1:
            return
        rng = hits[0]
        if any(_ranges_overlap(rng, occ) for occ in occupied):
            return
        ins_offset = rng[0] if pos == "before" else rng[1]
        if ins_offset in used_offsets:
            return
        if any(occ[0] < ins_offset < occ[1] for occ in occupied):
            return
        used_offsets.add(ins_offset)
        anchors.append((anchor, pos))

    body_start = 0
    if fm_match := _FM_BLOCK_RE.match(text):
        body_start = fm_match.end()

    lines = text[body_start:].splitlines(keepends=True)
    fence: str | None = None
    h1_lines: list[str] = []
    other_lines: list[str] = []
    for line in lines:
        if fm := _FENCE_LINE_RE.match(line):
            fence = (
                None
                if fence == fm.group(1)[0]
                else (fm.group(1)[0] if fence is None else fence)
            )
            continue
        if fence is not None or not line.strip():
            continue
        if hm := _HEADING_LINE_RE.match(line):
            if len(hm.group(1)) == 1:
                h1_lines.append(line)
            else:
                other_lines.append(line)
        else:
            other_lines.append(line)

    for line in h1_lines:
        _try_add(line, "after")
    for line in other_lines:
        _try_add(line, "after")
    if body_start > 0:
        # Frontmatter closing delimiter line (if unique & unlocked)
        fm_end_line_start = text.rfind("---", 0, body_start)
        if fm_end_line_start != -1:
            _try_add(text[fm_end_line_start:body_start], "after")
    for line in other_lines:
        _try_add(line, "before")
    return anchors


def _mock_markdown_proposals(
    rel_path: str,
    text: str,
    surface: SurfaceType,
    locks: Sequence[ImmutableSpan],
    existing_factors: Sequence[FactorSpec],
    clusters: Sequence[FailureCluster],
    cfg: DistillConfig,
) -> list[dict[str, Any]]:
    occupied = _occupied_ranges_in_text(text, locks, existing_factors)
    proposals: list[dict[str, Any]] = []

    if FactorOperation.ADD in cfg.operations:
        anchors = _find_markdown_anchors(text, occupied)
        for idx, (cluster, (anchor_text, anchor_pos)) in enumerate(
            zip(clusters, anchors), 1
        ):
            rule = _cluster_rule_sentence(cluster)
            label = cluster.expected_tool or cluster.expected_skill or f"Rule {idx:02d}"
            leading = "" if anchor_text.endswith("\n") else "\n"
            block = (
                f"{leading}\n## Distilled Guidance {idx:02d} ({label})\n"
                f"{rule}\n"
            )
            proposals.append(
                {
                    "surface_type": surface,
                    "file_path": rel_path,
                    "operation": FactorOperation.ADD,
                    "verbatim_text": block,
                    "absent_text": "",
                    "anchor_text": anchor_text,
                    "anchor_position": anchor_pos,
                    "target_tags": _cluster_target_tags(cluster),
                    "active_slices": _cluster_active_slices(cluster),
                }
            )
            if len(proposals) >= cfg.max_proposals:
                break
        return proposals

    if FactorOperation.REPLACE in cfg.operations:
        body_start = 0
        if fm_match := _FM_BLOCK_RE.match(text):
            body_start = fm_match.end()
        candidates: list[str] = []
        for line in text[body_start:].splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            hits = _find_ranges(text, stripped)
            if len(hits) == 1 and not any(
                _ranges_overlap(hits[0], occ) for occ in occupied
            ):
                candidates.append(stripped)
        for cluster, old_line in zip(clusters, candidates):
            rule = _cluster_rule_sentence(cluster)
            new_line = f"{old_line} {rule}"
            if _est_tokens(new_line) > cfg.max_proposal_tokens:
                continue
            proposals.append(
                {
                    "surface_type": surface,
                    "file_path": rel_path,
                    "operation": FactorOperation.REPLACE,
                    "verbatim_text": new_line,
                    "absent_text": old_line,
                    "anchor_text": None,
                    "target_tags": _cluster_target_tags(cluster),
                    "active_slices": _cluster_active_slices(cluster),
                }
            )
            if len(proposals) >= cfg.max_proposals:
                break
    return proposals


def _extract_adk_entry_text(entry: Mapping[str, Any]) -> str | None:
    for key in _ADK_TEXT_KEYS:
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _mock_adk_proposals(
    rel_path: str,
    text: str,
    locks: Sequence[ImmutableSpan],
    existing_factors: Sequence[FactorSpec],
    clusters: Sequence[FailureCluster],
    cfg: DistillConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return [], [f"Could not parse ADK memory JSON {rel_path!r} for mock distillation."]

    raw_entries = doc.get("memories") if isinstance(doc, Mapping) else doc
    if not isinstance(raw_entries, list):
        return [], [f"ADK memory file {rel_path!r} has no memories array."]

    texts: list[str | None] = [
        _extract_adk_entry_text(e) if isinstance(e, Mapping) else None
        for e in raw_entries
    ]
    counts: dict[str, int] = {}
    for t in texts:
        if t:
            counts[t] = counts.get(t, 0) + 1

    existing_needles = [
        n
        for f in existing_factors
        for n in (f.verbatim_text, f.absent_text, f.anchor_text)
        if n
    ]
    lock_needles = [lk.verbatim_text for lk in locks]

    free_entries: list[str] = []
    for t in texts:
        if not t or counts.get(t, 0) != 1:
            continue
        if any(lk in t or t in lk for lk in lock_needles):
            continue
        if any(en in t or t in en for en in existing_needles):
            continue
        free_entries.append(t)

    if not free_entries:
        warnings.append(
            f"No unlocked, non-overlapping ADK memory entry available in {rel_path!r} "
            f"for mock distillation."
        )
        return [], warnings

    proposals: list[dict[str, Any]] = []
    if FactorOperation.ADD in cfg.operations:
        slots: list[tuple[str, Literal["before", "after"]]] = []
        for entry_txt in free_entries:
            slots.append((entry_txt, "after"))
        for entry_txt in free_entries:
            slots.append((entry_txt, "before"))
        for cluster, (anchor_txt, anchor_pos) in zip(clusters, slots):
            rule = _cluster_rule_sentence(cluster)
            proposals.append(
                {
                    "surface_type": SurfaceType.ADK_MEMORY_JSON,
                    "file_path": rel_path,
                    "operation": FactorOperation.ADD,
                    "verbatim_text": rule,
                    "absent_text": "",
                    "anchor_text": anchor_txt,
                    "anchor_position": anchor_pos,
                    "target_tags": _cluster_target_tags(cluster),
                    "active_slices": _cluster_active_slices(cluster),
                }
            )
            if len(proposals) >= cfg.max_proposals:
                break
        return proposals, warnings

    if FactorOperation.REPLACE in cfg.operations:
        for cluster, old_txt in zip(clusters, free_entries):
            rule = _cluster_rule_sentence(cluster)
            new_txt = f"{old_txt} {rule}"
            if _est_tokens(new_txt) > cfg.max_proposal_tokens:
                continue
            proposals.append(
                {
                    "surface_type": SurfaceType.ADK_MEMORY_JSON,
                    "file_path": rel_path,
                    "operation": FactorOperation.REPLACE,
                    "verbatim_text": new_txt,
                    "absent_text": old_txt,
                    "anchor_text": None,
                    "target_tags": _cluster_target_tags(cluster),
                    "active_slices": _cluster_active_slices(cluster),
                }
            )
            if len(proposals) >= cfg.max_proposals:
                break
    return proposals, warnings


def _find_json_array_closing_bracket(text: str, array_start: int) -> int | None:
    """Locate the matching closing ``]`` for the JSON array starting at ``array_start``."""
    depth = 0
    in_str = False
    escape = False
    for idx in range(array_start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _find_langmem_items_array_bounds(text: str) -> tuple[int, int] | None:
    stripped_start = len(text) - len(text.lstrip())
    if stripped_start < len(text) and text[stripped_start] == "[":
        end = _find_json_array_closing_bracket(text, stripped_start)
        return (stripped_start, end) if end is not None else None
    m = re.search(r'"items"\s*:\s*\[', text)
    if not m:
        return None
    arr_start = m.end() - 1
    end = _find_json_array_closing_bracket(text, arr_start)
    return (arr_start, end) if end is not None else None


def _extract_langmem_item_text(item: Mapping[str, Any]) -> str | None:
    val = item.get("value")
    if isinstance(val, str) and val.strip():
        return val
    if isinstance(val, Mapping):
        for key in _LANGMEM_TEXT_KEYS:
            candidate = val.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
    return None


def _mock_langmem_proposals(
    rel_path: str,
    text: str,
    locks: Sequence[ImmutableSpan],
    existing_factors: Sequence[FactorSpec],
    clusters: Sequence[FailureCluster],
    cfg: DistillConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return [], [f"Could not parse LangMem store JSON {rel_path!r} for mock distillation."]

    raw_items = doc.get("items") if isinstance(doc, Mapping) else doc
    if not isinstance(raw_items, list):
        return [], [f"LangMem store file {rel_path!r} has no items array."]

    item_texts: list[str | None] = [
        _extract_langmem_item_text(it) if isinstance(it, Mapping) else None
        for it in raw_items
    ]
    counts: dict[str, int] = {}
    for t in item_texts:
        if t:
            counts[t] = counts.get(t, 0) + 1

    existing_needles = [
        n
        for f in existing_factors
        for n in (f.verbatim_text, f.absent_text, f.anchor_text)
        if n
    ]
    lock_needles = [lk.verbatim_text for lk in locks]

    free_texts: list[str] = []
    for t in item_texts:
        if not t or counts.get(t, 0) != 1:
            continue
        if any(lk in t or t in lk for lk in lock_needles):
            continue
        if any(en in t or t in en for en in existing_needles):
            continue
        free_texts.append(t)

    proposals: list[dict[str, Any]] = []

    if FactorOperation.ADD in cfg.operations:
        # Prefer anchoring inside unlocked non-pruned store item text first.
        for cluster, anchor_txt in zip(clusters, free_texts):
            rule = f" {_cluster_rule_sentence(cluster)}"
            proposals.append(
                {
                    "surface_type": SurfaceType.LANGMEM_STORE_JSON,
                    "file_path": rel_path,
                    "operation": FactorOperation.ADD,
                    "verbatim_text": rule,
                    "absent_text": "",
                    "anchor_text": anchor_txt,
                    "anchor_position": "after",
                    "target_tags": _cluster_target_tags(cluster),
                    "active_slices": _cluster_active_slices(cluster),
                }
            )
            if len(proposals) >= cfg.max_proposals:
                return proposals, warnings

        # Fallback: raw JSON array entry insertion before closing `]` of `"items"`
        # (works even when all unlocked items already have PRUNE factors).
        remaining = list(clusters[len(proposals) :])
        needed = cfg.max_proposals - len(proposals)
        if remaining and needed > 0:
            bounds = _find_langmem_items_array_bounds(text)
            if bounds is not None:
                arr_start, arr_end = bounds
                occupied = _occupied_ranges_in_text(text, locks, existing_factors)
                ws_start = arr_end
                while ws_start > arr_start + 1 and text[ws_start - 1] in (
                    " ",
                    "\t",
                    "\r",
                    "\n",
                ):
                    ws_start -= 1

                # Collect distinct, unique, unlocked insertion anchors inside the array boundary.
                raw_slots: list[tuple[str, Literal["before", "after"], bool]] = []
                used_offsets: set[int] = set()
                for off in range(ws_start, arr_end + 1):
                    anchor_end = min(len(text), arr_end + 8)
                    cand_anchor = text[off:anchor_end]
                    while (
                        cand_anchor
                        and len(_find_ranges(text, cand_anchor)) > 1
                        and anchor_end < len(text)
                    ):
                        anchor_end += 1
                        cand_anchor = text[off:anchor_end]
                    hits = _find_ranges(text, cand_anchor) if cand_anchor else []
                    if (
                        len(hits) == 1
                        and off not in used_offsets
                        and not any(_ranges_overlap(hits[0], occ) for occ in occupied)
                    ):
                        used_offsets.add(off)
                        raw_slots.append((cand_anchor, "before", False))
                    if len(raw_slots) >= needed:
                        break

                if len(raw_slots) < needed:
                    # Also try inserting right after the opening `[` when compact JSON has no trailing whitespace.
                    open_start = max(0, arr_start - 8)
                    cand_open = text[open_start : arr_start + 1]
                    while (
                        len(_find_ranges(text, cand_open)) > 1 and open_start > 0
                    ):
                        open_start -= 1
                        cand_open = text[open_start : arr_start + 1]
                    open_hits = _find_ranges(text, cand_open)
                    open_off = arr_start + 1
                    if (
                        len(open_hits) == 1
                        and open_off not in used_offsets
                        and not any(
                            _ranges_overlap(open_hits[0], occ) for occ in occupied
                        )
                    ):
                        used_offsets.add(open_off)
                        raw_slots.append((cand_open, "after", True))

                for cluster, (raw_anchor, raw_pos, is_head) in zip(
                    remaining[:needed], raw_slots
                ):
                    rule = _cluster_rule_sentence(cluster)
                    ns = ["distilled", cluster.slice_id]
                    new_item_obj = {
                        "namespace": ns,
                        "key": f"rule_{cluster.cluster_id[-8:]}",
                        "value": {"content": rule},
                    }
                    item_json = json.dumps(new_item_obj, ensure_ascii=text.isascii())
                    if is_head:
                        vtext = (
                            f"\n    {item_json},"
                            if raw_items
                            else f"\n    {item_json}"
                        )
                    else:
                        prefix = ",\n    " if raw_items else "\n    "
                        vtext = f"{prefix}{item_json}"
                    proposals.append(
                        {
                            "surface_type": SurfaceType.LANGMEM_STORE_JSON,
                            "file_path": rel_path,
                            "operation": FactorOperation.ADD,
                            "verbatim_text": vtext,
                            "absent_text": "",
                            "anchor_text": raw_anchor,
                            "anchor_position": raw_pos,
                            "target_tags": _cluster_target_tags(cluster),
                            "active_slices": _cluster_active_slices(cluster),
                        }
                    )
        return proposals, warnings

    if FactorOperation.REPLACE in cfg.operations:
        for cluster, old_txt in zip(clusters, free_texts):
            rule = _cluster_rule_sentence(cluster)
            new_txt = f"{old_txt} {rule}"
            if _est_tokens(new_txt) > cfg.max_proposal_tokens:
                continue
            proposals.append(
                {
                    "surface_type": SurfaceType.LANGMEM_STORE_JSON,
                    "file_path": rel_path,
                    "operation": FactorOperation.REPLACE,
                    "verbatim_text": new_txt,
                    "absent_text": old_txt,
                    "anchor_text": None,
                    "target_tags": _cluster_target_tags(cluster),
                    "active_slices": _cluster_active_slices(cluster),
                }
            )
            if len(proposals) >= cfg.max_proposals:
                break
    return proposals, warnings


def _mock_agentforce_xml_proposals(
    rel_path: str,
    text: str,
    locks: Sequence[ImmutableSpan],
    existing_factors: Sequence[FactorSpec],
    clusters: Sequence[FailureCluster],
    cfg: DistillConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    try:
        root = validate_agentforce_xml(text, file_path=rel_path)
    except AgentHarnessError as exc:
        return [], [f"Skipped invalid Agentforce XML {rel_path!r}: {exc.message}"]

    root_tag = root.tag.rsplit("}", 1)[-1] if "}" in root.tag else root.tag
    occupied = _occupied_ranges_in_text(text, locks, existing_factors)
    proposals: list[dict[str, Any]] = []

    if FactorOperation.ADD in cfg.operations:
        if root_tag in ("GenAiPlugin", "GenAiPlanner"):
            anchors: list[tuple[str, Literal["before", "after"]]] = []
            close_tag = f"</{root_tag}>"
            close_hits = _find_ranges(text, close_tag)
            if len(close_hits) == 1 and not any(
                _ranges_overlap(close_hits[0], occ) for occ in occupied
            ):
                anchors.append((close_tag, "before"))

            open_pat = re.compile(
                rf"<(?:[A-Za-z_][\w.-]*:)?{re.escape(root_tag)}(?:\s[^>]*)?>\r?\n?"
            )
            if open_match := open_pat.search(text):
                open_span_text = open_match.group(0)
                open_hits = _find_ranges(text, open_span_text)
                if len(open_hits) == 1 and not any(
                    _ranges_overlap(open_hits[0], occ) for occ in occupied
                ):
                    anchors.append((open_span_text, "after"))

            for idx, (cluster, (anchor_txt, anchor_pos)) in enumerate(
                zip(clusters, anchors), 1
            ):
                rule = xml_escape(_cluster_rule_sentence(cluster))
                dev_name = f"distilled_rule_{idx:02d}"
                label = xml_escape(f"Distilled Rule {idx:02d}")
                block = (
                    "    <genAiPluginInstructions>\n"
                    f"        <description>{rule}</description>\n"
                    f"        <developerName>{dev_name}</developerName>\n"
                    "        <language>en_US</language>\n"
                    f"        <masterLabel>{label}</masterLabel>\n"
                    "    </genAiPluginInstructions>\n"
                )
                proposals.append(
                    {
                        "surface_type": SurfaceType.AGENTFORCE_XML,
                        "file_path": rel_path,
                        "operation": FactorOperation.ADD,
                        "verbatim_text": block,
                        "absent_text": "",
                        "anchor_text": anchor_txt,
                        "anchor_position": anchor_pos,
                        "target_tags": _cluster_target_tags(cluster),
                        "active_slices": _cluster_active_slices(cluster),
                    }
                )
                if len(proposals) >= cfg.max_proposals:
                    break
            return proposals, warnings

        # GenAiFunction or other XML root: insert inside unlocked <description> if available
        close_desc = "</description>"
        desc_hits = _find_ranges(text, close_desc)
        if len(desc_hits) == 1 and not any(
            _ranges_overlap(desc_hits[0], occ) for occ in occupied
        ):
            cluster = clusters[0]
            rule = xml_escape(f" {_cluster_rule_sentence(cluster)}")
            proposals.append(
                {
                    "surface_type": SurfaceType.AGENTFORCE_XML,
                    "file_path": rel_path,
                    "operation": FactorOperation.ADD,
                    "verbatim_text": rule,
                    "absent_text": "",
                    "anchor_text": close_desc,
                    "anchor_position": "before",
                    "target_tags": _cluster_target_tags(cluster),
                    "active_slices": _cluster_active_slices(cluster),
                }
            )
        return proposals, warnings

    if FactorOperation.REPLACE in cfg.operations:
        for m in re.finditer(
            r"<(description|scope|classificationDescription)>(.*?)</\1>",
            text,
            re.DOTALL,
        ):
            inner = m.group(2)
            if not inner.strip():
                continue
            hits = _find_ranges(text, inner)
            if len(hits) != 1 or any(_ranges_overlap(hits[0], occ) for occ in occupied):
                continue
            cluster = clusters[len(proposals)]
            rule = xml_escape(_cluster_rule_sentence(cluster))
            replacement = f"{inner.rstrip()} {rule}"
            if _est_tokens(replacement) > cfg.max_proposal_tokens:
                continue
            proposals.append(
                {
                    "surface_type": SurfaceType.AGENTFORCE_XML,
                    "file_path": rel_path,
                    "operation": FactorOperation.REPLACE,
                    "verbatim_text": replacement,
                    "absent_text": inner,
                    "anchor_text": None,
                    "target_tags": _cluster_target_tags(cluster),
                    "active_slices": _cluster_active_slices(cluster),
                }
            )
            if len(proposals) >= min(cfg.max_proposals, len(clusters)):
                break
    return proposals, warnings


def _mock_mcp_proposals(
    rel_path: str,
    text: str,
    locks: Sequence[ImmutableSpan],
    existing_factors: Sequence[FactorSpec],
    clusters: Sequence[FailureCluster],
    cfg: DistillConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return [], [f"Could not parse MCP tools JSON {rel_path!r} for mock distillation."]

    raw_tools = doc if isinstance(doc, list) else (
        doc.get("tools") if isinstance(doc, Mapping) else None
    )
    if not isinstance(raw_tools, list):
        return [], [f"MCP tools file {rel_path!r} has no tools list."]

    lock_needles = [lk.verbatim_text for lk in locks]
    tool_entries: list[tuple[str, str]] = []
    for entry in raw_tools:
        if not isinstance(entry, Mapping):
            continue
        fn_obj = entry.get("function")
        target: Mapping[str, Any] = fn_obj if isinstance(fn_obj, Mapping) else entry
        name = target.get("name")
        desc = target.get("description")
        if isinstance(name, str) and name and isinstance(desc, str) and desc.strip():
            if any(lk in desc for lk in lock_needles):
                continue
            tool_entries.append((name, desc))

    proposals: list[dict[str, Any]] = []
    used_tools: set[str] = set()
    for cluster in clusters:
        if len(proposals) >= cfg.max_proposals:
            break
        ordered = sorted(
            tool_entries,
            key=lambda item: (0 if item[0] == cluster.expected_tool else 1, item[0]),
        )
        for name, desc in ordered:
            if name in used_tools:
                continue
            tool_factors = [
                f for f in existing_factors if f.tool_name in (None, name)
            ]
            occupied = _occupied_ranges_in_text(desc, locks, tool_factors)
            if FactorOperation.ADD in cfg.operations:
                # Choose an unlocked, non-factor lead prefix in desc
                lead_end = desc.find(".")
                anchor = desc[: lead_end + 1] if lead_end != -1 else desc
                hits = _find_ranges(desc, anchor)
                if len(hits) != 1 or any(
                    _ranges_overlap(hits[0], occ) for occ in occupied
                ):
                    continue
                rule = f" {_cluster_rule_sentence(cluster)}"
                proposals.append(
                    {
                        "surface_type": SurfaceType.MCP_TOOLS,
                        "file_path": rel_path,
                        "operation": FactorOperation.ADD,
                        "verbatim_text": rule,
                        "absent_text": "",
                        "anchor_text": anchor,
                        "anchor_position": "after",
                        "tool_name": name,
                        "target_tags": _cluster_target_tags(cluster),
                        "active_slices": _cluster_active_slices(cluster),
                    }
                )
                used_tools.add(name)
                break
            if FactorOperation.REPLACE in cfg.operations and not occupied:
                rule = _cluster_rule_sentence(cluster)
                new_desc = f"{desc} {rule}"
                if _est_tokens(new_desc) > cfg.max_proposal_tokens:
                    continue
                proposals.append(
                    {
                        "surface_type": SurfaceType.MCP_TOOLS,
                        "file_path": rel_path,
                        "operation": FactorOperation.REPLACE,
                        "verbatim_text": new_desc,
                        "absent_text": desc,
                        "anchor_text": None,
                        "tool_name": name,
                        "target_tags": _cluster_target_tags(cluster),
                        "active_slices": _cluster_active_slices(cluster),
                    }
                )
                used_tools.add(name)
                break
    return proposals, []


def _generate_mock_proposals(
    campaign: CampaignSpecV1,
    repo_root: Path,
    clusters: Sequence[FailureCluster],
    cfg: DistillConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    proposals: list[dict[str, Any]] = []
    warnings: list[str] = []

    for rel_path in campaign.artifact_paths:
        if len(proposals) >= cfg.max_proposals:
            break
        norm_rel, text = read_repo_file(repo_root, rel_path)
        surface = _infer_file_surface(campaign, norm_rel)
        locks = [s for s in campaign.immutable_spans if s.file_path == norm_rel]
        existing = [f for f in campaign.factors if f.file_path == norm_rel]
        rem_clusters = list(clusters)

        if surface in (SurfaceType.SKILL_MD, SurfaceType.INSTRUCTIONS_MD):
            file_props = _mock_markdown_proposals(
                norm_rel, text, surface, locks, existing, rem_clusters, cfg
            )
            file_warns: list[str] = []
        elif surface == SurfaceType.ADK_MEMORY_JSON:
            file_props, file_warns = _mock_adk_proposals(
                norm_rel, text, locks, existing, rem_clusters, cfg
            )
        elif surface == SurfaceType.LANGMEM_STORE_JSON:
            file_props, file_warns = _mock_langmem_proposals(
                norm_rel, text, locks, existing, rem_clusters, cfg
            )
        elif surface == SurfaceType.AGENTFORCE_XML:
            file_props, file_warns = _mock_agentforce_xml_proposals(
                norm_rel, text, locks, existing, rem_clusters, cfg
            )
        else:
            file_props, file_warns = _mock_mcp_proposals(
                norm_rel, text, locks, existing, rem_clusters, cfg
            )
        proposals.extend(file_props)
        warnings.extend(file_warns)

    return proposals[: cfg.max_proposals], warnings


# ---------------------------------------------------------------------------
# LLM Proposal Prompting & Safe JSON Parsing
# ---------------------------------------------------------------------------


def _build_distill_messages(
    campaign: CampaignSpecV1,
    repo_root: Path,
    clusters: Sequence[FailureCluster],
    cfg: DistillConfig,
) -> list[dict[str, str]]:
    files_payload: list[dict[str, str]] = []
    for rel in campaign.artifact_paths:
        norm_rel, content = read_repo_file(repo_root, rel)
        bounded = content if len(content) <= 16_000 else content[:16_000] + "\n...[truncated]"
        files_payload.append(
            {
                "file_path": norm_rel,
                "surface_type": _infer_file_surface(campaign, norm_rel).value,
                "content": bounded,
            }
        )

    locks_payload = [
        {
            "file_path": s.file_path,
            "verbatim_text": s.verbatim_text,
            "reason": s.reason,
        }
        for s in campaign.immutable_spans
    ]
    existing_payload = [
        {
            "factor_id": f.factor_id,
            "file_path": f.file_path,
            "operation": f.operation.value,
            "verbatim_text": f.verbatim_text[:200],
        }
        for f in campaign.factors
    ]
    clusters_payload = [
        c.model_dump(mode="json")
        for c in clusters[: max(cfg.max_proposals * 2, 6)]
    ]

    allowed_ops = [op.value for op in cfg.operations]
    system_prompt = (
        "You are PromptPrism's offline sleep-time consolidation distiller. "
        "Propose minimal, targeted edits to fix the observed screening failure clusters. "
        "NEVER modify, delete, or anchor inside any immutable_spans (read-only safety locklist). "
        "NEVER emit XML <!DOCTYPE> or <!ENTITY> declarations. "
        "Respond ONLY with a strict JSON array of proposal objects (no extra prose)."
    )
    user_payload = {
        "constraints": {
            "max_proposals": cfg.max_proposals,
            "max_proposal_tokens": cfg.max_proposal_tokens,
            "max_total_added_tokens": cfg.max_total_added_tokens,
            "allowed_operations": allowed_ops,
        },
        "proposal_schema": {
            "operation": "one of allowed_operations ('add', 'replace', 'prune')",
            "file_path": "relative path from target_files",
            "surface_type": "matching surface_type from target_files",
            "verbatim_text": "exact text to insert (add), replace with (replace), or prune",
            "absent_text": "'' for add; exact unique existing span for replace",
            "anchor_text": "exact unique unlocked span in file for add; null for replace/prune",
            "anchor_position": "'before' or 'after' (for add)",
            "target_tags": ["optional tag strings"],
            "active_slices": "optional list of slice_ids or null",
        },
        "target_files": files_payload,
        "immutable_spans_readonly": locks_payload,
        "existing_factors": existing_payload,
        "failure_clusters": clusters_payload,
    }
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]


def _parse_llm_proposals(
    raw_content: str,
) -> tuple[list[Any], list[RejectedProposal], list[str]]:
    """Parse strict JSON proposal list from LLM output (safely handling code fences)."""
    text = (raw_content or "").strip()
    if not text:
        return (
            [],
            [
                RejectedProposal(
                    proposal_index=0,
                    reason="LLM returned empty response.",
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary="",
                )
            ],
            ["Distiller LLM returned empty output."],
        )

    candidates_to_try: list[str] = []
    for match in _CODE_FENCE_RE.finditer(text):
        fenced = match.group(1).strip()
        if fenced:
            candidates_to_try.append(fenced)
    candidates_to_try.append(text)

    parsed: Any = None
    parsed_ok = False
    for blob in candidates_to_try:
        try:
            parsed = json.loads(blob)
            parsed_ok = True
            break
        except json.JSONDecodeError:
            # Fallback: scan for first '[' or '{' and decode a single JSON value.
            decoder = json.JSONDecoder()
            for idx, ch in enumerate(blob):
                if ch in ("[", "{"):
                    try:
                        parsed, _ = decoder.raw_decode(blob[idx:])
                        parsed_ok = True
                        break
                    except json.JSONDecodeError:
                        continue
            if parsed_ok:
                break

    if not parsed_ok:
        summary = text if len(text) <= 160 else text[:157] + "..."
        return (
            [],
            [
                RejectedProposal(
                    proposal_index=0,
                    reason="Malformed JSON in LLM distiller output.",
                    error_code=ErrorCode.INVALID_SCHEMA.value,
                    raw_summary=summary,
                )
            ],
            ["Failed to parse LLM distiller output as JSON; 0 proposals accepted."],
        )

    if isinstance(parsed, list):
        return parsed, [], []

    if isinstance(parsed, dict):
        for container_key in ("proposals", "factors", "candidates"):
            inner = parsed.get(container_key)
            if isinstance(inner, list):
                return inner, [], []
        if "verbatim_text" in parsed or "operation" in parsed:
            return [parsed], [], []

    summary = _summarize_raw_proposal(parsed)
    return (
        [],
        [
            RejectedProposal(
                proposal_index=0,
                reason="LLM JSON output must be a list of proposals or {'proposals': [...]}.",
                error_code=ErrorCode.INVALID_SCHEMA.value,
                raw_summary=summary,
            )
        ],
        ["LLM distiller returned unexpected JSON root structure."],
    )


# ---------------------------------------------------------------------------
# Main Public Entrypoint
# ---------------------------------------------------------------------------


def distill_candidates(
    campaign: CampaignSpecV1,
    repo_root: Path | str,
    screen_checkpoints: Path | str | Sequence[CheckpointRecordV1],
    *,
    client: LLMClient | None = None,
    mock: bool = False,
    config: DistillConfig | None = None,
    incumbent_cells: Sequence[ReplayCellResult] | None = None,
    cell_scorer: CellScorer | None = None,
    screen_path: Path | str | None = None,
    forbidden_holdout_session_ids: AbstractSet[str] | None = None,
    forbidden_holdout_sha256: str | None = None,
    allow_holdout_filename: bool = False,
) -> DistillResult:
    """Distill and deterministically pre-validate candidate factors from ``screen`` ONLY.

    Enforces the strict holdout firewall (never reads holdout checkpoints; fails closed with
    :attr:`ErrorCode.SPLIT_LEAKAGE` on any session overlap, partition SHA match, or holdout
    path/filename input).
    """
    cfg = config or DistillConfig()
    root = Path(repo_root)
    warnings: list[str] = []

    use_mock = bool(mock)
    if not use_mock and client is None:
        if cfg.allow_mock_fallback:
            use_mock = True
            warnings.append(
                "No LLM client supplied; fell back to deterministic mock distillation "
                "(allow_mock_fallback=True)."
            )
        else:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "distill_candidates requires either mock=True or an LLMClient "
                "(or DistillConfig(allow_mock_fallback=True)).",
            )

    records, screen_sha = _load_and_verify_screen_checkpoints(
        screen_checkpoints,
        screen_path=screen_path,
        campaign=campaign,
        repo_root=root,
        forbidden_holdout_session_ids=forbidden_holdout_session_ids,
        forbidden_holdout_sha256=forbidden_holdout_sha256,
        allow_holdout_filename=allow_holdout_filename,
    )

    if not records:
        warnings.append("No screen checkpoints provided; returning unchanged campaign.")
        return DistillResult(
            screen_partition_sha256=screen_sha,
            failure_clusters=[],
            accepted_factors=[],
            rejected_proposals=[],
            campaign=campaign.model_copy(deep=True),
            estimated_added_tokens=0,
            warnings=warnings,
        )

    clusters = cluster_screen_failures(
        records,
        incumbent_cells=incumbent_cells,
        scoring=campaign.scoring,
        cell_scorer=cell_scorer,
        min_cluster_failures=cfg.min_cluster_failures,
    )

    if not clusters:
        warnings.append(
            "No qualifying failure clusters found in screen checkpoints; "
            "returning unchanged campaign."
        )
        return DistillResult(
            screen_partition_sha256=screen_sha,
            failure_clusters=[],
            accepted_factors=[],
            rejected_proposals=[],
            campaign=campaign.model_copy(deep=True),
            estimated_added_tokens=0,
            warnings=warnings,
        )

    parse_rejected: list[RejectedProposal] = []
    raw_proposals: list[Any] = []

    if use_mock:
        raw_proposals, mock_warnings = _generate_mock_proposals(
            campaign, root, clusters, cfg
        )
        warnings.extend(mock_warnings)
    elif client is not None:
        messages = _build_distill_messages(campaign, root, clusters, cfg)
        response = client.generate(messages)
        if response.error:
            if cfg.allow_mock_fallback:
                warnings.append(
                    f"Distiller LLM call failed ({response.error}); "
                    f"fell back to deterministic mock distillation."
                )
                raw_proposals, mock_warnings = _generate_mock_proposals(
                    campaign, root, clusters, cfg
                )
                warnings.extend(mock_warnings)
            else:
                raise AgentHarnessError.from_code(
                    ErrorCode.PROVIDER_ERROR,
                    f"Distiller LLM call failed: {response.error}",
                    {"error": response.error},
                )
        else:
            raw_proposals, parse_rejected, parse_warnings = _parse_llm_proposals(
                response.content
            )
            warnings.extend(parse_warnings)

    accepted, val_rejected, merged_campaign = validate_distilled_proposals(
        campaign,
        root,
        raw_proposals,
        config=cfg,
    )
    all_rejected = [*parse_rejected, *val_rejected]
    added_tokens = sum(_proposal_added_tokens(f) for f in accepted)

    return DistillResult(
        screen_partition_sha256=screen_sha,
        failure_clusters=clusters,
        accepted_factors=accepted,
        rejected_proposals=all_rejected,
        campaign=merged_campaign,
        estimated_added_tokens=added_tokens,
        warnings=warnings,
    )


__all__ = [
    "DistillConfig",
    "FailureCluster",
    "RejectedProposal",
    "DistillResult",
    "cluster_screen_failures",
    "validate_distilled_proposals",
    "distill_candidates",
]
