"""Leaf schema hashing, semantic version validation, and coverage contracts."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Collection, Dict, Iterable, List, Optional, Set, Tuple

from pydantic import BaseModel, Field, field_validator

_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def canonical_json_sha256(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical ASCII JSON."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_schema_version(
    found: str,
    expected_major: int | Collection[int],
    artifact_name: str,
) -> Tuple[int, int, int]:
    """Validate a semantic version string against one or more expected major versions.

    Allows backward- and forward-compatible minor/patch versions within
    ``expected_major`` and fails closed on malformed strings or mismatched major
    versions.

    Returns:
        Parsed ``(major, minor, patch)`` integer tuple.

    Raises:
        ValueError: If ``found`` is not a strict ``MAJOR.MINOR.PATCH`` string,
            ``expected_major`` is invalid, or ``major`` is not in ``expected_major``.
    """
    allowed_majors: Tuple[int, ...]
    if isinstance(expected_major, bool):
        raise ValueError(
            f"expected_major must be a non-negative integer, got {expected_major!r}."
        )
    if isinstance(expected_major, int):
        if expected_major < 0:
            raise ValueError(
                f"expected_major must be a non-negative integer, got {expected_major!r}."
            )
        allowed_majors = (expected_major,)
    elif isinstance(expected_major, (str, bytes)) or not isinstance(
        expected_major, Collection
    ):
        raise ValueError(
            f"expected_major must be a non-negative integer or collection of integers, got {expected_major!r}."
        )
    else:
        parsed_majors: List[int] = []
        for item in expected_major:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(
                    f"expected_major entries must be non-negative integers, got {expected_major!r}."
                )
            parsed_majors.append(item)
        if not parsed_majors:
            raise ValueError("expected_major collection cannot be empty.")
        allowed_majors = tuple(sorted(set(parsed_majors)))
    if not isinstance(found, str):
        raise ValueError(
            f"Invalid {artifact_name} schema_version {found!r}: "
            "expected a 'MAJOR.MINOR.PATCH' string."
        )
    match = _SEMVER_RE.match(found)
    if match is None:
        raise ValueError(
            f"Malformed {artifact_name} schema_version {found!r}: "
            "expected strict 'MAJOR.MINOR.PATCH'."
        )
    major, minor, patch = (
        int(match.group(1)),
        int(match.group(2)),
        int(match.group(3)),
    )
    if major not in allowed_majors:
        expected_desc = (
            f"{allowed_majors[0]}.x.x"
            if len(allowed_majors) == 1
            else " or ".join(f"{m}.x.x" for m in allowed_majors)
        )
        raise ValueError(
            f"Incompatible {artifact_name} schema_version {found!r}: "
            f"expected major version {expected_desc}, found {major}.x.x."
        )
    return (major, minor, patch)


def _normalize_id_list(raw: Any, *, field_label: str) -> List[str]:
    if isinstance(raw, (str, bytes)):
        raise ValueError(
            f"{field_label} must be a collection of sample IDs, not a bare string/bytes."
        )
    if not isinstance(raw, Iterable):
        raise ValueError(
            f"{field_label} must be an iterable of sample IDs, got {type(raw).__name__}."
        )
    return sorted({str(item) for item in raw})


class CoverageSpec(BaseModel):
    """Leaf coverage contract decoupling TestSet from diagnostics, Experiment, and CLI."""

    schema_version: str = "1.0.0"
    coverage_map: Dict[str, List[str]] = Field(default_factory=dict)
    baseline_sample_ids: Optional[List[str]] = None
    factor_roles: Dict[str, str] = Field(default_factory=dict)
    source: Optional[str] = None
    split: Optional[str] = None
    test_set_sha256: Optional[str] = None
    split_sha256: Optional[str] = None
    judge_scored_fraction: Optional[float] = None
    generator_model_id: Optional[str] = None
    factor_id_to_name: Dict[str, str] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("coverage_map", mode="before")
    @classmethod
    def _normalize_coverage_map(cls, v: Any) -> Dict[str, List[str]]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError(
                f"coverage_map must be a dict mapping factor keys to sample IDs, got {type(v).__name__}."
            )
        return {
            str(k): _normalize_id_list(sids, field_label=f"coverage_map[{k!r}]")
            for k, sids in v.items()
        }

    @field_validator("baseline_sample_ids", mode="before")
    @classmethod
    def _normalize_baseline_ids(cls, v: Any) -> Optional[List[str]]:
        if v is None:
            return None
        return _normalize_id_list(v, field_label="baseline_sample_ids")

    def coverage_sets(self) -> Dict[str, Set[str]]:
        """Return ``coverage_map`` with each factor's sample IDs as a Python ``set``."""
        return {k: set(v) for k, v in self.coverage_map.items()}


__all__ = [
    "canonical_json_sha256",
    "validate_schema_version",
    "CoverageSpec",
]
