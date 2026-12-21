"""Unified 7-verdict pruning taxonomy and v1/v2 reader compatibility shim."""

from __future__ import annotations

from enum import StrEnum
from typing import FrozenSet


class PruningVerdict(StrEnum):
    """Canonical 7-verdict taxonomy shared across classic and agent PromptPrism audits."""

    KEEP = "KEEP"
    KEEP_TARGETED = "KEEP_TARGETED"
    REMOVE_HARMFUL = "REMOVE_HARMFUL"
    SAFE_TO_PRUNE = "SAFE_TO_PRUNE"
    UNTESTED = "UNTESTED"
    CONFLICT_REVIEW = "CONFLICT_REVIEW"
    INCONCLUSIVE = "INCONCLUSIVE"


PRUNING_VERDICTS: FrozenSet[str] = frozenset(v.value for v in PruningVerdict)

_LEGACY_VERDICT_MAP: dict[str, PruningVerdict] = {
    "INSUFFICIENT_EVIDENCE": PruningVerdict.INCONCLUSIVE,
    "INCONCLUSIVE_NEED_MORE_ITEMS": PruningVerdict.INCONCLUSIVE,
}


def normalize_verdict(value: str | PruningVerdict) -> PruningVerdict:
    """Normalize canonical or legacy v1/v2 verdict strings into a ``PruningVerdict``.

    Maps historical ``"INSUFFICIENT_EVIDENCE"`` and ``"INCONCLUSIVE_NEED_MORE_ITEMS"``
    strings onto ``PruningVerdict.INCONCLUSIVE``. Raises ``ValueError`` on unknown values.
    """
    if isinstance(value, PruningVerdict):
        return value
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid pruning verdict {value!r}: expected str or PruningVerdict."
        )
    if value in _LEGACY_VERDICT_MAP:
        return _LEGACY_VERDICT_MAP[value]
    return PruningVerdict(value)


__all__ = [
    "PruningVerdict",
    "PRUNING_VERDICTS",
    "normalize_verdict",
]
