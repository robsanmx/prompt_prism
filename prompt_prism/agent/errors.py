"""Unified error codes, CLI exit codes, and exception model for ``prompt_prism.agent``."""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Any


class ExitCode(IntEnum):
    OK = 0
    GATE_FAIL = 2
    SPLIT_OR_HOLDOUT_ERROR = 3
    INTEGRITY_OR_DRIFT_ERROR = 4
    BUDGET_OR_POWER_BLOCKED = 5
    PROVIDER_OR_CACHE_ERROR = 6


class ErrorCode(StrEnum):
    INVALID_SCHEMA = "INVALID_SCHEMA"
    SAFETY_REGRESSION = "SAFETY_REGRESSION"
    QUALITY_REGRESSION = "QUALITY_REGRESSION"
    NONINFERIORITY_NOT_PROVEN = "NONINFERIORITY_NOT_PROVEN"
    VERTEX_CONFLICT = "VERTEX_CONFLICT"
    GENUINE_DROP_BLOCKED = "GENUINE_DROP_BLOCKED"
    TIER_BELOW_MINIMUM = "TIER_BELOW_MINIMUM"
    SCHEMA_INVARIANCE_VIOLATION = "SCHEMA_INVARIANCE_VIOLATION"
    SPLIT_LEAKAGE = "SPLIT_LEAKAGE"
    HOLDOUT_BUDGET_EXHAUSTED = "HOLDOUT_BUDGET_EXHAUSTED"
    BLAST_RADIUS_UNCOVERED = "BLAST_RADIUS_UNCOVERED"
    IMPORT_ERROR = "IMPORT_ERROR"
    SPAN_NOT_FOUND = "SPAN_NOT_FOUND"
    SPAN_AMBIGUOUS = "SPAN_AMBIGUOUS"
    LOCKLIST_VIOLATION = "LOCKLIST_VIOLATION"
    STALE_BASE_REF = "STALE_BASE_REF"
    ARTIFACT_HASH_MISMATCH = "ARTIFACT_HASH_MISMATCH"
    MODEL_VERSION_DRIFT = "MODEL_VERSION_DRIFT"
    COST_LIMIT_EXCEEDED = "COST_LIMIT_EXCEEDED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    CACHE_ERROR = "CACHE_ERROR"
    UNBALANCED_GRID = "UNBALANCED_GRID"


_EXIT_BY_CODE: tuple[tuple[ExitCode, tuple[ErrorCode, ...]], ...] = (
    (
        ExitCode.GATE_FAIL,
        (
            ErrorCode.INVALID_SCHEMA,
            ErrorCode.SAFETY_REGRESSION,
            ErrorCode.QUALITY_REGRESSION,
            ErrorCode.NONINFERIORITY_NOT_PROVEN,
            ErrorCode.VERTEX_CONFLICT,
            ErrorCode.GENUINE_DROP_BLOCKED,
            ErrorCode.TIER_BELOW_MINIMUM,
            ErrorCode.SCHEMA_INVARIANCE_VIOLATION,
        ),
    ),
    (
        ExitCode.SPLIT_OR_HOLDOUT_ERROR,
        (
            ErrorCode.SPLIT_LEAKAGE,
            ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
            ErrorCode.BLAST_RADIUS_UNCOVERED,
            ErrorCode.IMPORT_ERROR,
        ),
    ),
    (
        ExitCode.INTEGRITY_OR_DRIFT_ERROR,
        (
            ErrorCode.SPAN_NOT_FOUND,
            ErrorCode.SPAN_AMBIGUOUS,
            ErrorCode.LOCKLIST_VIOLATION,
            ErrorCode.STALE_BASE_REF,
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            ErrorCode.MODEL_VERSION_DRIFT,
        ),
    ),
    (
        ExitCode.BUDGET_OR_POWER_BLOCKED,
        (ErrorCode.COST_LIMIT_EXCEEDED, ErrorCode.INSUFFICIENT_EVIDENCE),
    ),
    (
        ExitCode.PROVIDER_OR_CACHE_ERROR,
        (ErrorCode.PROVIDER_ERROR, ErrorCode.CACHE_ERROR, ErrorCode.UNBALANCED_GRID),
    ),
)
ERROR_EXIT_CODES: dict[ErrorCode, ExitCode] = {
    c: ec for ec, cs in _EXIT_BY_CODE for c in cs
}


def exit_code_for(code: ErrorCode | str) -> ExitCode:
    return ERROR_EXIT_CODES[ErrorCode(code)]


class AgentHarnessError(Exception):
    """Unified fail-closed exception for ``prompt_prism.agent``."""

    def __init__(
        self,
        code: ErrorCode | str,
        exit_code: int | None = None,
        message: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        resolved = ErrorCode(code)
        if exit_code is None:
            resolved_exit = int(ERROR_EXIT_CODES[resolved])
        elif isinstance(exit_code, bool) or not isinstance(exit_code, int):
            raise TypeError(f"exit_code must be an int, got {type(exit_code).__name__}")
        else:
            resolved_exit = int(exit_code)
        self.code = resolved
        self.exit_code = resolved_exit
        self.message = message
        self.details: dict[str, Any] = dict(details) if details is not None else {}
        super().__init__(f"[{resolved.value}] {message}" if message else resolved.value)

    @classmethod
    def from_code(
        cls, code: ErrorCode | str, message: str, details: dict[str, Any] | None = None
    ) -> AgentHarnessError:
        resolved = ErrorCode(code)
        return cls(resolved, int(ERROR_EXIT_CODES[resolved]), message, details)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "exit_code": self.exit_code,
            "message": self.message,
            "details": dict(self.details),
        }


__all__ = [
    "ExitCode",
    "ErrorCode",
    "ERROR_EXIT_CODES",
    "exit_code_for",
    "AgentHarnessError",
]
