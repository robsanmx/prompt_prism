"""Unified CLI exit codes shared across all ``prompt-prism`` subcommands."""

from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """Canonical exit-code contract across ``prompt-prism`` CLI commands.

    Semantic codes:
      - ``0``: ``OK`` — command or gate passed.
      - ``2``: ``GATE_FAIL`` / ``INVALID_SCHEMA`` — statistical, safety, or schema failure.
      - ``3``: ``SPLIT_OR_DATA_ERROR`` (alias ``SPLIT_OR_HOLDOUT_ERROR``) — data/split/holdout error.
      - ``4``: ``INTEGRITY_OR_DRIFT`` (alias ``INTEGRITY_OR_DRIFT_ERROR``) — hash/locklist/git/drift error.
      - ``5``: ``BUDGET_OR_POWER`` (aliases ``BUDGET_OR_POWER_BLOCKED``, ``COST_OR_POWER_ERROR``) — spend/power block.
      - ``6``: ``PROVIDER_OR_RUNTIME_ERROR`` (alias ``PROVIDER_OR_CACHE_ERROR``) — LLM/cache/OS/runtime error.
    """

    OK = 0
    GATE_FAIL = 2
    INVALID_SCHEMA = 2
    SPLIT_OR_DATA_ERROR = 3
    SPLIT_OR_HOLDOUT_ERROR = 3
    INTEGRITY_OR_DRIFT = 4
    INTEGRITY_OR_DRIFT_ERROR = 4
    BUDGET_OR_POWER = 5
    BUDGET_OR_POWER_BLOCKED = 5
    COST_OR_POWER_ERROR = 5
    PROVIDER_OR_RUNTIME_ERROR = 6
    PROVIDER_OR_CACHE_ERROR = 6


__all__ = ["ExitCode"]
