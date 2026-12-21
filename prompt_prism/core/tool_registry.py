"""Canonical stdlib-only tool and skill argument registry shared across PromptPrism."""

from __future__ import annotations

DEFAULT_SKILL_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "skill",
        "activate_skill",
        "use_skill",
        "load_skill",
        "read_skill",
        "invoke_skill",
        "run_skill",
    }
)

DEFAULT_READ_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read",
        "read_file",
        "view_file",
        "open_file",
        "cat",
        "cat_file",
        "get_file",
        "file_read",
        "read_text_file",
        "fs_read",
    }
)

# Superset of normalized and snake_case argument keys used by agent importers and metrics.
SKILL_NAME_ARG_KEYS: frozenset[str] = frozenset(
    {
        "skill",
        "name",
        "skill_name",
        "skillname",
        "id",
        "skill_id",
        "skillid",
        "command",
        "path",
    }
)

READ_PATH_ARG_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "file_path",
        "filepath",
        "file",
        "target_file",
        "targetfile",
        "absolute_path",
        "absolutepath",
        "filename",
        "uri",
    }
)


def normalize_arg_key(key: str) -> str:
    """Normalize a tool-call argument key for case/separator-insensitive matching."""
    return key.lower().replace("_", "").replace("-", "")


__all__ = [
    "DEFAULT_SKILL_TOOL_NAMES",
    "DEFAULT_READ_TOOL_NAMES",
    "SKILL_NAME_ARG_KEYS",
    "READ_PATH_ARG_KEYS",
    "normalize_arg_key",
]
