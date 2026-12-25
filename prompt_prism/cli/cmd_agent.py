"""Thin facade for ``prism agent`` / ``prompt-prism agent`` CLI subcommands.

Implementation lives in the modular :mod:`prompt_prism.cli.agent` subpackage
(zero heavy scientific/provider top-level imports so CLI cold-start stays pure).
"""

from __future__ import annotations

from .agent import (
    _COMMIT_SHA_RE,
    _apply_patch_in_temp_dir,
    _emit_json,
    _git_run,
    _git_show_file,
    _handle_business_impact,
    _handle_confirm,
    _handle_consolidate,
    _handle_demo,
    _handle_distill,
    _handle_export,
    _handle_export_skills_eval,
    _handle_import,
    _handle_init,
    _handle_plan,
    _handle_schema,
    _handle_screen,
    _handle_verify_promotion,
    _load_campaign_yaml,
    _log,
    _missing_subcommand,
    _resolve_client,
    _resolve_git_context,
    _resolve_optional_client,
    _resolve_split_path,
    _run_handler,
    register_subcommands,
)

__all__ = [
    "_COMMIT_SHA_RE",
    "_apply_patch_in_temp_dir",
    "_emit_json",
    "_git_run",
    "_git_show_file",
    "_handle_business_impact",
    "_handle_confirm",
    "_handle_consolidate",
    "_handle_demo",
    "_handle_distill",
    "_handle_export",
    "_handle_export_skills_eval",
    "_handle_import",
    "_handle_init",
    "_handle_plan",
    "_handle_schema",
    "_handle_screen",
    "_handle_verify_promotion",
    "_load_campaign_yaml",
    "_log",
    "_missing_subcommand",
    "_resolve_client",
    "_resolve_git_context",
    "_resolve_optional_client",
    "_resolve_split_path",
    "_run_handler",
    "register_subcommands",
]
