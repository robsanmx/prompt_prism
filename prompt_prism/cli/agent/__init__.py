"""Modular CLI subcommand package for ``prompt-prism agent`` (zero heavy top-level imports)."""

from __future__ import annotations

from typing import Any

from .business import _handle_business_impact, register_business_subcommands
from .common import (
    _COMMIT_SHA_RE,
    _emit_json,
    _git_run,
    _git_show_file,
    _load_campaign_yaml,
    _log,
    _missing_subcommand,
    _resolve_client,
    _resolve_git_context,
    _resolve_optional_client,
    _resolve_split_path,
    _run_handler,
)
from .consolidate import (
    _handle_consolidate,
    _handle_distill,
    register_consolidate_subcommands,
)
from .import_export import (
    _handle_export,
    _handle_export_skills_eval,
    _handle_import,
    register_import_export_subcommands,
)
from .init_plan import (
    _handle_demo,
    _handle_init,
    _handle_plan,
    _handle_schema,
    register_init_plan_subcommands,
)
from .screen_confirm import (
    _handle_confirm,
    _handle_screen,
    register_screen_confirm_subcommands,
)
from .verify import (
    _apply_patch_in_temp_dir,
    _handle_verify_promotion,
    register_verify_subcommands,
)


def register_subcommands(subparsers: Any) -> None:
    """Register ``prism agent {demo, init, plan, screen, confirm, verify-promotion, import, export, export-skills-eval, business-impact, schema}``."""
    from ...agent.models import EvidenceTier

    tier_choices = [t.value for t in EvidenceTier]
    default_tier = EvidenceTier.CONFIRMATION_VALIDATED.value

    agent_parser = subparsers.add_parser(
        "agent",
        help="Audit and prune coding-agent SKILL.md, CLAUDE.md/AGENTS.md, and MCP tool definitions",
    )
    agent_parser.set_defaults(_handler=lambda _args: _missing_subcommand(agent_parser))
    agent_sub = agent_parser.add_subparsers(
        dest="agent_command", help="Agent context-rot audit commands"
    )

    register_init_plan_subcommands(
        agent_sub, tier_choices=tier_choices, default_tier=default_tier
    )
    register_screen_confirm_subcommands(agent_sub)
    register_verify_subcommands(
        agent_sub, tier_choices=tier_choices, default_tier=default_tier
    )
    register_import_export_subcommands(agent_sub)
    register_consolidate_subcommands(agent_sub, tier_choices=tier_choices)
    register_business_subcommands(agent_sub)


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
