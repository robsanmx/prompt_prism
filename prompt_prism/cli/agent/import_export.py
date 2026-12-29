"""CLI handlers and parser registration for ``agent {import, export, export-skills-eval}``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

from ...core.exit_codes import ExitCode
from .common import _log, _run_handler


def _handle_import(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.adapters.base import resolve_trace_adapter
    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.importers import (
        import_agent_traces,
        import_otel_genai,
        import_sessions,
        split_screen_holdout,
    )

    from_adk = getattr(args, "from_adk_session", None)
    from_langsmith = getattr(args, "from_langsmith", None)
    from_af = getattr(args, "from_agentforce_stdm", None)
    adapter_opt = getattr(args, "adapter", None)

    sources = [
        bool(args.from_agent_trace),
        bool(args.from_jsonl),
        bool(args.from_otel),
        bool(from_adk),
        bool(from_langsmith),
        bool(from_af),
    ]
    if sum(sources) != 1:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "Specify exactly one of --from-agent-trace, --from-jsonl, --from-otel, "
            "--from-adk-session, --from-langsmith, or --from-agentforce-stdm.",
        )

    implied_adapter: str | None = None
    source_path_str = ""
    if from_adk:
        implied_adapter, source_path_str = "adk", str(from_adk)
    elif from_langsmith:
        implied_adapter, source_path_str = "langgraph", str(from_langsmith)
    elif from_af:
        implied_adapter, source_path_str = "agentforce", str(from_af)
    elif args.from_agent_trace:
        source_path_str = str(args.from_agent_trace)
    elif args.from_otel:
        source_path_str = str(args.from_otel)
    else:
        source_path_str = str(args.from_jsonl)

    if implied_adapter and adapter_opt and adapter_opt != implied_adapter:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Conflicting --adapter={adapter_opt!r} with source implying adapter {implied_adapter!r}.",
        )
    eff_adapter = implied_adapter or adapter_opt

    preserve_trajectory = bool(getattr(args, "preserve_trajectory", False))
    include_text_turns = (
        bool(getattr(args, "include_text_turns", False)) or preserve_trajectory
    )
    dedupe = (not bool(args.no_deduplicate)) and (not preserve_trajectory)
    tools_path = Path(args.tools) if args.tools else None
    rules_path = Path(args.rules) if args.rules else None
    if eff_adapter:
        import inspect

        _log(f"Importing traces via '{eff_adapter}' adapter from {source_path_str}...")
        adapter = resolve_trace_adapter(eff_adapter)
        if (
            include_text_turns
            and "include_text_turns"
            in inspect.signature(adapter.import_traces).parameters
        ):
            import_fn: Any = adapter.import_traces
            report = import_fn(
                Path(source_path_str),
                tools_path=tools_path,
                rules_path=rules_path,
                slice_id=args.slice_id,
                deduplicate=dedupe,
                include_text_turns=include_text_turns,
                out_dir=None,
                holdout_fraction=float(args.holdout_fraction),
                seed=int(args.seed),
            )
        else:
            report = adapter.import_traces(
                Path(source_path_str),
                tools_path=tools_path,
                rules_path=rules_path,
                slice_id=args.slice_id,
                deduplicate=dedupe,
                out_dir=None,
                holdout_fraction=float(args.holdout_fraction),
                seed=int(args.seed),
            )
    elif args.from_agent_trace:
        _log(f"Importing agent-trace v1 sessions from {args.from_agent_trace}...")
        report = import_agent_traces(
            Path(args.from_agent_trace),
            default_slice_id=args.slice_id,
            deduplicate=dedupe,
            include_text_turns=include_text_turns,
            tools_path=tools_path,
            rules_path=rules_path,
        )
    elif args.from_otel:
        _log(f"Importing OTel GenAI spans from {args.from_otel}...")
        report = import_otel_genai(
            Path(args.from_otel),
            default_slice_id=args.slice_id,
            deduplicate=dedupe,
            include_text_turns=include_text_turns,
            tools_path=tools_path,
            rules_path=rules_path,
        )
    else:
        _log(f"Importing JSONL session transcripts from {args.from_jsonl}...")
        report = import_sessions(
            Path(args.from_jsonl),
            default_slice_id=args.slice_id,
            deduplicate=dedupe,
            include_text_turns=include_text_turns,
            tools_path=tools_path,
            rules_path=rules_path,
        )

    for warning in report.warnings:
        _log(f"WARNING: {warning}")

    split_res = split_screen_holdout(
        report.checkpoints,
        holdout_fraction=float(args.holdout_fraction),
        seed=int(args.seed),
        out_dir=Path(args.out_dir),
        allow_multi_turn_per_slice=not dedupe,
    )
    _log(
        f"Imported {report.sessions_imported} session(s) -> "
        f"screen={len(split_res.screen)} ({len(split_res.screen_sessions)} sessions), "
        f"holdout={len(split_res.holdout)} ({len(split_res.holdout_sessions)} sessions), "
        f"skipped={len(report.skipped)}."
    )
    return (
        {
            "ok": True,
            "command": "import",
            "source_format": report.source_format,
            "import_mode": report.import_mode,
            "include_text_turns": include_text_turns,
            "preserve_trajectory": preserve_trajectory,
            "rules_matched_checkpoints": report.rules_matched_checkpoints,
            "warnings": list(report.warnings),
            "sessions_imported": report.sessions_imported,
            "deduplicated_count": report.deduplicated_count,
            "skipped": report.skipped,
            "screen_count": len(split_res.screen),
            "holdout_count": len(split_res.holdout),
            "screen_sessions": split_res.screen_sessions,
            "holdout_sessions": split_res.holdout_sessions,
            "screen_path": split_res.screen_path,
            "holdout_path": split_res.holdout_path,
            "screen_partition_sha256": split_res.screen_partition_sha256,
            "holdout_partition_sha256": split_res.holdout_partition_sha256,
        },
        int(ExitCode.OK),
    )


def _handle_export(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.importers import (
        export_promptfoo,
        export_skills_eval,
        load_checkpoints_jsonl,
    )

    checkpoints = load_checkpoints_jsonl(Path(args.checkpoints))
    if args.format == "agentforce-test":
        from ...agent.adapters.agentforce import export_agentforce_testing_center

        _log(
            f"Exporting Agentforce Testing Center bundle ({len(checkpoints)} cases) to {args.out_dir}..."
        )
        exported = export_agentforce_testing_center(
            repo_root=Path(args.repo),
            patch_path=Path(args.patch),
            checkpoints_path=Path(args.checkpoints),
            out_dir=Path(args.out_dir),
            agent_name=getattr(args, "agent_name", None),
        )
        _log(
            f"Exported Agentforce Testing Center spec ({exported.get('case_count', len(checkpoints))} cases), baseline/, and winner/."
        )
    elif args.format == "promptfoo":
        _log(
            f"Exporting 2-arm Promptfoo bundle ({len(checkpoints)} cases) to {args.out_dir}..."
        )
        exported = export_promptfoo(
            repo_root=Path(args.repo),
            patch_path=Path(args.patch),
            checkpoints_path=checkpoints,
            out_dir=Path(args.out_dir),
            model_id=args.model,
            surface_type=args.surface,
        )
        _log(
            f"Exported promptfooconfig.yaml ({exported['case_count']} cases), baseline/, and winner/."
        )
    else:
        _log(
            f"Exporting 2-arm skills eval bundle ({len(checkpoints)} cases) to {args.out_dir}..."
        )
        exported = export_skills_eval(
            repo_root=Path(args.repo),
            candidate_patch=Path(args.patch),
            checkpoints=checkpoints,
            out_dir=Path(args.out_dir),
            skill_name=args.skill_name,
        )
        _log(
            f"Exported cases.json ({exported['case_count']} cases), baseline/, and winner/."
        )
    return (
        {"ok": True, "command": "export", "format": args.format, **exported},
        int(ExitCode.OK),
    )


def _handle_export_skills_eval(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.importers import export_skills_eval, load_checkpoints_jsonl

    checkpoints = load_checkpoints_jsonl(Path(args.checkpoints))
    _log(
        f"Exporting 2-arm skills eval bundle ({len(checkpoints)} cases) to {args.out_dir}..."
    )
    exported = export_skills_eval(
        repo_root=Path(args.repo),
        candidate_patch=Path(args.patch),
        checkpoints=checkpoints,
        out_dir=Path(args.out_dir),
        skill_name=args.skill_name,
    )
    _log(
        f"Exported cases.json ({exported['case_count']} cases), baseline/, and winner/."
    )
    return ({"ok": True, "command": "export-skills-eval", **exported}, int(ExitCode.OK))


def register_import_export_subcommands(agent_sub: Any) -> None:
    """Register ``import``, ``export``, and ``export-skills-eval`` on ``agent_sub``."""
    # agent import
    p_imp = agent_sub.add_parser(
        "import",
        help="Import .agent-traces/ v1 sessions, JSONL transcripts, or OTel GenAI spans into session-stratified splits",
    )
    p_imp.add_argument(
        "--from-agent-trace",
        type=str,
        default=None,
        help="Path to .agent-traces/ session or parent directory (default: none)",
    )
    p_imp.add_argument(
        "--from-jsonl",
        type=str,
        default=None,
        help="Path to Claude Code / Codex JSONL transcript file or directory (default: none)",
    )
    p_imp.add_argument(
        "--from-otel",
        type=str,
        default=None,
        help="Path to OpenTelemetry GenAI semantic convention JSONL/JSON span file or directory (default: none)",
    )
    p_imp.add_argument(
        "--from-adk-session",
        type=str,
        default=None,
        help="Path to Google ADK .evalset.json, Session JSON/JSONL, or ADK OTel spans (default: none)",
    )
    p_imp.add_argument(
        "--from-langsmith",
        type=str,
        default=None,
        help="Path to LangSmith run-tree JSONL/JSON or LangGraph OTel spans (default: none)",
    )
    p_imp.add_argument(
        "--from-agentforce-stdm",
        type=str,
        default=None,
        help="Path to Salesforce Data Cloud STDM JSONL/CSV export (default: none)",
    )
    p_imp.add_argument(
        "--adapter",
        type=str,
        choices=("adk", "langgraph", "agentforce"),
        default=None,
        help="Optional trace adapter override (adk, langgraph, agentforce) for --from-otel/--from-jsonl (default: none)",
    )
    p_imp.add_argument(
        "--tools",
        type=str,
        default=None,
        help="Optional OpenAI, MCP, or Anthropic tools JSON file to attach normalized tools[] and arg schemas (default: none)",
    )
    p_imp.add_argument(
        "--rules",
        type=str,
        default=None,
        help="Optional YAML/JSON deterministic rubric rules file enriching checkpoints with expected/forbidden tools and arg schemas (default: none)",
    )
    p_imp.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for screen.jsonl & holdout.jsonl",
    )
    p_imp.add_argument(
        "--slice-id",
        type=str,
        default="default",
        help="Default slice_id assigned when trace metadata omits one (default: default)",
    )
    p_imp.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.5,
        help="Fraction of distinct sessions routed to holdout.jsonl in (0, 1) (default: 0.5)",
    )
    p_imp.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic hash seed for session-level screen/holdout splitting (default: 42)",
    )
    p_imp.add_argument(
        "--no-deduplicate",
        action="store_true",
        help="Keep multiple checkpoints per (session_id, slice_id) instead of deduplicating",
    )
    p_imp.add_argument(
        "--include-text-turns",
        action="store_true",
        help="Emit checkpoints for text-only / non-tool assistant turns (JSONL, agent-trace, and OTel imports)",
    )
    p_imp.add_argument(
        "--preserve-trajectory",
        action="store_true",
        help="Preserve full multi-turn trajectories (enables --no-deduplicate and --include-text-turns)",
    )
    p_imp.set_defaults(_handler=lambda a: _run_handler(_handle_import, a))

    # agent export (unified exporter: promptfoo or skills-eval)
    p_export = agent_sub.add_parser(
        "export",
        help="Export 2-arm (baseline vs winner) eval bundles in Promptfoo, skills-eval, or Agentforce Testing Center format",
    )
    p_export.add_argument(
        "--format",
        type=str,
        choices=("promptfoo", "skills-eval", "agentforce-test"),
        required=True,
        help="Target 2-arm export format: promptfoo, skills-eval, or agentforce-test",
    )
    p_export.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Target repository root containing baseline artifacts (default: .)",
    )
    p_export.add_argument(
        "--patch", type=str, required=True, help="Path to candidate.patch"
    )
    p_export.add_argument(
        "--checkpoints", type=str, required=True, help="Path to checkpoints JSONL"
    )
    p_export.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for baseline/, winner/, and eval config",
    )
    p_export.add_argument(
        "--model",
        type=str,
        default="openai:gpt-4o-mini",
        help="Provider/model identifier for promptfoo export (default: openai:gpt-4o-mini)",
    )
    p_export.add_argument(
        "--skill-name",
        type=str,
        default=None,
        help="Optional default skill_name metadata for skills-eval export (default: inferred per checkpoint)",
    )
    p_export.add_argument(
        "--agent-name",
        type=str,
        default=None,
        help="Optional agent name metadata for agentforce-test export (default: inferred)",
    )
    p_export.add_argument(
        "--surface",
        type=str,
        choices=(
            "skill_md",
            "instructions_md",
            "mcp_tools",
            "adk_memory_json",
            "langmem_store_json",
            "agentforce_xml",
        ),
        default=None,
        help="Optional explicit surface type for promptfoo export (default: auto-detected)",
    )
    p_export.set_defaults(_handler=lambda a: _run_handler(_handle_export, a))

    # agent export-skills-eval (backward-compatible alias)
    p_exp = agent_sub.add_parser(
        "export-skills-eval",
        help="Export 2-arm (baseline vs winner) cases.json and fixtures for agent-strace skills eval",
    )
    p_exp.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Target repository root containing baseline skill artifacts (default: .)",
    )
    p_exp.add_argument(
        "--patch", type=str, required=True, help="Path to candidate.patch"
    )
    p_exp.add_argument(
        "--checkpoints", type=str, required=True, help="Path to checkpoints JSONL"
    )
    p_exp.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for cases.json + baseline/ + winner/",
    )
    p_exp.add_argument(
        "--skill-name",
        type=str,
        default=None,
        help="Optional default skill_name metadata written into cases.json (default: inferred per checkpoint)",
    )
    p_exp.set_defaults(_handler=lambda a: _run_handler(_handle_export_skills_eval, a))


__all__ = [
    "_handle_export",
    "_handle_export_skills_eval",
    "_handle_import",
    "register_import_export_subcommands",
]
