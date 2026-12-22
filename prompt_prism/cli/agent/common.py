"""Shared CLI helpers for ``prompt-prism agent`` subcommands.

Git/patch and campaign-YAML helpers are re-exported directly from the canonical
:mod:`prompt_prism.agent._audit_verify` module (zero heavy scientific/provider
top-level imports).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, NoReturn, Tuple

from ...agent._audit_verify import (
    _COMMIT_SHA_RE,
    _git_run,
    _git_show_file,
    _resolve_git_context,
)
from ...agent._audit_verify import load_campaign_yaml as _load_campaign_yaml
from ...core.exit_codes import ExitCode


def _missing_subcommand(parser: argparse.ArgumentParser) -> NoReturn:
    parser.print_help(sys.stderr)
    sys.exit(int(ExitCode.INVALID_SCHEMA))


def _log(message: str) -> None:
    """Write human-readable progress exclusively to stderr."""
    print(f"[prism agent] {message}", file=sys.stderr)


def _emit_json(payload: Dict[str, Any], *, compact: bool = False) -> None:
    """Emit structured machine-readable JSON exclusively to stdout."""
    if compact:
        print(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _run_handler(
    fn: Callable[[argparse.Namespace], Tuple[Any, int]],
    args: argparse.Namespace,
) -> None:
    """Run an agent CLI handler with deterministic JSON stdout + exit codes."""
    from pydantic import ValidationError

    from ...agent.errors import AgentHarnessError, ErrorCode

    try:
        output, exit_code = fn(args)
        if isinstance(output, str):
            print(output)
        else:
            _emit_json(output)
        if exit_code != int(ExitCode.OK):
            sys.exit(exit_code)
    except AgentHarnessError as exc:
        _log(f"ERROR [{exc.code.value}]: {exc.message}")
        _emit_json({"ok": False, "error": exc.to_dict()})
        sys.exit(exc.exit_code)
    except ImportError as exc:
        msg = str(exc)
        if "litellm" in msg.lower() and "prompt-prism[cloud]" not in msg:
            msg = f"{msg} (install with: pip install 'prompt-prism[cloud]')"
        err = AgentHarnessError.from_code(ErrorCode.PROVIDER_ERROR, msg)
        _log(f"ERROR [{err.code.value}]: {err.message}")
        _emit_json({"ok": False, "error": err.to_dict()})
        sys.exit(err.exit_code)
    except (
        ValidationError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
    ) as exc:
        err = AgentHarnessError.from_code(ErrorCode.INVALID_SCHEMA, str(exc))
        _log(f"ERROR [{err.code.value}]: {err.message}")
        _emit_json({"ok": False, "error": err.to_dict()})
        sys.exit(err.exit_code)
    except FileNotFoundError as exc:
        err = AgentHarnessError.from_code(ErrorCode.SPAN_NOT_FOUND, str(exc))
        _log(f"ERROR [{err.code.value}]: {err.message}")
        _emit_json({"ok": False, "error": err.to_dict()})
        sys.exit(err.exit_code)
    except OSError as exc:
        err = AgentHarnessError.from_code(
            ErrorCode.PROVIDER_ERROR,
            str(exc),
            {"errno": exc.errno},
        )
        _log(f"ERROR [{err.code.value}]: {err.message}")
        _emit_json({"ok": False, "error": err.to_dict()})
        sys.exit(err.exit_code)


def _resolve_split_path(
    explicit: str | None,
    campaign_val: str | None,
    *,
    campaign_path: Path,
    repo_root: Path,
    label: str,
) -> Path:
    from ...agent.errors import AgentHarnessError, ErrorCode

    raw = explicit or campaign_val
    if not raw:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Missing {label} checkpoints path; pass --{label} or set {label}_path in campaign.yaml.",
        )
    p = Path(raw)
    if p.is_file():
        return p
    for base in (campaign_path.parent, repo_root):
        cand = base / raw
        if cand.is_file():
            return cand
    raise AgentHarnessError.from_code(
        ErrorCode.SPAN_NOT_FOUND,
        f"{label} checkpoints file not found: {raw}",
        {"path": str(raw)},
    )


def _resolve_optional_client(client_spec: str | None) -> Any:
    if not client_spec:
        return None
    from ..client_loader import load_client_from_spec

    return load_client_from_spec(client_spec)


def _resolve_client(client_spec: str | None, *, use_mock: bool = False) -> Any:
    from ...agent.errors import AgentHarnessError, ErrorCode

    if use_mock and client_spec:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "--mock and --client are mutually exclusive.",
        )
    if use_mock:
        from ...agent.mock import ClauseAwareMockClient

        return ClauseAwareMockClient()
    return _resolve_optional_client(client_spec)


__all__ = [
    "_COMMIT_SHA_RE",
    "_emit_json",
    "_git_run",
    "_git_show_file",
    "_load_campaign_yaml",
    "_log",
    "_missing_subcommand",
    "_resolve_client",
    "_resolve_git_context",
    "_resolve_optional_client",
    "_resolve_split_path",
    "_run_handler",
]
