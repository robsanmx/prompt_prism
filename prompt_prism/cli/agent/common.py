"""Shared stdlib-only CLI helpers for ``prompt-prism agent`` subcommands."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, NoReturn, Sequence, Tuple

from ...core.exit_codes import ExitCode

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")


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


def _load_campaign_yaml(path: Path) -> Any:
    """Load and validate a ``CampaignSpecV1`` from YAML or JSON."""
    import yaml

    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.models import CampaignSpecV1

    if not path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Campaign file not found: {path}",
            {"campaign_path": str(path)},
        )
    raw_text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Failed to parse campaign YAML '{path}': {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Campaign file '{path}' must decode to a mapping.",
        )
    return CampaignSpecV1.model_validate(data)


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


def _git_run(repo_root: Path, git_args: Sequence[str]) -> Tuple[int, str, str]:
    from ...agent.patch_utils import run_git

    proc = run_git(repo_root, git_args)
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", errors="replace"),
        proc.stderr.decode("utf-8", errors="replace"),
    )


def _resolve_git_context(repo_root: Path, base_ref: str) -> Tuple[Path, str, str]:
    """Return ``(git_toplevel, rel_prefix, base_commit_sha)`` for ``repo_root`` at ``base_ref``."""
    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.patch_utils import validate_git_ref

    safe_ref = validate_git_ref(base_ref)
    if not repo_root.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Repository directory not found: '{repo_root}'.",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    rc_top, out_top, err_top = _git_run(repo_root, ["rev-parse", "--show-toplevel"])
    if rc_top != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"'{repo_root}' is not inside a git repository: {err_top.strip()}",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    git_top = Path(out_top.strip()).resolve()
    try:
        rel_sub = repo_root.resolve().relative_to(git_top).as_posix()
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Cannot compute repo prefix relative to git root '{git_top}': {exc}",
        ) from exc
    prefix = "" if rel_sub in ("", ".") else f"{rel_sub}/"

    rc_sha, out_sha, err_sha = _git_run(
        git_top,
        ["rev-parse", "--verify", "--end-of-options", f"{safe_ref}^{{commit}}"],
    )
    resolved_sha = out_sha.strip()
    if rc_sha != 0 or not _COMMIT_SHA_RE.fullmatch(resolved_sha):
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Cannot resolve git base ref '{base_ref}': {err_sha.strip()}",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    return git_top, prefix, resolved_sha


def _git_show_file(git_top: Path, base_commit_sha: str, git_rel_path: str) -> str:
    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.models import _validate_rel_path
    from ...agent.patch_utils import validate_git_ref

    safe_sha = validate_git_ref(base_commit_sha)
    if not _COMMIT_SHA_RE.fullmatch(safe_sha):
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Expected resolved 40/64-hex commit SHA for git show, got {base_commit_sha!r}.",
            {"base_commit_sha": base_commit_sha, "path": git_rel_path},
        )
    try:
        norm_rel = _validate_rel_path(git_rel_path)
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Invalid repository path for git show: {git_rel_path!r}: {exc}",
            {"base_commit_sha": safe_sha, "path": git_rel_path},
        ) from exc
    spec = f"{safe_sha}:{norm_rel}"
    rc, out, err = _git_run(git_top, ["show", "--end-of-options", spec])
    if rc != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Failed to read '{spec}' via git show: {err.strip()}",
            {"base_commit_sha": safe_sha, "path": norm_rel},
        )
    return out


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
