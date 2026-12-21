"""Hardened git subprocess, ref validation, and unified-patch verification utilities."""

from __future__ import annotations

import os
import re

# Fixed-arg git invocations with shell=False only.
import subprocess  # nosec B404
import unicodedata
from pathlib import Path, PurePosixPath
from typing import AbstractSet, Mapping, Sequence

from .errors import AgentHarnessError, ErrorCode
from .models import _validate_rel_path

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_INDEX_HEADER_RE = re.compile(r"^index [0-9a-fA-F]+\.\.[0-9a-fA-F]+(?: ([0-7]+))?$")
_ALLOWED_FILE_MODES = frozenset({"100644", "100755"})
_FORBIDDEN_HEADER_PREFIXES = (
    ("GIT binary patch", "Binary patches are forbidden."),
    ("Binary files ", "Binary file diffs are forbidden."),
    ("new file mode ", "Creating new files in patches is forbidden."),
    ("deleted file mode ", "Deleting files in patches is forbidden."),
    ("old mode ", "Changing file modes in patches is forbidden."),
    ("new mode ", "Changing file modes in patches is forbidden."),
    ("mode ", "Changing file modes in patches is forbidden."),
    ("rename from ", "Renaming files in patches is forbidden."),
    ("rename to ", "Renaming files in patches is forbidden."),
    ("copy from ", "Copying files in patches is forbidden."),
    ("copy to ", "Copying files in patches is forbidden."),
    ("similarity index ", "Rename/copy similarity headers are forbidden."),
    ("dissimilarity index ", "Rename/copy dissimilarity headers are forbidden."),
)


def run_git(
    cwd: Path,
    args: Sequence[str],
    *,
    input_text: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[bytes]:
    """Execute ``git`` safely with ``shell=False``, bounded timeout, and structured errors."""
    cmd = ["git", *args]
    input_bytes = input_text.encode("utf-8") if input_text is not None else None
    proc_env = dict(env) if env is not None else None
    try:
        # Fixed-arg git command with shell=False.
        return subprocess.run(  # nosec B603
            cmd,
            cwd=str(Path(cwd)),
            input=input_bytes,
            env=proc_env,
            capture_output=True,
            shell=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.PROVIDER_ERROR,
            "git executable not found",
            {"args": list(args)},
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.PROVIDER_ERROR,
            f"git command timed out after {timeout}s",
            {"args": list(args), "timeout": timeout},
        ) from exc


def validate_git_ref(base_ref: str) -> str:
    """Validate that a git ref is non-empty, not flag-like, and free of control/whitespace chars."""
    if not isinstance(base_ref, str) or not base_ref:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Invalid empty git ref: {base_ref!r}.",
            {"base_ref": base_ref},
        )
    if base_ref.startswith("-"):
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Git ref must not start with '-': {base_ref!r}.",
            {"base_ref": base_ref},
        )
    for ch in base_ref:
        if (
            ch == "\x00"
            or ch.isspace()
            or ord(ch) < 0x20
            or ord(ch) == 0x7F
            or unicodedata.category(ch).startswith("C")
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"Git ref contains disallowed whitespace or control characters: {base_ref!r}.",
                {"base_ref": base_ref},
            )
    return base_ref


def _validate_patch_rel_path(raw_path: str) -> str:
    if (
        not raw_path
        or raw_path != raw_path.strip()
        or "\\" in raw_path
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_path)
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Unsafe relative path in patch: {raw_path!r}.",
            {"path": raw_path},
        )
    try:
        norm = _validate_rel_path(raw_path)
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Unsafe relative path in patch: {raw_path!r}.",
            {"path": raw_path},
        ) from exc
    if any(part in ("", ".", "..") for part in norm.split("/")):
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Non-canonical relative path in patch: {raw_path!r}.",
            {"path": raw_path},
        )
    return norm


def _normalize_allowed_paths(allowed_paths: AbstractSet[str]) -> set[str]:
    normalized: set[str] = set()
    for raw in allowed_paths:
        try:
            norm = PurePosixPath(_validate_rel_path(raw)).as_posix()
        except ValueError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Invalid allowed path: {raw!r}.",
                {"path": raw},
            ) from exc
        if norm in ("", ".") or any(
            part in ("", ".", "..") for part in norm.split("/")
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Non-canonical allowed path: {raw!r}.",
                {"path": raw},
            )
        normalized.add(norm)
    return normalized


def _parse_diff_git_header(line: str) -> tuple[str, str]:
    rest = line[len("diff --git ") :]
    if not rest.startswith("a/"):
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Unsupported diff --git header (expected a/<path> b/<path>): {line!r}.",
        )
    # Exact symmetry check handles paths containing spaces cleanly.
    if (len(rest) - 5) % 2 == 0 and len(rest) >= 7:
        p_len = (len(rest) - 5) // 2
        if rest[2 + p_len : 5 + p_len] == " b/":
            left = rest[2 : 2 + p_len]
            right = rest[5 + p_len :]
            if left == right:
                return left, right
    if " b/" in rest:
        left_part, right_part = rest.split(" b/", 1)
        return left_part[2:], right_part
    raise AgentHarnessError.from_code(
        ErrorCode.ARTIFACT_HASH_MISMATCH,
        f"Malformed diff --git header: {line!r}.",
    )


def _check_path_allowed(
    raw_path: str, allowed_set: set[str] | None, *, label: str
) -> str:
    norm = _validate_patch_rel_path(raw_path)
    if allowed_set is not None and norm not in allowed_set:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Patch {label} references disallowed path {norm!r}.",
            {"path": norm, "allowed_paths": sorted(allowed_set)},
        )
    return norm


def validate_unified_patch(
    patch_bytes: bytes, allowed_paths: AbstractSet[str] | None = None
) -> None:
    """Statically validate that a unified git diff only edits text files in ``allowed_paths``."""
    if not isinstance(patch_bytes, (bytes, bytearray)):
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Patch payload must be bytes.",
        )
    raw_bytes = bytes(patch_bytes)
    if b"\x00" in raw_bytes:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Patch contains NUL bytes.",
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Patch is not valid UTF-8: {exc}",
        ) from exc

    allowed_set = (
        _normalize_allowed_paths(allowed_paths) if allowed_paths is not None else None
    )
    if not text.strip():
        return

    saw_diff_header = False
    current_path: str | None = None
    saw_minus = False
    saw_plus = False
    in_hunk = False
    old_rem = 0
    new_rem = 0
    after_hunk = False

    for line in text.splitlines():
        if in_hunk:
            if line.startswith("\\ "):
                continue
            if line.startswith(" ") or line == "":
                old_rem -= 1
                new_rem -= 1
            elif line.startswith("-"):
                old_rem -= 1
            elif line.startswith("+"):
                new_rem -= 1
            else:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Malformed unified diff hunk line: {line!r}.",
                )
            if old_rem < 0 or new_rem < 0:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    "Unified diff hunk line count exceeded header bounds.",
                )
            if old_rem == 0 and new_rem == 0:
                in_hunk = False
                after_hunk = True
            continue

        if not line:
            continue
        if after_hunk and line.startswith("\\ "):
            continue
        after_hunk = False

        for prefix, reason in _FORBIDDEN_HEADER_PREFIXES:
            if line == prefix or line.startswith(prefix):
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Forbidden patch directive ({reason}): {line!r}.",
                )

        if line.startswith("diff --git "):
            left_raw, right_raw = _parse_diff_git_header(line)
            left = _check_path_allowed(left_raw, allowed_set, label="diff --git old")
            right = _check_path_allowed(right_raw, allowed_set, label="diff --git new")
            if left != right:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Patch diff --git paths differ (rename/copy forbidden): {left!r} -> {right!r}.",
                    {"old_path": left, "new_path": right},
                )
            current_path = left
            saw_diff_header = True
            saw_minus = False
            saw_plus = False
            continue

        if current_path is None:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Patch content outside diff --git section is forbidden: {line!r}.",
            )

        if line.startswith("index "):
            idx_match = _INDEX_HEADER_RE.match(line)
            if idx_match is None:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Malformed patch index header: {line!r}.",
                )
            mode = idx_match.group(1)
            if mode is not None and mode not in _ALLOWED_FILE_MODES:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Disallowed file mode {mode!r} in patch (symlinks/gitlinks forbidden).",
                    {"mode": mode, "path": current_path},
                )
            continue

        if line.startswith("--- "):
            raw_from = line[4:].split("\t", 1)[0]
            if raw_from == "/dev/null" or not raw_from.startswith("a/"):
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Disallowed --- header in patch: {line!r}.",
                )
            from_path = _check_path_allowed(raw_from[2:], allowed_set, label="---")
            if from_path != current_path:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Patch --- path {from_path!r} does not match diff --git path {current_path!r}.",
                )
            saw_minus = True
            continue

        if line.startswith("+++ "):
            raw_to = line[4:].split("\t", 1)[0]
            if raw_to == "/dev/null" or not raw_to.startswith("b/"):
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Disallowed +++ header in patch: {line!r}.",
                )
            to_path = _check_path_allowed(raw_to[2:], allowed_set, label="+++")
            if to_path != current_path:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Patch +++ path {to_path!r} does not match diff --git path {current_path!r}.",
                )
            saw_plus = True
            continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match is not None:
            if not (saw_minus and saw_plus):
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    "Unified diff hunk encountered before ---/+++ headers.",
                )
            old_rem = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            new_rem = int(hunk_match.group(4)) if hunk_match.group(4) is not None else 1
            in_hunk = old_rem > 0 or new_rem > 0
            continue

        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Unsupported or disallowed patch header line: {line!r}.",
        )

    if in_hunk:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Truncated unified diff hunk reached EOF before expected line count.",
        )
    if not saw_diff_header:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Patch is missing a valid diff --git header.",
        )


def verify_patch_with_git_apply(
    tmp_root: Path, patch_path: Path, allowed_paths: AbstractSet[str]
) -> None:
    """Verify patch metadata using two separate ``git apply`` invocations (Apple Git safe)."""
    allowed_set = _normalize_allowed_paths(allowed_paths)
    resolved_patch = Path(patch_path).resolve()
    raw_bytes = resolved_patch.read_bytes()
    if b"\x00" in raw_bytes:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Patch contains NUL bytes.",
        )
    if not raw_bytes.strip():
        return

    # Run --summary and --numstat -z separately: Apple Git mixes NUL and newline
    # delimiters when both flags are combined in a single invocation.
    summary_proc = run_git(tmp_root, ["apply", "--summary", "--", str(resolved_patch)])
    if summary_proc.returncode != 0:
        err_msg = summary_proc.stderr.decode("utf-8", errors="replace").strip()
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"git apply --summary rejected patch: {err_msg}",
        )
    if summary_proc.stdout != b"":
        summary_text = summary_proc.stdout.decode("utf-8", errors="replace").strip()
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Patch performs disallowed create/delete/rename/copy/mode operations: {summary_text}",
            {"summary": summary_text},
        )

    numstat_proc = run_git(
        tmp_root, ["apply", "--numstat", "-z", "--", str(resolved_patch)]
    )
    if numstat_proc.returncode != 0:
        err_msg = numstat_proc.stderr.decode("utf-8", errors="replace").strip()
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"git apply --numstat -z rejected patch: {err_msg}",
        )
    out = numstat_proc.stdout
    if not out or not out.endswith(b"\x00"):
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "git apply --numstat -z returned empty or malformed output for non-empty patch.",
        )

    records = out.split(b"\x00")[:-1]
    if not records:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "git apply --numstat -z reported zero modified files for non-empty patch.",
        )

    for rec_bytes in records:
        try:
            rec = rec_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Non-UTF-8 path in git apply --numstat output: {exc}",
            ) from exc
        parts = rec.split("\t", 2)
        if len(parts) != 3:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Malformed git apply --numstat record: {rec!r}.",
            )
        added, deleted, raw_path = parts
        if added == "-" or deleted == "-":
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Binary patch hunk rejected for path {raw_path!r}.",
                {"path": raw_path},
            )
        if not (added.isdigit() and deleted.isdigit()):
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Unexpected git apply --numstat counters ({added!r}, {deleted!r}) for {raw_path!r}.",
            )
        _check_path_allowed(raw_path, allowed_set, label="git apply --numstat")


def verify_workspace_tree_post_apply(
    tmp_root: Path, expected_files: AbstractSet[str]
) -> None:
    """Assert zero symlinks and exact relative file set equality in ``tmp_root`` (excluding ``.git``)."""
    expected_set = _normalize_allowed_paths(expected_files)
    root = Path(tmp_root).resolve()
    actual_rel_paths: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        if cur == root and ".git" in dirnames:
            dirnames.remove(".git")
        for dname in dirnames:
            dpath = cur / dname
            if dpath.is_symlink():
                rel = dpath.relative_to(root).as_posix()
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Symlink directory detected after patch apply: {rel!r}.",
                    {"path": rel},
                )
        for fname in filenames:
            fpath = cur / fname
            rel = fpath.relative_to(root).as_posix()
            if fpath.is_symlink():
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Symlink file detected after patch apply: {rel!r}.",
                    {"path": rel},
                )
            if not fpath.is_file():
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Non-regular file detected after patch apply: {rel!r}.",
                    {"path": rel},
                )
            actual_rel_paths.add(rel)

    if actual_rel_paths != expected_set:
        unexpected = sorted(actual_rel_paths - expected_set)
        missing = sorted(expected_set - actual_rel_paths)
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            f"Post-apply workspace file set mismatch (unexpected={unexpected}, missing={missing}).",
            {"unexpected_files": unexpected, "missing_files": missing},
        )


__all__ = [
    "run_git",
    "validate_git_ref",
    "validate_unified_patch",
    "verify_patch_with_git_apply",
    "verify_workspace_tree_post_apply",
]
