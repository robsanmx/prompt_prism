#!/usr/bin/env python3
"""Pre-publish release integrity verifier for PromptPrism.

Verifies:
1. Version equality (SemVer) across:
   - ``pyproject.toml`` (``[project].version``)
   - ``prompt_prism/_version.py`` (``_FALLBACK_VERSION``)
   - ``.claude-plugin/plugin.json`` (``version``)
   - ``.claude-plugin/marketplace.json`` (top-level + every ``plugins[*].version``)
   - Top ``## [X.Y.Z]`` heading in ``CHANGELOG.md``
2. Optional ``--check-dist <dir>`` inspecting built ``.whl`` / ``.tar.gz`` archives for:
   - ``prompt_prism/py.typed``
   - ``prompt_prism/__main__.py``
   - ``prompt_prism/agent/fixtures/warehouse_query/{SKILL.md,screen.jsonl,holdout.jsonl}``
   - Canonical ``skills/prompt-prism/SKILL.md`` (in sdist ``.tar.gz``)
   - ZERO ``.db`` / ``.sqlite`` / ``.sqlite3`` / ``.png`` / ``graphify-out`` / ``.codegraph`` / ``.env`` contamination
3. Optional ``--verify-benchmarks`` invoking ``benchmarks/real_agent_audit/verify_all.py``
   offline with all provider API keys stripped.

Usage:
    python scripts/release_check.py
    python scripts/release_check.py --verify-benchmarks
    python scripts/release_check.py --check-dist dist --verify-benchmarks
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[A-Za-z0-9.+-]*)?$")
FALLBACK_VERSION_RE = re.compile(
    r'^\s*_FALLBACK_VERSION\s*(?::\s*[^=]+)?=\s*["\']([^"\']+)["\']', re.MULTILINE
)
CHANGELOG_HEADING_RE = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)

WHEEL_REQUIRED_PATHS: Tuple[str, ...] = (
    "prompt_prism/py.typed",
    "prompt_prism/__main__.py",
    "prompt_prism/agent/fixtures/warehouse_query/SKILL.md",
    "prompt_prism/agent/fixtures/warehouse_query/screen.jsonl",
    "prompt_prism/agent/fixtures/warehouse_query/holdout.jsonl",
)

SDIST_REQUIRED_PATHS: Tuple[str, ...] = (
    *WHEEL_REQUIRED_PATHS,
    "skills/prompt-prism/SKILL.md",
)

FORBIDDEN_SUFFIXES: Tuple[str, ...] = (".db", ".sqlite", ".sqlite3", ".png")
FORBIDDEN_SEGMENTS: Tuple[str, ...] = ("graphify-out", ".codegraph")


def _normalize_member_path(member_path: str) -> str:
    norm = member_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def _is_contaminated_member(member_path: str) -> Optional[str]:
    """Return a contamination reason if ``member_path`` is forbidden, else ``None``."""
    norm = _normalize_member_path(member_path)
    if not norm or norm.endswith("/"):
        return None
    parts = [p for p in norm.split("/") if p]
    lower_parts = [p.lower() for p in parts]

    for seg in FORBIDDEN_SEGMENTS:
        if seg in lower_parts:
            return f"forbidden directory '{seg}'"

    basename = parts[-1]
    basename_low = basename.lower()
    if basename_low == ".env" or basename_low.startswith(".env."):
        return "forbidden .env file"

    for suffix in FORBIDDEN_SUFFIXES:
        if basename_low.endswith(suffix):
            return f"forbidden suffix '{suffix}'"

    return None


def check_versions(repo_root: Path) -> Dict[str, Any]:
    """Verify SemVer validity and exact equality across all release manifests."""
    errors: List[str] = []
    versions: Dict[str, Optional[str]] = {}

    # 1. pyproject.toml
    pyproject_path = repo_root / "pyproject.toml"
    if not pyproject_path.is_file():
        errors.append(f"Missing {pyproject_path}")
        versions["pyproject.toml"] = None
    else:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        proj_ver = data.get("project", {}).get("version")
        versions["pyproject.toml"] = str(proj_ver).strip() if proj_ver else None

    # 2. prompt_prism/_version.py
    version_py = repo_root / "prompt_prism" / "_version.py"
    if not version_py.is_file():
        errors.append(f"Missing {version_py}")
        versions["prompt_prism/_version.py"] = None
    else:
        v_text = version_py.read_text(encoding="utf-8")
        m_ver = FALLBACK_VERSION_RE.search(v_text)
        if not m_ver:
            errors.append(f"Could not parse _FALLBACK_VERSION in {version_py}")
            versions["prompt_prism/_version.py"] = None
        else:
            versions["prompt_prism/_version.py"] = m_ver.group(1).strip()

    # 3. .claude-plugin/plugin.json
    plugin_path = repo_root / ".claude-plugin" / "plugin.json"
    if not plugin_path.is_file():
        errors.append(f"Missing {plugin_path}")
        versions[".claude-plugin/plugin.json"] = None
    else:
        plugin_data = json.loads(plugin_path.read_text(encoding="utf-8"))
        pv = plugin_data.get("version")
        versions[".claude-plugin/plugin.json"] = str(pv).strip() if pv else None

    # 4. .claude-plugin/marketplace.json
    marketplace_path = repo_root / ".claude-plugin" / "marketplace.json"
    if not marketplace_path.is_file():
        errors.append(f"Missing {marketplace_path}")
        versions[".claude-plugin/marketplace.json"] = None
    else:
        mp_data = json.loads(marketplace_path.read_text(encoding="utf-8"))
        mp_ver = mp_data.get("version")
        versions[".claude-plugin/marketplace.json"] = (
            str(mp_ver).strip() if mp_ver else None
        )
        plugins = mp_data.get("plugins")
        if not isinstance(plugins, list) or not plugins:
            errors.append(".claude-plugin/marketplace.json has empty 'plugins' list")
        else:
            for idx, entry in enumerate(plugins):
                ev = entry.get("version") if isinstance(entry, dict) else None
                versions[f".claude-plugin/marketplace.json:plugins[{idx}]"] = (
                    str(ev).strip() if ev else None
                )

    # 5. CHANGELOG.md top ## [X.Y.Z] heading
    changelog_path = repo_root / "CHANGELOG.md"
    if not changelog_path.is_file():
        errors.append(f"Missing {changelog_path}")
        versions["CHANGELOG.md"] = None
    else:
        cl_text = changelog_path.read_text(encoding="utf-8")
        m_cl = CHANGELOG_HEADING_RE.search(cl_text)
        if not m_cl:
            errors.append(
                f"No top-level '## [X.Y.Z]' version heading found in {changelog_path}"
            )
            versions["CHANGELOG.md"] = None
        else:
            versions["CHANGELOG.md"] = m_cl.group(1).strip()

    expected = versions.get("pyproject.toml")
    if not expected or not SEMVER_RE.match(expected):
        errors.append(
            f"Declared pyproject.toml version {expected!r} is missing or not valid SemVer"
        )

    for source, found in versions.items():
        if found is None:
            errors.append(f"Missing version in {source}")
        elif not SEMVER_RE.match(found):
            errors.append(f"Non-SemVer version {found!r} in {source}")
        elif expected and found != expected:
            errors.append(
                f"Version mismatch in {source}: found {found!r}, expected {expected!r}"
            )

    return {
        "ok": len(errors) == 0,
        "expected_version": expected,
        "versions": versions,
        "errors": errors,
    }


def _strip_sdist_prefix(member_name: str) -> str:
    norm = _normalize_member_path(member_name)
    if "/" not in norm:
        return norm
    return norm.split("/", 1)[1]


def _inspect_wheel(whl_path: Path) -> Dict[str, Any]:
    with zipfile.ZipFile(whl_path, "r") as zf:
        members = [name.replace("\\", "/") for name in zf.namelist()]
    member_set: Set[str] = set(members)
    missing = [req for req in WHEEL_REQUIRED_PATHS if req not in member_set]
    contaminated = [
        {"path": m, "reason": reason}
        for m in members
        if (reason := _is_contaminated_member(m)) is not None
    ]
    return {
        "artifact": whl_path.name,
        "kind": "wheel",
        "member_count": len(members),
        "missing_required": missing,
        "contaminated": contaminated,
        "ok": not missing and not contaminated,
    }


def _inspect_sdist(sdist_path: Path) -> Dict[str, Any]:
    with tarfile.open(sdist_path, "r:gz") as tf:
        raw_members = [m.name.replace("\\", "/") for m in tf.getmembers() if m.isfile()]
    stripped = [_strip_sdist_prefix(m) for m in raw_members]
    member_set: Set[str] = set(stripped)
    missing = [req for req in SDIST_REQUIRED_PATHS if req not in member_set]
    contaminated = [
        {"path": m, "reason": reason}
        for m in stripped
        if (reason := _is_contaminated_member(m)) is not None
    ]
    return {
        "artifact": sdist_path.name,
        "kind": "sdist",
        "member_count": len(raw_members),
        "missing_required": missing,
        "contaminated": contaminated,
        "ok": not missing and not contaminated,
    }


def check_dist(dist_dir: Path) -> Dict[str, Any]:
    """Inspect built ``.whl`` and ``.tar.gz`` artifacts in ``dist_dir``."""
    errors: List[str] = []
    if not dist_dir.is_dir():
        return {
            "ok": False,
            "dist_dir": str(dist_dir),
            "artifacts": [],
            "errors": [f"Distribution directory not found: {dist_dir}"],
        }

    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    if not wheels and not sdists:
        return {
            "ok": False,
            "dist_dir": str(dist_dir),
            "artifacts": [],
            "errors": [f"No .whl or .tar.gz artifacts found in {dist_dir}"],
        }

    results: List[Dict[str, Any]] = []
    for whl in wheels:
        res = _inspect_wheel(whl)
        results.append(res)
        if res["missing_required"]:
            errors.append(
                f"{whl.name}: missing required files {res['missing_required']}"
            )
        if res["contaminated"]:
            errors.append(f"{whl.name}: contaminated members {res['contaminated']}")

    for sdist in sdists:
        res = _inspect_sdist(sdist)
        results.append(res)
        if res["missing_required"]:
            errors.append(
                f"{sdist.name}: missing required files {res['missing_required']}"
            )
        if res["contaminated"]:
            errors.append(f"{sdist.name}: contaminated members {res['contaminated']}")

    return {
        "ok": len(errors) == 0 and all(r["ok"] for r in results),
        "dist_dir": str(dist_dir),
        "artifacts": results,
        "errors": errors,
    }


def verify_benchmarks(repo_root: Path) -> Dict[str, Any]:
    """Invoke ``benchmarks/real_agent_audit/verify_all.py`` offline with API keys stripped."""
    script = repo_root / "benchmarks" / "real_agent_audit" / "verify_all.py"
    if not script.is_file():
        return {
            "ok": False,
            "script": str(script),
            "errors": [f"Benchmark verifier script not found: {script}"],
        }

    env = dict(os.environ)
    env["GEMINI_API_KEY"] = ""
    env["ANTHROPIC_API_KEY"] = ""
    env["OPENAI_API_KEY"] = ""
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
    )

    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    parsed: Optional[Dict[str, Any]] = None
    errors: List[str] = []
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            errors.append(f"verify_all.py returned non-JSON output: {exc}")
    if proc.returncode != 0:
        errors.append(
            f"verify_all.py exited with code {proc.returncode}: "
            f"{proc.stderr.strip()[-400:]}"
        )
    if parsed is not None:
        if not parsed.get("ok"):
            errors.append("verify_all.py reported ok != true")
        if not parsed.get("git_status_unchanged"):
            errors.append("verify_all.py reported git_status_unchanged != true")
    elif not errors:
        errors.append("verify_all.py produced empty stdout")

    return {
        "ok": len(errors) == 0,
        "exit_code": proc.returncode,
        "elapsed_s": parsed.get("elapsed_s") if isinstance(parsed, dict) else None,
        "git_status_unchanged": (
            parsed.get("git_status_unchanged") if isinstance(parsed, dict) else None
        ),
        "errors": errors,
    }


def run_release_check(
    *,
    repo_root: Path,
    dist_dir: Optional[Path] = None,
    run_benchmarks: bool = False,
) -> Dict[str, Any]:
    """Execute all requested release integrity checks and return a structured report."""
    version_res = check_versions(repo_root)
    report: Dict[str, Any] = {
        "ok": version_res["ok"],
        "repo_root": str(repo_root),
        "version_check": version_res,
    }
    if dist_dir is not None:
        dist_res = check_dist(dist_dir)
        report["dist_check"] = dist_res
        report["ok"] = report["ok"] and dist_res["ok"]
    if run_benchmarks:
        bench_res = verify_benchmarks(repo_root)
        report["benchmarks_check"] = bench_res
        report["ok"] = report["ok"] and bench_res["ok"]
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-publish release integrity verifier for PromptPrism."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of scripts/).",
    )
    parser.add_argument(
        "--check-dist",
        type=Path,
        default=None,
        help="Optional dist/ directory containing built .whl and .tar.gz archives to audit.",
    )
    parser.add_argument(
        "--verify-benchmarks",
        action="store_true",
        help="Run benchmarks/real_agent_audit/verify_all.py offline with API keys stripped.",
    )
    args = parser.parse_args(argv)

    report = run_release_check(
        repo_root=args.repo_root.resolve(),
        dist_dir=args.check_dist.resolve() if args.check_dist is not None else None,
        run_benchmarks=args.verify_benchmarks,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
