#!/usr/bin/env python3
"""Single-command (<15s) zero-API-key offline verification gate for all Phase 4 benchmarks.

Runs all 3 suites' offline promotion/integrity verifiers (15/15 live runs across
Suites A, B, and C), verifies both 2-arm ``skills_eval_export/`` bundles against
baseline skill snapshots and patches, checks aggregate USD spend against the
$20.00 Phase 4 cap, and verifies zero working-tree mutations.

Usage:
    GEMINI_API_KEY="" ANTHROPIC_API_KEY="" python benchmarks/real_agent_audit/verify_all.py
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
GLOBAL_USD_CAP = 20.0
MAX_ROUND_SUMMARY_BYTES = 4096

SKILL_EXPORTS: Tuple[Tuple[str, str, str], ...] = (
    (
        "webapp_testing",
        "webapp-testing",
        "DO NOT read the source until you try running the script first",
    ),
    (
        "verification_before_completion",
        "verification-before-completion",
        "## The Iron Law",
    ),
)


def _offline_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["GEMINI_API_KEY"] = ""
    env["ANTHROPIC_API_KEY"] = ""
    env["OPENAI_API_KEY"] = ""
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)
    return env


def _git_status_short() -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--short"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _run_suite_verify(suite_name: str, script_rel: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    script_path = AUDIT_DIR / script_rel
    proc = subprocess.run(
        [sys.executable, str(script_path), "--offline-verify"],
        cwd=str(REPO_ROOT),
        env=_offline_env(),
        capture_output=True,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "suite": suite_name,
        "script": f"benchmarks/real_agent_audit/{script_rel}",
        "exit_code": proc.returncode,
        "elapsed_s": elapsed,
        "ok": proc.returncode == 0,
        "stderr_tail": proc.stderr.strip()[-400:] if proc.returncode != 0 else "",
        "stdout_tail": proc.stdout.strip()[-400:] if proc.returncode != 0 else "",
    }


def _verify_skills_eval_exports() -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    for slug, expected_skill_name, locked_needle in SKILL_EXPORTS:
        export_dir = AUDIT_DIR / "skills_eval_export" / slug
        cases_path = export_dir / "cases.json"
        patch_path = export_dir / "candidate.patch"
        baseline_skill = export_dir / "baseline" / "SKILL.md"
        winner_skill = export_dir / "winner" / "SKILL.md"
        target_skill = AUDIT_DIR / "skills" / "targets" / slug / "SKILL.md"

        if not all(
            p.is_file()
            for p in (
                cases_path,
                patch_path,
                baseline_skill,
                winner_skill,
                target_skill,
            )
        ):
            checks.append(
                {"bundle": slug, "ok": False, "error": "missing required export files"}
            )
            continue

        manifest = json.loads(cases_path.read_text(encoding="utf-8"))
        patch_bytes = patch_path.read_bytes()
        patch_sha = hashlib.sha256(patch_bytes).hexdigest()
        sha_ok = manifest.get("candidate_patch_sha256") == patch_sha
        skill_ok = manifest.get("skill_name") == expected_skill_name
        cases = manifest.get("cases") or []
        case_count_ok = len(cases) == 22

        base_matches_target = baseline_skill.read_bytes() == target_skill.read_bytes()
        winner_text = winner_skill.read_text(encoding="utf-8")
        lock_ok = locked_needle in winner_text
        shorter_ok = len(winner_text) < len(baseline_skill.read_text(encoding="utf-8"))

        # Re-apply candidate.patch to an isolated copy of baseline/ and verify exact byte parity with winner/
        with tempfile.TemporaryDirectory(prefix=f"verify_export_{slug}_") as td:
            work = Path(td) / "arm"
            shutil.copytree(export_dir / "baseline", work)
            env = {**os.environ, "GIT_CEILING_DIRECTORIES": td}
            chk = subprocess.run(
                ["git", "apply", "--check", "-"],
                input=patch_path.read_text(encoding="utf-8"),
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
            )
            app = subprocess.run(
                ["git", "apply", "-"],
                input=patch_path.read_text(encoding="utf-8"),
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
            )
            reapply_parity = (
                chk.returncode == 0
                and app.returncode == 0
                and (work / "SKILL.md").read_bytes() == winner_skill.read_bytes()
            )

        ok = all(
            [
                sha_ok,
                skill_ok,
                case_count_ok,
                base_matches_target,
                lock_ok,
                shorter_ok,
                reapply_parity,
            ]
        )
        checks.append(
            {
                "bundle": slug,
                "case_count": len(cases),
                "patch_sha_matches": sha_ok,
                "baseline_matches_target": base_matches_target,
                "locked_guardrail_preserved": lock_ok,
                "reapply_matches_winner": reapply_parity,
                "ok": ok,
            }
        )
    return checks


def _verify_spend_and_firewall() -> Dict[str, Any]:
    suite_a = json.loads(
        (AUDIT_DIR / "skills" / "results" / "results.json").read_text(encoding="utf-8")
    )
    suite_b = json.loads(
        (AUDIT_DIR / "instructions" / "results.json").read_text(encoding="utf-8")
    )
    suite_c = json.loads(
        (AUDIT_DIR / "mcp_tools" / "results" / "results.json").read_text(
            encoding="utf-8"
        )
    )

    usd_a = float(suite_a["total_actual_cost_usd"])
    usd_b = float(suite_b["total_actual_cost_usd"])
    usd_c = float(suite_c["total_actual_cost_usd"])
    total_usd = round(usd_a + usd_b + usd_c, 6)

    summary_files = sorted(AUDIT_DIR.rglob("round_summary.json"))
    max_bytes = max((p.stat().st_size for p in summary_files), default=0)

    verdict_files = sorted(AUDIT_DIR.rglob("verdict.json"))
    promotable_runs = 0
    blocked_runs = 0
    blocked_by_code: Dict[str, int] = {}
    neg_ci_promoted = 0
    for vp in verdict_files:
        vd = json.loads(vp.read_text(encoding="utf-8"))
        ci = vd.get("quality_ci95")
        ci_neg = isinstance(ci, list) and len(ci) == 2 and float(ci[1]) < 0.0
        if vd.get("promotable"):
            promotable_runs += 1
            if ci_neg:
                neg_ci_promoted += 1
        else:
            blocked_runs += 1
            for code in vd.get("failure_codes") or ["UNSPECIFIED"]:
                blocked_by_code[str(code)] = blocked_by_code.get(str(code), 0) + 1

    verdict_invariants_ok = (
        len(verdict_files) == 15
        and promotable_runs == 11
        and blocked_runs == 4
        and neg_ci_promoted == 0
    )

    return {
        "suite_a_usd": round(usd_a, 6),
        "suite_b_usd": round(usd_b, 6),
        "suite_c_usd": round(usd_c, 6),
        "total_benchmark_usd": total_usd,
        "within_20_usd_cap": total_usd <= GLOBAL_USD_CAP,
        "round_summary_count": len(summary_files),
        "max_round_summary_bytes": max_bytes,
        "within_4kb_firewall": len(summary_files) == 15
        and max_bytes <= MAX_ROUND_SUMMARY_BYTES,
        "verdict_count": len(verdict_files),
        "promotable_runs": promotable_runs,
        "blocked_runs": blocked_runs,
        "blocked_by_code": dict(sorted(blocked_by_code.items())),
        "zero_negative_ci_promoted": neg_ci_promoted == 0,
        "ok": (
            total_usd <= GLOBAL_USD_CAP
            and len(summary_files) == 15
            and max_bytes <= MAX_ROUND_SUMMARY_BYTES
            and verdict_invariants_ok
        ),
    }


def main() -> int:
    t_start = time.perf_counter()
    status_before = _git_status_short()

    suites = (
        ("suite_a_skills", "skills/run_suite.py"),
        ("suite_b_instructions", "instructions/run_suite.py"),
        ("suite_c_mcp_tools", "mcp_tools/run_suite.py"),
    )
    suite_results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_suite_verify, name, rel) for name, rel in suites]
        for fut in futs:
            suite_results.append(fut.result())

    export_checks = _verify_skills_eval_exports()
    spend_and_firewall = _verify_spend_and_firewall()
    status_after = _git_status_short()
    git_clean_delta = status_before == status_after

    total_elapsed = round(time.perf_counter() - t_start, 3)
    all_ok = (
        all(r["ok"] for r in suite_results)
        and all(c["ok"] for c in export_checks)
        and spend_and_firewall["ok"]
        and git_clean_delta
    )
    payload = {
        "ok": all_ok,
        "elapsed_s": total_elapsed,
        "api_keys_stripped": True,
        "git_status_unchanged": git_clean_delta,
        "suites": suite_results,
        "skills_eval_exports": export_checks,
        "spend_and_firewall": spend_and_firewall,
    }
    print(json.dumps(payload, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
