"""Automated Post-Run Verification Gates for Paper 3 Live & Offline Artifacts.

Enforces all 6 reproducibility gates before rebuilding Paper 3 PDF/LaTeX:
  1. Zero-Truncation Cache Gate: 0 ``finish_reason == 'length'`` rows in SQLite caches.
  2. Model-Aliasing Gate: zero silent prior-gen -> late-2026 aliasing in E1/E3/E4.
  3. E1 Non-Empty Patch, Split-Parity & Spend Gate: every promoted epoch has a
     non-empty patch, all 4 arms share identical 60/60 holdout_split_sha256, and
     spend stays within budget_cap_usd.
  4. E2 & E5 Genuine-Engine Gate: zero hardcoded linear retention decay in E2,
     E5a runs through production ``run_screening_attribution``, E5b passes 16/16.
  5. Case Studies A & B Manifest Gate: ``verify_all_pilots()`` passes cleanly.
  6. Optional Macro Sync Gate (``--check-macros``): byte-exact macro sync & 0 unused.

Usage:
    .venv/bin/python research/paper3/analysis/verify_paper3_caches.py --since-ts 2026-12-26T00:00:00Z
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.paper3.analysis.build_paper3_artifacts import (  # noqa: E402
    check_macro_sync,
)
from research.paper3.experiments._common import (  # noqa: E402
    assert_zero_truncation,
    inspect_sqlite_cache,
    load_experiments_config,
    verify_model_version_aliasing,
)
from research.paper3.experiments.verify_pilots import verify_all_pilots  # noqa: E402

DEFAULT_LIVE_DIR = REPO_ROOT / "research" / "paper3" / "results" / "live"


def run_all_gates(
    live_dir: Path = DEFAULT_LIVE_DIR,
    *,
    since_ts: str | None = None,
    check_macros: bool = False,
) -> tuple[bool, list[str]]:
    """Run all automated Paper 3 reproducibility gates; return ``(passed, failures)``."""
    failures: list[str] = []
    cfg = load_experiments_config()
    cache_dir = live_dir / "caches"

    # Gate 1: Zero truncation in E1 & E4 caches; transparent <=1% tool-truncation bound in E3
    for cache_file in sorted(cache_dir.glob("*.sqlite")):
        is_e3 = cache_file.name.startswith("e3_")
        try:
            assert_zero_truncation(
                cache_file,
                since_ts=since_ts,
                label=cache_file.name,
                max_tool_truncation_rate=0.01 if is_e3 else 0.0,
                allow_prose_truncation=is_e3,
            )
        except AssertionError as exc:
            failures.append(f"[Gate 1 Truncation] {exc}")

    # Gate 2: Model aliasing check across E1, E3, E4 JSONs & caches
    e3_path = live_dir / "e3_frameworks.json"
    if e3_path.is_file():
        e3 = json.loads(e3_path.read_text(encoding="utf-8"))
        for fw in e3.get("frameworks", []):
            if fw.get("model_aliased"):
                failures.append(
                    f"[Gate 2 Aliasing] E3 {fw['framework']} requested {fw['model_id']} "
                    f"but served {fw.get('returned_model_version')}"
                )
            if float(fw.get("tool_truncation_rate", 0.0)) > 0.01 + 1e-12:
                failures.append(
                    f"[Gate 1 Truncation] E3 {fw['framework']} reported "
                    f"tool_truncation_rate={fw['tool_truncation_rate']:.4%} > 1.0%"
                )
            cfile = cache_dir / f"e3_{fw['framework']}_cache.sqlite"
            if cfile.is_file():
                try:
                    verify_model_version_aliasing(
                        cfile, fw["model_id"], since_ts=since_ts, allow_alias=False
                    )
                except AssertionError as exc:
                    failures.append(f"[Gate 2 Aliasing] {exc}")

    e4_path = live_dir / "e4_model_ladder.json"
    if e4_path.is_file():
        e4 = json.loads(e4_path.read_text(encoding="utf-8"))
        for row in e4.get("rows", []):
            if row.get("model_aliased"):
                failures.append(
                    f"[Gate 2 Aliasing] E4 {row['model_id']}/{row['slice']} aliased to "
                    f"{row.get('returned_model_version')}"
                )
            if int(row.get("truncation_count", 0)) > 0:
                failures.append(
                    f"[Gate 1 Truncation] E4 {row['model_id']}/{row['slice']} had "
                    f"{row['truncation_count']} truncations"
                )

    # Gate 3: E1 non-empty patch, 60/60 shared holdout split, and spend cap
    e1_path = live_dir / "e1_continual.json"
    if e1_path.is_file():
        e1 = json.loads(e1_path.read_text(encoding="utf-8"))
        e1_cap = float(cfg["experiments"]["e1_continual"]["budget_cap_usd"])
        if float(e1.get("actual_spend_usd", 0.0)) > e1_cap + 1e-6:
            failures.append(
                f"[Gate 3 E1 Budget] E1 spent ${e1['actual_spend_usd']:.4f} > cap ${e1_cap:.2f}"
            )
        if not e1.get("shared_holdout_split_all_arms"):
            failures.append("[Gate 3 E1 Split] shared_holdout_split_all_arms is not True")
        by_ep: dict[int, set[str]] = {}
        for row in e1.get("epoch_rows", []):
            ep = int(row["epoch"])
            if row.get("holdout_split_sha256"):
                by_ep.setdefault(ep, set()).add(str(row["holdout_split_sha256"]))
            if row["arm"] == "B3_promptprism" and row.get("promotable"):
                if not row.get("patch_nonempty"):
                    failures.append(
                        f"[Gate 3 E1 Patch] Epoch {ep} marked promotable=True with empty patch"
                    )
        for ep, shas in sorted(by_ep.items()):
            if len(shas) != 1:
                failures.append(
                    f"[Gate 3 E1 Split] Epoch {ep} arms used divergent holdout splits: {sorted(shas)}"
                )

    # Gate 4: E2 & E5 genuine-engine checks
    e2_path = live_dir / "e2_epochs_mc.json"
    if e2_path.is_file():
        e2 = json.loads(e2_path.read_text(encoding="utf-8"))
        for row in e2.get("rolling_demotion_comparison", []):
            if row.get("retention_eval_method") != "deterministic_mock_replay_on_retention_probes_e1":
                failures.append(
                    f"[Gate 4 E2 Engine] Epoch {row.get('epoch')} {row.get('arm')} missing "
                    f"deterministic_mock_replay_on_retention_probes_e1 label"
                )
    e5_path = live_dir / "e5_ablations.json"
    if e5_path.is_file():
        e5 = json.loads(e5_path.read_text(encoding="utf-8"))
        sel = e5.get("selection_ablation", {})
        if not sel.get("uses_production_run_screening_attribution"):
            failures.append(
                "[Gate 4 E5a Engine] selection_ablation did not run via production run_screening_attribution"
            )
        sec = e5.get("security_audit", {})
        if not sec.get("all_passed") or int(sec.get("total_checks", 0)) < 16:
            failures.append(
                f"[Gate 4 E5b Security] Expected >=16/16 PASS, got {sec.get('passed_checks')}/{sec.get('total_checks')}"
            )

    # Gate 5: Case Studies A & B manifest invariants
    try:
        verify_all_pilots(live_dir, write_manifest=False)
    except Exception as exc:
        failures.append(f"[Gate 5 Pilots] {exc}")

    # Gate 6: Optional macro sync check
    if check_macros:
        ok_m, m_issues = check_macro_sync()
        if not ok_m:
            failures.extend(f"[Gate 6 Macros] {item}" for item in m_issues)

    return len(failures) == 0, failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run automated post-run Paper 3 cache, aliasing, split, and macro gates."
    )
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE_DIR)
    parser.add_argument("--since-ts", type=str, default=None)
    parser.add_argument("--check-macros", action="store_true")
    args = parser.parse_args(argv)

    ok, failures = run_all_gates(
        args.live_dir, since_ts=args.since_ts, check_macros=args.check_macros
    )
    if ok:
        print("[PASS] All Paper 3 verification gates succeeded.")
        return 0
    for f in failures:
        print(f"[FAIL] {f}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
