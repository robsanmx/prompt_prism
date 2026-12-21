"""Research reproducibility tests for Paper 2 offline table regeneration and null-boundary Type I audit.

Kept under ``tests/research/`` so isolated wheel verification in ``publish.yml``
(``--ignore=tests/research -o pythonpath=""``) never imports from the non-packaged
``research`` tree.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from research.analysis import regenerate_paper2_tables as regen
from research.simulation.coverage_calibration import run_null_boundary_type1_audit


def test_paper2_offline_regeneration_and_null_boundary_audit() -> None:
    """Verify $0 offline Paper 2 regeneration --check passes and null-boundary Type I audit is controlled."""
    assert regen.main(["--check"]) == 0

    null_rows = run_null_boundary_type1_audit(alpha=0.05, reps=100, seed=2026)
    assert len(null_rows) >= 8
    assert all(r["controlled"] for r in null_rows)


def test_regenerate_paper2_check_ignores_untracked_paper_hf_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default --check verifies tracked docs/paper/main.tex only, ignoring gitignored paper_hf/ unless requested."""
    stale_hf = tmp_path / "paper_hf" / "paper2_pruning_stability.tex"
    stale_hf.parent.mkdir(parents=True, exist_ok=True)
    stale_hf.write_text("stale draft without matching tables\n", encoding="utf-8")

    # Point REPO_ROOT to a temp mirror with tracked docs/paper/main.tex and a stale paper_hf/ draft
    mirror_tex = tmp_path / "docs" / "paper" / "main.tex"
    mirror_tex.parent.mkdir(parents=True, exist_ok=True)
    mirror_tex.write_text(
        (regen.REPO_ROOT / "docs" / "paper" / "main.tex").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    real_results = regen.REPO_ROOT / "research" / "results" / "dspy_benchmark"
    real_md = regen.REPO_ROOT / "docs" / "banking77_benchmark.md"
    monkeypatch.setattr(regen, "REPO_ROOT", tmp_path)

    # Default --check succeeds despite stale paper_hf/ draft
    assert (
        regen.main(
            [
                "--check",
                "--results-dir",
                str(real_results),
                "--benchmark-md",
                str(real_md),
            ]
        )
        == 0
    )

    # Explicit --paper-tex pointing at stale draft fails cleanly
    assert (
        regen.main(
            [
                "--check",
                "--results-dir",
                str(real_results),
                "--benchmark-md",
                str(real_md),
                "--paper-tex",
                str(stale_hf),
            ]
        )
        == 1
    )
