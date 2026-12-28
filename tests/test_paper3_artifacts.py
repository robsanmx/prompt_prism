"""Contract and anti-hardcoding regression tests for Paper 3 research harness & artifact builder."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from research.paper3.analysis.build_paper3_artifacts import (
    build_latex_macros,
    load_live_results,
)
from research.paper3.experiments._common import (
    assert_zero_truncation,
    get_model_decoding_config,
    paired_bootstrap_ci,
    verify_model_version_aliasing,
)
from research.paper3.experiments.verify_pilots import (
    compute_pilot_b_spend_usd,
    verify_all_pilots,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "research" / "paper3" / "analysis" / "build_paper3_artifacts.py"
E2_SCRIPT = REPO_ROOT / "research" / "paper3" / "experiments" / "run_e2_epochs_mc.py"
E3_SCRIPT = REPO_ROOT / "research" / "paper3" / "experiments" / "run_e3_frameworks.py"
E5_SCRIPT = REPO_ROOT / "research" / "paper3" / "experiments" / "run_e5_ablations.py"


def test_no_hardcoded_figure_annotations_in_artifact_builder() -> None:
    src = BUILD_SCRIPT.read_text(encoding="utf-8")
    forbidden_literals = (
        "(14/14 tamper / XXE / leakage checks blocked)",
        "4/4 CONFIRMATION_VALIDATED",
        "Firewall 4/4",
        "FWER 3.7x-4.2x above 0.05",
        "Naive Append (171 -> 596 tok, +248.5%)",
        "PromptPrism Consolidate (171 -> 337 tok, -43.5% vs Naive)",
        "Stochastic-Decoding Boundary (temp=1.0)",
        "safely held back 4/5 epochs",
    )
    for lit in forbidden_literals:
        assert lit not in src, f"Hardcoded figure literal still present: {lit!r}"


def test_no_hardcoded_linear_decay_in_e2_and_no_max_tokens_64_in_e3() -> None:
    e2_src = E2_SCRIPT.read_text(encoding="utf-8")
    assert "1.0 - 0.14" not in e2_src, "Hardcoded linear decay formula must be removed from E2"
    e3_src = E3_SCRIPT.read_text(encoding="utf-8")
    assert "max_tokens=64" not in e3_src, "Hardcoded max_tokens=64 must be removed from E3"
    e5_src = E5_SCRIPT.read_text(encoding="utf-8")
    assert "run_screening_attribution(" in e5_src, "E5a must invoke production run_screening_attribution"


def test_reasoning_models_have_probed_max_tokens_2048() -> None:
    for mid in (
        "gemini/gemini-3.8-flash",
        "gemini/gemini-4-helium",
        "gemini/gemini-4-neon",
        "anthropic/claude-haiku-5-5",
        "anthropic/claude-sonnet-5-6",
    ):
        cfg = get_model_decoding_config(mid)
        assert cfg["max_tokens"] >= 2048
        assert "temperature" not in cfg

    lite_cfg = get_model_decoding_config("gemini/gemini-3.5-flash-lite")
    assert lite_cfg["max_tokens"] == 512
    assert "temperature" not in lite_cfg


def test_cache_truncation_and_aliasing_gates(tmp_path: Path) -> None:
    db = tmp_path / "test_cache.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE response_kv (cache_key TEXT PRIMARY KEY, value_json TEXT, created_at TEXT)"
    )
    ok_payload = json.dumps(
        {
            "returned_model_version": "gemini-3.8-flash",
            "metadata": {"finish_reason": "tool_calls"},
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 420},
            "tool_calls": [{"name": "activate_skill"}],
        }
    )
    conn.execute(
        "INSERT INTO response_kv VALUES (?, ?, ?)",
        ("k1", ok_payload, "2026-12-26 01:00:00"),
    )
    conn.commit()
    conn.close()

    stats = assert_zero_truncation(db)
    assert stats["truncation_count"] == 0
    alias = verify_model_version_aliasing(db, "gemini/gemini-3.8-flash")
    assert alias["aliased"] is False

    # Inject truncated & aliased row and verify both fail closed
    conn = sqlite3.connect(str(db))
    bad_payload = json.dumps(
        {
            "returned_model_version": "gemini-3.5-flash-lite",
            "metadata": {"finish_reason": "length"},
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 512},
            "tool_calls": [],
        }
    )
    conn.execute(
        "INSERT INTO response_kv VALUES (?, ?, ?)",
        ("k2", bad_payload, "2026-12-26 02:00:00"),
    )
    conn.commit()
    conn.close()

    with pytest.raises(AssertionError, match="finish_reason='length'"):
        assert_zero_truncation(db)
    with pytest.raises(AssertionError, match="Silent model aliasing"):
        verify_model_version_aliasing(db, "gemini/gemini-2.5-flash")


def test_paired_bootstrap_ci_and_pilot_verification() -> None:
    lo, hi = paired_bootstrap_ci([0.1, 0.2, 0.15, 0.25, 0.2], n_boot=1000, seed=7)
    assert 0.1 <= lo <= hi <= 0.25

    manifest = verify_all_pilots(write_manifest=False)
    assert manifest["all_verified"] is True
    assert manifest["pilot_b"]["study_classification"] == "external_workstation_observational_audit"
    assert manifest["pilot_b"]["disclosed_parameters"]["ladder_gaffke_ni_margin"] == 0.1
    assert manifest["pilot_b"]["disclosed_parameters"]["ladder_n_checks_per_tier"] == 32

    spend = compute_pilot_b_spend_usd({"input_tokens": 997202, "output_tokens": 216105})
    assert spend["usd_lower_bound_flash_lite"] < spend["usd_equal_3tier_blend"] < spend["usd_upper_bound_neon"]


def test_build_latex_macros_ascii_names_and_7_model_compat() -> None:
    data = load_live_results()
    tex = build_latex_macros(data)
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", tex)
    assert len(names) >= 150
    assert len(names) == len(set(names)), "Duplicate LaTeX macro names detected"
    # Verify previously unused legacy macros were pruned
    assert "PThreeEOneBThreeVerifiedZeroLlm" not in names
    assert "PThreePilotSkillsLOneN" not in names
    # Verify new transparency & 4-decimal macros exist
    assert "PThreeETwoBonfSixtyFwerExact" in names
    assert "PThreePilotSkillsLadderMargin" in names
    assert "PThreePilotSkillsLadderNPerTier" in names
    assert "PThreePilotSkillsSpendBlendUSD" in names
