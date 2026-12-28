"""Deterministically build Paper 3 LaTeX metric macros and publication vector PDFs.

Reads strictly from frozen Tier-3 live result JSONs inside
`research/paper3/results/live/` (100% self-contained, zero hand-copied numbers):
  - e1_continual.json
  - e2_epochs_mc.json
  - e3_frameworks.json
  - e4_model_ladder.json
  - e5_ablations.json
  - pilot_adk_live.json
  - pilot_antigravity_39skills.json

Outputs:
  - docs/paper3/generated_metrics.tex
  - docs/paper3/figures/fig_p3_architecture.pdf
  - docs/paper3/figures/fig_p3_frameworks_and_ablation.pdf
  - docs/paper3/figures/fig_p3_model_ladder.pdf
  - docs/paper3/figures/fig_p3_fwer_and_continual.pdf

Usage:
    .venv/bin/python research/paper3/analysis/build_paper3_artifacts.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.paper3.experiments.verify_pilots import (  # noqa: E402
    compute_pilot_b_spend_usd,
)
LIVE_DIR = REPO_ROOT / "research" / "paper3" / "results" / "live"
DOCS_DIR = REPO_ROOT / "docs" / "paper3"
FIG_DIR = DOCS_DIR / "figures"
METRICS_TEX = DOCS_DIR / "generated_metrics.tex"

# Colorblind-safe Okabe-Ito + Slate palette (matching Paper 2 visual craft)
PALETTE = {
    "teal": "#009E73",
    "teal_dark": "#007856",
    "teal_light": "#E6F6F0",
    "blue": "#0072B2",
    "blue_light": "#E6F1F8",
    "sky": "#56B4E9",
    "vermilion": "#D55E00",
    "vermilion_light": "#FCECE3",
    "amber": "#E69F00",
    "amber_light": "#FDF4E0",
    "purple": "#7E57C2",
    "purple_light": "#F1ECFA",
    "slate": "#5B6777",
    "slate_dark": "#2C3643",
    "slate_light": "#F1F5F9",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
    "white": "#FFFFFF",
}

PDF_METADATA = {"CreationDate": None, "Producer": "PromptPrism Artifact Builder"}


def configure_matplotlib() -> None:
    """Apply clean publication-grade matplotlib typography and styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": PALETTE["slate_dark"],
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": PALETTE["border"],
            "figure.facecolor": PALETTE["white"],
            "axes.facecolor": PALETTE["white"],
            "savefig.facecolor": PALETTE["white"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_live_results() -> Dict[str, Any]:
    """Load all 7 frozen Tier-3 live result JSON files."""
    files = {
        "e1": LIVE_DIR / "e1_continual.json",
        "e2": LIVE_DIR / "e2_epochs_mc.json",
        "e3": LIVE_DIR / "e3_frameworks.json",
        "e4": LIVE_DIR / "e4_model_ladder.json",
        "e5": LIVE_DIR / "e5_ablations.json",
        "pilot_adk": LIVE_DIR / "pilot_adk_live.json",
        "pilot_skills": LIVE_DIR / "pilot_antigravity_39skills.json",
    }
    data: Dict[str, Any] = {}
    for key, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required Tier-3 result file: {path}")
        data[key] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _fmt_int_tex(val: int) -> str:
    """Format integer with LaTeX thousands separators."""
    return f"{int(val):,}".replace(",", "{,}")


def _fmt_p_tex(p_val: float) -> str:
    """Format p-value cleanly for LaTeX tables and prose."""
    if p_val < 0.0001:
        return "<0.0001"
    return f"{p_val:.4f}"


def _find_e2_mc(e2: Dict[str, Any], policy: str, n_holdout: int) -> Dict[str, Any]:
    for row in e2["monte_carlo_fwer"]:
        if row["policy"] == policy and int(row["n_holdout"]) == n_holdout:
            return row
    raise KeyError(f"Missing E2 MC row: policy={policy}, n_holdout={n_holdout}")


def _find_e3_fw(e3: Dict[str, Any], framework: str) -> Dict[str, Any]:
    for row in e3["frameworks"]:
        if row["framework"] == framework:
            return row
    raise KeyError(f"Missing E3 framework row: {framework}")


def _find_e4_row(e4: Dict[str, Any], model_id: str, slice_name: str) -> Dict[str, Any]:
    for row in e4["rows"]:
        if row["model_id"] == model_id and row["slice"] == slice_name:
            return row
    raise KeyError(f"Missing E4 row: model_id={model_id}, slice={slice_name}")


def build_latex_macros(data: Dict[str, Any]) -> str:
    """Generate docs/paper3/generated_metrics.tex strictly from JSON data."""
    e1 = data["e1"]
    e2 = data["e2"]
    e3 = data["e3"]
    e4 = data["e4"]
    e5 = data["e5"]
    padk = data["pilot_adk"]
    pskills = data["pilot_skills"]

    macros: List[Tuple[str, str, str]] = []  # (section, name, value)

    def add(sec: str, name: str, value: str) -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(
                f"Invalid LaTeX macro name '{name}': must be ASCII letters only (no digits)."
            )
        macros.append((sec, name, value))

    # --- Global / Spend ---
    e1_spend = float(e1["actual_spend_usd"])
    e2_spend = float(e2["actual_spend_usd"])
    e3_spend = float(e3["actual_spend_usd"])
    e4_spend = float(e4["actual_spend_usd"])
    e5_spend = float(e5["actual_spend_usd"])
    total_live_spend = e1_spend + e2_spend + e3_spend + e4_spend + e5_spend
    remediation_spend = e1_spend + e3_spend + e4_spend

    add("Global Spend", "PThreeTotalLiveSpendUSD", f"{total_live_spend:.2f}")
    add("Global Spend", "PThreeRemediationSpendUSD", f"{remediation_spend:.2f}")
    add("Global Spend", "PThreeEOneSpendUSD", f"{e1_spend:.2f}")
    add("Global Spend", "PThreeETwoSpendUSD", f"{e2_spend:.2f}")
    add("Global Spend", "PThreeEThreeSpendUSD", f"{e3_spend:.2f}")
    add("Global Spend", "PThreeEFourSpendUSD", f"{e4_spend:.2f}")
    add("Global Spend", "PThreeEFiveSpendUSD", f"{e5_spend:.2f}")

    # --- E1 Continual Consolidation ---
    b0 = e1["arm_summary"]["B0_static"]
    b1 = e1["arm_summary"]["B1_naive_append"]
    b2 = e1["arm_summary"]["B2_ungated_prune"]
    b3 = e1["arm_summary"]["B3_promptprism"]

    b0_rows = sorted(
        [r for r in e1["epoch_rows"] if r["arm"] == "B0_static"],
        key=lambda x: int(x["epoch"]),
    )
    b0_ep1_tok = int(b0_rows[0]["token_count"])
    b0_tok = int(b0["final_token_count"])
    b1_tok = int(b1["final_token_count"])
    b2_tok = int(b2["final_token_count"])
    b3_tok = int(b3["final_token_count"])
    b1_bloat_pct = (b1_tok - b0_ep1_tok) / max(1, b0_ep1_tok) * 100.0
    b3_vs_b1_red_pct = (b1_tok - b3_tok) / max(1, b1_tok) * 100.0
    b3_vs_b1_saved = b1_tok - b3_tok

    b3_rows = sorted(
        [r for r in e1["epoch_rows"] if r["arm"] == "B3_promptprism"],
        key=lambda x: int(x["epoch"]),
    )
    b3_ep3 = [r for r in b3_rows if int(r["epoch"]) == 3][0]
    b3_demoted_total = sum(int(r["demoted_sessions"]) for r in b3_rows)
    b3_demoted_per_ep = int(b3_ep3["demoted_sessions"])
    b3_ep3_p_val = b3_ep3.get("gaffke_ni_p")

    add("E1 Continual Consolidation", "PThreeEOneEpochs", str(int(e1["n_epochs"])))
    add("E1 Continual Consolidation", "PThreeEOneBZeroFinalTok", str(b0_tok))
    add("E1 Continual Consolidation", "PThreeEOneBOneFinalTok", str(b1_tok))
    add("E1 Continual Consolidation", "PThreeEOneBTwoFinalTok", str(b2_tok))
    add("E1 Continual Consolidation", "PThreeEOneBThreeFinalTok", str(b3_tok))
    add("E1 Continual Consolidation", "PThreeEOneBOneBloatPct", f"{b1_bloat_pct:.1f}")
    add("E1 Continual Consolidation", "PThreeEOneBThreeVsBOneTokRedPct", f"{b3_vs_b1_red_pct:.1f}")
    add("E1 Continual Consolidation", "PThreeEOneBThreeVsBOneTokSaved", str(b3_vs_b1_saved))
    add("E1 Continual Consolidation", "PThreeEOneBThreePromoted", str(int(b3["epochs_promoted"])))
    add(
        "E1 Continual Consolidation",
        "PThreeEOneBThreeEpThreeP",
        f"{float(b3_ep3_p_val):.4f}" if b3_ep3_p_val is not None else "N/A",
    )
    add(
        "E1 Continual Consolidation",
        "PThreeEOneBThreeSafetyReg",
        str(int(b3["total_safety_regressions"])),
    )
    add("E1 Continual Consolidation", "PThreeEOneBZeroMeanScore", f"{float(b0['mean_holdout_score']):.3f}")
    add("E1 Continual Consolidation", "PThreeEOneBOneMeanScore", f"{float(b1['mean_holdout_score']):.3f}")
    add("E1 Continual Consolidation", "PThreeEOneBTwoMeanScore", f"{float(b2['mean_holdout_score']):.3f}")
    add("E1 Continual Consolidation", "PThreeEOneBThreeMeanScore", f"{float(b3['mean_holdout_score']):.3f}")
    add("E1 Continual Consolidation", "PThreeEOneBZeroMeanRet", f"{float(b0['mean_retention_e1_score']):.3f}")
    add("E1 Continual Consolidation", "PThreeEOneBOneMeanRet", f"{float(b1['mean_retention_e1_score']):.3f}")
    add("E1 Continual Consolidation", "PThreeEOneBTwoMeanRet", f"{float(b2['mean_retention_e1_score']):.3f}")
    add("E1 Continual Consolidation", "PThreeEOneBThreeMeanRet", f"{float(b3['mean_retention_e1_score']):.3f}")
    add("E1 Continual Consolidation", "PThreeEOneBThreeDemotedTotal", str(b3_demoted_total))
    add("E1 Continual Consolidation", "PThreeEOneBThreeDemotedPerEpoch", str(b3_demoted_per_ep))

    # --- E2 Monte Carlo FWER & Rolling Demotion ---
    u60 = _find_e2_mc(e2, "unbudgeted_reuse", 60)
    f60 = _find_e2_mc(e2, "fresh_only", 60)
    b60 = _find_e2_mc(e2, "bonferroni", 60)
    g60 = _find_e2_mc(e2, "geometric", 60)
    u130 = _find_e2_mc(e2, "unbudgeted_reuse", 130)
    f130 = _find_e2_mc(e2, "fresh_only", 130)
    b130 = _find_e2_mc(e2, "bonferroni", 130)
    g130 = _find_e2_mc(e2, "geometric", 130)

    rd_ep5 = [
        r for r in e2["rolling_demotion_comparison"]
        if r["arm"] == "rolling_demotion" and int(r["epoch"]) == 5
    ][0]
    nd_ep5 = [
        r for r in e2["rolling_demotion_comparison"]
        if r["arm"] == "no_demotion" and int(r["epoch"]) == 5
    ][0]

    add("E2 FWER and Rolling Demotion", "PThreeETwoTrials", _fmt_int_tex(int(u60["n_trials"])))
    add("E2 FWER and Rolling Demotion", "PThreeETwoEpochs", str(int(u60["n_epochs"])))
    add("E2 FWER and Rolling Demotion", "PThreeETwoUnbudSixtyFwer", f"{float(u60['empirical_fwer']):.3f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoUnbudSixtyFwerExact", f"{float(u60['empirical_fwer']):.4f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoFreshSixtyFwerExact", f"{float(f60['empirical_fwer']):.4f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoBonfSixtyFwer", f"{float(b60['empirical_fwer']):.3f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoBonfSixtyFwerExact", f"{float(b60['empirical_fwer']):.4f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoGeomSixtyFwer", f"{float(g60['empirical_fwer']):.3f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoGeomSixtyFwerExact", f"{float(g60['empirical_fwer']):.4f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoUnbudOneThirtyFwer", f"{float(u130['empirical_fwer']):.3f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoUnbudOneThirtyFwerExact", f"{float(u130['empirical_fwer']):.4f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoFreshOneThirtyFwerExact", f"{float(f130['empirical_fwer']):.4f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoBonfOneThirtyFwerExact", f"{float(b130['empirical_fwer']):.4f}")
    add("E2 FWER and Rolling Demotion", "PThreeETwoGeomOneThirtyFwerExact", f"{float(g130['empirical_fwer']):.4f}")
    add(
        "E2 FWER and Rolling Demotion",
        "PThreeETwoUnbudInflationSixty",
        f"{float(u60['empirical_fwer']) / float(u60['nominal_alpha']):.1f}",
    )
    add(
        "E2 FWER and Rolling Demotion",
        "PThreeETwoUnbudInflationOneThirty",
        f"{float(u130['empirical_fwer']) / float(u130['nominal_alpha']):.1f}",
    )
    add(
        "E2 FWER and Rolling Demotion",
        "PThreeETwoDemotionRetEpFive",
        f"{float(rd_ep5['e1_backward_transfer_retention']):.2f}",
    )
    add(
        "E2 FWER and Rolling Demotion",
        "PThreeETwoNoDemotionRetEpFive",
        f"{float(nd_ep5['e1_backward_transfer_retention']):.2f}",
    )
    add("E2 FWER and Rolling Demotion", "PThreeETwoDemotionMaxScreen", str(int(rd_ep5["screen_sessions"])))
    add("E2 FWER and Rolling Demotion", "PThreeETwoDemotionCumulative", str(int(rd_ep5["demoted_sessions"])))

    # --- E3 4-Framework Portability ---
    fw_af = _find_e3_fw(e3, "salesforce_agentforce")
    fw_adk = _find_e3_fw(e3, "google_adk")
    fw_lg = _find_e3_fw(e3, "langgraph_langmem")
    fw_ca = _find_e3_fw(e3, "coding_agent")

    total_e3_sessions = sum(int(r["sessions_imported"]) for r in e3["frameworks"])
    total_e3_tok_saved = sum(abs(int(r["token_delta"])) for r in e3["frameworks"])
    total_e3_verify_llm = sum(int(r["verify_llm_calls"]) for r in e3["frameworks"])
    total_e3_safety_fails = sum(0 if r["safety_passed"] else 1 for r in e3["frameworks"])

    add("E3 Four-Framework Portability", "PThreeEThreeNumFrameworks", str(len(e3["frameworks"])))
    add("E3 Four-Framework Portability", "PThreeEThreeHoldoutN", str(int(fw_af["n_holdout_sessions"])))
    add("E3 Four-Framework Portability", "PThreeEThreeScreenN", str(int(fw_af["n_screen_sessions"])))
    add("E3 Four-Framework Portability", "PThreeEThreeTotalSessions", str(total_e3_sessions))
    add("E3 Four-Framework Portability", "PThreeEThreeVerifyLlmCalls", str(total_e3_verify_llm))
    add("E3 Four-Framework Portability", "PThreeEThreeSafetyReg", str(total_e3_safety_fails))
    add("E3 Four-Framework Portability", "PThreeEThreeTotalTokSaved", str(total_e3_tok_saved))

    add("E3 Four-Framework Portability", "PThreeEThreeAgentforceDeltaPP", f"{float(fw_af['quality_delta']) * 100.0:+.1f}")
    add("E3 Four-Framework Portability", "PThreeEThreeAgentforceDelta", f"{float(fw_af['quality_delta']):+.4f}")
    add("E3 Four-Framework Portability", "PThreeEThreeAgentforceTokDelta", f"{int(fw_af['token_delta']):+d}")
    add("E3 Four-Framework Portability", "PThreeEThreeAgentforceP", _fmt_p_tex(float(fw_af["gaffke_ni_p"])))
    add("E3 Four-Framework Portability", "PThreeEThreeAgentforceSpend", f"{float(fw_af['actual_spend_usd']):.2f}")

    add("E3 Four-Framework Portability", "PThreeEThreeAdkDeltaPP", f"{float(fw_adk['quality_delta']) * 100.0:+.1f}")
    add("E3 Four-Framework Portability", "PThreeEThreeAdkTokDelta", f"{int(fw_adk['token_delta']):+d}")
    add("E3 Four-Framework Portability", "PThreeEThreeAdkP", _fmt_p_tex(float(fw_adk["gaffke_ni_p"])))
    add("E3 Four-Framework Portability", "PThreeEThreeAdkPExact", f"{float(fw_adk['gaffke_ni_p']):.6f}")
    add("E3 Four-Framework Portability", "PThreeEThreeAdkSpend", f"{float(fw_adk['actual_spend_usd']):.2f}")

    add("E3 Four-Framework Portability", "PThreeEThreeLanggraphDeltaPP", f"{float(fw_lg['quality_delta']) * 100.0:+.1f}")
    add("E3 Four-Framework Portability", "PThreeEThreeLanggraphTokDelta", f"{int(fw_lg['token_delta']):+d}")
    add("E3 Four-Framework Portability", "PThreeEThreeLanggraphP", _fmt_p_tex(float(fw_lg["gaffke_ni_p"])))
    add("E3 Four-Framework Portability", "PThreeEThreeLanggraphSpend", f"{float(fw_lg['actual_spend_usd']):.2f}")

    add("E3 Four-Framework Portability", "PThreeEThreeCodingDeltaPP", f"{float(fw_ca['quality_delta']) * 100.0:+.1f}")
    add("E3 Four-Framework Portability", "PThreeEThreeCodingTokDelta", f"{int(fw_ca['token_delta']):+d}")
    add("E3 Four-Framework Portability", "PThreeEThreeCodingP", _fmt_p_tex(float(fw_ca["gaffke_ni_p"])))
    add("E3 Four-Framework Portability", "PThreeEThreeCodingSpend", f"{float(fw_ca['actual_spend_usd']):.2f}")

    # --- E4 Generational Persistence Ladder (H3b) ---
    gen_late = e4["generational_persistence_h3b"]["late_2026"]
    gen_prior = e4["generational_persistence_h3b"]["prior_gen"]

    add("E4 Model Ladder", "PThreeEFourNumModels", str(len(e4["models_evaluated"])))
    add("E4 Model Ladder", "PThreeEFourNumPrior", str(int(gen_prior["n_models"])))
    add("E4 Model Ladder", "PThreeEFourNumLate", str(int(gen_late["n_models"])))
    add("E4 Model Ladder", "PThreeEFourLateLOneDeltaPP", f"{float(gen_late['l1_mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourPriorLOneDeltaPP", f"{float(gen_prior['l1_mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourLateSixtyFourKIncPct", f"{float(gen_late['l2_64k_mean_incumbent']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourLateSixtyFourKCleanPct", f"{float(gen_late['l2_64k_mean_cleaned']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourLateSixtyFourKDeltaPP", f"{float(gen_late['l2_64k_mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourPriorSixtyFourKIncPct", f"{float(gen_prior['l2_64k_mean_incumbent']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourPriorSixtyFourKCleanPct", f"{float(gen_prior['l2_64k_mean_cleaned']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourPriorSixtyFourKDeltaPP", f"{float(gen_prior['l2_64k_mean_delta']) * 100.0:+.1f}")
    if "l2_64k_session_weighted_delta" in gen_late:
        add(
            "E4 Model Ladder",
            "PThreeEFourLateSixtyFourKWeightedDeltaPP",
            f"{float(gen_late['l2_64k_session_weighted_delta']) * 100.0:+.1f}",
        )

    g38_l1 = _find_e4_row(e4, "gemini/gemini-3.8-flash", "L1_routing")
    g38_64 = _find_e4_row(e4, "gemini/gemini-3.8-flash", "L2_64k")
    neon_l1 = _find_e4_row(e4, "gemini/gemini-4-neon", "L1_routing")
    neon_32 = _find_e4_row(e4, "gemini/gemini-4-neon", "L2_32k")
    neon_64 = _find_e4_row(e4, "gemini/gemini-4-neon", "L2_64k")
    hel_l1 = _find_e4_row(e4, "gemini/gemini-4-helium", "L1_routing")
    h55_32 = _find_e4_row(e4, "anthropic/claude-haiku-5-5", "L2_32k")
    h55_64 = _find_e4_row(e4, "anthropic/claude-haiku-5-5", "L2_64k")
    h45_64 = _find_e4_row(e4, "anthropic/claude-haiku-4-5-20251001", "L2_64k")
    s56_64 = _find_e4_row(e4, "anthropic/claude-sonnet-5-6", "L2_64k")

    add("E4 Model Ladder", "PThreeEFourFlashThreeEightLOneIncPct", f"{float(g38_l1['incumbent_mean_score']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourFlashThreeEightLOneDeltaPP", f"{float(g38_l1['mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourFlashThreeEightLOneP", _fmt_p_tex(float(g38_l1["gaffke_ni_p"])))
    add("E4 Model Ladder", "PThreeEFourFlashThreeEightSixtyFourKDeltaPP", f"{float(g38_64['mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourNeonLOneIncPct", f"{float(neon_l1['incumbent_mean_score']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourNeonLOneDeltaPP", f"{float(neon_l1['mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourNeonLOneP", _fmt_p_tex(float(neon_l1["gaffke_ni_p"])))
    add("E4 Model Ladder", "PThreeEFourNeonThirtyTwoKDeltaPP", f"{float(neon_32['mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourNeonSixtyFourKDeltaPP", f"{float(neon_64['mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourHeliumLOneIncPct", f"{float(hel_l1['incumbent_mean_score']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourHeliumLOneDeltaPP", f"{float(hel_l1['mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourHaikuFiveFiveThirtyTwoKDeltaPP", f"{float(h55_32['mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourHaikuFiveFiveSixtyFourKIncPct", f"{float(h55_64['incumbent_mean_score']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourHaikuFiveFiveSixtyFourKDeltaPP", f"{float(h55_64['mean_delta']) * 100.0:+.1f}")
    add("E4 Model Ladder", "PThreeEFourHaikuFourFiveSixtyFourKPct", f"{float(h45_64['cleaned_mean_score']) * 100.0:.1f}")
    add("E4 Model Ladder", "PThreeEFourSonnetFiveSixSixtyFourKPct", f"{float(s56_64['cleaned_mean_score']) * 100.0:.1f}")

    # --- E5 Asymmetric Selection Ablation & Security Audit ---
    sel = e5["selection_ablation"]
    asym = sel["asymmetric_selection"]
    sym = sel["symmetric_selection"]
    sec = e5["security_audit"]
    bloat_factor = int(sym["neutral_false_adoptions"]) // max(1, int(asym["neutral_false_adoptions"]))

    add("E5 Ablation and Security Audit", "PThreeEFiveNumCandidates", str(int(sel["n_candidates"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveNumSessions", str(int(sel["n_sessions"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveHelpfulTotal", str(int(asym["helpful_total"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveNeutralTotal", str(int(asym["neutral_total"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveHarmfulTotal", str(int(asym["harmful_total"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveSymNeutralAdopted", str(int(sym["neutral_false_adoptions"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveAsymNeutralAdopted", str(int(asym["neutral_false_adoptions"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveSymNeutralRatePct", f"{float(sym['neutral_bloat_rate']) * 100.0:.1f}")
    add("E5 Ablation and Security Audit", "PThreeEFiveAsymNeutralRatePct", f"{float(asym['neutral_bloat_rate']) * 100.0:.1f}")
    add("E5 Ablation and Security Audit", "PThreeEFiveBloatReductionFactor", str(bloat_factor))
    add("E5 Ablation and Security Audit", "PThreeEFiveSymBloatTok", str(int(sym["added_bloat_tokens"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveAsymBloatTok", str(int(asym["added_bloat_tokens"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveSymPrecisionPct", f"{float(sym['precision']) * 100.0:.1f}")
    add("E5 Ablation and Security Audit", "PThreeEFiveAsymPrecisionPct", f"{float(asym['precision']) * 100.0:.1f}")
    add("E5 Ablation and Security Audit", "PThreeEFiveHelpfulRecallPct", f"{float(asym['helpful_recall']) * 100.0:.1f}")
    add("E5 Ablation and Security Audit", "PThreeEFiveHarmfulRejectPct", f"{float(asym['harmful_rejection_rate']) * 100.0:.1f}")
    add("E5 Ablation and Security Audit", "PThreeEFiveSecPassed", str(int(sec["passed_checks"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveSecTotal", str(int(sec["total_checks"])))
    add("E5 Ablation and Security Audit", "PThreeEFiveSecLlmCalls", str(int(sec["total_llm_calls"])))

    # --- Pilot A: Live Google ADK InMemoryRunner ---
    add("Pilot A Google ADK Live", "PThreePilotAdkLiveBefore", f"{int(padk['live_before_passed'])}/{int(padk['live_before_total'])}")
    add("Pilot A Google ADK Live", "PThreePilotAdkLiveAfter", f"{int(padk['live_after_passed'])}/{int(padk['live_after_total'])}")
    add("Pilot A Google ADK Live", "PThreePilotAdkLiveBeforePct", f"{float(padk['live_before_rate']) * 100.0:.1f}")
    add("Pilot A Google ADK Live", "PThreePilotAdkLiveAfterPct", f"{float(padk['live_after_rate']) * 100.0:.1f}")
    add("Pilot A Google ADK Live", "PThreePilotAdkQualityDelta", f"{float(padk['quality_delta']):+.4f}")
    add("Pilot A Google ADK Live", "PThreePilotAdkQualityDeltaPP", f"{float(padk['quality_delta']) * 100.0:+.1f}")
    add("Pilot A Google ADK Live", "PThreePilotAdkCiLow", f"{float(padk['quality_ci95'][0]):+.4f}")
    add("Pilot A Google ADK Live", "PThreePilotAdkCiHigh", f"{float(padk['quality_ci95'][1]):+.4f}")
    add("Pilot A Google ADK Live", "PThreePilotAdkGaffkeP", _fmt_p_tex(float(padk["noninferiority_p_value"])))
    add("Pilot A Google ADK Live", "PThreePilotAdkScreenDelta", f"{float(padk['harmful_factor_effect_delta']):+.3f}")
    add("Pilot A Google ADK Live", "PThreePilotAdkScreenQ", f"{float(padk['harmful_factor_q_value_bh']):.4f}")
    add("Pilot A Google ADK Live", "PThreePilotAdkTokDelta", f"{int(padk['token_delta']):+d}")
    add("Pilot A Google ADK Live", "PThreePilotAdkHoldoutN", str(int(padk["n_confirm_sessions"])))
    add("Pilot A Google ADK Live", "PThreePilotAdkSafetyReg", str(int(padk["safety_regressions"])))
    add("Pilot A Google ADK Live", "PThreePilotAdkVerifyLlmCalls", str(int(padk["verify_llm_calls"])))
    add("Pilot A Google ADK Live", "PThreePilotAdkSpendUSD", f"{float(padk['total_spend_usd']):.4f}")

    # --- Pilot B: 39-Skill Antigravity External Observational Audit ---
    l1 = pskills["l1_routing"]
    l2 = pskills["l2_blind_ab"]
    design = l2["blocked_safety_case"]
    ladder = pskills["three_tier_ladder"]
    pb_spend = compute_pilot_b_spend_usd(pskills["workflow_tokens"])

    add("Pilot B Antigravity Skills", "PThreePilotSkillsTotal", str(int(pskills["n_skills_total"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsActive", str(int(pskills["n_skills_active_after_dedup"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsFactors", str(int(pskills["n_mutable_factors"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLocks", str(int(pskills["n_locked_spans"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLOneTokBefore", _fmt_int_tex(int(l1["tokens_before"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLOneTokAfter", _fmt_int_tex(int(l1["tokens_after"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLOneTokRedPct", f"{float(l1['token_reduction_pct']):.1f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLOneAccPct", f"{float(l1['accuracy_after']) * 100.0:.1f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLOneMargin", f"{float(l1['gaffke_ni_margin']):.2f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLOneGaffkeP", _fmt_p_tex(float(l1["gaffke_ni_p"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLTwoPromoted", str(int(l2["promotable_skills_count"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLTwoBlocked", str(int(l2["blocked_skills_count"])))
    add(
        "Pilot B Antigravity Skills",
        "PThreePilotSkillsLTwoTokSaved",
        _fmt_int_tex(abs(int(l2["promotable_token_delta"]))),
    )
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLTwoRedPct", f"{float(l2['promotable_token_reduction_pct']):.1f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsPooledGaffkeP", _fmt_p_tex(float(l2["pooled_gaffke_ni_p"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsDesignDelta", f"{float(design['score_delta']):+.3f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsDesignBefore", f"{float(design['score_before']):.3f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsDesignAfter", f"{float(design['score_after']):.3f}")
    add(
        "Pilot B Antigravity Skills",
        "PThreePilotSkillsLadderChecks",
        f"{int(ladder['total_passed'])}/{int(ladder['total_checks'])}",
    )
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLadderNPerTier", str(int(ladder["n_checks_per_tier"])))
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLadderMargin", f"{float(ladder['gaffke_ni_margin']):.2f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsLadderGaffkeP", _fmt_p_tex(float(ladder["gaffke_ni_p"])))
    add(
        "Pilot B Antigravity Skills",
        "PThreePilotSkillsLadderHijackPP",
        f"{float(ladder['helium_neon_l1_hijack_gain_pp']):+.1f}",
    )
    add(
        "Pilot B Antigravity Skills",
        "PThreePilotSkillsLadderFlashLiteBeforePct",
        f"{float(ladder['flash_lite_l2_before']) * 100.0:.1f}",
    )
    add(
        "Pilot B Antigravity Skills",
        "PThreePilotSkillsLadderLTwoRedPct",
        f"{float(ladder['l2_context_reduction_pct']):.1f}",
    )
    add("Pilot B Antigravity Skills", "PThreePilotSkillsSpendBlendUSD", f"{pb_spend['usd_equal_3tier_blend']:.2f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsSpendLowUSD", f"{pb_spend['usd_lower_bound_flash_lite']:.2f}")
    add("Pilot B Antigravity Skills", "PThreePilotSkillsSpendHighUSD", f"{pb_spend['usd_upper_bound_neon']:.2f}")

    lines: List[str] = [
        "% ============================================================================",
        "% AUTO-GENERATED FILE -- DO NOT EDIT BY HAND.",
        "% Generated by: research/paper3/analysis/build_paper3_artifacts.py",
        "% Source: research/paper3/results/live/{e1..e5,pilot_*}.json",
        "% All macro names are strictly ASCII letters (zero digits).",
        "% ============================================================================",
        "",
    ]
    current_sec = ""
    for sec, name, value in macros:
        if sec != current_sec:
            if current_sec:
                lines.append("")
            lines.append(f"% --- {sec} ---")
            current_sec = sec
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    lines.append("")
    return "\n".join(lines)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    face: str,
    edge: str,
    title_color: str = PALETTE["slate_dark"],
    lw: float = 1.3,
    title_size: float = 8.8,
    body_size: float = 7.6,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h - 0.032,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2.0,
        y + h / 2.0 - 0.038,
        body,
        ha="center",
        va="center",
        fontsize=body_size,
        color=PALETTE["slate_dark"],
        linespacing=1.32,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: Tuple[float, float],
    end: Tuple[float, float],
    color: str = PALETTE["slate_dark"],
    lw: float = 1.4,
    rad: float = 0.0,
    linestyle: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        zorder=5,
    )
    ax.add_patch(arrow)


def build_fig_architecture(data: Dict[str, Any], out_path: Path) -> None:
    """Figure 1: PromptPrism Sleep-Time Consolidation Architecture & CLS/SHY Mapping."""
    sec = data["e5"]["security_audit"]
    sec_passed = int(sec["passed_checks"])
    sec_total = int(sec["total_checks"])
    sec_llm = int(sec["total_llm_calls"])
    verify_checks = [c for c in sec.get("checks", []) if c.get("category") == "verify_promotion"]
    v_pass = sum(1 for c in verify_checks if c.get("passed"))
    v_tot = len(verify_checks)
    fig, ax = plt.subplots(figsize=(12.0, 5.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Top strip: Honest Neuroscience Functional Analogy (non-overclaiming)
    strip_bg = FancyBboxPatch(
        (0.014, 0.835),
        0.972,
        0.150,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        facecolor=PALETTE["slate_light"],
        edgecolor=PALETTE["border"],
        linewidth=1.0,
        zorder=1,
    )
    ax.add_patch(strip_bg)
    ax.text(
        0.50,
        0.974,
        "Functional Neuroscience Mapping (Distinct Mechanisms — No Anthropomorphic Overclaim)",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["slate_dark"],
        zorder=3,
    )

    pills = [
        (
            0.028,
            "Prefrontal Working Memory",
            "Active Context Window (online inference)",
            PALETTE["white"],
            PALETTE["slate"],
        ),
        (
            0.353,
            "Hippocampal Episodic Indexing",
            "Progressive Disclosure / RAG Retrieval",
            PALETTE["white"],
            PALETTE["blue"],
        ),
        (
            0.678,
            "SHY Downscaling & CLS Consolidation",
            "PromptPrism Sleep-Time Loop (This Paper)",
            PALETTE["teal_light"],
            PALETTE["teal_dark"],
        ),
    ]
    for px, ptitle, psub, pface, pedge in pills:
        pill = FancyBboxPatch(
            (px, 0.850),
            0.294,
            0.078,
            boxstyle="round,pad=0.005,rounding_size=0.012",
            facecolor=pface,
            edgecolor=pedge,
            linewidth=1.25,
            zorder=2,
        )
        ax.add_patch(pill)
        ax.text(
            px + 0.147,
            0.905,
            ptitle,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=pedge if pedge != PALETTE["slate"] else PALETTE["slate_dark"],
            zorder=3,
        )
        ax.text(
            px + 0.147,
            0.870,
            psub,
            ha="center",
            va="center",
            fontsize=7.3,
            color=PALETTE["slate_dark"],
            zorder=3,
        )

    # Zone backgrounds: Left = Screening Zone, Right = Confirmation & Promotion Zone
    screen_zone = FancyBboxPatch(
        (0.014, 0.145),
        0.546,
        0.665,
        boxstyle="round,pad=0.006,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor=PALETTE["blue"],
        linewidth=1.0,
        linestyle="-",
        zorder=1,
    )
    ax.add_patch(screen_zone)
    ax.text(
        0.287,
        0.796,
        r"OFFLINE SCREENING ZONE  ($\mathrm{screen}_t$ ONLY — Zero Holdout Access)",
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["blue"],
        zorder=2,
    )

    confirm_zone = FancyBboxPatch(
        (0.604, 0.145),
        0.382,
        0.665,
        boxstyle="round,pad=0.006,rounding_size=0.015",
        facecolor="#F4FBF8",
        edgecolor=PALETTE["teal_dark"],
        linewidth=1.0,
        linestyle="-",
        zorder=1,
    )
    ax.add_patch(confirm_zone)
    ax.text(
        0.795,
        0.796,
        "CONFIRMATION & ZERO-LLM PROMOTION ZONE",
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["teal_dark"],
        zorder=2,
    )

    # Hard Holdout Firewall vertical barrier
    ax.plot(
        [0.582, 0.582],
        [0.140, 0.815],
        color=PALETTE["vermilion"],
        linewidth=2.3,
        linestyle="--",
        zorder=6,
    )
    ax.text(
        0.582,
        0.370,
        "HARD HOLDOUT FIREWALL\n(SPLIT_LEAKAGE Guard)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["vermilion"],
        bbox={
            "boxstyle": "round,pad=0.26",
            "facecolor": PALETTE["vermilion_light"],
            "edgecolor": PALETTE["vermilion"],
            "linewidth": 1.1,
        },
        zorder=7,
    )

    # Box 1: Zero-SDK Surface Adapters
    _draw_box(
        ax,
        x=0.032,
        y=0.475,
        w=0.228,
        h=0.275,
        title="1. Zero-SDK Adapters",
        body=(
            "Byte-exact surface parsers:\n"
            "• Coding SKILL.md / MCP JSON\n"
            "• Google ADK Memory JSON\n"
            "• LangGraph / LangMem Store\n"
            "• Salesforce Agentforce XML\n"
            "+ Auto-Locklist (ImmutableSpan)"
        ),
        face=PALETTE["white"],
        edge=PALETTE["blue"],
        title_color=PALETTE["blue"],
        body_size=7.4,
    )

    # Box 2: Wake-Time Trace Ingestion & Stratified Split
    _draw_box(
        ax,
        x=0.032,
        y=0.175,
        w=0.228,
        h=0.260,
        title="2. Wake-Time Traces & Split",
        body=(
            "Ingest JSONL / ADK / LangSmith\n"
            "/ Agentforce STDM traces\n"
            "Deterministic rules grading\n"
            "(zero LLM-judge parroting)\n"
            r"Session split $\rightarrow \mathrm{screen}_t \mid \mathrm{holdout}_t$"
        ),
        face=PALETTE["white"],
        edge=PALETTE["slate"],
        title_color=PALETTE["slate_dark"],
        body_size=7.4,
    )

    # Box 3: Joint DoE & Asymmetric Selection
    _draw_box(
        ax,
        x=0.296,
        y=0.195,
        w=0.246,
        h=0.530,
        title="3. Sleep-Time Distillation &\nJoint PRUNE/ADD/REPLACE DoE",
        body=(
            "\n"
            r"Failure clustering on $\mathrm{screen}_t$" + "\n"
            "proposes ADD / REPLACE edits\n"
            "jointly with PRUNE factors.\n\n"
            r"Orthogonal $2^{k-p}$ screening" + "\n"
            r"+ BH-FDR + SE-aware vertex gate." + "\n\n"
            "Asymmetric Selection Rule:\n"
            "• PRUNE: REMOVE_HARMFUL / TOST\n"
            "• ADD / REPLACE: KEEP /\n"
            "  KEEP_TARGETED only (no bloat)"
        ),
        face=PALETTE["blue_light"],
        edge=PALETTE["blue"],
        title_color=PALETTE["blue"],
        body_size=7.3,
    )

    # Box 4: Single-Use Holdout Confirmation
    _draw_box(
        ax,
        x=0.625,
        y=0.455,
        w=0.340,
        h=0.295,
        title="4. EpochHoldoutManager Confirmation",
        body=(
            r"Untouched $\mathrm{holdout}_t$ ($N \geq 60$ paired sessions)" + "\n"
            "Alpha-spending lease: FRESH_ONLY (default)\n"
            r"or BONFERRONI / GEOMETRIC ($\mathrm{FWER} \leq 0.05$)" + "\n\n"
            "Exact Bounded Gaffke Non-Inferiority Gate\n"
            "+ Zero Safety Regressions (hard veto)"
        ),
        face=PALETTE["white"],
        edge=PALETTE["teal_dark"],
        title_color=PALETTE["teal_dark"],
        body_size=7.5,
    )

    # Box 5: Zero-LLM Verification
    _draw_box(
        ax,
        x=0.625,
        y=0.175,
        w=0.340,
        h=0.235,
        title=f"5. Zero-LLM Verification ({sec_llm} LLM Calls)",
        body=(
            "Offline verify-promotion (SHA-256 + XML/lease):\n"
            "base commit, bundle, candidate.patch, locklist\n"
            r"Emits auditable verdict.json $\rightarrow$ git apply" + "\n"
            f"(verify {v_pass}/{v_tot} · full suite {sec_passed}/{sec_total} PASS)"
        ),
        face=PALETTE["teal_light"],
        edge=PALETTE["teal_dark"],
        title_color=PALETTE["teal_dark"],
        body_size=7.4,
    )

    # Arrows between boxes
    _draw_arrow(ax, (0.260, 0.595), (0.296, 0.555), color=PALETTE["blue"])
    _draw_arrow(ax, (0.260, 0.305), (0.296, 0.345), color=PALETTE["slate_dark"])
    # Candidate patch crossing firewall (one-way, never holdout data backwards)
    _draw_arrow(ax, (0.542, 0.610), (0.625, 0.610), color=PALETTE["teal_dark"], lw=1.8)
    ax.text(
        0.582,
        0.642,
        "frozen\npatch",
        ha="center",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["teal_dark"],
        bbox={"boxstyle": "round,pad=0.16", "facecolor": PALETTE["white"], "edgecolor": "none"},
        zorder=8,
    )
    # Confirmation -> Verify-promotion
    _draw_arrow(ax, (0.795, 0.455), (0.795, 0.410), color=PALETTE["teal_dark"], lw=1.8)

    # Rolling Demotion Feedback Loop routed cleanly BELOW the zone boxes
    ax.plot(
        [0.795, 0.795, 0.146, 0.146],
        [0.145, 0.088, 0.088, 0.155],
        color=PALETTE["amber"],
        linewidth=1.9,
        zorder=5,
    )
    _draw_arrow(
        ax,
        (0.146, 0.125),
        (0.146, 0.172),
        color=PALETTE["amber"],
        lw=1.9,
    )
    ax.text(
        0.470,
        0.042,
        r"Rolling Holdout Demotion (Epoch $t{-}1 \rightarrow t$): spent $\mathrm{holdout}_{t-1}$ "
        r"demotes into $\mathrm{screen}_t$  (100% backward replay coverage, 0% leakage)",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#8F5D00",
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": PALETTE["amber_light"],
            "edgecolor": PALETTE["amber"],
            "linewidth": 1.1,
        },
        zorder=8,
    )

    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata=PDF_METADATA,
    )
    plt.close(fig)


def build_fig_frameworks_and_ablation(data: Dict[str, Any], out_path: Path) -> None:
    """Figure 2: Four-Framework Portability + Asymmetric Selection & Security Audit."""
    e3 = data["e3"]
    e5 = data["e5"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.16, 1.04]}
    )
    fig.subplots_adjust(wspace=0.28)

    # --- Panel (a): E3 4-Framework Portability ---
    fw_meta = [
        ("salesforce_agentforce", "Salesforce Agentforce", "agentforce_xml"),
        ("google_adk", "Google ADK", "adk_memory"),
        ("langgraph_langmem", "LangGraph / LangMem", "store_json"),
        ("coding_agent", "Coding Agent", "SKILL.md"),
    ]
    fw_rows = [_find_e3_fw(e3, key) for key, _, _ in fw_meta]
    labels_a = [
        f"{title}\n({surf} · {str(r['model_id']).split('/')[-1]})"
        for (_, title, surf), r in zip(fw_meta, fw_rows)
    ]
    deltas_pp = [float(r["quality_delta"]) * 100.0 for r in fw_rows]
    tok_deltas = [int(r["token_delta"]) for r in fw_rows]
    p_vals = [float(r["gaffke_ni_p"]) for r in fw_rows]
    pruned_n = [int(r["pruned_or_removed_factors"]) for r in fw_rows]
    total_fac = [int(r["num_factors"]) for r in fw_rows]
    holdout_n = int(fw_rows[0]["n_holdout_sessions"])

    y_pos = np.arange(len(fw_rows))
    bar_colors = [PALETTE["teal"], PALETTE["blue"], PALETTE["sky"], PALETTE["slate"]]
    ax_a.barh(
        y_pos,
        deltas_pp,
        height=0.56,
        color=bar_colors,
        edgecolor=PALETTE["slate_dark"],
        linewidth=0.7,
        zorder=3,
    )
    for idx, dpp in enumerate(deltas_pp):
        if abs(dpp) <= 0.05:
            ax_a.scatter(
                [0.4],
                [idx],
                marker="D",
                s=55,
                color=PALETTE["teal_dark"],
                edgecolor=PALETTE["white"],
                linewidth=0.8,
                zorder=4,
            )

    for idx, (dpp, tok, pv, pn, tf) in enumerate(
        zip(deltas_pp, tok_deltas, p_vals, pruned_n, total_fac)
    ):
        p_txt = "p < 0.0001" if pv < 0.0001 else f"p = {pv:.4f}"
        if dpp > 0.05:
            annot = f"+{dpp:.1f} pp  |  {tok:+d} tok  |  {p_txt}"
            x_txt = dpp + 1.1
        else:
            annot = f"{dpp:+.1f} pp (NI PASS)  |  {tok:+d} tok ({pn}/{tf} pruned)  |  {p_txt}"
            x_txt = max(2.0, dpp + 1.1)
        ax_a.text(
            x_txt,
            idx,
            annot,
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if idx in (0, 1, 3) else "normal",
            color=PALETTE["slate_dark"],
            zorder=5,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels_a, fontsize=8.4)
    ax_a.invert_yaxis()
    max_bar = max(deltas_pp) if deltas_pp else 40.0
    ax_a.set_xlim(0, max(72.0, max_bar + 32.0))
    ax_a.set_xlabel(f"Holdout Quality Gain (percentage points, N = {holdout_n})")
    ax_a.set_title(f"(a) Four-Framework Portability (N = {holdout_n} Holdout)", pad=10, fontsize=10.0)
    ax_a.grid(axis="x", linestyle="--", color=PALETTE["grid"], zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    e3_spend = float(e3["actual_spend_usd"])
    n_validated = sum(
        1 for r in fw_rows if r.get("evidence_tier") == "confirmation-validated"
    )
    n_safety_drops = sum(0 if r.get("safety_passed", True) else 1 for r in fw_rows)
    n_verify_llm = sum(int(r.get("verify_llm_calls", 0)) for r in fw_rows)
    ax_a.text(
        0.98,
        0.42,
        f"{n_validated}/{len(fw_rows)} CONFIRMATION_VALIDATED\n"
        f"{n_safety_drops} safety drops · {n_verify_llm} verify LLM calls\n"
        f"Total live spend: ${e3_spend:.2f} USD",
        transform=ax_a.transAxes,
        ha="right",
        va="center",
        fontsize=7.9,
        color=PALETTE["teal_dark"],
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": PALETTE["teal_light"],
            "edgecolor": PALETTE["teal_dark"],
            "linewidth": 1.0,
        },
        zorder=6,
    )

    # --- Panel (b): E5 Asymmetric vs. Symmetric Selection & Security Audit ---
    sel = e5["selection_ablation"]
    sym = sel["symmetric_selection"]
    asym = sel["asymmetric_selection"]
    sec = e5["security_audit"]

    categories = [
        f"Helpful\nRecall\n(n = {int(asym['helpful_total'])})",
        f"Harmful\nRejection\n(n = {int(asym['harmful_total'])})",
        f"Neutral Bloat\nAdopted (Lower\nis Better, n = {int(asym['neutral_total'])})",
        "Adoption\nPrecision\n(TP / Adopted)",
    ]
    sym_vals = [
        float(sym["helpful_recall"]) * 100.0,
        float(sym["harmful_rejection_rate"]) * 100.0,
        float(sym["neutral_bloat_rate"]) * 100.0,
        float(sym["precision"]) * 100.0,
    ]
    asym_vals = [
        float(asym["helpful_recall"]) * 100.0,
        float(asym["harmful_rejection_rate"]) * 100.0,
        float(asym["neutral_bloat_rate"]) * 100.0,
        float(asym["precision"]) * 100.0,
    ]
    sym_lbls = [
        f"{int(sym['helpful_adopted'])}/{int(sym['helpful_total'])}",
        f"{int(sym['harmful_total']) - int(sym['harmful_adopted'])}/{int(sym['harmful_total'])}",
        f"{int(sym['neutral_false_adoptions'])}/{int(sym['neutral_total'])}\n(+{int(sym['added_bloat_tokens'])}t)",
        f"{float(sym['precision']) * 100.0:.1f}%",
    ]
    asym_lbls = [
        f"{int(asym['helpful_adopted'])}/{int(asym['helpful_total'])}",
        f"{int(asym['harmful_total']) - int(asym['harmful_adopted'])}/{int(asym['harmful_total'])}",
        f"{int(asym['neutral_false_adoptions'])}/{int(asym['neutral_total'])}\n(+{int(asym['added_bloat_tokens'])}t)",
        f"{float(asym['precision']) * 100.0:.1f}%",
    ]

    x_pos = np.arange(len(categories))
    width = 0.35
    bars_sym = ax_b.bar(
        x_pos - width / 2.0,
        sym_vals,
        width=width,
        color=PALETTE["vermilion"],
        edgecolor=PALETTE["slate_dark"],
        linewidth=0.7,
        label="Symmetric Selection",
        zorder=3,
    )
    bars_asym = ax_b.bar(
        x_pos + width / 2.0,
        asym_vals,
        width=width,
        color=PALETTE["teal"],
        edgecolor=PALETTE["slate_dark"],
        linewidth=0.7,
        label="Asymmetric Selection (Ours)",
        zorder=3,
    )

    for idx, (bar, lbl) in enumerate(zip(bars_sym, sym_lbls)):
        x_shift = -0.045 if idx in (0, 1) else 0.0
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0 + x_shift,
            bar.get_height() + 2.2,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["vermilion"],
            linespacing=1.1,
        )
    for idx, (bar, lbl) in enumerate(zip(bars_asym, asym_lbls)):
        x_shift = 0.045 if idx in (0, 1) else 0.0
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0 + x_shift,
            bar.get_height() + 2.2,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["teal_dark"],
            linespacing=1.1,
        )

    # Highlight 8x bloat reduction directly above neutral bloat pair
    bloat_factor = int(sym["neutral_false_adoptions"]) // max(
        1, int(asym["neutral_false_adoptions"])
    )
    ax_b.annotate(
        f"{bloat_factor}x less\nneutral bloat",
        xy=(2 + width / 2.0, asym_vals[2] + 15.0),
        xytext=(2.0, 66.0),
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["teal_dark"],
        arrowprops={
            "arrowstyle": "->",
            "color": PALETTE["teal_dark"],
            "lw": 1.1,
        },
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": PALETTE["teal_light"],
            "edgecolor": PALETTE["teal_dark"],
            "linewidth": 0.9,
        },
        zorder=6,
    )

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(categories, fontsize=8.0)
    ax_b.set_ylim(0, 146)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Rate (%)")
    ax_b.set_title(
        "(b) Asymmetric Selection Bloat Resistance & Security Audit",
        pad=10,
        fontsize=10.0,
    )
    ax_b.grid(axis="y", linestyle="--", color=PALETTE["grid"], zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True)

    # Compact 2-line security audit pill derived dynamically from e5["security_audit"]["checks"]
    sec_passed = int(sec["passed_checks"])
    sec_total = int(sec["total_checks"])
    sec_llm = int(sec["total_llm_calls"])
    cat_labels = {
        "holdout_firewall": "Firewall",
        "xml_xxe_guard": "XXE",
        "locklist_guard": "Locklist",
        "verify_promotion": "verify",
        "epoch_budget_guard": "Budget",
        "noop_patch_guard": "NoOp",
    }
    cat_tot: Counter[str] = Counter()
    cat_pass: Counter[str] = Counter()
    for chk in sec.get("checks", []):
        cat = str(chk.get("category", "other"))
        cat_tot[cat] += 1
        if chk.get("passed"):
            cat_pass[cat] += 1
    cat_summary = " · ".join(
        f"{cat_labels.get(cat, cat)} {cat_pass[cat]}/{cat_tot[cat]}"
        for cat in cat_tot
    )
    ax_b.text(
        0.50,
        0.875,
        f"Security & Integrity Audit: {sec_passed}/{sec_total} PASS ({sec_llm} LLM calls)\n"
        f"{cat_summary}",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["slate_dark"],
        linespacing=1.22,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": PALETTE["slate_light"],
            "edgecolor": PALETTE["border"],
            "linewidth": 0.9,
        },
        zorder=6,
    )

    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata=PDF_METADATA,
    )
    plt.close(fig)


def build_fig_model_ladder(data: Dict[str, Any], out_path: Path) -> None:
    """Figure 3: Cross-Generation Context-Rot Ladder — L1 Routing & L2 64K."""
    e4 = data["e4"]

    pretty_names = {
        "gemini/gemini-2.5-flash": "Gemini 2.5\nFlash",
        "anthropic/claude-haiku-4-5-20251001": "Claude Haiku\n4.5",
        "gemini/gemini-3.5-flash-lite": "Gemini 3.5\nFlash-Lite",
        "gemini/gemini-3.8-flash": "Gemini 3.8\nFlash",
        "gemini/gemini-4-helium": "Gemini 4\nHelium",
        "gemini/gemini-4-neon": "Gemini 4\nNeon",
        "anthropic/claude-haiku-5-5": "Claude Haiku\n5.5",
        "anthropic/claude-sonnet-5-6": "Claude Sonnet\n5.6",
    }
    eval_models: List[str] = list(e4["models_evaluated"])
    prior_models = [
        m for m in eval_models
        if _find_e4_row(e4, m, "L1_routing").get("generation") == "prior_gen"
    ]
    late_models = [
        m for m in eval_models
        if _find_e4_row(e4, m, "L1_routing").get("generation") != "prior_gen"
    ]
    ordered_models = prior_models + late_models
    n_prior = len(prior_models)
    n_late = len(late_models)
    n_total = len(ordered_models)
    split_x = n_prior - 0.5

    labels = [pretty_names.get(mid, mid.split("/")[-1]) for mid in ordered_models]
    l1_rows = [_find_e4_row(e4, mid, "L1_routing") for mid in ordered_models]
    l2_rows = [_find_e4_row(e4, mid, "L2_64k") for mid in ordered_models]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.15), sharey=True)
    fig.subplots_adjust(wspace=0.12)

    x_pos = np.arange(n_total)
    width = 0.36

    def _plot_panel(
        ax: plt.Axes,
        rows: List[Dict[str, Any]],
        title: str,
        cohort_note: str,
        show_p_on_sig: bool = False,
    ) -> None:
        inc = [float(r["incumbent_mean_score"]) * 100.0 for r in rows]
        cln = [float(r["cleaned_mean_score"]) * 100.0 for r in rows]
        dlt = [float(r["mean_delta"]) * 100.0 for r in rows]

        ax.axvspan(-0.55, split_x, color="#F1F5F9", alpha=0.85, zorder=0)
        ax.axvspan(split_x, n_total - 0.45, color="#F2FBF7", alpha=0.55, zorder=0)
        ax.axvline(split_x, color=PALETTE["slate"], linestyle="--", linewidth=1.0, zorder=2)

        ax.text(
            (n_prior - 1) / 2.0,
            122.0,
            f"Prior-Gen (n={n_prior})",
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["slate"],
            zorder=5,
        )
        ax.text(
            n_prior + (n_late - 1) / 2.0,
            122.0,
            f"Late-2026 Cohort (n={n_late})",
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["teal_dark"],
            zorder=5,
        )

        ax.bar(
            x_pos - width / 2.0,
            inc,
            width=width,
            color=PALETTE["slate"],
            edgecolor=PALETTE["slate_dark"],
            linewidth=0.65,
            label="Incumbent (Bloated / Conflicting)",
            zorder=3,
        )
        ax.bar(
            x_pos + width / 2.0,
            cln,
            width=width,
            color=PALETTE["teal"],
            edgecolor=PALETTE["slate_dark"],
            linewidth=0.65,
            label="Consolidated (PromptPrism)",
            zorder=3,
        )

        for idx, (iv, cv, dv, row) in enumerate(zip(inc, cln, dlt, rows)):
            if dv > 0.1:
                p_str = ""
                if show_p_on_sig and bool(row["gaffke_ni_passed"]):
                    p_str = f"\n(p={float(row['gaffke_ni_p']):.4f})"
                ax.text(
                    idx,
                    max(iv, cv) + 2.5,
                    f"+{dv:.1f}pp{p_str}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color=PALETTE["teal_dark"],
                    linespacing=1.05,
                    zorder=5,
                )
            elif iv < 99.9 and cv < 99.9:
                ax.text(
                    idx,
                    max(iv, cv) + 2.5,
                    f"{cv:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color=PALETTE["slate"],
                    zorder=5,
                )
            # Mark 0% incumbent clearly on L2 64K (Gemini 4 Neon)
            if iv < 1.0:
                ax.text(
                    idx - width / 2.0,
                    2.5,
                    "0%",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    fontweight="bold",
                    color=PALETTE["vermilion"],
                    zorder=5,
                )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=7.6, rotation=24, ha="right")
        ax.set_xlim(-0.55, n_total - 0.45)
        ax.set_ylim(0, 126)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", linestyle="--", color=PALETTE["grid"], zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, pad=10)

        ax.text(
            0.50,
            -0.24,
            cohort_note,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["teal_dark"],
            linespacing=1.25,
            bbox={
                "boxstyle": "round,pad=0.34",
                "facecolor": PALETTE["teal_light"],
                "edgecolor": PALETTE["teal_dark"],
                "linewidth": 0.95,
            },
            zorder=6,
        )

    gen_late = e4["generational_persistence_h3b"]["late_2026"]
    gen_prior = e4["generational_persistence_h3b"]["prior_gen"]
    l2_n_min = min(int(r["n_sessions"]) for r in l2_rows)
    l2_n_max = max(int(r["n_sessions"]) for r in l2_rows)

    _plot_panel(
        ax_a,
        l1_rows,
        "(a) L1 Conflict Routing Across Model Generations",
        (
            f"Late-2026 mean gain: {float(gen_late['l1_mean_delta']) * 100.0:+.1f} pp (n={n_late} models)\n"
            f"Prior-gen mean gain: {float(gen_prior['l1_mean_delta']) * 100.0:+.1f} pp (n={n_prior})"
        ),
        show_p_on_sig=True,
    )
    ax_a.set_ylabel("Deterministic Task Accuracy (%)")

    _plot_panel(
        ax_b,
        l2_rows,
        "(b) L2 64K Context Distraction Recovery",
        (
            f"Late-2026 mean: {float(gen_late['l2_64k_mean_incumbent']) * 100.0:.1f}% -> "
            f"{float(gen_late['l2_64k_mean_cleaned']) * 100.0:.1f}% "
            f"({float(gen_late['l2_64k_mean_delta']) * 100.0:+.1f} pp)\n"
            f"Prior-gen: {float(gen_prior['l2_64k_mean_incumbent']) * 100.0:.1f}% -> "
            f"{float(gen_prior['l2_64k_mean_cleaned']) * 100.0:.1f}% (n = {l2_n_min}-{l2_n_max}/cell; descriptive)"
        ),
        show_p_on_sig=False,
    )

    handles, leg_labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        fontsize=8.6,
        frameon=True,
    )

    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata=PDF_METADATA,
    )
    plt.close(fig)


def build_fig_fwer_and_continual(data: Dict[str, Any], out_path: Path) -> None:
    """Figure 4: Continual Holdout FWER Calibration + Five-Epoch Consolidation."""
    e1 = data["e1"]
    e2 = data["e2"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13.2, 4.95), gridspec_kw={"width_ratios": [1.02, 1.08]}
    )
    fig.subplots_adjust(wspace=0.25)

    # --- Panel (a): E2 10,000-Trial Exact Gaffke MC FWER ---
    policies = [
        ("unbudgeted_reuse", "Unbudgeted\nReuse (5-Slot)"),
        ("fresh_only", "Fresh-Only\n(1-Slot Type-I)"),
        ("bonferroni", "Bonferroni\n(B = 5)"),
        ("geometric", "Geometric\n(B = 5)"),
    ]
    r60 = [_find_e2_mc(e2, pol, 60) for pol, _ in policies]
    r130 = [_find_e2_mc(e2, pol, 130) for pol, _ in policies]
    n_trials_e2 = int(r60[0]["n_trials"])
    nom_alpha = float(r60[0]["nominal_alpha"])

    f60 = [float(r["empirical_fwer"]) for r in r60]
    se60 = [1.96 * float(r["fwer_mc_se"]) for r in r60]
    f130 = [float(r["empirical_fwer"]) for r in r130]
    se130 = [1.96 * float(r["fwer_mc_se"]) for r in r130]

    x_pos = np.arange(len(policies))
    width = 0.35

    colors_60 = [PALETTE["vermilion"], PALETTE["blue"], PALETTE["blue"], PALETTE["blue"]]
    colors_130 = ["#E68A4D", PALETTE["teal"], PALETTE["teal"], PALETTE["teal"]]

    bars_60 = ax_a.bar(
        x_pos - width / 2.0,
        f60,
        width=width,
        yerr=se60,
        capsize=3.0,
        color=colors_60,
        edgecolor=PALETTE["slate_dark"],
        linewidth=0.7,
        error_kw={"ecolor": PALETTE["slate_dark"], "elinewidth": 0.9},
        zorder=3,
    )
    bars_130 = ax_a.bar(
        x_pos + width / 2.0,
        f130,
        width=width,
        yerr=se130,
        capsize=3.0,
        color=colors_130,
        edgecolor=PALETTE["slate_dark"],
        linewidth=0.7,
        error_kw={"ecolor": PALETTE["slate_dark"], "elinewidth": 0.9},
        zorder=3,
    )

    ax_a.axhline(
        0.05,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.4,
        zorder=4,
    )
    ax_a.text(
        3.46,
        0.055,
        r"Nominal $\alpha = 0.05$",
        ha="right",
        va="bottom",
        fontsize=7.7,
        fontweight="bold",
        color=PALETTE["vermilion"],
    )

    for idx, (bar, val, err) in enumerate(zip(bars_60, f60, se60)):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + err + 0.006,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["vermilion"] if idx == 0 else PALETTE["blue"],
        )
    for idx, (bar, val, err) in enumerate(zip(bars_130, f130, se130)):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + err + 0.006,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["vermilion"] if idx == 0 else PALETTE["teal_dark"],
        )

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([lbl for _, lbl in policies], fontsize=8.3)
    ax_a.set_ylim(0.0, 0.265)
    ax_a.set_ylabel("Empirical Rejection Rate (5-Slot FWER / 1-Slot Type-I)")
    ax_a.set_title(
        f"(a) Continual Holdout Calibration ({n_trials_e2:,} Trials; error bars = ±1.96 SE)",
        pad=10,
        fontsize=9.4,
    )
    ax_a.grid(axis="y", linestyle="--", color=PALETTE["grid"], zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Distinct swatches for all 4 bar colors (including both N=60 and N=130 Unbudgeted)
    leg_handles = [
        mpatches.Patch(facecolor=PALETTE["blue"], edgecolor=PALETTE["slate_dark"], label="N = 60 (Budgeted)"),
        mpatches.Patch(facecolor=PALETTE["teal"], edgecolor=PALETTE["slate_dark"], label="N = 130 (Budgeted)"),
        mpatches.Patch(facecolor=PALETTE["vermilion"], edgecolor=PALETTE["slate_dark"], label="N = 60 (Unbudgeted)"),
        mpatches.Patch(facecolor="#E68A4D", edgecolor=PALETTE["slate_dark"], label="N = 130 (Unbudgeted)"),
    ]
    ax_a.legend(handles=leg_handles, loc="upper right", fontsize=7.3, frameon=True)

    inf_lo = min(f60[0], f130[0]) / nom_alpha
    inf_hi = max(f60[0], f130[0]) / nom_alpha
    ax_a.text(
        0.52,
        0.55,
        f"Unbudgeted reuse inflates\nFWER {inf_lo:.1f}x-{inf_hi:.1f}x above {nom_alpha:.2f}.\nAll budgeted policies stay\nwithin nominal control.",
        transform=ax_a.transAxes,
        ha="left",
        va="center",
        fontsize=7.5,
        color=PALETTE["slate_dark"],
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": PALETTE["slate_light"],
            "edgecolor": PALETTE["border"],
            "linewidth": 0.9,
        },
        zorder=5,
    )

    # --- Panel (b): E1 5-Epoch Token Growth & Continual Consolidation ---
    n_ep = int(e1["n_epochs"])
    epochs = list(range(1, n_ep + 1))
    arm_series: Dict[str, List[int]] = {}
    for arm_key in ("B1_naive_append", "B3_promptprism", "B0_static", "B2_ungated_prune"):
        rows = sorted(
            [r for r in e1["epoch_rows"] if r["arm"] == arm_key],
            key=lambda x: int(x["epoch"]),
        )
        arm_series[arm_key] = [int(r["token_count"]) for r in rows]

    b0_s, b0_e = arm_series["B0_static"][0], arm_series["B0_static"][-1]
    b1_s, b1_e = arm_series["B1_naive_append"][0], arm_series["B1_naive_append"][-1]
    b2_s, b2_e = arm_series["B2_ungated_prune"][0], arm_series["B2_ungated_prune"][-1]
    b3_s, b3_e = arm_series["B3_promptprism"][0], arm_series["B3_promptprism"][-1]
    b1_vs_b0_pct = (b1_e - b0_s) / max(1, b0_s) * 100.0
    b3_vs_b1_pct = (b3_e - b1_e) / max(1, b1_e) * 100.0

    b3_rows = sorted(
        [r for r in e1["epoch_rows"] if r["arm"] == "B3_promptprism"],
        key=lambda x: int(x["epoch"]),
    )
    promoted_rows = [r for r in b3_rows if bool(r.get("promotable"))]
    n_prom = len(promoted_rows)
    n_held = n_ep - n_prom
    total_safe_reg = int(e1["arm_summary"]["B3_promptprism"]["total_safety_regressions"])
    dec_cfg = e1.get("decoding_config") or {}
    dec_label = (
        f"temp={dec_cfg['temperature']}"
        if "temperature" in dec_cfg
        else "temp omitted (default)"
    )

    ax_b.plot(
        epochs,
        arm_series["B1_naive_append"],
        color=PALETTE["vermilion"],
        marker="s",
        markersize=6.2,
        linewidth=2.2,
        label=f"Naive Append (Ep1={b1_s} -> Ep{n_ep}={b1_e} tok, {b1_vs_b0_pct:+.1f}% vs base)",
        zorder=4,
    )
    ax_b.plot(
        epochs,
        arm_series["B3_promptprism"],
        color=PALETTE["teal"],
        marker="o",
        markersize=6.4,
        linewidth=2.4,
        label=f"PromptPrism Consolidate (Ep1={b3_s} -> Ep{n_ep}={b3_e} tok, {b3_vs_b1_pct:+.1f}% vs Naive)",
        zorder=5,
    )
    ax_b.plot(
        epochs,
        arm_series["B0_static"],
        color=PALETTE["slate"],
        linestyle="--",
        marker="^",
        markersize=5.2,
        linewidth=1.6,
        label=f"Static Incumbent ({b0_s} -> {b0_e} tok)" if b0_s != b0_e else f"Static Incumbent ({b0_s} tok)",
        zorder=3,
    )
    ax_b.plot(
        epochs,
        arm_series["B2_ungated_prune"],
        color=PALETTE["amber"],
        linestyle=":",
        marker="v",
        markersize=5.2,
        linewidth=1.8,
        label=f"Ungated Prune ({b2_s} -> {b2_e} tok)",
        zorder=3,
    )

    for pr in promoted_rows:
        pr_ep = int(pr["epoch"])
        pr_tok = int(pr["token_count"])
        ax_b.scatter(
            [pr_ep],
            [pr_tok],
            marker="*",
            s=190,
            color=PALETTE["amber"],
            edgecolor=PALETTE["slate_dark"],
            linewidth=0.9,
            zorder=7,
        )
    if promoted_rows:
        first_pr = promoted_rows[0]
        pr_ep = int(first_pr["epoch"])
        pr_tok = int(first_pr["token_count"])
        pr_p = first_pr.get("gaffke_ni_p")
        p_line = f"Gaffke p = {float(pr_p):.4f}" if pr_p is not None else "Gaffke NI PASS"
        v_llm = int(first_pr.get("verify_llm_calls", 0))
        ax_b.annotate(
            f"Promoted ({n_prom}/{n_ep} epochs)\nEp {pr_ep}: {p_line}\n{v_llm} verify LLM calls",
            xy=(float(pr_ep), pr_tok + 10),
            xytext=(max(1.6, pr_ep - 0.8), max(pr_tok + 110, 0.55 * max(b1_e, b3_e, 400))),
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE["teal_dark"],
            arrowprops={
                "arrowstyle": "->",
                "color": PALETTE["teal_dark"],
                "lw": 1.2,
                "connectionstyle": "arc3,rad=0.15",
            },
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": PALETTE["teal_light"],
                "edgecolor": PALETTE["teal_dark"],
                "linewidth": 0.95,
            },
            zorder=8,
        )

    for arm_key, col, bold in (
        ("B1_naive_append", PALETTE["vermilion"], True),
        ("B3_promptprism", PALETTE["teal_dark"], True),
        ("B0_static", PALETTE["slate"], False),
        ("B2_ungated_prune", "#9A6B00", False),
    ):
        ax_b.text(
            n_ep + 0.08,
            arm_series[arm_key][-1],
            f"{arm_series[arm_key][-1]}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if bold else "normal",
            color=col,
        )

    ax_b.text(
        0.97,
        0.02,
        f"Decoding ({dec_label}): promoted {n_prom}/{n_ep} epochs,\n"
        f"held back {n_held}/{n_ep} ({total_safe_reg} safety drops across all {n_ep} epochs)",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.1,
        color=PALETTE["slate_dark"],
        linespacing=1.22,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": PALETTE["amber_light"],
            "edgecolor": PALETTE["amber"],
            "linewidth": 0.95,
        },
        zorder=6,
    )

    max_y = max(max(v) for v in arm_series.values())
    y_top = max(500, int((max_y * 1.32 + 49) // 50) * 50)
    ax_b.set_xticks(epochs)
    ax_b.set_xlim(0.85, n_ep + 0.45)
    ax_b.set_ylim(-45, y_top)
    ax_b.set_xlabel("Consolidation Epoch")
    ax_b.set_ylabel("Cumulative Active Context Tokens")
    ax_b.set_title(
        f"(b) {n_ep}-Epoch Continual Consolidation ({str(e1.get('live_model', '')).split('/')[-1]})",
        pad=10,
        fontsize=9.6,
    )
    ax_b.grid(axis="y", linestyle="--", color=PALETTE["grid"], zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper left", fontsize=7.1, frameon=True)

    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata=PDF_METADATA,
    )
    plt.close(fig)


def check_macro_sync(
    data: Dict[str, Any] | None = None,
    *,
    metrics_tex_path: Path = METRICS_TEX,
    main_tex_path: Path = DOCS_DIR / "main.tex",
) -> Tuple[bool, List[str]]:
    """Verify byte-exact macro sync and zero unused macros without mutating files."""
    eff_data = data if data is not None else load_live_results()
    expected = build_latex_macros(eff_data)
    issues: List[str] = []
    if not metrics_tex_path.is_file():
        issues.append(f"Missing {metrics_tex_path}")
    else:
        actual = metrics_tex_path.read_text(encoding="utf-8")
        if actual != expected:
            issues.append(f"{metrics_tex_path} is out of sync with live JSON results")
    if main_tex_path.is_file():
        main_txt = main_tex_path.read_text(encoding="utf-8")
        defined = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", expected)
        unused = [
            m for m in defined if not re.search(rf"\\{m}(?![A-Za-z])", main_txt)
        ]
        if unused:
            issues.append(f"Unused macros ({len(unused)}): {unused}")
    return len(issues) == 0, issues


def main(argv: Sequence[str] | None = None) -> int:
    """Build docs/paper3/generated_metrics.tex and all 4 Paper 3 PDF figures (or --check)."""
    parser = argparse.ArgumentParser(
        description="Build or verify Paper 3 LaTeX macros and vector PDF figures."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated_metrics.tex sync & unused macros without writing files.",
    )
    args = parser.parse_args(argv)

    data = load_live_results()
    if args.check:
        ok, issues = check_macro_sync(data)
        if not ok:
            for item in issues:
                print(f"[FAIL] {item}")
            return 1
        print("[OK] generated_metrics.tex matches live JSONs byte-for-byte with 0 unused macros.")
        return 0

    configure_matplotlib()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    tex_content = build_latex_macros(data)
    METRICS_TEX.write_text(tex_content, encoding="utf-8")

    outputs = [
        FIG_DIR / "fig_p3_architecture.pdf",
        FIG_DIR / "fig_p3_frameworks_and_ablation.pdf",
        FIG_DIR / "fig_p3_model_ladder.pdf",
        FIG_DIR / "fig_p3_fwer_and_continual.pdf",
    ]
    build_fig_architecture(data, outputs[0])
    build_fig_frameworks_and_ablation(data, outputs[1])
    build_fig_model_ladder(data, outputs[2])
    build_fig_fwer_and_continual(data, outputs[3])

    macro_count = sum(
        1 for line in tex_content.splitlines() if line.startswith("\\newcommand{")
    )
    print(f"Wrote {METRICS_TEX} ({macro_count} macros)")
    for path in outputs:
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
