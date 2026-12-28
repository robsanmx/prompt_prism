# Sleep-Time Consolidation for Agent Context

**Full Title:** *Sleep-Time Consolidation for Agent Context: Causal Credit Assignment, Asymmetric Selection, and Continual Holdout Gating Against Context Rot*  
**Author:** Roberto Sanchez (PromptPrism Research Group)  
**Date:** December 25, 2026  

[![Read Paper PDF](https://img.shields.io/badge/PDF-Read%20Full%20Paper%20(15%20pages)-b31b1b.svg)](Sleep_Time_Consolidation_for_Agent_Context.pdf)
[![arXiv Source Bundle](https://img.shields.io/badge/arXiv-LaTeX%20Source%20(.tar.gz)-blue.svg)](arxiv_paper3.tar.gz)

---

## Summary

Long-lived LLM agents accumulate skill files (`SKILL.md`), instruction manuals (`AGENTS.md`), MCP tool schemas, memory stores, and enterprise routing rules over time. Appending bug-fix rules without pruning them causes **context rot**: prompts grow monotonically, stale shortcuts hijack tool calls, and reused evaluation sets hide safety regressions.

We present **PromptPrism's offline sleep-time consolidation engine**, inspired by Complementary Learning Systems (CLS) and Synaptic Homeostasis (SHY). It combines holdout-firewalled rule distillation (`distill.py`), balanced factorial experiments over joint prune, add, and replace edits, an asymmetric bloat-resistant selection rule, rolling holdout demotion (`epochs.py`) with exact Gaffke (2005) / Gil-Pelaez (1951) non-inferiority bounds, zero-SDK framework adapters, and offline cryptographic verification at zero LLM calls.

### Headline Verified Results

1. **Four-Framework Portability Study:** All `4/4` zero-SDK adapters validate on untouched `N = 60` holdouts (`480` sessions total, cross-framework BH `q < 0.05`) with `0` safety regressions, `0` locklist violations, `0` silent model aliasing, and `0` verification LLM calls (`$3.87` live JSON spend; `-283` tokens saved): Salesforce Agentforce XML (`gemini-3.5-flash-lite`) **`+41.2 pp`** (`-145` tokens), Google ADK on `claude-haiku-5-5` **`+7.5 pp`** (`-58` tokens, `0` truncations), LangGraph/LangMem **`+4.0 pp`** (`-41` tokens), and Coding Agent on `gemini-3.8-flash` **`-39` tokens** at exact parity (`+0.0 pp`, `0.36%` tool truncation).
2. **Cross-Generation Model-Ladder Study (7 Verified Models):** Raising reasoning models from `512` to `2,048` output tokens removes all thinking-budget truncation (`0` truncations across all 7 models; aliased `gemini-2.5-flash` removed). Late-2026 models hold **`100.0% -> 100.0%`** on simple L1 routing and 64K execution (`+0.0 pp` unweighted and weighted), yet genuine distractor recovery still appears at **32K** (`claude-haiku-5-5 +20.0 pp`, `gemini-3.8-flash +10.0 pp`; cohort `+5.0 pp` unweighted / `+6.0 pp` weighted) and **8K** (`claude-haiku-4-5 +10.0 pp`).
3. **Continual Holdout Calibration & Asymmetric Selection Audit:** Over `10,000` exact Gaffke Monte Carlo trials (`B = 5` slots, `m = 0.05`, `alpha = 0.05`), unbudgeted holdout reuse inflates FWER to **`0.211`** (`N = 60`) and **`0.186`** (`N = 130`), while `FRESH_ONLY` (1-slot Type-I error), `BONFERRONI`, and `GEOMETRIC` keep error within `0.05` (`0.5 SE`). Rolling demotion preserves `100%` vs. `0%` Epoch-1 holdout coverage (`240` retired sessions rolled into screening, `S_5 = 300`, `0` leakage). Production screening attribution cuts neutral token bloat **`8x`** (`1/20, +35` tokens vs. `8/20, +278` tokens; `95.2%` vs. `71.4%` precision across a 5-regime noise sweep), and our offline security suite passes **`16/16`** checks at `0` LLM calls.
4. **Five-Epoch Continual Consolidation Study:** On `gemini-3.5-flash-lite` (`0` truncations, identical stale drift across all 4 arms, exact `60/60` shared holdouts, `$2.74`), **Naive Append** bloated **`+189.5%`** (`171 -> 495` tokens), whereas **PromptPrism Consolidate** conservatively short-circuited all `5/5` epochs as no-ops (`0/5` promoted, `0` holdout leases spent, `0` safety drops, **`1.000`** Epoch-1 retention vs. Ungated Prune's `0.804`, and **`-31.9%`** fewer tokens than Naive Append). Total valid Tier-1 five-study live spend is `$9.83` (`$12.31` grand total billed; full protocol amendments `DEV-P3-001..005` in Appendix B and `deviations.md`).
5. **Real-World Case Studies (Section 5.6):** Case Study A lifts a live Google ADK `InMemoryRunner` agent from **`3/6` to `6/6`** (`+27.5 pp`, Gaffke `p = 0.0014` at `m = 0.05`, `$0.0564`). Case Study B (an external observational workstation audit of `39` Antigravity skills at `m = 0.10`, estimated spend `$3.41` equal 3-tier blend, range `$0.84-$5.73`) trims L1 routing metadata **`-44.9%`** at `100.0%` accuracy (`40/40`, `p = 0.0148`) while blocking a **`-0.190` safety regression** on `design-taste-frontend` (`2` task-level safety failures).

---

## Files in This Directory

| File | Description |
|:---|:---|
| [`Sleep_Time_Consolidation_for_Agent_Context.pdf`](Sleep_Time_Consolidation_for_Agent_Context.pdf) | Compiled 15-page paper PDF (4 vector figures, 8 tables, 31 verified references, Appendices A-C) |
| [`main.tex`](main.tex) | arXiv-ready LaTeX source (pure 7-bit ASCII, Tectonic & `pdfLaTeX` compatible, `\input{generated_metrics.tex}`) |
| [`generated_metrics.tex`](generated_metrics.tex) | Auto-generated machine-bound LaTeX macros (164 macros derived directly from live JSONs, 0 unused) |
| [`main.bbl`](main.bbl) | Pre-compiled BibTeX bibliography for arXiv AutoTeX |
| [`references.bib`](references.bib) | Raw BibTeX references (31 verified primary DOIs & arXiv IDs) |
| [`figures/fig_p3_architecture.pdf`](figures/fig_p3_architecture.pdf) | Figure 1: Sleep-Time Consolidation Loop & CLS/SHY architectural boundaries |
| [`figures/fig_p3_frameworks_and_ablation.pdf`](figures/fig_p3_frameworks_and_ablation.pdf) | Figure 2: Four-Framework Portability Study & Asymmetric Selection Ablation / Security Audit |
| [`figures/fig_p3_model_ladder.pdf`](figures/fig_p3_model_ladder.pdf) | Figure 3: Cross-Generation Model-Ladder Study (L1 conflict routing & L2 64K distractor recovery) |
| [`figures/fig_p3_fwer_and_continual.pdf`](figures/fig_p3_fwer_and_continual.pdf) | Figure 4: Continual Holdout Calibration Study & Five-Epoch Continual Consolidation Study |
| [`arxiv_paper3.tar.gz`](arxiv_paper3.tar.gz) | Clean arXiv source bundle (`main.tex`, `main.bbl`, `references.bib`, `generated_metrics.tex`, `figures/*.pdf`) |
| [`arxiv_paper3_metadata.txt`](arxiv_paper3_metadata.txt) | Copy-paste arXiv submission metadata (categories, comments, `< 1,920`-char abstract, upload checklist) |

---

## Reproducing All Numbers, Figures, and PDF

- **Preregistration, SAP, COI & Protocol Amendments:** [`research/paper3/protocol/`](../../research/paper3/protocol/)
- **Unified Benchmark Runner:** [`research/paper3/reproduce_paper3.py`](../../research/paper3/reproduce_paper3.py) (`--mode mock` at `$0.00`; `--mode live`)
- **Archived Live Results & Case Studies:** [`research/paper3/results/live/`](../../research/paper3/results/live/)
- **Deterministic Macro & Figure Builder:** [`research/paper3/analysis/build_paper3_artifacts.py`](../../research/paper3/analysis/build_paper3_artifacts.py)
- **Architecture Specification:** [`docs/adr/0002-sleep-time-consolidation-and-adapters.md`](../adr/0002-sleep-time-consolidation-and-adapters.md)

---

## Citation

```bibtex
@misc{sanchez2026sleeptime,
  title={Sleep-Time Consolidation for Agent Context: Causal Credit Assignment, Asymmetric Selection, and Continual Holdout Gating Against Context Rot},
  author={Sanchez, Roberto},
  year={2026},
  month={December},
  howpublished={PromptPrism Research Group Technical Report},
  url={https://github.com/robsanmx/prompt_prism/blob/main/docs/paper3/Sleep_Time_Consolidation_for_Agent_Context.pdf}
}
```
