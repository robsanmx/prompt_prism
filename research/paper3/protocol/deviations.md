# Paper 3 Protocol Deviations Log

**Working Title:** *Sleep-Time Consolidation for Agent Context: Causal Credit Assignment, Asymmetric Selection, and Continual Holdout Gating Against Context Rot*  
**Owner:** Roberto Sanchez (`@robsanmx`), Methodology Lead & Systems Lead  
**Frozen Engine Baseline SHA:** `3815ed1` (`3815ed14ebe11a74bc8a74b1a2c66a1865a1987b`)  
**Protocol Reference:** [`research/paper3/protocol/preregistration.md`](preregistration.md) | [`research/paper3/protocol/statistical_analysis_plan.md`](statistical_analysis_plan.md)  
**Rule:** Any divergence from preregistered sample sizes ($N = 60$ holdout floor), verified model identifiers, `$15.00` global spend cap, deterministic metrics, exclusion rules, or statistical procedures during Phase 2 or Phase 3 execution MUST be logged here immediately upon discovery, prior to finalizing manuscript conclusions.

---

## Pre-Specified Fallback Triggers (Phase 3 Readiness)

To distinguish planned operational contingencies from unplanned deviations, any invocation of the following contingencies must still be logged below with exact timestamps, affected experiments, and inferential impact:
1. **Model Deprecation / Snapshot Drift:** If any of the 8 verified generational models (`gemini/gemini-2.5-flash`, `gemini/gemini-3.5-flash-lite`, `gemini/gemini-3.8-flash`, `gemini/gemini-4-helium`, `gemini/gemini-4-neon`, `anthropic/claude-haiku-4-5-20251001`, `anthropic/claude-haiku-5-5`, `anthropic/claude-sonnet-5-6`) is deprecated, rejects a `decoding_config` parameter, or returns a changed `returned_model_version` mid-run.
2. **Global USD Spend Cap Trigger (`$15.00`):** If realized token usage approaches the `$15.00` hard cap and `SpendTracker` halts an experiment cleanly prior to full completion.
3. **Provider Rate-Limit / Transient Outage:** If sustained HTTP 429/5xx responses require pausing and resuming from WAL SQLite `cache.db` across separate wall-clock windows.
4. **Adapter / Schema Edge Case:** If a live model response triggers an unexpected tool-call wire format requiring parser normalization without altering deterministic metric definitions.

---

## Deviation Entry Template

```markdown
### DEV-P3-XXX: [Brief Summary of Deviation]
* **Date:** YYYY-MM-DD
* **Phase / Experiment:** Phase X — E[1–5]
* **Owner:** [Name]
* **Planned Protocol:** [Exact preregistered specification]
* **Enacted Deviation:** [What was actually executed]
* **Trigger / Cause:** [Root cause, e.g., API deprecation, spend-cap trigger, rate limit]
* **Inferential Impact:** [Effect on H1–H4, Gaffke bounds, FWER, or bootstrap CIs]
* **Mitigation / Remediation:** [Fallback applied, re-analysis, or scope qualification]
* **Review Sign-off:** [Date & Independent Reviewer]
```

---

## Active Deviations

*None logged as of Phase 1 Preregistration Lock (2026-12-25, baseline commit `3815ed1`). All Phase 3 live execution deviations, if any arise, will be appended chronologically below.*
