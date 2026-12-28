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

### DEV-P3-001: Increase `max_tokens` from 64 to 512 (Replay) / 1024 (Distill) for Thinking-Enabled Late-2026 Models
* **Date:** 2026-12-25
* **Phase / Experiment:** Phase 3 — E1 & E4
* **Owner:** Roberto Sanchez (`@robsanmx`)
* **Planned Protocol:** `run_e1_continual.py` and `run_e4_model_ladder.py` initially passed `max_tokens=64` in `get_model_decoding_config(...)` under the assumption of short tool-call JSON responses.
* **Enacted Deviation:** Raised `max_tokens` to `512` for Mode-A replay in E1 and E4 (and `1024` for the 1-call-per-epoch upstream `distill_client` in E1), bumped `max_workers_live` from `4` to `8`, and re-executed ONLY `--only e4,e1` (preserving already-verified E2, E3, and E5 results untouched).
* **Trigger / Cause:** Post-run SQLite WAL cache inspection of `e1_replay_cache.sqlite` and `e4_ladder_cache.sqlite` revealed that thinking-enabled late-2026 models (`gemini/gemini-3.8-flash`, `gemini/gemini-4-helium`, `gemini/gemini-4-neon`, `anthropic/claude-haiku-5-5`) consumed 58–64 tokens on internal `reasoning_tokens` / `thinking_blocks`, triggering `finish_reason='length'` (`MAX_TOKENS`) with `content=None, tool_calls=None` (`0.000` score across all arms). A 4-model tool-call probe at `max_tokens=1024` verified clean `finish_reason='tool_calls'` at `66–89` realized completion tokens on all four models.
* **Inferential Impact:** Eliminates an artificial output-truncation floor artifact unrelated to context rot; does not alter hypotheses H1–H4, deterministic metric definitions, session splits, `N = 60` holdout floors, or already-banked E2/E3/E5 verdicts. Original truncated Phase 3 spend (`$11.02`) and DEV-P3-001 remediation spend are both reported transparently in the paper.
* **Mitigation / Remediation:** Logged prior to re-running `--only e4,e1`; both runs use `max_tokens=512` replay (`1024` distill) with cache keys naturally isolated by `decoding_sha256`.
* **Review Sign-off:** 2026-12-25 (verified via 4-model tool-call probe + cache audit)

### DEV-P3-002: Raise `max_tokens` to 2,048 Across Reasoning Models (E3, E4, E1) & Add 3-Way Truncation Telemetry
* **Date:** 2026-12-26
* **Phase / Experiment:** Phase 3A — E1, E3 & E4
* **Owner:** Roberto Sanchez (`@robsanmx`)
* **Planned Protocol:** `DEV-P3-001` raised `max_tokens` to `512` in E1/E4 only, leaving `run_e3_frameworks.py` at `max_tokens=64`.
* **Enacted Deviation:** Following an independent SQLite cache audit revealing that (a) E3 `coding_agent` (`gemini-3.8-flash`) had `1,320/1,320` (`100%`) and `google_adk` (`claude-haiku-5-5`) had `1,263/1,320` (`95.7%`) `finish_reason='length'` truncations at `max_tokens=64`, (b) E4 had `20/20` (`100%`) of all late-2026 failures caused by `finish_reason='length'` at `max_tokens=512`, and (c) E1 Pass 2 still had `4,093/6,061` (`67.5%`) `finish_reason='length'` at `max_tokens=512`, we ran a Phase 0 64K-context micro-probe (`$0.6194`) verifying `0/5` truncations at `max_tokens=2048` (peak `559` tokens on `gemini-4-neon`), raised `max_tokens=2048` for all 5 reasoning models in `configs/models.yaml` (`512` for non-reasoning models), added automated `assert_zero_truncation()` / 3-way truncation telemetry (`truncation_count`, `prose_truncation_count`, `tool_truncation_count`), and re-executed E4, E3, and E1 on fresh/clean caches (`0` truncations on E4 & E1; `0` on E3 ADK/LangGraph/Agentforce; uniform `max_tokens=2048` with `5/1,380 = 0.36%` residual tool-truncations and `31` non-tool prose essays disclosed transparently on E3 `coding_agent`).
* **Trigger / Cause:** Unbounded internal thinking tokens on late-2026 reasoning models exceeded both `64` and `512` ceilings.
* **Inferential Impact:** Eliminates severe truncation confounds across E3, E4, and E1. E4 late-2026 L1 & 64K accuracies shift to `100.0% -> 100.0%` (`0` truncations), while genuine unconfounded recovery persists at 32K (`gemini-3.8-flash +10.0 pp`, `claude-haiku-5-5 +20.0 pp`) and 8K (`claude-haiku-4-5 +10.0 pp`). E3 `coding_agent` now accurately isolates `f_aggressive_auto_export` (`REMOVE_HARMFUL`, `-39` tok) while preserving `f_schema_inspection_workflow` (`KEEP`).
* **Mitigation / Remediation:** All pre-rerun truncated caches archived outside the repo (`/tmp/paper3_pre_rerun_caches_backup/`); `verify_paper3_caches.py` enforces Gate 1 automatically.
* **Review Sign-off:** 2026-12-26 (verified via Phase 0 micro-probe + `verify_paper3_caches.py` PASS)

### DEV-P3-003: Server-Side Model Aliasing Remediation (`gemini/gemini-2.5-flash` -> `gemini-3.5-flash-lite`)
* **Date:** 2026-12-26
* **Phase / Experiment:** Phase 3A — E3 & E4
* **Owner:** Roberto Sanchez (`@robsanmx`)
* **Planned Protocol:** Evaluate `gemini/gemini-2.5-flash` as a distinct Prior-Gen reference model in E3 (`salesforce_agentforce`) and E4 (`prior_gen` cohort).
* **Enacted Deviation:** Live API telemetry (`returned_model_version`) confirmed Google's API silently aliases `gemini/gemini-2.5-flash` to late-2026 `gemini-3.5-flash-lite` (1,320/1,320 E3 Agentforce rows, 72/72 E4 rows, and re-confirmed in Phase 0 probe). We therefore dropped duplicate aliased `gemini/gemini-2.5-flash` from E4's Prior-Gen cohort (leaving 7 non-aliased models: 1 prior-gen `anthropic/claude-haiku-4-5-20251001` + 6 late-2026 models), relabeled E3 `salesforce_agentforce` honestly as `gemini/gemini-3.5-flash-lite`, and enforced `verify_model_version_aliasing()` across all live caches.
* **Trigger / Cause:** Provider-side model aliasing (Pre-Specified Fallback Trigger #1).
* **Inferential Impact:** Prevents double-counting a late-2026 model inside the Prior-Gen cohort; all 7 E4 models and 4 E3 frameworks now verify `model_aliased == False`.
* **Mitigation / Remediation:** Annotated `deprecated_server_side_alias: true` in `configs/models.yaml`; verified `0` silent aliasing via `verify_paper3_caches.py`.
* **Review Sign-off:** 2026-12-26

### DEV-P3-004: E1 Experimental Fairness, Shared Holdout Parity, `NO_OP_PATCH` Short-Circuit, and Tier-1 Model Selection
* **Date:** 2026-12-26
* **Phase / Experiment:** Phase 3A — E1
* **Owner:** Roberto Sanchez (`@robsanmx`)
* **Planned Protocol:** Run E1 on `gemini/gemini-3.8-flash` (plus 2 `companion_models`) comparing `B0`–`B3` under a `$15.00` global budget.
* **Enacted Deviation:** (1) Fixed 3 benchmark defects discovered during independent audit: injected `_inject_epoch_stale_section` symmetrically into ALL 4 arms (`B0`–`B3`), replaced `B1`/`B2`'s unfair oracle `rule_hint` with the same holdout-firewalled `distill()` proposals seen by `B3`, and ran `B3` first each epoch so all 4 arms evaluate on the **exact same** 60-session `EpochHoldoutManager` holdout split (`60/60` overlap, `holdout_split_sha256` verified). (2) Enabled `skip_triage=False`, threaded a shared `SpendTracker`, and short-circuited empty patches (`NO_OP_PATCH`) before holdout confirmation so zero phantom empty-patch promotions occur. (3) Under approved Tier-1 budget (`global.max_spend_usd: 22.0`), switched E1 primary live model to non-thinking late-2026 `gemini/gemini-3.5-flash-lite` (`$2.7441` realized spend vs cap `$8.00`) and dropped `companion_models`.
* **Trigger / Cause:** Post-audit methodology integrity fixes + Tier-1 spend discipline (Fallback Trigger #2).
* **Inferential Impact:** Eliminates the phantom Epoch-3 empty-patch promotion and asymmetric drift/oracle confounds; demonstrates fail-closed `NO_OP_PATCH` short-circuiting (`0/5` promoted, `0` wasted holdout leases, `0` safety regressions, `1.000` retention vs `B2_ungated_prune`'s `0.804`).
* **Mitigation / Remediation:** All 4 arms verified on identical `holdout_split_sha256` via `verify_paper3_caches.py` Gate 3.
* **Review Sign-off:** 2026-12-26

### DEV-P3-005: Genuine-Engine Offline Replacements (E2, E5a), SAP Additions, and Case Study B Transparency
* **Date:** 2026-12-26
* **Phase / Experiment:** Phase 3A — E2, E4, E5, Case Studies A & B
* **Owner:** Roberto Sanchez (`@robsanmx`)
* **Planned Protocol:** Preregistered E2 rolling-demotion audit, E5a selection ablation, E3/E4 cross-cell BH & paired bootstrap CIs (`statistical_analysis_plan.md`), and Case Studies A & B reporting.
* **Enacted Deviation:** (1) Replaced E2's hardcoded linear decay proxy with real deterministic multi-epoch `AgentAudit.screen()` + `EpochHoldoutManager` replay on `retention_probes_e1.jsonl`, separated `fresh_only` (`per_epoch_type1_error`) from 5-slot shared-holdout FWER, and added `adaptive_worst_case_union_bound`. (2) Replaced E5a's synthetic Gaussian loop with direct calls to production `prompt_prism.agent.stats.run_screening_attribution()` over real `FactorSpec(operation=ADD)` fixtures + 5-regime sensitivity sweep, and expanded E5b to `16/16` deterministic checks (`noop_empty_patch_rejected` + `verify_tampered_lease_candidate_sha`). (3) Implemented paired bootstrap 95% CIs (`B=5,000`), cross-cell BH q-values, and both unweighted & session-weighted cohort means in E4, plus cross-framework BH q-values and `skip_triage=False` (`rho_empirical`) in E3. (4) Added `verify_pilots.py` classifying Case Study B explicitly as an external workstation observational audit disclosing `m=0.10`, `N=32` (`0.90^32=0.034337`), and token-derived spend (`$3.41` equal 3-tier blend, range `$0.84–$5.73`).
* **Trigger / Cause:** Independent audit remediation ensuring zero synthetic shortcuts or undocumented parameter changes.
* **Inferential Impact:** Aligns all offline studies, statistical tables, and case studies 1:1 with production code and SAP commitments.
* **Mitigation / Remediation:** Automated verification via `verify_pilots.py`, `verify_paper3_caches.py`, and `tests/test_paper3_artifacts.py`.
* **Review Sign-off:** 2026-12-26

---

## Updated Post-Amendment Artifact Checksums (Phase 3A Tier-1 Freeze)

Original frozen digests remain preserved unmodified in [`preregistration.md`](preregistration.md). Updated Tier-1 amended checksums:

| File | SHA-256 (Phase 3A Tier-1 Freeze) |
|---|---|
| `research/paper3/configs/experiments.yaml` | `7ed6aee46cabc79adc9dfd3a98c4a645ab0319b3ca312f6aba4fa5bece0d4306` |
| `research/paper3/configs/models.yaml` | `d86a276039f5e20e252ce05707deffe67a2557b0e439da8442450948c5a71930` |
| `research/paper3/data/dataset_manifest.yaml` | `a4e4aece6c8bc3c0609e8151c4612e0f967c008cb6de7bfaaf9da2585e78c716` |
