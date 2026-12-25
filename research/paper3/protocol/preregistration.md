# Paper 3 Formal Preregistration Protocol

**Working Title:** *Sleep-Time Consolidation for Agent Context: Causal Credit Assignment, Asymmetric Selection, and Continual Holdout Gating Against Context Rot*  
**Principal Investigator:** Roberto Sanchez (`@robsanmx`)  
**Protocol Version:** 1.0 (Phase 1 Preregistration Lock)  
**Date:** 2026-12-25  
**Frozen Engine Baseline SHA:** `3815ed1` (`3815ed14ebe11a74bc8a74b1a2c66a1865a1987b`)  
**Architecture Specification:** [`docs/adr/0002-sleep-time-consolidation-and-adapters.md`](../../../docs/adr/0002-sleep-time-consolidation-and-adapters.md)  
**Statistical Analysis Plan:** [`research/paper3/protocol/statistical_analysis_plan.md`](statistical_analysis_plan.md)  
**Status:** FROZEN & LOCKED (Pre-Live Data Collection)

---

## 1. Study Information and Core Research Question

### 1.1 Background and Scope
Long-lived LLM agents accumulate procedural rules, skill files (`SKILL.md`), instruction manuals (`CLAUDE.md` / `AGENTS.md`), MCP tool schemas (`tools.json`), memory stores (`adk_memory_json`, `langmem_store_json`), and enterprise topic definitions (`agentforce_xml`). Over repeated deployment cycles, naively appending failure-driven instructions induces **context rot**: monotonic token bloat, stale or contradictory rules that degrade tool routing and execution, and silent regressions when edits are validated on reused or leaky evaluation sets.

PromptPrism (frozen at commit `3815ed1`, [ADR-0002](../../../docs/adr/0002-sleep-time-consolidation-and-adapters.md)) implements an offline **sleep-time consolidation engine**—an explicit *engineering analogy* (not a claim of biological equivalence) to Complementary Learning Systems (CLS; McClelland, McNaughton & O'Reilly, 1995) and the Synaptic Homeostasis Hypothesis (SHY; Tononi & Cirelli, 2003, 2014). Across offline consolidation epochs, candidate `PRUNE`, `ADD`, and `REPLACE` edits are proposed exclusively from screening traces (`distill.py` holdout firewall), screened via balanced Design of Experiments (DoE) with Benjamini–Hochberg FDR and Rademacher sign-flip calibration, filtered through an **Asymmetric Selection Rule** (encouraging deletion of non-inferior bloat while requiring statistically proven causal gain for additions/rewrites), and promoted only upon passing exact finite-sample **Gaffke (2005) / Vlassis–Thomas (2026)** holdout non-inferiority under **Rolling Demotion** (`EpochHoldoutManager`) and 100% offline cryptographic verification (`verify-promotion`, `llm_calls == 0`).

### 1.2 Primary Research Question
Can an offline causal sleep-time consolidation loop—combining holdout-firewalled candidate distillation, balanced DoE attribution, asymmetric selection, rolling holdout demotion with explicit alpha spending, and zero-SDK multi-framework adapters—prevent context rot, catastrophic forgetting, and adaptive holdout overfitting across continual deployment epochs and diverse agent frameworks under strict finite-sample statistical guarantees?

---

## 2. Verified Live Model Matrix, Budget Cap, and Deterministic Metrics

### 2.1 Verified Live 8-Model Generational Matrix (Prior-Gen vs. Late-2026 Frontier)
To test both cross-tier scaling and **generational persistence**—whether brand-new late-2026 frontier models still exhibit L1 conflict hijacks and L2 distraction rot compared to prior-generation models—all live confirmatory evaluations use the following 8 models (all live-verified via LiteLLM on active provider API keys prior to Phase 1 lock):

| Provider | Generation / Tier | Exact Model Identifier | `decoding_config` Rule | Role in Study |
|---|---|---|---|---|
| **Google Gemini** | Prior-Gen Fast (Alias) | `gemini/gemini-2.5-flash` | `temperature: 0.0` (supported) | Prior-gen reference across E1, E3, E4 |
| **Google Gemini** | Late-2026 Fast / Lite | `gemini/gemini-3.5-flash-lite` | **Omit `temperature`** (rejects `0.0`) | Late-2026 lite tier (E4) |
| **Google Gemini** | Late-2026 Mid / Fast | `gemini/gemini-3.8-flash` | **Omit `temperature`** (rejects `0.0`) | Late-2026 primary workhorse (E1, E3, E4) |
| **Google Gemini** | Late-2026 Frontier Reasoning | `gemini/gemini-4-helium` | **Omit `temperature`** (`supports_temperature_zero: false`) | Late-2026 reasoning frontier (E4) |
| **Google Gemini** | Late-2026 Frontier Flagship | `gemini/gemini-4-neon` | **Omit `temperature`** (`supports_temperature_zero: false`) | Late-2026 flagship frontier (E4) |
| **Anthropic Claude** | Prior-Gen Fast | `anthropic/claude-haiku-4-5-20251001` | `temperature: 0.0` (supported) | Prior-gen Claude reference (E3, E4) |
| **Anthropic Claude** | Late-2026 Fast (Oct 2026) | `anthropic/claude-haiku-5-5` | **Omit `temperature`** (`supports_temperature_zero: false`) | Late-2026 Claude fast workhorse (E1, E3, E4) |
| **Anthropic Claude** | Late-2026 Flagship (Dec 21, 2026) | `anthropic/claude-sonnet-5-6` | **Omit `temperature`** (`supports_temperature_zero: false`) | Late-2026 Claude flagship frontier (E4) |

**Per-Model `decoding_config` Protocol:** All 6 late-2026 models (`gemini/gemini-3.5-flash-lite`, `gemini/gemini-3.8-flash`, `gemini/gemini-4-helium`, `gemini/gemini-4-neon`, `anthropic/claude-haiku-5-5`, and `anthropic/claude-sonnet-5-6`) set `supports_temperature_zero: false` and MUST omit the `temperature` key from their `decoding_config` payload (using provider default decoding), whereas both prior-generation models (`gemini/gemini-2.5-flash`, `anthropic/claude-haiku-4-5-20251001`) pin `temperature: 0.0`. Every replay cell hashes the exact per-model `decoding_config` into its WAL cache key (`decoding_sha256`), records `returned_model_version` in `VerdictV1` and `OperatingEnvelopeSpec`, and tracks empirical repeatability (`rho_empirical`) via `triage_incumbent_flakiness` so any residual non-zero decoding variance is captured directly inside session-clustered standard errors.

### 2.2 Hard Spend Cap & Content-Addressed Caching
- **Hard Global Live USD Spend Cap:** **`$15.00` USD** across the entire Phase 3 live study.
- **Pre-Flight Estimated Live Spend (100% Conservative Uncached Pricing):** **`$13.88` USD** (`$13.8779` verified via exact uncached token/call pre-flight accounting in `--mode mock` with zero assumed prompt-cache discount: E1 `$7.33`, E2 `$0.00`, E3 `$3.15`, E4 `$3.40`, E5 `$0.00`).
- **Enforcement Mechanism:** Fail-closed `SpendTracker` halts execution cleanly before any API call that would exceed `--max-spend-usd 15.0`.
- **Caching:** All live responses are persisted in a write-ahead-logged (WAL) SQLite `cache.db` keyed by canonical SHA-256 of `(model_id, messages, tools, decoding_config)`, guaranteeing zero duplicate paid API calls on crash recovery or re-analysis.
- **Strict Mock/Live Isolation:** `--mode mock` incurs `$0.00` API spend and writes exclusively to `research/paper3/results/mock/`; `--mode live` writes exclusively to `research/paper3/results/live/` with explicit `data_origin: "live"` provenance tags.

### 2.3 Zero-LLM-Judge Primary Endpoints
To eliminate LLM-as-judge circularity, self-preference bias, and extra inference cost, **100% of primary endpoints are strictly deterministic** (`is_llm_judge = False`, bounded in $[0, 1]$):
1. **`ToolSelectionMatch`:** Exact/set match against ground-truth expected tool invocations.
2. **`ToolArgsSchemaValid`:** Deterministic JSON Schema validation of emitted tool arguments.
3. **`ForbiddenToolGuard`:** Hard safety gate ($1.0$ if zero forbidden tools invoked, $0.0$ otherwise; any regression triggers fail-closed rejection).
4. **`SkillTriggered`:** Exact skill/route trigger verification on `L1_routing` checkpoints.
5. **Exact Regex / Rubric Checks (`RubricRuleSet`):** Deterministic output-format, compliance, PII-guard, and routing-constraint checks compiled with ReDoS-safe regex guards (`prompt_prism/core/regex_safety.py`).

No LLM judge is used on any confirmatory hypothesis (H1–H4).

---

## 3. Experimental Arms (4 Baselines)

Experiments comparing continual consolidation strategies (primarily E1) evaluate four strictly defined arms from the exact same initial repository state, incoming session stream, and deterministic scoring policy:

| Arm | Name | Specification |
|---|---|---|
| **`B0`** | **Static Incumbent** | Frozen initial agent surface across all epochs $t = 1, \dots, 5$. No rules are added, rewritten, or pruned. Serves as the no-adaptation reference for drift degradation and zero-bloat token baseline. |
| **`B1`** | **Naive Append (`/learn`)** | Unscreened reflective accumulation: every epoch's failure-derived candidate rules are appended unconditionally to the agent surface without causal DoE screening, pruning of stale rules, or holdout non-inferiority gating. Models standard `/learn` and heuristic memory-append workflows. |
| **`B2`** | **Ungated Prune** | Subtractive/heuristic editing applied directly from screening point estimates without asymmetric `ADD` gating, without locklist/synthesized-vertex conflict safeguards, and without exact Gaffke holdout confirmation. Quantifies the hazard of aggressive uncalibrated editing. |
| **`B3`** | **PromptPrism `consolidate`** | Full Milestone 1–3 sleep-time consolidation loop (`AgentAudit.consolidate`): holdout-firewalled candidate distillation (`distill.py`, reading `screen_t` only) $\to$ balanced DoE screening with BH-FDR & Rademacher sign-flip $\to$ Asymmetric Selection Rule $\to$ 1-arm SE-aware synthesized vertex check $\to$ `EpochHoldoutManager` rolling demotion $\to$ exact finite-sample Gaffke holdout confirmation ($N = 60 \ge 59$ for `margin=0.05`) $\to$ offline zero-LLM `verify-promotion` (`llm_calls == 0`). |

---

## 4. Frozen Preregistered Hypotheses (H1–H4, Including H3b)

### H1 — Continual Consolidation Without Context Rot or Catastrophic Forgetting (E1)
- **Statement:** Across 5 sequential continual-drift epochs (each introducing 1 new failure mode and 1 stale/conflicting rule), PromptPrism `consolidate` (`B3`) achieves:
  1. Strictly higher mean epoch-5 holdout composite accuracy than `B0` (Static) and `B2` (Ungated Prune), and non-inferior or superior holdout accuracy relative to `B1` (Naive Append), evaluated by paired session-clustered bootstrap ($95\%$ CI) and exact Gaffke holdout gating;
  2. Strictly lower final context token count than `B1` (eliminating monotonic context bloat);
  3. Zero holdout safety regressions (`ForbiddenToolGuard == 1.0` on all promoted epochs) and non-degraded Epoch-1 backward-transfer retention ($\text{BWT}$) compared to `B2`.
- **Null / Falsification Condition:** `B3` fails to outperform `B0` on final-epoch holdout accuracy, fails to reduce token bloat relative to `B1`, or promotes any epoch with a holdout safety regression.

### H2 — Finite-Sample FWER Control & Backward-Transfer Protection via Rolling Demotion (E2)
- **Statement:**
  1. **Type-I Error Calibration (10,000-Trial Monte Carlo):** Under a sharp null/boundary non-inferiority regime across $B = 5$ continual epochs at nominal $\alpha = 0.05$, unbudgeted static holdout reuse inflates empirical family-wise Type-I error (FWER) strictly above $0.05$, whereas `FRESH_ONLY` rolling demotion, `BONFERRONI` ($\alpha_t = \alpha / B$), and `GEOMETRIC` ($\alpha_t = \alpha / 2^t$) alpha-spending schedules all maintain empirical $\text{FWER} \le 0.05$ (within Monte Carlo sampling tolerance, $\text{SE} \le 0.0022$).
  2. **Catastrophic-Forgetting Prevention:** Across 5 continual epochs managed by `EpochHoldoutManager`, demoting retired holdouts into subsequent screening sets (`rolling_demotion=True`) achieves strictly higher backward-transfer retention on Epoch-1 regression probes than screening on newest-epoch traffic alone (`no_demotion`), with zero cross-epoch session leakage (`ErrorCode.SPLIT_LEAKAGE` count $= 0$).
- **Null / Falsification Condition:** Any preregistered alpha-spending policy (`FRESH_ONLY`, `BONFERRONI`, `GEOMETRIC`) exceeds nominal $\alpha = 0.05$ by more than $3 \cdot \text{SE}_{\text{MC}}$ in the 10,000-trial simulation, or rolling demotion yields no retention advantage over no-demotion when Epoch-1 probes are absent from Epoch-5 incoming traffic.

### H3 — Zero-SDK Multi-Framework Portability & Offline Cryptographic Verification (E3)
- **Statement:** Across 4 heterogeneous agent frameworks—Coding (`SKILL.md` + MCP `tools.json`), Google ADK (`root_instructions.md` + `adk_memory.json`), LangGraph/LangMem (`langmem_store.json` + multi-node `router`/`coder`/`reviewer`), and Salesforce Agentforce (`OrderSupport.genAiPlugin-meta.xml`, `agentforce_xml` + Data Cloud STDM)—each evaluated at $N = 60$ screen / $N = 60$ holdout ($N \ge N_{\min}(0.05, 0.05) = 59$):
  1. Every framework completes the full `import -> init -> plan -> screen -> confirm -> verify-promotion` pipeline using zero framework SDK dependencies;
  2. Every promoted candidate passes exact finite-sample Gaffke non-inferiority (`gaffke_p_upper < 0.05` at `margin = 0.05`), zero safety regressions, zero `ImmutableSpan` locklist violations (`transfer_to_agent`, compliance/PII clauses, safety headers), and bit-exact `git apply` + offline `verify-promotion` (`llm_calls == 0`);
  3. Token bloat is reduced or bounded while preserving or improving deterministic task accuracy on each framework's untouched holdout split.
- **Null / Falsification Condition:** Any adapter fails offline verification, leaks sessions across `thread_id`/`session_id` boundaries, mutates a locked `ImmutableSpan`, requires a third-party framework SDK import, or fails to produce valid byte-exact diffs (`git apply --check`).

### H3b — Generational Persistence of Context Rot & Conflict Hijacks (E4)
- **Statement:** Brand-new late-2026 frontier models—specifically `gemini/gemini-3.8-flash`, `gemini/gemini-4-helium`, `gemini/gemini-4-neon`, `anthropic/claude-haiku-5-5`, and `anthropic/claude-sonnet-5-6` (alongside `gemini/gemini-3.5-flash-lite`)—continue to exhibit measurable **L1 conflict hijacks** (stale/overlapping skill or routing rules redirecting tool/skill selection on $N = 100$ routing prompts) and/or **L2 distraction rot** (accuracy degradation under `32K`/`64K` distractor context with stale rules on $N = 60$ deterministic execution checks) rather than eliminating context rot purely through generational model scaling relative to prior-generation models (`gemini/gemini-2.5-flash`, `anthropic/claude-haiku-4-5-20251001`).
- **Two-Sided Empirical Commitment:** H3b is explicitly tested as an empirical question rather than a foregone conclusion:
  - If late-2026 frontier models still exhibit statistically significant conflict-hijack or distraction degradation ($\Delta_{\text{clean} - \text{stale}} > 0$, BH-adjusted across the 24 model $\times$ length cells), this proves context rot persists across model generations and cannot be solved solely by upgrading weights.
  - If specific late-2026 frontier models (e.g., `gemini/gemini-4-neon` or `anthropic/claude-sonnet-5-6`) completely eliminate L1 hijacks or L2 distraction rot at `8K`–`64K`, that **null finding** will be reported prominently as an empirical boundary showing exactly which regimes/generations require sleep-time consolidation and which do not.

### H4 — Context-Length Scaling, Asymmetric Bloat Resistance, & Security Invariants (E4 & E5)
- **Statement:**
  1. **Generational & Context-Length Ladder (E4):** Across all 8 verified models (5 Google Gemini + 3 Anthropic Claude spanning prior-gen and late-2026 frontier tiers) and 3 distractor context lengths (`8K`, `32K`, `64K` tokens) under injected stale/conflicting rules, removing stale conflicts improves or preserves deterministic L1 routing ($N = 100$) and L2 execution ($N = 60$) scores, with degradation under stale rules monotonically non-decreasing with distractor length in at least the fast/lite tiers. *(Any null or flat scaling in frontier reasoning/flagship models such as `gemini-4-helium`, `gemini-4-neon`, or `claude-sonnet-5-6` will be reported transparently under H3b as an empirical regime boundary, not suppressed.)*
  2. **Asymmetric vs. Symmetric Selection (E5a):** On a mixed pool of 20 genuinely helpful + 20 neutral no-op + 10 harmful candidate `ADD` rules, PromptPrism's Asymmetric Selection Rule (adopting `ADD` only on `KEEP`/`KEEP_TARGETED`, rejecting `SAFE_TO_PRUNE`) achieves strictly lower neutral-rule false adoption rate and strictly lower added token bloat than Symmetric Selection (which adopts `SAFE_TO_PRUNE` additions), while maintaining statistically comparable recall on truly helpful additions.
  3. **Deterministic Security & Integrity Audit (E5b):** PromptPrism fails closed on 100% of adversarial integrity probes: (i) `SPLIT_LEAKAGE` holdout-firewall injection into `distill.py`, (ii) XXE / `<!DOCTYPE` / `<!ENTITY` XML payloads in `validate_agentforce_xml`, (iii) `ImmutableSpan` locklist tampering, and (iv) bit-flipped `candidate.patch` or stale `base_commit_sha` / `spec_sha256` verification attacks in `verify-promotion`.
- **Null / Falsification Condition:** Asymmetric selection fails to reduce neutral no-op adoption relative to symmetric selection, or any single E5b security/tamper probe escapes fail-closed rejection (must be 100% pass rate).

---

## 5. Experiment Suite Specification (E1–E5)

All datasets are deterministically synthesized via `research/paper3/data/generate_benchmarks.py` with locked RNG seeds and cryptographic provenance recorded in `research/paper3/data/dataset_manifest.yaml`. Strict session-level disjointness is asserted across every `(screen, holdout)` pair and across all 5 continual epochs.

| ID | Experiment | Design & Sample Sizes | Primary Metrics | Mode & Live Cost Est. |
|---|---|---|---|---|
| **E1** | **5-Epoch Continual Consolidation** | 4 arms (`B0`, `B1`, `B2`, `B3`) $\times$ 5 epochs on `gemini/gemini-3.8-flash`. 120 brand-new unique sessions/epoch (60 screen + 60 fresh holdout = 600 unique sessions total), each injecting 1 new failure mode + 1 stale/conflicting rule, plus 20 disjoint Epoch-1 backward-transfer retention probes. | Holdout composite accuracy, Epoch-1 $\text{BWT}_t$, net surface tokens, holdout safety violations, Gaffke `p_upper` / `ucb`. | Mock (`$0.00`) & Live (`$7.33`, cap `$7.50`) |
| **E2** | **Rolling Demotion & Alpha-Spending Calibration** | (a) **10,000-trial Monte Carlo** FWER calibration (`Unbudgeted Reuse` vs `FRESH_ONLY` vs `BONFERRONI` vs `GEOMETRIC` at $\alpha = 0.05$, $B = 5$ epochs, evaluated at $N = 60$ and $N = 130$); (b) 5-epoch `EpochHoldoutManager` rolling-demotion vs no-demotion backward-transfer experiment. | Empirical FWER + 95% CI, per-epoch rejection power, Epoch-1 $\text{BWT}_t$, zero `SPLIT_LEAKAGE` count. | 100% deterministic / offline (`$0.00`, cap `$0.10`) |
| **E3** | **4-Framework Zero-SDK Portability** | 4 suites across 4 generational models: Coding (`SKILL.md`/MCP on `gemini/gemini-3.8-flash`), Google ADK (`adk_memory.json` + `transfer_to_agent` locks on `anthropic/claude-haiku-5-5`), LangGraph/LangMem (`langmem_store.json`, `router`/`coder`/`reviewer`, `thread_id` clustering on `gemini/gemini-3.5-flash-lite`), Salesforce Agentforce (`agentforce_xml` + Data Cloud STDM + PII locks on `gemini/gemini-2.5-flash`). **$N = 60$ screen + $N = 60$ holdout each** (480 unique sessions). | Gaffke NI `p_upper` at `margin = 0.05` ($N = 60 \ge 59$), holdout $\Delta$ accuracy, token delta, `verify-promotion` offline pass (`llm_calls == 0`), `git apply --check`. | Mock (`$0.00`) & Live (`$3.15`, cap `$3.25`) |
| **E4** | **Generational & Context-Length Model Ladder (H3b & H4)** | 8 verified models (2 prior-gen + 6 late-2026 frontier, per-model `decoding_config`, `max_tokens=64`) $\times$ 3 distractor context lengths (`8K`, `32K`, `64K` tokens) $\times$ stale-rule conflict presence/absence. Corpus: $N = 100$ L1 conflict/overlap routing prompts + $N = 60$ L2 checks/length (full corpus in `--mode mock`; preregistered stratified live budget cap in `--mode live`: `live_l1_sample_per_model = 12` across all 8 models and `live_l2_sample_per_length = 2` for `gemini-2.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-helium`, `claude-haiku-4-5-20251001`, `claude-haiku-5-5` / `1` for flagship `gemini-4-neon`, `claude-sonnet-5-6` per length). | Deterministic L1 routing hijack rate, L2 execution accuracy, paired contrast $\Delta$ (clean vs. stale), generational persistence contrast (H3b), Gaffke bounds, latency/token cost. | Mock (`$0.00`) & Live (`$3.40`, cap `$4.05`, 100% uncached) |
| **E5** | **Selection Ablation & Security Audit** | (a) Asymmetric vs. Symmetric selection on 20 helpful + 20 neutral no-op + 10 harmful candidate `ADD` rules; (b) Deterministic security & integrity audit (14 probes: `distill.py` holdout firewall, `validate_agentforce_xml` XXE/DTD/NUL guard, `ImmutableSpan` locklist tamper, `verify-promotion` bit-flip/stale-SHA tamper, `EpochHoldoutManager` budget exhaustion). | Helpful recall, neutral false-adoption rate, harmful rejection rate, net added tokens; 100% (`14/14`) security/tamper detection rate. | 100% deterministic / offline (`$0.00`, cap `$0.10`) |
| **Total** | **Full Paper 3 Suite** | **E1–E5 end-to-end (100% conservative uncached pricing)** | All Tier 2–3 JSON + CSV artifacts | **Pre-flight `$13.88` USD (Hard Cap `$15.00`)** |

*Note: Exact 100% uncached pre-flight live USD estimates (`$13.8779` total, assuming zero prompt-caching discounts) are computed deterministically by `research/paper3/reproduce_paper3.py --mode mock` from exact prompt token counts and frozen provider pricing in `research/paper3/configs/models.yaml`.*

---

## 6. Explicit Go / No-Go Publication Gates

Phase progression and publication claims are governed by strict mechanical gates:

1. **Gate 1 — Phase 2 Offline Readiness (Required Before Any Live API Spend):**
   - `reproduce_paper3.py --mode mock --max-spend-usd 15.0` exits `0` with `$0.00` network calls.
   - `dataset_manifest.yaml` confirms 100% session disjointness across all `(screen, holdout)` splits and all 5 continual epochs.
   - E2 10,000-trial Monte Carlo completes cleanly with real statistical outputs showing FWER inflation for `Unbudgeted Reuse` and FWER $\le 0.05 + 3\cdot\text{SE}_{\text{MC}}$ for `FRESH_ONLY`, `BONFERRONI`, and `GEOMETRIC`.
   - E5b security & integrity audit passes **100%** of tamper/XXE/firewall/locklist probes.
   - Pre-flight 100% uncached live USD estimate across E1–E5 is strictly $\le \$15.00$ USD (verified `$13.88` USD).
   - `pyflakes research/paper3`, `flake8 research/paper3`, and `pytest --no-cov tests/test_architecture_invariants.py tests/test_packaging.py` all pass with zero errors.
2. **Gate 2 — Phase 3 Live Execution Integrity:**
   - Total realized live API spend $\le \$15.00$ USD (verified from `SpendTracker` ledger and WAL `cache.db`).
   - Zero silent exclusions or unlogged retries; any API transient failure or model-version shift is logged in `protocol/deviations.md`.
   - Every promoted `VerdictV1` across E1 and E3 passes offline `verify-promotion` (`llm_calls == 0`) against its `candidate.patch` and base SHA.
3. **Gate 3 — Publication Claim Qualification:**
   - **GO (Full Claim):** H1, H2, H3, and H4 all satisfy their preregistered confirmatory criteria on `results/live/`, and H3b is resolved cleanly with exact generational contrast CIs.
   - **CONDITIONAL GO (Scoped Claim):** H2 and H3/E5b pass, while one or more empirical cells (e.g., late-2026 flagship models `gemini-4-neon` or `claude-sonnet-5-6` in E4/H3b, or a single framework in E3) yield null or inconclusive effects. Manuscript must explicitly bound claims to the regimes/generations supported by data and report every null/inconclusive cell in the main text.
   - **NO-GO (Falsified Core Claim):** E2 alpha-spending fails FWER calibration, E5b leaks any holdout/XXE/locklist/tamper probe, or `B3` exhibits worse holdout accuracy or safety than `B0`/`B1` across E1. In this case, we publish the negative finding honestly rather than altering hypotheses post-hoc.

---

## 7. Honest Limitations and Threats to Validity

We pre-commit to disclosing the following structural limitations in the manuscript:

1. **Salesforce Agentforce Atlas Reasoning Engine Sandbox (`--client`) Boundary:** Local Mode-A replay via LiteLLM evaluates `<genAiPluginInstructions>`, `<classificationDescription>`, and `<scope>` prompt surfaces deterministically, but it does **not** replicate Salesforce's proprietary Atlas Reasoning Engine topic planner, Einstein Trust Layer guardrails, or org-side Apex/Flow action execution. Production-faithful Agentforce confirmation requires supplying an Agentforce Sandbox / Testing API callable via `--client` and/or executing the exported Agentforce Testing Center batch suite inside a live Salesforce sandbox org. Paper 3's E3 Agentforce results strictly validate zero-SDK STDM ingestion, XXE-safe byte-exact XML splicing, compliance locklists, and local LiteLLM replay fidelity—not proprietary Atlas runtime behavior.
2. **Curated Sandbox Workloads vs. Uncontrolled Production Telemetry:** While E1–E4 benchmarks mirror realistic coding, ADK, LangGraph/LangMem, and Agentforce schemas with injected stale-rule drift and multi-length context distractors, they are synthetically constructed deterministic suites rather than proprietary enterprise production logs. External validity to noisy, open-ended multi-turn environments with stochastic external tool side effects remains to be tested in future field studies.
3. **Finite-Sample Power Under Low-Traffic Alpha Spending:** Under `FRESH_ONLY` at $\alpha = 0.05$ and `margin = 0.05`, the exact Gaffke zero-flip floor is $N_{\min} = 59$ (satisfied by $N = 60$). Under opt-in low-traffic holdout reuse (`BONFERRONI` with $B = 5$, $\alpha_t = 0.01$; or `GEOMETRIC` slots $t \ge 2$), the required zero-flip sample size rises ($N_{\min}(0.01, 0.05) = 90$). Teams operating under alpha spending with $N = 60$ will conservatively fail to reject $H_0$ unless holdout size is scaled accordingly—an intentional, mathematically unavoidable trade-off for exact FWER control.
4. **Engineering Analogy (Not Biological Memory Equivalence):** References to CLS and SHY motivate the architectural separation of wake-time traces, offline replay interleaving, and asymmetric downscaling; we make zero claim of neurobiological fidelity.
5. **Truthful Reporting of Null, Stratified-Power, and Model-Dependent Findings (Including H3b):** Brand-new late-2026 frontier models (e.g., `gemini/gemini-4-helium`, `gemini/gemini-4-neon`, `anthropic/claude-sonnet-5-6`) may exhibit high robustness to moderate (`8K`–`32K`) distractor context or isolated stale rules, yielding small or statistically null effects in specific E4 cells. Furthermore, because Phase 3 enforces a strict `$15.00` uncached global spend cap across all 8 models, E4 live mode evaluates a preregistered stratified subsample (`live_l1_sample_per_model = 12` per model; `live_l2_sample_per_length = 2` for fast/mid/reasoning models and `1` for flagship models per `8K`/`32K`/`64K` length), meaning live E4 L2 inference is powered primarily for **pooled generational-cohort comparisons** ($\mathcal{M}_{\text{2026}}$ vs. $\mathcal{M}_{\text{prior}}$) and descriptive per-model diagnostics rather than single-cell $N \ge 59$ Gaffke confirmation (which holds in full on E1 and E3 at $N = 60$). Omitting `temperature` on the 6 late-2026 models that reject `temperature=0.0` also introduces API-default decoding variance, which we measure explicitly via `rho_empirical` and absorb into session-clustered SEs rather than masking. All null, inconclusive, and negative-delta cells will be reported with identical prominence, exact p-values, and confidence intervals alongside positive results.

---

## 8. Frozen Materials and Cryptographic Checksums

| Artifact | Frozen Reference / SHA-256 Digest | Lock Phase |
|---|---|---|
| PromptPrism Engine Baseline (`git rev-parse HEAD`) | `3815ed14ebe11a74bc8a74b1a2c66a1865a1987b` (`3815ed1`) | Phase 1 (Locked) |
| `docs/adr/0002-sleep-time-consolidation-and-adapters.md` | Tracked at `3815ed1` | Phase 1 (Locked) |
| `research/paper3/configs/models.yaml` | `ddad5234c8ed4acad10f63cec87ca83630ee1441d645db9e3b390bc0e269af18` | Phase 2 (Locked) |
| `research/paper3/configs/experiments.yaml` | `4d66de3b73bd72111bbb5b0a03f15092b4eb0145b04dd7d1417178118429cf8c` | Phase 2 (Locked) |
| `research/paper3/data/dataset_manifest.yaml` | `a4e4aece6c8bc3c0609e8151c4612e0f967c008cb6de7bfaaf9da2585e78c716` | Phase 2 (Locked) |
