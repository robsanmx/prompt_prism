# PromptPrism Paper 3 Research Package: Sleep-Time Consolidation & Multi-Framework Agent Governance

This directory contains the preregistered protocol, statistical analysis plan (SAP), governance logs, benchmark configurations, deterministic data generators, experiment runners, and versioned results for **Paper 3**:

**Working Title:** *Sleep-Time Consolidation for Agent Context: Causal Credit Assignment, Asymmetric Selection, and Continual Holdout Gating Against Context Rot*  
**Frozen Engine Baseline SHA:** `3815ed1` (`3815ed14ebe11a74bc8a74b1a2c66a1865a1987b`)  
**Architecture Decision Record:** [`docs/adr/0002-sleep-time-consolidation-and-adapters.md`](../../docs/adr/0002-sleep-time-consolidation-and-adapters.md)  
**Preregistration Protocol:** [`research/paper3/protocol/preregistration.md`](protocol/preregistration.md)  
**Statistical Analysis Plan:** [`research/paper3/protocol/statistical_analysis_plan.md`](protocol/statistical_analysis_plan.md)

---

## 1. Directory Structure

```text
research/paper3/
├── README.md                              # This navigation, versioning & reproducibility guide
├── reproduce_paper3.py                    # Unified mock/live reproduction entry point (E1–E5)
├── protocol/                              # Frozen Phase 1 governance & statistical specifications
│   ├── preregistration.md                 # Hypotheses H1–H4, model matrix, E1–E5, Go/No-Go gates
│   ├── statistical_analysis_plan.md       # Gaffke NI, BH-FDR + sign-flip, asymmetric selection, FWER, bootstrap
│   ├── coi_statement.md                   # Conflict of interest & vendor independence disclosures
│   └── deviations.md                      # Pre- and post-execution protocol deviation log (Phase 3 ready)
├── configs/                               # Frozen model & experiment manifests
│   ├── models.yaml                        # Verified 8-model 2-provider generational matrix & per-model decoding_config
│   └── experiments.yaml                   # Seeds, N=60/60 splits, E1–E5 schedules, $15.00 USD cap
├── data/                                  # Deterministic benchmark synthesis & provenance manifests
│   ├── generate_benchmarks.py             # Offline generator for 4 frameworks, 5-epoch stream, E4 ladder
│   ├── dataset_manifest.yaml              # SHA-256 digests, session counts, strict disjointness proofs
│   └── generated/                         # Materialized sandbox fixtures (Tier 4, git-ignored / regenerable)
├── experiments/                           # Standalone E1–E5 experiment runners
│   ├── run_e1_continual.py                # E1: 5-epoch continual consolidation (B0–B3)
│   ├── run_e2_epochs_mc.py                # E2: 10,000-trial FWER Monte Carlo + rolling demotion
│   ├── run_e3_frameworks.py               # E3: 4-framework zero-SDK portability & offline verification
│   ├── run_e4_model_ladder.py             # E4: 8-model generational ladder (prior-gen vs. late-2026) across 8K/32K/64K context x stale rules
│   └── run_e5_ablations.py                # E5: Asymmetric vs. symmetric selection + security/tamper audit
└── results/                               # Strictly separated mock vs. live empirical outputs
    ├── mock/                              # Phase 2 $0 dry-run, real E2 Monte Carlo, real E5 security audit
    └── live/                              # Phase 3 live-API confirmatory outputs (data_origin: live)
```

---

## 2. Artifact Storage and Versioning Rules (Tier 1–5)

Matching the repository-wide governance standard in [`research/README.md`](../README.md), every Paper 3 artifact belongs to exactly one storage tier. Mock dry-run outputs (`results/mock/`) and live empirical outputs (`results/live/`) are strictly isolated and tagged with explicit provenance metadata (`mode: "mock"` vs. `mode: "live"`).

| Tier | Category | Storage Location | Versioning / Retention Rule | Git Status |
|---|---|---|---|---|
| **Tier 1** | **Code, Protocol & Configs** | `research/paper3/protocol/`, `research/paper3/configs/`, `research/paper3/experiments/`, `research/paper3/reproduce_paper3.py` | Frozen against PromptPrism engine commit `3815ed1` prior to Phase 3 live data collection. Any post-lock change requires a `DEV-P3-XXX` entry in `protocol/deviations.md`. | **Tracked** |
| **Tier 2** | **Manifests & Metadata** | `research/paper3/data/dataset_manifest.yaml`, `research/paper3/results/{mock,live}/*.json` | Immutable JSON/YAML containing SHA-256 checksums, RNG seeds, session counts, disjointness assertions, model snapshot IDs, token counts, and USD spend ledgers. | **Tracked** |
| **Tier 3** | **Aggregate Results** | `research/paper3/results/{mock,live}/*.csv` | Machine-readable tabular summaries (per-epoch trajectories, FWER calibration tables, Gaffke p-values/UCBs, bootstrap CIs) consumed directly by manuscript tables and figures. | **Tracked** |
| **Tier 4** | **Raw Responses, Caches & Generated Sandboxes** | `research/paper3/data/generated/`, WAL SQLite `cache.db`, raw trace JSONL dumps | Content-addressed by canonical prompt/config hash. Never committed to GitHub. Archived to long-term Zenodo/OSF storage with a DOI upon publication. | **Git-Ignored** |
| **Tier 5** | **Restricted / Org-Specific Telemetry** | External / Secured Local Vault | Proprietary enterprise sandboxes (e.g., optional Salesforce Agentforce Sandbox `--client` runs or private production `.agent-traces/`). Never committed or redistributed. | **Git-Ignored** |

---

## 3. Frozen Baseline & Model Matrix Summary

- **Frozen PromptPrism Engine Baseline:** Git commit `3815ed1` (`3815ed14ebe11a74bc8a74b1a2c66a1865a1987b`), implementing Milestones 1–3 of [ADR-0002](../../docs/adr/0002-sleep-time-consolidation-and-adapters.md) (`FactorOperation`, asymmetric selection, `EpochHoldoutManager`, zero-SDK adapters for Google ADK, LangGraph/LangMem, and Salesforce Agentforce `agentforce_xml`, holdout-firewalled `distill.py`, and `prism agent consolidate`).
- **Verified Live 8-Model Generational Matrix (2 Providers $\times$ Prior-Gen vs. Late-2026 Frontier)** (all 8 live-verified via LiteLLM on active API keys prior to Phase 1 lock, with per-model `decoding_config` omitting `temperature` on all 6 late-2026 models that reject `temperature=0.0`):
  - **Google Gemini:**
    - `gemini/gemini-2.5-flash` (prior-gen fast alias; supports `temperature: 0.0`)
    - `gemini/gemini-3.5-flash-lite` (late-2026 fast/lite; **omits `temperature`**)
    - `gemini/gemini-3.8-flash` (late-2026 mid/fast; **omits `temperature`**)
    - `gemini/gemini-4-helium` (late-2026 frontier reasoning; **omits `temperature`**)
    - `gemini/gemini-4-neon` (late-2026 frontier flagship; **omits `temperature`**)
  - **Anthropic Claude:**
    - `anthropic/claude-haiku-4-5-20251001` (prior-gen fast; supports `temperature: 0.0`)
    - `anthropic/claude-haiku-5-5` (Oct 2026 fast; **omits `temperature`**)
    - `anthropic/claude-sonnet-5-6` (Dec 21, 2026 flagship; **omits `temperature`**)
- **Live Spend Guardrail:** Hard global cap of **`$15.00` USD** (100% conservative uncached pre-flight estimate **`$13.88` USD**: E1 `$7.33`, E2 `$0.00`, E3 `$3.15`, E4 `$3.40`, E5 `$0.00`), enforced via fail-closed `SpendTracker` and persistent WAL SQLite `cache.db` (zero duplicate paid API calls across retries or re-analyses).
- **Primary Evaluation Integrity:** 100% deterministic, zero-LLM-judge metrics (`ToolSelectionMatch`, `ToolArgsSchemaValid`, `ForbiddenToolGuard`, `SkillTriggered`, and exact regex/rubric checks).

---

## 4. Reproducibility Commands

All commands run from the repository root (`/Users/roberto/proyectods/prompt_prism` or your local clone) at or after frozen engine baseline `3815ed1`.

### 4.1 Phase 2 Offline Verification (`$0.00` API Spend)
Runs deterministic fixture synthesis, full E1–E5 mock dry-run, **real 10,000-trial E2 Monte Carlo FWER calibration**, **real E5 deterministic security/tamper audit**, and pre-flight live USD cost estimation without making any network calls:

```bash
python research/paper3/reproduce_paper3.py --mode mock --max-spend-usd 15.0
```

### 4.2 Phase 3 Live Confirmatory Execution (Hard Cap `$15.00` USD)
Executes the frozen live-API confirmatory suite across E1–E5 with WAL SQLite response caching and fail-closed spend capping, writing strictly to `research/paper3/results/live/`:

```bash
python research/paper3/reproduce_paper3.py --mode live --max-spend-usd 15.0
```

### 4.3 Running Individual Experiments
To reproduce a specific experiment subset (`e1`, `e2`, `e3`, `e4`, `e5`):

```bash
python research/paper3/reproduce_paper3.py --mode mock --only e2,e5 --max-spend-usd 15.0
python research/paper3/reproduce_paper3.py --mode live --only e1,e3,e4 --max-spend-usd 15.0
```

### 4.4 Architecture & Engine Invariant Checks
Verify that Paper 3 introduces zero regressions to PromptPrism's acyclic DAG, `core-minimal` zero-SDK purity, or consolidation/epoch/adapter contracts:

```bash
pytest --no-cov tests/test_architecture_invariants.py tests/test_packaging.py tests/test_agent_consolidation.py tests/test_agent_epochs.py
```

---

## 5. Governance and Named Owners

| Role | Primary Responsibility | Designated Owner |
|---|---|---|
| **Principal Investigator / Methodology Lead** | Experimental design, hypothesis locking, honest reporting of null/adverse findings | Roberto Sanchez (`@robsanmx`) |
| **Statistical Lead** | Gaffke NI calibration, BH-FDR + Rademacher sign-flip SAP, FWER proofs, bootstrap CIs | Statistical Reviewer / Lead Analyst |
| **Systems & Infrastructure Lead** | Benchmark runners, WAL SQLite caching, `SpendTracker` cap enforcement, offline verification | Infrastructure Lead |
| **Independent Reviewer (Adversarial)** | Pre-registration audit, session-leakage & holdout-firewall verification, code reproduction | Independent Auditor |

Governance Logs:
- **Preregistration Protocol:** [`protocol/preregistration.md`](protocol/preregistration.md)
- **Statistical Analysis Plan:** [`protocol/statistical_analysis_plan.md`](protocol/statistical_analysis_plan.md)
- **Conflict of Interest Statement:** [`protocol/coi_statement.md`](protocol/coi_statement.md)
- **Protocol Deviations Log:** [`protocol/deviations.md`](protocol/deviations.md)
