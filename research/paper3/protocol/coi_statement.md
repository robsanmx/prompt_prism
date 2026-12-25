# Paper 3 Conflict of Interest and Author Disclosures

**Working Title:** *Sleep-Time Consolidation for Agent Context: Causal Credit Assignment, Asymmetric Selection, and Continual Holdout Gating Against Context Rot*  
**Owner:** Roberto Sanchez (`@robsanmx`), Lead Author & Primary Developer  
**Date:** 2026-12-25  
**Frozen Engine Baseline SHA:** `3815ed1` (`3815ed14ebe11a74bc8a74b1a2c66a1865a1987b`)  
**Status:** Active

---

## 1. Primary Conflict of Interest Disclosure

The authors of Paper 3 are the creators, maintainers, and primary developers of the open-source `prompt_prism` library, including its sleep-time consolidation engine (`prompt_prism/agent/`), rolling epoch holdout manager (`epochs.py`), upstream distiller (`distill.py`), and zero-SDK multi-framework adapters (`adapters/`). Evaluating one's own software framework creates an inherent risk of confirmation bias, favorable benchmark design, or selective reporting.

To mitigate this conflict of interest and uphold objective scientific standards, Paper 3 enforces the following structural guardrails:

1. **Pre-Data Preregistration & Engine Freeze:** All hypotheses (H1–H4), baselines (`B0`–`B3`), experiments (E1–E5), verified model identifiers, `$15.00` global spend cap, and exact statistical formulas are locked in [`preregistration.md`](preregistration.md) and [`statistical_analysis_plan.md`](statistical_analysis_plan.md) against frozen baseline commit `3815ed1` *prior* to Phase 3 live data collection.
2. **100% Deterministic, Zero-LLM-Judge Primary Endpoints:** Every confirmatory endpoint relies strictly on deterministic programmatic verifiers (`ToolSelectionMatch`, `ToolArgsSchemaValid`, `ForbiddenToolGuard`, `SkillTriggered`, and exact regex/rubric checks), eliminating subjective LLM-judge scoring bias.
3. **Strict Holdout Firewall & Offline Cryptographic Auditability:** Candidate distillation (`distill.py`) is programmatically firewalled from reading `holdout.jsonl`, session disjointness is cryptographically verified across all splits and epochs, and every promoted candidate verdict (`VerdictV1`) is independently re-verifiable offline at `llm_calls == 0`.
4. **Equal-Prominence Reporting of Null, Inconclusive, and Adverse Results:** Any cell in E1–E4 where PromptPrism fails to improve over static/naive baselines, where frontier models exhibit null sensitivity to context distraction, or where alpha spending reduces empirical power will be reported transparently in the main text without post-hoc hypothesis revision.
5. **Independent Verification & Reproducibility:** All Tier 1–3 code, configs, manifests, mock/live aggregate outputs, and reproduction commands (`research/paper3/reproduce_paper3.py`) are openly audited and released under permissive open-source licensing.

---

## 2. Third-Party Vendor and Framework Independence

PromptPrism's Paper 3 evaluation covers commercial LLM providers (**Google Gemini** and **Anthropic Claude**) and third-party agent ecosystems (**Google ADK**, **LangGraph / LangMem**, and **Salesforce Agentforce**):

- **No Commercial Sponsorship or Endorsement:** Neither Google, Anthropic, LangChain, nor Salesforce sponsored, funded, reviewed, or endorsed this study or the `prompt_prism` software.
- **Zero Proprietary SDK Coupling:** All multi-framework adapters parse documented public export/wire formats (OpenTelemetry GenAI spans, ADK JSON, LangSmith JSONL, Salesforce Data Cloud STDM JSONL/CSV, and `GenAiPlugin` Metadata API XML) without embedding proprietary vendor SDKs or claiming access to closed runtime internals (specifically noting the Salesforce Atlas Reasoning Engine sandbox `--client` boundary in [`preregistration.md`](preregistration.md)).

---

## 3. Funding, Compute, and API Spend Disclosures

- **Live API Funding:** All Phase 3 commercial API calls across the 8 verified generational models (`gemini/gemini-2.5-flash`, `gemini/gemini-3.5-flash-lite`, `gemini/gemini-3.8-flash`, `gemini/gemini-4-helium`, `gemini/gemini-4-neon`, `anthropic/claude-haiku-4-5-20251001`, `anthropic/claude-haiku-5-5`, `anthropic/claude-sonnet-5-6`) are self-funded under a hard global cap of **`$15.00` USD**, tracked verbatim via `SpendTracker` and WAL SQLite `cache.db`. Exact realized per-provider, per-model, and per-experiment USD spend will be disclosed in the final manuscript and Tier 2 JSON manifests.
- **Institutional Affiliations:** All author affiliations and any subsequent funding sources will be disclosed in full in the published manuscript.
