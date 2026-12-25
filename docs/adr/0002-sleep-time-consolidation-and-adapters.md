# ADR-0002: Sleep-Time Consolidation Engine & Multi-Framework Adapters

## Status

Accepted (Milestone 1 implemented; Milestones 2–3 specified)

## Date

2026-12-24

## Context

PromptPrism's Repository Agent Facade (`prompt_prism.agent`, formalized in [ADR-0001](./0001-dual-facade-over-shared-core.md)) was initially built as a **subtractive context-rot auditor**: it slices existing repository surfaces (`SKILL.md`, `CLAUDE.md` / `AGENTS.md`, MCP `tools.json`), runs fractional-factorial / Plackett-Burman screening over session-clustered replay checkpoints (`CheckpointRecordV1`), prunes dead or harmful clauses under `ImmutableSpan` locklists, and gates promotion on exact finite-sample holdout non-inferiority (`VerdictV1`).

Production agent maintenance, however, is not purely subtractive. Across repeated deployment cycles, teams need to both **prune** accumulated bloat and **consolidate** newly discovered procedural rules, revised tool descriptions, or distilled failure remedies back into version-controlled agent surfaces—without causing context rot, safety regressions, catastrophic forgetting, or adaptive holdout overfitting.

### 1. Engineering Inspiration from Memory Consolidation (Without Overclaiming)

This architecture draws an explicit *engineering analogy*—not a claim of biological equivalence—from two complementary theories in systems neuroscience:

- **Complementary Learning Systems (CLS; McClelland, McNaughton & O'Reilly, 1995):** Fast-changing episodic traces (wake-time agent interaction logs captured as `CheckpointRecordV1` sessions) are kept separate from slow, curated semantic/procedural parameters (version-controlled prompt surfaces, tool schemas, and memory banks). Interleaving prior episodic traces during offline updates guards against catastrophic forgetting when integrating new rules.
- **Synaptic Homeostasis Hypothesis (SHY; Tononi & Cirelli, 2003, 2014):** Offline "sleep-time" consolidation performs selective downscaling—pruning weak, redundant, or harmful instructions to restore signal-to-noise ratio and reclaim context budget—while preserving or strengthening only the signals that demonstrate genuine utility.

In PromptPrism, "sleep-time consolidation" denotes a strictly bounded offline CI/batch workflow: wake-time telemetry accumulates in trace logs, while offline consolidation epochs screen candidate deletions (`PRUNE`), insertions (`ADD`), and rewrites (`REPLACE`) under causal experimental design and statistical holdout gating.

### 2. Gap in 2023–2026 LLM Memory & Prompt-Evolution Systems

Recent agent memory and self-improvement frameworks—including **HippoRAG 2**, **Zep / Graphiti**, **A-MEM**, **Letta Sleep-time Compute**, **Mem0**, **MemoryBank**, and **GEPA**—advance episodic retrieval, knowledge-graph maintenance, reflective memory rewriting, and evolutionary prompt search. Yet they overwhelmingly rely on **heuristics**: LLM-as-editor self-reflection, recency/frequency decay curves, embedding/graph similarity, or uncalibrated evolutionary/Pareto scoring on reused validation sets. None provide:

1. **Paired causal credit assignment** isolating each candidate rule's marginal effect under balanced Design of Experiments (item-clustered contrasts, Benjamini–Hochberg FDR control, sign-flip permutation checks, and TOST equivalence).
2. **Asymmetric bloat resistance** that distinguishes "harmless to delete" from "proven worthy of permanent context tokens."
3. **Exact finite-sample holdout non-inferiority gating** (Gaffke 2005 / Vlassis–Thomas 2026 via Gil-Pelaez 1951) paired with rolling holdout hygiene across continual epochs.
4. **Cryptographically hash-bound, 100% offline zero-LLM promotion proofs** (`VerdictV1` + `ImmutableSpan` locklists + `git apply` patch verification).

PromptPrism does **not** replace runtime vector or graph memory stores; instead, it serves as the **offline causal consolidation and promotion gate** behind them—deciding which proposed edits or distilled memories earn promotion into production surfaces.

### 3. Why Consolidation Stays Inside `prompt_prism.agent` (Layer 3)

Per [ADR-0001](./0001-dual-facade-over-shared-core.md), `prompt_prism.agent` occupies **Layer 3** of the strictly acyclic subpackage DAG (`agent -> analysis, design, evaluation, runner, core`, never importing `template`, `testgen`, `visualization`, `cli`, or `prompt_prism.experiment`). Keeping sleep-time consolidation (`epochs.py`, `adapters/`, `distill.py`) inside `prompt_prism.agent` rather than splitting out a new top-level subpackage or separate repository:

- Reuses the exact same DoE generators (`design/`), calibrated attribution and Gaffke bounds (`analysis/`), deterministic tool metrics (`evaluation/`), WAL `ResponseCache` / `LiteLLMClient` / `loader.py` (`runner/`), and atomic locking/hashing primitives (`core/fs.py`, `core/schema.py`, `core/verdicts.py`).
- Leaves `EXPECTED_SUBPACKAGES` in [`tests/test_architecture_invariants.py`](../../tests/test_architecture_invariants.py) unchanged and preserves `core-minimal` zero-optional-dependency import purity.
- Avoids multi-package release skew while keeping `Experiment` (single-turn Jinja2 facade) completely decoupled from agent repository splicing.

## Decision

Extend `prompt_prism.agent` across **three sequential milestones**—a generalized consolidation engine and rolling epoch manager (Milestone 1), zero-SDK multi-framework adapters (Milestone 2), and a holdout-firewalled upstream distiller with consolidation CLI commands (Milestone 3)—while preserving 100% backwards compatibility with existing v2.2/v3.0 pruning campaigns and offline zero-LLM verification.

---

### 1. Milestone 1 — Core Consolidation Engine

#### 1.1 Unified Factor Operations & Native Polarity (`prompt_prism/agent/models.py`)

Generalize `FactorSpec` from prune-only factors to three explicit operations via `FactorOperation(StrEnum)`:

| `FactorOperation` | `incumbent_level` | Incumbent (`level == incumbent_level`) | Candidate Change (`level != incumbent_level`) | `absent_text` | `anchor_text` |
|---|---|---|---|---|---|
| `PRUNE = "prune"` (default) | `1` | `verbatim_text` present in repo | Replace `verbatim_text` with `absent_text` (`level = 0`) | `""` or fallback | `None` (required) |
| `ADD = "add"` | `0` | Absent from repo | Insert `verbatim_text` `"before"` or `"after"` `anchor_text` (`level = 1`) | `""` (required) | Non-empty unique repo span (required) |
| `REPLACE = "replace"` | `0` | `absent_text` present in repo | Replace `absent_text` with `verbatim_text` (`level = 1`) | Non-empty unique repo span (required) | `None` (required) |

Key contract invariants:

- **Preserved native polarity (`0 = absent`, `1 = present`):** `FactorSpec.ABSENT_LEVEL = 0` and `FactorSpec.PRESENT_LEVEL = 1` remain invariant across all three operations. Every paired contrast in `analysis/` computes `effect_delta = mean(1) - mean(0)`, so positive `effect_delta` universally means the candidate clause (`verbatim_text`) improves performance.
- **Auto-resolved and validated `incumbent_level`:** `FactorSpec.incumbent_level: Literal[0, 1] | None = None` auto-resolves in `@model_validator` to `1` for `PRUNE` and `0` for `ADD`/`REPLACE`, and fails closed (`ValidationError`) if a caller supplies mismatched polarity. `anchor_position: Literal["before", "after"] = "after"` controls insertion side for `ADD`.
- **Campaign-wide incumbent vector:** `CampaignSpecV1.incumbent_levels() -> dict[str, int]` returns `{f.factor_id: f.incumbent_level for f in self.factors}` and replaces all hardcoded all-`1` incumbent dicts across screening, incumbent triage, synthesized-vertex checking, confirmation, and slice-blast-radius computation (`stats.py`, `runner.py`, `audit.py`).
- **Bit-exact legacy `CampaignSpecV1.spec_sha256()`:** To guarantee committed v2.2/v3.0 `campaign.yaml` + `verdict.json` pairs keep bit-identical SHA-256 digests, `spec_sha256()` omits Milestone 1 defaults (`operation == "prune"`, `incumbent_level == 1`, `anchor_text is None`, `anchor_position == "after"`) from each factor dict prior to canonical hashing, while cryptographically binding any non-default consolidation configuration.

#### 1.2 Byte-Exact Splicing & Locklist Enforcement (`prompt_prism/agent/workspace.py`, `prompt_prism/agent/_audit_verify.py`)

Extend `splice_campaign()` to handle mixed `PRUNE`, `ADD`, and `REPLACE` factors in a single deterministic pass per file:

- **`PRUNE` (`incumbent_level=1`):** Locates `verbatim_text` uniquely and outside `ImmutableSpan` locklists; replaces with `absent_text` when `level == 0` (unchanged).
- **`REPLACE` (`incumbent_level=0`):** Locates `absent_text` uniquely and outside locklists; replaces with `verbatim_text` when `level == 1`.
- **`ADD` (`incumbent_level=0`):** Locates `anchor_text` uniquely and outside locklists; when `level == 1`, splices `verbatim_text` as a zero-width insertion immediately before (`anchor_start`) or after (`anchor_end`) `anchor_text` without modifying `anchor_text` itself.
- **Fail-closed conflict & locklist guards:** Missing spans (`ErrorCode.SPAN_NOT_FOUND`), ambiguous/duplicate spans or overlapping multi-factor edits (`ErrorCode.SPAN_AMBIGUOUS`), and spans overlapping or mutating any `ImmutableSpan` (`ErrorCode.LOCKLIST_VIOLATION`) fail closed with `AgentHarnessError`. `validate_locklist()` executes post-splice on every modified file bundle (and again offline in `verify_promotion_artifacts()`).
- **Clean diffs & offline level inference:** `emit_unified_diff()` emits `git apply`-verified diffs for mixed `PRUNE + ADD + REPLACE` edits, and `_infer_levels_from_patched_files()` in `prompt_prism/agent/_audit_verify.py` accurately infers `{0, 1}` levels across all three operations so `prism agent verify-promotion` remains 100% offline and zero-LLM.

#### 1.3 Asymmetric Selection Rule (`prompt_prism/agent/stats.py`)

In `run_screening_attribution()`, selection from screening verdicts is intentionally **asymmetric** by operation (aligned with SHY downscaling: deleting dead weight is encouraged once non-inferiority is shown, whereas adding or rewriting prompt text must prove causal benefit):

| Verdict / Condition | `PRUNE` (`incumbent = 1`) | `ADD` / `REPLACE` (`incumbent = 0`) | Rationale |
|---|---|---|---|
| Safety regression on candidate side | `mean(_safety_ok\|0) < mean(_safety_ok\|1) - 1e-12` → force `KEEP`, stay `1` | `mean(_safety_ok\|1) < mean(_safety_ok\|0) - 1e-12` → force `REMOVE_HARMFUL`, stay `0` | Symmetric hard safety guard |
| `KEEP` or `KEEP_TARGETED` | Stay `1` (keep clause) | **Adopt (`1`)** | Statistically proven positive gain (BH FDR / sign-flip calibrated) |
| `REMOVE_HARMFUL` | **Prune (`0`)** | Reject (stay `0`) | Clause causally harms score |
| `SAFE_TO_PRUNE` | **Prune (`0`)** *(subject to coverage gate)* | **Reject (stay `0`)** | Neutral/equivalent additions are dead token bloat |
| `UNTESTED`, `INCONCLUSIVE`, `CONFLICT_REVIEW` | Stay `1` (fail-closed) | **Reject (stay `0`)** (fail-closed) | Insufficient or conflicting evidence |

Signed consolidation accounting across `run_screening_attribution()`, `required_confirmation_slices()`, and `evaluate_confirmation()`:

- **`expected_additive_delta`:** Adds `+effect_delta` for adopted `ADD`/`REPLACE` (`0 -> 1`) and `-effect_delta` for pruned `PRUNE` (`1 -> 0`).
- **`expected_additive_se`:** Root sum of squared `se_item_clustered` across all factors where `selected_level != incumbent_level`.
- **`token_delta`:** Signed net token change (`-tok` for pruned `PRUNE`, `+tok` for adopted `ADD`, net `tok(verbatim_text) - tok(absent_text)` for adopted `REPLACE`).
- **`required_confirmation_slices()`:** Treats any factor with `selected_level != incumbent_level` as edited when computing global-surface blast radius.

#### 1.4 Rolling Demotion Epoch Holdout Manager (`prompt_prism/agent/epochs.py`)

Repeated consolidation across epochs `t = 1, 2, ...` creates two dual hazards: **adaptive holdout overfitting** (if the same holdout set is reused repeatedly without statistical adjustment) and **catastrophic forgetting** (if screening only sees the newest traffic slice). `prompt_prism/agent/epochs.py` resolves both via **Rolling Demotion**:

```text
Epoch t-1:  incoming_{t-1} ──► [new_screen_{t-1}]   +   [holdout_{t-1}] (fresh, unseen)
                                                               │
                                                demote after epoch t-1 closes
                                                               ▼
Epoch t:    incoming_t     ──► [new_screen_t ∪ demoted holdout_{t-1} replay buffer]  = screen_t
                           ──► [holdout_t]                                           = fresh, unseen
```

Core contracts and guarantees in `prompt_prism/agent/epochs.py`:

- **Pydantic v2 contracts (`ConfigDict(extra="forbid")`, `schema_version="1.0.0"`):**
  - `AlphaSpendingPolicy(StrEnum)`: `FRESH_ONLY = "fresh_only"` (default fail-closed), `BONFERRONI = "bonferroni"` (`alpha_t = alpha / B`), `GEOMETRIC = "geometric"` (`alpha_t = alpha / 2^t`).
  - `EpochRecordV1`: records `epoch_id`, `epoch_index` (`>= 1`), `created_at`, `screen_partition_sha256`, `holdout_partition_sha256`, `screen_session_ids`, `holdout_session_ids`, `demoted_from_epoch_id`, `effective_alpha`, `alpha_policy`, `holdout_reused`, `reuse_slot_index`, `promoted`, and `verdict_sha256`.
  - `EpochPlan`: bundles `epoch_record`, `screen_checkpoints`, `holdout_checkpoints`, `effective_alpha`, `new_session_count`, `demoted_session_count`, `screen_path`, `holdout_path`, and `warnings`.
- **`EpochHoldoutManager(ledger_path)`:** Persists epoch state atomically using `exclusive_file_lock` + `atomic_write_text` from `prompt_prism/core/fs.py` (matching `HoldoutLeaseStore`).
  - `prepare_epoch(...)`:
    1. Deduplicates incoming checkpoints against **all** previously seen `session_id`s across prior epochs so no historical session can ever leak back into a fresh holdout.
    2. Splits brand-new sessions into session-disjoint `(new_screen_t, holdout_t)` via `split_screen_holdout`.
    3. Demotes retired prior holdout sessions (`previous_holdout_checkpoints` or persisted replay bank, bounded by `max_replay_sessions`) into `screen_t` to preserve regression coverage against catastrophic forgetting.
    4. Enforces strict disjointness fail-closed with `AgentHarnessError(ErrorCode.SPLIT_LEAKAGE, ...)`: `set(screen_session_ids).isdisjoint(holdout_session_ids)` and (when `holdout_reused=False`) zero overlap with any prior epoch's screen or holdout sessions.
    5. **Low-traffic fallback:** When fresh holdout sessions `< min_holdout_sessions`, `FRESH_ONLY` raises `AgentHarnessError(ErrorCode.HOLDOUT_BUDGET_EXHAUSTED, ...)`. Under opt-in `BONFERRONI` or `GEOMETRIC`, `compute_effective_alpha(base_alpha, *, policy, reuse_slot, max_reuse_budget)` allocates strictly bounded `effective_alpha` over `active_holdout_checkpoints` up to `max_reuse_budget` total uses, tracking cumulative spent alpha and failing closed with `HOLDOUT_BUDGET_EXHAUSTED` once exhausted.
  - `record_epoch_outcome(epoch_id, *, promoted, verdict_sha256=None) -> EpochRecordV1`: records final promotion outcome and verdict digest atomically.

---

### 2. Milestone 2 — Zero-SDK Multi-Framework Adapters (`prompt_prism/agent/adapters/`)

Real agent deployments span multiple orchestration frameworks. Rather than adding framework SDK dependencies, PromptPrism defines a **zero-SDK adapter layer** nested strictly inside `prompt_prism/agent/adapters/` (Layer 3):

#### 2.1 Protocols & Zero-Dependency Invariant (`prompt_prism/agent/adapters/base.py`)

- Defines two structural `typing.Protocol` contracts:
  - `TraceAdapter`: imports framework-native trace/session exports into `ImportReport` / `list[CheckpointRecordV1]` with strict session clustering and optional `RubricRuleSet` (`--rules`) enrichment.
  - `SurfaceAdapter`: auto-slices framework-native editable surfaces into `(list[FactorSpec], list[ImmutableSpan])` and performs byte-exact splicing + locklist validation.
- **Zero new mandatory SDK dependencies in `pyproject.toml`:** Adapters parse canonical wire/export formats (JSON, JSONL, CSV, XML, OpenTelemetry GenAI spans) using Python stdlib and existing core dependencies (`pydantic`, `pyyaml`, `jsonschema`). `core-minimal` never installs `google-adk`, `langgraph`, `langmem`, `langsmith`, or Salesforce SDKs.
- **`EXPECTED_SUBPACKAGES` unchanged:** Because `adapters/` lives inside `prompt_prism/agent/`, top-level subpackages and Layer 3 DAG boundaries enforced by `tests/test_architecture_invariants.py` remain invariant.

#### 2.2 Google ADK (`prompt_prism/agent/adapters/adk.py`)

- **Trace ingestion:** Composes directly with `import_otel_genai` (see [`docs/integrations.md`](../integrations.md)) for native ADK OpenTelemetry GenAI spans (`gen_ai.*`), and additionally parses ADK `.evalset.json` and ADK `Session` event JSON exports into `CheckpointRecordV1` clustered by session/invocation ID.
- **Surface representation:** Adds `adk_memory_json` (`SurfaceType.ADK_MEMORY_JSON`, additive in Milestone 2) for ADK memory/session-bank JSON artifacts alongside standard instruction Markdown and tool schemas.
- **Multi-agent routing locklists:** Automatically locks `transfer_to_agent` tool declarations and delegation/handoff clauses as `ImmutableSpan`s so pruning or consolidation cannot silently break sub-agent routing.

#### 2.3 LangGraph / LangMem (`prompt_prism/agent/adapters/langgraph.py`)

- **Trace ingestion:** Ingests both OTel GenAI spans and LangSmith run-tree JSONL exports into `CheckpointRecordV1`.
- **Graph-aware slicing (`thread_id` / `node_name`):** Maps LangGraph `thread_id` to `CheckpointRecordV1.session_id` (guaranteeing zero cross-turn split leakage across multi-step graph threads) and maps `node_name` into `slice_id` / `surface_tags` so node-scoped instructions are audited strictly on their active slices (`FactorSpec.active_slices`).
- **Memory-store gating (`langmem_store_json`):** Adds `langmem_store_json` (`SurfaceType.LANGMEM_STORE_JSON`, additive in Milestone 2) to represent proposed LangMem `BaseStore` namespace/key mutations as `ADD` / `REPLACE` / `PRUNE` consolidation factors—gating long-term semantic memory writes through Milestone 1 causal attribution and holdout non-inferiority before persisting them.

#### 2.4 Salesforce Agentforce (`prompt_prism/agent/adapters/agentforce.py`)

- **Trace ingestion (Data Cloud STDM):** Imports Salesforce Data Cloud Session Tracing Data Model (STDM) JSONL and CSV exports (`AiAgentSession`, `AiAgentInteraction`, `AiAgentInteractionStep` / messages) into `CheckpointRecordV1` with session-level clustering.
- **XXE-safe byte-exact XML surface (`SurfaceType.AGENTFORCE_XML`):** Additive `SurfaceType.AGENTFORCE_XML` slices Salesforce `GenAiPlugin` / `GenAiFunction` Metadata API XML elements—specifically `<genAiPluginInstructions>`, `<classificationDescription>`, and `<scope>`—using stdlib XML parsing with explicit **XXE / entity-expansion guards** (rejecting `<!DOCTYPE` and `<!ENTITY` declarations prior to parsing, zero `lxml`/`defusedxml` dependency). Splicing operates directly on exact source character spans rather than re-serializing the DOM, preserving XML declarations, namespaces, comments, attribute order, and whitespace byte-for-byte for `git apply` and `sf project deploy`.
- **Atlas Reasoning Engine sandbox `--client` caveat:** Agentforce's proprietary Atlas Reasoning Engine topic planner and Einstein Trust Layer orchestration cannot be replicated identically by a generic LiteLLM chat-completions endpoint alone. Local Mode-A replay via LiteLLM is suitable for fast offline screening of topic instructions and descriptions, whereas production-faithful confirmation SHOULD plug in an Agentforce Sandbox / Testing API callable via `--client` (routed through `prompt_prism/runner/loader.py`).
- **Agentforce Testing Center export:** Emits Agentforce Testing Center-compatible batch test export specs alongside PromptPrism's offline-verified `candidate.patch`, mirroring `export_promptfoo` and `export_skills_eval` so Salesforce teams can run native org-side regression suites before deployment.

---

### 3. Milestone 3 — Upstream Distiller & Consolidate CLI

#### 3.1 Holdout-Firewalled Upstream Distiller (`prompt_prism/agent/distill.py`)

- **Strict holdout firewall:** `prompt_prism/agent/distill.py` reads **ONLY `screen.jsonl`** (never `holdout.jsonl`). Its public API accepts only screening checkpoints/paths and refuses any holdout partition input, preventing holdout leakage during hypothesis generation.
- **Deterministic pre-validation & token caps:** Every candidate `ADD`, `REPLACE`, or `PRUNE` `FactorSpec` proposed from screening failure clusters is bounded by configurable per-factor and total-campaign token caps and deterministically pre-validated before any screening replay runs:
  - Unique resolution of `anchor_text` (`ADD`), `absent_text` (`REPLACE`), or `verbatim_text` (`PRUNE`) against the repo files.
  - Zero overlap with `ImmutableSpan` locklists (`validate_locklist` pre-check).
  - Valid `FactorSpec` / `CampaignSpecV1` schema and zero duplicate `factor_id`s.
- **Untrusted hypothesis model:** Distilled proposals are treated strictly as untrusted candidates; none can bypass Milestone 1 DoE screening, asymmetric selection, or holdout non-inferiority confirmation.

#### 3.2 Consolidate CLI & Offline Verification Invariant

Expose two additive CLI workflows under `prism agent` (routing optional LLM client resolution strictly through `prompt_prism/cli/client_loader.py` -> `prompt_prism/runner/loader.py`):

- `prism agent distill`: Analyzes `screen.jsonl` incumbent failures against target repo surfaces and writes a pre-validated consolidation `campaign.yaml` containing candidate `ADD` / `REPLACE` / `PRUNE` factors.
- `prism agent consolidate`: Executes one complete sleep-time consolidation epoch end-to-end (`EpochHoldoutManager.prepare_epoch` -> optional `distill` -> `screen` -> `confirm` -> `record_epoch_outcome`), outputting `candidate.patch`, `verdict.json`, and updated epoch ledger state.
- **100% offline zero-LLM verification preserved:** `prism agent verify-promotion` (`AgentAudit.verify_promotion` / `verify_promotion_artifacts`) remains strictly offline (`llm_calls == 0`, zero provider/SDK imports), verifying `spec_sha256`, `base_commit_sha`, `base_bundle_sha256`, `candidate_bundle_sha256`, `candidate_patch_sha256`, `ImmutableSpan` locklists, and `VerdictV1` promotion proofs on mixed `PRUNE + ADD + REPLACE` patches.

## Alternatives Considered

### 1. Invert Factor Polarity for `ADD`/`REPLACE` (`0 = incumbent, 1 = edited`) (Rejected)

- **Why considered:** Would let every campaign treat the all-`0` vector as the incumbent regardless of operation type.
- **Why rejected:** Breaks uniform semantic interpretation across mixed `PRUNE + ADD + REPLACE` DoE matrices: a positive `effect_delta` would mean "clause helps" for `ADD` but "removing clause helps" for `PRUNE`, inviting sign-flip defects across `analysis/`, reporting, and human review. Preserving native polarity (`0 = absent`, `1 = present`) alongside explicit `incumbent_level` (`1` for `PRUNE`, `0` for `ADD`/`REPLACE`) keeps every contrast direction uniform and backwards-compatible with v2.2/v3.0 campaigns.

### 2. Symmetric Selection Rule (Adopt `ADD`/`REPLACE` on `SAFE_TO_PRUNE`) (Rejected)

- **Why considered:** Simpler selection logic treating all operations identically.
- **Why rejected:** Under a symmetric rule, any neutral no-op instruction passing TOST non-inferiority would be promoted into production prompts every epoch, causing unbounded monotonic context bloat—the exact context-rot failure mode PromptPrism exists to prevent.

### 3. Reuse a Static Holdout Set Without Rolling Demotion or Alpha Spending (Rejected)

- **Why considered:** Simplest continual loop when incoming traffic is modest.
- **Why rejected:** Repeatedly testing candidate patches against a fixed holdout set invalidates finite-sample Gaffke non-inferiority bounds through adaptive selection bias. Rolling demotion guarantees a fresh holdout every epoch while turning retired holdouts into a catastrophic-forgetting replay buffer; when traffic is too low, explicit `BONFERRONI` / `GEOMETRIC` alpha-spending caps error rates instead of silently eroding statistical validity.

### 4. Bundle Framework SDKs or Add a New Top-Level `prompt_prism.adapters` Subpackage (Rejected)

- **Why considered:** Direct Python bindings to Google ADK, LangGraph/LangMem, or Salesforce clients could hide export steps.
- **Why rejected:** Mandatory framework SDKs would explode install size, pull heavy transitive dependency trees (breaking `core-minimal` purity and CI speed), create version conflicts with user environments, and widen the CVE surface. A new top-level subpackage would also churn ADR-0001's `EXPECTED_SUBPACKAGES` without architectural benefit. Zero-SDK wire-format adapters inside `prompt_prism/agent/adapters/` compose cleanly with existing `--client` hooks.

### 5. DOM Round-Trip Serialization (`ElementTree.tostring`) for Agentforce XML (Rejected)

- **Why considered:** Simpler than tracking byte/character offsets in XML files.
- **Why rejected:** XML DOM serialization strips comments, reorders attributes, normalizes namespaces/quotes, and alters indentation—producing noisy diffs that fail code review, break `git apply` determinism, and invalidate byte-exact `candidate_bundle_sha256` verification.

## Consequences

### Positive

- **Unified pruning + consolidation engine:** Existing DoE screening, coverage gating, synthesized-vertex checks, Gaffke holdout non-inferiority, and offline `verify-promotion` extend seamlessly from subtractive pruning to full sleep-time consolidation (`PRUNE + ADD + REPLACE`).
- **Zero regressions for legacy campaigns:** Bit-exact `CampaignSpecV1.spec_sha256()` preserves cryptographic parity for all committed v2.2/v3.0 `campaign.yaml` and `verdict.json` artifacts.
- **Continual learning without holdout decay or forgetting:** Rolling demotion keeps every epoch's holdout strictly unseen while continuously replaying retired holdouts inside `screen_t`, with fail-closed `FRESH_ONLY` default and mathematically bounded `BONFERRONI`/`GEOMETRIC` fallback.
- **Framework reach with zero dependency bloat:** Google ADK, LangGraph/LangMem, and Salesforce Agentforce plug into one audited Layer 3 core without compromising `core-minimal` packaging or offline CI verification.

### Trade-offs

- **Higher screening bar for `ADD`/`REPLACE`:** Requiring proven gain (`KEEP` or `KEEP_TARGETED`) instead of non-inferiority means subtle small-effect additions need adequate `screen_t` sample size to be adopted—an intentional bias toward lean, high-signal context surfaces.
- **Anchor fragility on rapidly shifting files:** `ADD` relies on unique `anchor_text` matching and `REPLACE` on unique `absent_text` matching; edits on rapidly mutating files may fail closed with `SPAN_NOT_FOUND` or `SPAN_AMBIGUOUS` and require re-distilling or re-anchoring against current `HEAD`.
- **Agentforce local replay fidelity:** Offline LiteLLM screening approximates Agentforce topic behavior but does not emulate Atlas Reasoning Engine internals; teams requiring end-to-end fidelity must supply a sandbox `--client` for confirmation and/or run the exported Agentforce Testing Center suite.
- **Additional ledger state:** Continual multi-epoch consolidation requires committing or persisting the `EpochHoldoutManager` ledger alongside campaign artifacts so seen-session deduplication and alpha-spending budgets remain auditable across CI runs.

## Enforcement

Architectural, statistical, and cryptographic invariants are enforced automatically in CI:

1. **Acyclic DAG & `core-minimal` purity ([`tests/test_architecture_invariants.py`](../../tests/test_architecture_invariants.py)):** Verifies zero subpackage import cycles (Tarjan SCC + Kahn toposort), strict ADR-0001 Layer 3 boundaries for `prompt_prism.agent` (including `epochs.py`, `adapters/`, and `distill.py`), unchanged `EXPECTED_SUBPACKAGES`, and zero retired Gen-1 or duplicate retryability definitions.
2. **Core consolidation engine ([`tests/test_agent_consolidation.py`](../../tests/test_agent_consolidation.py)):** Verifies legacy `CampaignSpecV1.spec_sha256()` bit-exactness, `FactorOperation` (`PRUNE` / `ADD` / `REPLACE`) validation and `incumbent_levels()`, byte-exact splicing and `ImmutableSpan` locklist enforcement across all operations, asymmetric selection (`SAFE_TO_PRUNE` prunes existing clauses but rejects `ADD`; `KEEP`/`KEEP_TARGETED` adopts `ADD`; safety drops reject `ADD`), and end-to-end offline zero-LLM `verify-promotion` on mixed consolidation patches in a temporary git repository.
3. **Rolling epoch holdout manager ([`tests/test_agent_epochs.py`](../../tests/test_agent_epochs.py)):** Verifies multi-epoch rolling demotion (`epoch 1 -> 2 -> 3`), zero session leakage (`ErrorCode.SPLIT_LEAKAGE`), duplicate incoming session filtering, `max_replay_sessions` capping, `FRESH_ONLY` fail-closed exhaustion (`ErrorCode.HOLDOUT_BUDGET_EXHAUSTED`), `BONFERRONI` and `GEOMETRIC` alpha spending + budget exhaustion, atomic ledger persistence/reload, and `record_epoch_outcome()`.
4. **Milestones 2–3 (planned test gates):** Dedicated offline tests for each zero-SDK adapter (OTel/evalset/STDM/LangSmith parsing, XXE rejection on `AGENTFORCE_XML`, `transfer_to_agent` locklists, `thread_id`/`node_name` slicing) and for `distill.py`'s strict `screen.jsonl`-only holdout firewall and deterministic pre-validation.
