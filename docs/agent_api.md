# Agent Audit Python API (`AgentAudit`)

`AgentAudit` is the high-level Python orchestrator for auditing and consolidating agent context artifacts (`SKILL.md`, `CLAUDE.md`/`AGENTS.md`, MCP `tools.json`, Google ADK `adk_memory_json`, LangMem `langmem_store_json`, and Salesforce `agentforce_xml`)—analogous to `Experiment` for classic single-turn prompts.

It preserves lazy-import purity (`from prompt_prism import AgentAudit` does not load `pandas`, `numpy`, `scipy`, or `litellm`) and enforces the same fail-closed invariants as the CLI (`prompt-prism agent ...`).

## 12-Line Offline Quickstart (Zero API Keys)

Copy-paste and run immediately after `pip install prompt-prism`:

```python
from pathlib import Path
from prompt_prism import AgentAudit
from prompt_prism.agent import scaffold_demo_workspace

repo = scaffold_demo_workspace(Path("./prism_demo"))
screen, holdout = repo / "screen.jsonl", repo / "holdout.jsonl"
audit = AgentAudit.from_artifacts(repo, ["SKILL.md"], equivalence_margin=0.10, allow_uncovered_pruning=True)
plan = audit.plan(screen, holdout=holdout)
scr = audit.screen(screen, mock=True)
verdict = audit.confirm(holdout, patch=scr.patch, mock=True, screen=screen)
verified = audit.verify_promotion(verdict, scr.patch)
impact = audit.business_impact(verdict, summary=scr.summary, monthly_requests=250_000)
print(plan.design_plan_id, verdict.token_delta, verdict.promotable, verified.verified, impact.headline)
```

> **Why `allow_uncovered_pruning=True` in the demo:** v3.0.0 defaults to fail-closed `allow_uncovered_pruning=False`, which holds uncovered neutral clauses (such as `f_conversational_tone` in the demo fixture) as `UNTESTED`. Passing `allow_uncovered_pruning=True` enables incumbent-fidelity bloat pruning so both `f_aggressive_auto_export` (`REMOVE_HARMFUL`) and `f_conversational_tone` (`SAFE_TO_PRUNE`) are pruned (`token_delta=-92`, `promotable=True`, `verified=True`).

## Live LLM Audit

Install the cloud extra (`pip install "prompt-prism[cloud]"`) and export your provider API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`):

```python
from pathlib import Path
from prompt_prism import AgentAudit

audit = AgentAudit.from_artifacts(
    Path("."),
    ["skills/my-skill/SKILL.md"],
    model_id="openai/gpt-4o-mini",
    equivalence_margin=0.05,
    extra_lock_patterns=[r"ACME-POLICY-\d+"],
)
plan = audit.plan("splits/screen.jsonl", holdout="splits/holdout.jsonl")
assert plan.within_budget

scr = audit.screen("splits/screen.jsonl", out_dir="audit_out", n_sign_flip=2000)
verdict = audit.confirm(
    "splits/holdout.jsonl",
    patch=scr.patch,
    screen="splits/screen.jsonl",
    out_dir="audit_out",
)
verified = audit.verify_promotion(verdict, scr.patch, base_ref="HEAD")
```

## Method Reference

### Constructors

- **`AgentAudit.from_artifacts(repo_root, artifacts, *, surface=None, model_id="gemini/gemini-2.5-flash", equivalence_margin=0.05, extra_lock_patterns=None, mcp_granularity="tail", campaign_id=None, allow_uncovered_pruning=False) -> AgentAudit`**
  Auto-slices Markdown (`SKILL.md`, `CLAUDE.md`/`AGENTS.md`) and MCP `tools.json` artifacts via `auto_slice_campaign()`. Locks `SKILL.md` frontmatter `name:`, safety/destructive clauses, and any `extra_lock_patterns` into `immutable_spans`. Defaults to `mcp_granularity="tail"` so MCP tool registries stay bounded (`<= 8` factors, Resolution IV screening) while preserving lead descriptions, and defaults to fail-closed `allow_uncovered_pruning=False` (pass `allow_uncovered_pruning=True` for incumbent-fidelity bloat pruning when checkpoints lack per-clause `surface_tags`/`target_tags` coverage).
- **`AgentAudit.from_campaign(repo_root, campaign) -> AgentAudit`**
  Loads an existing `CampaignSpecV1` instance or a `Path` to `campaign.yaml`.

### Lifecycle Methods

- **`.plan(screen, holdout=None, *, cache_db=None, round_id="round_01", max_spend_usd=None) -> AgentPlanResult`**
  Selects the screening design (`FullFactorial` for `k <= 3`, bounded Resolution IV for `4 <= k <= 8`), filters ineligible checkpoints symmetrically across arms, checks zero `session_id` leakage between `screen` and `holdout`, and returns cache-aware USD bounds (`screen_cost_estimate`, `holdout_cost_estimate`, `attainable_tier`, `meets_target_tier`).
- **`.screen(screen, *, client=None, mock=False, out_dir=None, cache_db=None, n_sign_flip=2000, max_workers=4, round_id="round_01", skip_triage=False, seed=42, max_spend_usd=None) -> AgentScreenResult`**
  Executes 2x incumbent flakiness triage, runs the screening DoE replay matrix, computes BH-FDR + exact bounded Gaffke TOST attribution (`n_sign_flip=2000`), runs the active 1-arm synthesized-vertex check, and emits a non-mutating unified diff (`patch`). Returns `AgentScreenResult(summary, patch, attribution, vertex, triage, cost_usd, cache_hit_ratio, patch_path, summary_path)`.
- **`.confirm(holdout, *, patch, base_ref="HEAD", client=None, mock=False, screen=None, out_dir=None, cache_db=None, max_workers=4, ledger_path=None, max_spend_usd=None, stability_certificate=None) -> VerdictV1`**
  Verifies a clean git working tree against `base_ref`, validates `patch` and locklist invariants in an isolated workspace, enforces strict `session_id` independence + zero leakage against `screen`, acquires an idempotent `HoldoutLease`, runs paired holdout confirmation, and returns a hash-bound `VerdictV1`.
- **`.distill(screen_checkpoints, *, client=None, mock=False, config=None, incumbent_cells=None, forbidden_holdout_session_ids=None, forbidden_holdout_sha256=None, out_campaign_path=None) -> AgentDistillResult`**
  Runs holdout-firewalled upstream distillation strictly on `screen_checkpoints` via `distill_candidates()`. Automatically cross-checks `self.campaign.holdout_path` (deriving `forbidden_holdout_session_ids` and `forbidden_holdout_sha256`) and fails closed with `ErrorCode.SPLIT_LEAKAGE` on any holdout overlap. Runs Layer 1 + Layer 2 trajectory DAG RCA (`use_trajectory_rca=True`), distills proposals through a compact 5-slot state machine (`DistillStateTrace`), and deterministically pre-validates every candidate `ADD`/`REPLACE`/`PRUNE` proposal against token caps, procedural hygiene (`reject_debug_logs=True`), dry-run splicing, `ImmutableSpan` locklists, and XXE checks, optionally writing the enriched `campaign.yaml` to `out_campaign_path`.
- **`.consolidate(incoming_checkpoints=None, *, epoch_ledger_path, out_dir, base_ref="HEAD", distill=True, distill_config=None, base_alpha=None, holdout_fraction=0.5, min_holdout_sessions=1, max_replay_sessions=None, alpha_policy="fresh_only", max_reuse_budget=1, seed=42, client=None, distill_client=None, mock=False, cache_db=None, n_sign_flip=2000, max_spend_usd=None, max_workers=None, skip_triage=False, verify=True, min_verify_tier=None, active_holdout_checkpoints=None, previous_holdout_checkpoints=None, on_progress=None) -> AgentConsolidateResult`**
  Executes one complete continual sleep-time consolidation epoch without mutating live repository files: `EpochHoldoutManager.prepare_epoch()` -> optional holdout-firewalled `distill()` on `epoch_plan.screen_checkpoints` -> `screen()` -> `confirm()` (propagating `epoch_plan.effective_alpha`) -> `record_epoch_outcome()` -> optional zero-LLM `verify_promotion()`. Writes `campaign.yaml`, `round_summary.json`, `candidate.patch`, `verdict.json`, and updated epoch ledger under `out_dir`.
- **`.verify_promotion(verdict, patch, *, base_ref="HEAD", min_tier=EvidenceTier.CONFIRMATION_VALIDATED) -> AgentVerifyResult`**
  Zero-LLM offline verification suitable for CI merge gates. Recomputes base & candidate bundle SHA-256 hashes from git `base_ref`, validates unified patch safety (`validate_unified_patch`, `verify_patch_with_git_apply`, `verify_workspace_tree_post_apply`), enforces `validate_locklist()`, checks safety/quality/tier gates, and binds any embedded `PromptStabilityCertificate` envelope. Returns `AgentVerifyResult(verified=True, verdict_id=..., campaign_id=..., base_ref=..., base_commit_sha=..., evidence_tier=..., min_tier=..., candidate_bundle_sha256=..., candidate_patch_sha256=..., llm_calls=0)`.
- **`.business_impact(verdict, summary=None, *, monthly_requests=100_000, input_price_per_1m_usd=None, cache_hit_rate=0.0, cache_read_discount=0.75) -> BusinessImpactReport`**
  Translates a `VerdictV1` (or `verdict.json` path) into a plain-English `BusinessImpactReport` with monthly/annual USD savings, cache-aware effective token pricing, payback/ROI multiples, locked guardrail counts from `self.campaign`, and zero fabricated savings for blocked patches (`promotable=False` always yields `$0.00`). Pair with `render_business_markdown(report)`, `render_business_text(report)`, or `analyze_business_portfolio(results_dir)` (lazily exported from `prompt_prism` and `prompt_prism.agent`).

## Consolidation Primitives (`FactorOperation`, Asymmetric Selection, Rolling Epochs & Distillation)

### Unified `FactorOperation` & Native Polarity

`FactorSpec` preserves uniform native polarity (`0 = absent`, `1 = present`) across all three operations in `FactorOperation(StrEnum)` while tracking each factor's baseline via `incumbent_level` (auto-resolved and validated by Pydantic; `CampaignSpecV1.incumbent_levels()` returns the campaign-wide incumbent vector):

| `FactorOperation` | `incumbent_level` | Incumbent State | Candidate Change | Key Fields |
| :--- | :---: | :--- | :--- | :--- |
| `FactorOperation.PRUNE` (`"prune"`, default) | `1` | `verbatim_text` present | Replace `verbatim_text` with `absent_text` (`level = 0`) | `anchor_text=None` |
| `FactorOperation.ADD` (`"add"`) | `0` | Absent from repo | Insert `verbatim_text` `"before"`/`"after"` `anchor_text` (`level = 1`) | Non-empty unique `anchor_text`, `anchor_position="after"`, `absent_text=""` |
| `FactorOperation.REPLACE` (`"replace"`) | `0` | `absent_text` present | Replace `absent_text` with `verbatim_text` (`level = 1`) | Non-empty unique `absent_text`, `anchor_text=None` |

### Asymmetric Selection Rule

To prevent context bloat while enabling continual rule learning, `run_screening_attribution()` applies an asymmetric decision rule:

- **`PRUNE` (`incumbent_level = 1`):** Prunes to `0` on `REMOVE_HARMFUL` or `SAFE_TO_PRUNE` (subject to coverage gating); keeps `1` on `KEEP`, `KEEP_TARGETED`, `UNTESTED`, `INCONCLUSIVE`, `CONFLICT_REVIEW`, or any candidate safety drop.
- **`ADD` / `REPLACE` (`incumbent_level = 0`):** Adopts `1` **only** on statistically proven positive gain (`KEEP` or `KEEP_TARGETED`); rejects (stays `0`) on `SAFE_TO_PRUNE` (neutral token bloat), `REMOVE_HARMFUL`, `UNTESTED`, `INCONCLUSIVE`, `CONFLICT_REVIEW`, or any candidate safety drop.

### Rolling Holdout Epochs (`EpochHoldoutManager` & `AlphaSpendingPolicy`)

Manage multi-epoch rolling holdout demotion (retiring completed holdout sessions into subsequent `screen_t` replay buffers) and bounded alpha spending under low traffic:

```python
from pathlib import Path
from prompt_prism.agent import (
    AlphaSpendingPolicy,
    EpochHoldoutManager,
    compute_effective_alpha,
)

mgr = EpochHoldoutManager(Path("audit_out/epoch_ledger.json"))
plan = mgr.prepare_epoch(
    incoming_checkpoints,
    base_alpha=0.05,
    holdout_fraction=0.5,
    min_holdout_sessions=1,
    max_replay_sessions=50,
    alpha_policy=AlphaSpendingPolicy.FRESH_ONLY,  # or BONFERRONI / GEOMETRIC
    max_reuse_budget=1,
    out_dir=Path("audit_out/epoch_01"),
)
# After holdout confirmation:
mgr.record_epoch_outcome(
    plan.epoch_record.epoch_id,
    promoted=verdict.promotable,
    verdict_sha256=verdict.verdict_sha256(),
)
```

- `AlphaSpendingPolicy.FRESH_ONLY` (default): fails closed with `ErrorCode.HOLDOUT_BUDGET_EXHAUSTED` whenever fresh unseen holdout sessions `< min_holdout_sessions`.
- `AlphaSpendingPolicy.BONFERRONI` (`base_alpha / max_reuse_budget`) and `AlphaSpendingPolicy.GEOMETRIC` (`base_alpha / 2^(reuse_slot + 1)`): opt-in bounded reuse of the active holdout partition tracked via `compute_effective_alpha(...)` and atomic file-locked ledger persistence.

### Per-Metric Diagnostics & Trajectory DAG RCA (`analyze_session_trajectories`)

Screen-only root-cause analysis (`prompt_prism/agent/rca.py`) separates upstream root failures from downstream cascaded symptoms before distillation, enforcing the same fail-closed `ErrorCode.SPLIT_LEAKAGE` holdout firewall:

- **Layer 1 (`NodeFailureDiagnosis`, `FailureMode`, `FailureSeverity`):** Unpacks per-metric deterministic scores into `FailureMode` (`safety_violation`, `wrong_tool_selected`, `missing_expected_tool`, `invalid_tool_args`, `tool_execution_error`, `skill_not_triggered`, `unexpected_skill_trigger`, `rubric_failed`, `low_quality`) and `FailureSeverity` (`low`, `medium`, `high`, `critical`). Extracts bounded failure artifacts: up to 3 `arg_schema_errors` (`<= 160` chars each), up to 3 `tool_execution_errors` (`<= 160` chars each, populated from `metadata["tool_span_errors"]` / explicit metadata, plus opt-in `include_tool_output_errors: bool = False` conservative built-in crash heuristics—Python tracebacks, non-zero `exit_code`, structured JSON `error`/`isError`—respecting the explicit passing-session guard when a terminal checkpoint declares `session_failed=False` or `is_correct=True`), and `response_excerpt` (`<= 160` chars). Optional `tool_error_patterns: Sequence[str] | None = None` (ReDoS-safe regexes matched case-insensitively against tool outputs, evaluated automatically even when `include_tool_output_errors=False`) and `ignored_tool_names: Sequence[str] | None = None` (read-only/lookup tools excluded from tool-output crash scanning) merge with any per-checkpoint `metadata["tool_error_patterns"]` and `metadata["ignored_tool_names"]` attached via `--rules`.
- **Layer 2 (`SessionTrajectoryDAG`, `TrajectoryNode`, `TrajectoryEdge`, `EdgeKind`, `CausalRole`, `RootCauseReport`):** Reconstructs a cycle-safe DAG per `session_id` via a 3-tier edge hierarchy:
  1. `EdgeKind.EXPLICIT_PARENT`: `parent_checkpoint_ids`, `parent_run_id`/`ancestor_run_ids`, or `parent_span_id`/`ancestor_span_ids`.
  2. `EdgeKind.TOOL_DATAFLOW` / `EdgeKind.AGENT_HANDOFF`: `emitted_tool_call_ids` (or message `tool_calls`) matched to earliest consuming `role="tool"` turns, and `adk_transfer_target` matched to earliest receiving `adk_agent` turns.
  3. `EdgeKind.TURN_ORDER`: fallback for nodes lacking Tier 1/2 incoming edges, plus non-adjacent `agent_handoff` orphan bridging for skipped intermediate turns.
- **Cycle-safe attribution & edge guards:** Breaks cycles deterministically via Tarjan SCC detection + Kahn topological sort (`cycle_edges_dropped`), propagates delayed faults through passing intermediate turns, prevents upstream `low`/`medium` faults from shadowing downstream `high`/`critical` failures (`severity_escalation=True`, populating `escalated_from_ancestor_ids` and `severity_escalated_root_ids`), scopes `fallback_all_when_no_metadata=True` strictly to single-turn sessions (warning and skipping unlabeled multi-turn sessions to avoid false turn-0 root attribution), and reports `silent_terminal_failure_sessions` when terminal failure markers appear with zero earlier failing turns.

```python
from pathlib import Path
from prompt_prism.agent import (
    FailureMode,
    FailureSeverity,
    RootCauseReport,
    analyze_session_trajectories,
)

report: RootCauseReport = analyze_session_trajectories(
    Path("splits/screen.jsonl"),
    incumbent_cells=None,              # or pass screening ReplayCellResult sequence
    forbidden_holdout_session_ids=holdout_sids,
    severity_escalation=True,          # prevent low/medium faults shadowing high/critical
    include_tool_output_errors=False,  # opt-in conservative built-in crash heuristics
    tool_error_patterns=(              # merges with checkpoint metadata["tool_error_patterns"]
        r"Execution failed\.",
        r"\*\*Exit Code:\*\*\s*[1-9]\d*",
    ),
    ignored_tool_names=("grep", "read_file", "search_logs"),  # merges with metadata["ignored_tool_names"]
)
print(
    report.total_root_failures,
    report.total_cascaded_symptoms,
    report.severity_escalated_root_ids,
    report.silent_terminal_failure_sessions,
)
```

### Holdout-Firewalled Upstream Distiller (`distill_candidates`)

```python
from pathlib import Path
from prompt_prism.agent import DistillConfig, DistillStateTrace, distill_candidates

cfg = DistillConfig(
    max_proposals=4,
    max_proposal_tokens=120,
    max_total_added_tokens=400,
    max_total_factors=16,
    min_cluster_failures=1,
    use_state_machine_prompt=True,   # 5-slot state machine emitting DistillStateTrace + safe_add_anchors hints
    reject_debug_logs=True,          # deterministic hygiene rejecting stack traces, raw logs & incident recaps
    use_trajectory_rca=True,         # localize root failures via analyze_session_trajectories()
    include_cascaded_failures=False, # cluster root failures only (omit cascaded downstream symptoms)
    severity_escalation=True,        # propagate severity escalation into trajectory RCA
    include_tool_output_errors=False,# opt-in built-in crash heuristics (honors passing-session guard)
    tool_error_patterns=(),          # tuple[str, ...]; merges with checkpoint metadata["tool_error_patterns"]
    ignored_tool_names=(),           # tuple[str, ...]; merges with checkpoint metadata["ignored_tool_names"]
)
distilled = distill_candidates(
    campaign,
    Path("."),
    Path("splits/screen.jsonl"),
    mock=True,  # or client=llm_client
    config=cfg,
    forbidden_holdout_session_ids=holdout_sids,
)
trace: DistillStateTrace | None = distilled.state_trace
rca: RootCauseReport | None = distilled.rca_report
```

- **`DistillStateTrace`** captures bounded reasoning slots (`source_summary`, `known_surface`, `failure_patterns`, `leave_out`) alongside the emitted `proposals` list; for Markdown targets, `_build_distill_messages()` also attaches unique unlocked `safe_add_anchors` hints.
- **`FailureCluster`** carries RCA-enriched fields (`failure_modes`, `root_cause_count`, `cascaded_symptom_count`, `causal_paths`, `arg_schema_errors`, `tool_execution_errors`, `max_severity`, `metric_failure_counts`, `sample_response_excerpts`), and `DistillResult` attaches both `state_trace` and `rca_report`.
- **`cluster_screen_failures()`** accepts matching tool-error calibration parameters (`include_tool_output_errors: bool = False`, `tool_error_patterns: Sequence[str] | None = None`, `ignored_tool_names: Sequence[str] | None = None`), merging explicit overrides with per-checkpoint `--rules` metadata.
- Also exported lazily from `prompt_prism.agent`: `cluster_screen_failures()`, `validate_distilled_proposals()`, `DistillStateTrace`, `DistillResult`, `FailureCluster`, `RejectedProposal`, `FailureMode`, `FailureSeverity`, `EdgeKind`, `CausalRole`, `NodeFailureDiagnosis`, `TrajectoryEdge`, `TrajectoryNode`, `SessionTrajectoryDAG`, `RootCauseReport`, and `analyze_session_trajectories()`.

### Trace Importers & Declarative Rubric Rules (`import_sessions`, `import_agent_traces`, `RubricRuleSet`)

All session importers support full multi-turn trajectory preservation (`deduplicate=False`, `include_text_turns=True`, matching CLI `--preserve-trajectory` / `--include-text-turns` across `--from-otel`, `--from-agent-trace`, and `--from-jsonl`) and declarative enrichment via `RubricRuleSet` / `RubricRuleSpec`:

- **`import_sessions(source_path, *, default_slice_id="default", deduplicate=True, include_text_turns=False, tools_path=None, tools=None, rules_path=None, rules=None) -> ImportReport`** — auto-detects `.agent-traces/` directories or Claude Code / Codex JSONL transcript files.
- **`import_agent_traces(trace_dir, *, default_slice_id="default", deduplicate=True, include_text_turns=False, tools_path=None, tools=None, rules_path=None, rules=None) -> ImportReport`** — imports `.agent-traces/` v1 session directories with identical `include_text_turns` and `deduplicate` parity to `import_jsonl_transcripts()` and `import_otel_genai()`.
- **`RubricRuleSet` & `RubricRuleSpec`** (`load_rubric_rules()`, `apply_rubric_rules()`) — accept optional top-level and per-rule `tool_error_patterns: list[str]` (ReDoS-safe regexes matched case-insensitively against tool outputs) and `ignored_tool_names: list[str]` (read-only/lookup tools excluded from tool-output crash scanning). Declared values are persisted on checkpoint `metadata["tool_error_patterns"]` / `metadata["ignored_tool_names"]` during import and evaluated automatically by `analyze_session_trajectories()` and `distill_candidates()` without requiring `include_tool_output_errors=True`.

```python
from pathlib import Path
from prompt_prism.agent import (
    RubricRuleSet,
    RubricRuleSpec,
    import_agent_traces,
    import_sessions,
)

rules = RubricRuleSet(
    tool_error_patterns=[r"Execution failed\.", r"\*\*Exit Code:\*\*\s*[1-9]\d*"],
    ignored_tool_names=["grep", "read_file", "search_logs"],
    rules=[
        RubricRuleSpec(
            rule_id="bash_sandbox",
            match_tools=["Bash"],
            tool_error_patterns=[r"SandboxTimeoutError:"],
        )
    ],
)
report = import_sessions(
    Path("./transcripts"),
    deduplicate=False,
    include_text_turns=True,  # parity across .agent-traces/, JSONL, and OTel
    rules=rules,
)
trace_report = import_agent_traces(
    Path("./.agent-traces"),
    deduplicate=False,
    include_text_turns=True,
    rules_path=Path("./eval_rules.yaml"),
)
```

### Zero-SDK Framework Adapter Registry (`resolve_trace_adapter` / `resolve_surface_adapter`)

Built-in zero-SDK adapters (`"adk"`, `"langgraph"`, `"agentforce"` for traces; `SurfaceType.ADK_MEMORY_JSON`, `SurfaceType.LANGMEM_STORE_JSON`, `SurfaceType.AGENTFORCE_XML` for surfaces) are resolved lazily without importing any framework SDK:

```python
from prompt_prism.agent import (
    SurfaceType,
    list_surface_adapters,
    list_trace_adapters,
    register_surface_adapter,
    register_trace_adapter,
    resolve_surface_adapter,
    resolve_trace_adapter,
)

trace_adapter = resolve_trace_adapter("langgraph")            # TraceAdapter protocol
surface_adapter = resolve_surface_adapter(SurfaceType.AGENTFORCE_XML)  # SurfaceAdapter protocol
```

Custom adapters implementing `TraceAdapter` or `SurfaceAdapter` can be registered at runtime with `register_trace_adapter()` / `register_surface_adapter()`.

## Return Models & Errors

All public result models are strictly typed Pydantic v2 models exported from `prompt_prism.agent`:

- `AgentPlanResult`, `AgentScreenResult`, `AgentDistillResult`, `AgentConsolidateResult`, `AgentVerifyResult`
- `FactorOperation`, `FactorSpec`, `SurfaceType`, `CampaignSpecV1`, `RoundSummaryV1`, `VerdictV1`, `EvidenceTier`
- `AlphaSpendingPolicy`, `EpochRecordV1`, `EpochPlan`
- `DistillConfig`, `DistillStateTrace`, `FailureCluster`, `RejectedProposal`, `DistillResult`
- `FailureMode`, `FailureSeverity`, `EdgeKind`, `CausalRole`, `NodeFailureDiagnosis`, `TrajectoryEdge`, `TrajectoryNode`, `SessionTrajectoryDAG`, `RootCauseReport`
- `ImportReport`, `SplitResult`, `RubricRuleSet`, `RubricRuleSpec`
- `BusinessImpactReport`, `PortfolioBusinessImpact`, `ClauseBusinessImpact`, `CostProjection`, `RiskProtectionSummary`

Fail-closed violations raise `AgentHarnessError` with a structured `ErrorCode` (for example `SPAN_NOT_FOUND`, `SPAN_AMBIGUOUS`, `LOCKLIST_VIOLATION`, `STALE_BASE_REF`, `ARTIFACT_HASH_MISMATCH`, `SPLIT_LEAKAGE`, `HOLDOUT_BUDGET_EXHAUSTED`, `SAFETY_REGRESSION`, `TIER_BELOW_MINIMUM`) and deterministic CLI `exit_code`.
