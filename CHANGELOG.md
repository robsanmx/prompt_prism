# Changelog

All notable changes to **PromptPrism** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## Unreleased

### Added
- **ADR-0002 & Joint Consolidation Engine (`docs/adr/0002-sleep-time-consolidation-and-adapters.md`, `prompt_prism/agent/{models,workspace,stats,_audit_verify}.py`):**
  - Generalized `FactorSpec` from prune-only factors to joint `PRUNE` / `ADD` / `REPLACE` consolidation via `FactorOperation`, auto-resolved `incumbent_level` (`1` for `PRUNE`, `0` for `ADD`/`REPLACE`), `anchor_text` / `anchor_position`, and `CampaignSpecV1.incumbent_levels()`, while preserving native `0 = absent` / `1 = present` contrast polarity and bit-exact legacy `CampaignSpecV1.spec_sha256()` digest parity for existing v2.2/v3.0 campaigns.
  - Extended `splice_campaign()`, `emit_unified_diff()`, `validate_locklist()`, and offline `_infer_levels_from_patched_files()` to handle mixed `PRUNE` + `ADD` + `REPLACE` edits under fail-closed `ImmutableSpan` enforcement and 100% offline zero-LLM `verify-promotion`.
  - Implemented the **Asymmetric Selection Rule** in `run_screening_attribution()` (`SAFE_TO_PRUNE` prunes existing clauses while rejecting neutral `ADD`/`REPLACE` bloat; `ADD`/`REPLACE` require proven `KEEP`/`KEEP_TARGETED` gains and pass symmetric hard safety guards) with signed `expected_additive_delta`, `expected_additive_se`, and net `token_delta` accounting.
- **Rolling Holdout Epoch Manager (`prompt_prism/agent/epochs.py`):**
  - Added `EpochHoldoutManager`, `EpochRecordV1`, `EpochPlan`, and `AlphaSpendingPolicy` (`fresh_only` default fail-closed, plus opt-in `bonferroni` and `geometric` bounded reuse via `compute_effective_alpha()`), persisted atomically with `exclusive_file_lock` + `atomic_write_text`.
  - Enforces cross-epoch seen-session deduplication (`ErrorCode.SPLIT_LEAKAGE` on overlap) and rolling holdout-to-screen demotion (`max_replay_sessions`) to prevent adaptive holdout overfitting and catastrophic forgetting across continual epochs.
- **Zero-SDK Multi-Framework Adapters (`prompt_prism/agent/adapters/{base,adk,langgraph,agentforce}.py`, `prompt_prism/cli/agent/{import_export,init_plan}.py`):**
  - Defined `TraceAdapter` and `SurfaceAdapter` structural protocols and registries (`register_*_adapter`, `resolve_*_adapter`, `list_*_adapters`) inside Layer 3 (`prompt_prism.agent`) with zero new mandatory SDK dependencies.
  - **Google ADK:** Added `ADKTraceAdapter` / `import_adk_traces` (`--from-adk-session`, `--from-otel --adapter adk` for `.evalset.json`, `Session` events, and ADK OTel spans), `ADKSurfaceAdapter` (`SurfaceType.ADK_MEMORY_JSON` / `--surface adk_memory_json`), and automatic `transfer_to_agent` routing locklists (`lock_adk_routing_spans()`, `ADK_ROUTING_TOOL_NAMES`).
  - **LangGraph / LangMem:** Added `LangGraphTraceAdapter` / `import_langgraph_traces` (`--from-langsmith`, `--from-otel --adapter langgraph` with `thread_id` → `session_id` and `node_name` → `slice_id` slicing), `LangMemSurfaceAdapter` (`SurfaceType.LANGMEM_STORE_JSON` / `--surface langmem_store_json`), and pure-Python `BaseStore` gating helpers (`export_store_snapshot()`, `apply_verified_store_patch()`).
  - **Salesforce Agentforce:** Added `AgentforceTraceAdapter` / `import_agentforce_stdm` (`--from-agentforce-stdm` for Data Cloud STDM JSONL/JSON/CSV), XXE-safe byte-exact XML splicing (`SurfaceType.AGENTFORCE_XML` / `--surface agentforce_xml`, `AgentforceXMLSurfaceAdapter`, `validate_agentforce_xml()`), `AgentforceSandboxClient` (`AgentforceSandboxCallable`) for Atlas Reasoning Engine `--client` confirmation, and Agentforce Testing Center 2-arm export (`export_agentforce_testing_center()`, `prism agent export --format agentforce-test`).
- **Holdout-Firewalled Distiller & Consolidation CLI (`prompt_prism/agent/{distill,audit,__init__}.py`, `prompt_prism/cli/agent/consolidate.py`, `docs/{integrations,agent_api}.md`, `skills/prompt-prism/SKILL.md`):**
  - Added screen-only `distill.py` (`distill_candidates()`, `cluster_screen_failures()`, `validate_distilled_proposals()`, `DistillConfig`, `DistillResult`) enforcing a strict holdout firewall (`ErrorCode.SPLIT_LEAKAGE` on holdout overlap/SHA/path) and deterministic pre-validation (token/factor caps, locklists, dry-run splicing, XXE checks).
  - Added `AgentAudit.distill()` (`AgentDistillResult`), `AgentAudit.consolidate()` (`AgentConsolidateResult`), and modular CLI subcommands `prism agent distill` and `prism agent consolidate` with `<= 4 KB` JSON stdout summaries and zero-LLM offline `verify-promotion`.
- **Per-Metric Diagnostics & Trajectory DAG Root-Cause Analysis (`prompt_prism/agent/rca.py`, `prompt_prism/agent/__init__.py`, `prompt_prism/cli/agent/init_plan.py`):**
  - Added holdout-firewalled screen-only Layer 1 diagnostics (`FailureMode` incl. `tool_execution_error`, `FailureSeverity` `low`/`medium`/`high`/`critical`, `NodeFailureDiagnosis` with bounded `arg_schema_errors`, `tool_execution_errors`, and `<= 160`-char `response_excerpt`) and Layer 2 per-session trajectory DAG attribution (`analyze_session_trajectories()`, `RootCauseReport`, `SessionTrajectoryDAG`, `TrajectoryNode`, `TrajectoryEdge`, `EdgeKind`, `CausalRole`).
  - Reconstructs cycle-safe DAGs via a 3-tier edge hierarchy (`explicit_parent` -> `tool_dataflow`/`agent_handoff` -> `turn_order` fallback with non-adjacent handoff orphan bridging and Tarjan SCC + Kahn back-edge cycle breaking), propagates delayed faults through passing intermediate turns, prevents upstream low/medium faults from shadowing downstream high/critical failures (`severity_escalation=True`), scopes unlabeled fallback to single-turn sessions, flags `silent_terminal_failure_sessions`, and supports opt-in `include_tool_output_errors`.
  - Exposed Draft 2020-12 JSON Schemas for `root_cause_report`, `distill_config`, `distill_result`, `epoch_record`, and `epoch_plan` via `prism agent schema`.
- **Hardened OTel GenAI / OpenInference v0.1 Importer & Cross-Source Parent Lineage (`prompt_prism/agent/importers.py`, `prompt_prism/agent/adapters/{adk,langgraph,agentforce}.py`, `prompt_prism/cli/agent/import_export.py`):**
  - Extended `import_otel_genai()` to parse pretty-printed JSON and NDJSON, recursively flatten `child_spans` + `span_attributes`, normalize OpenInference v0.1 dotted `llm.*` attributes, sort spans via ISO-8601 and nanosecond timestamps, normalize `tool-response` roles and `"Call id:"` prefixes, extract `node_name`/`agent_name` from span/ancestor metadata, and project failing `TOOL`-span errors into `metadata["tool_span_errors"]`.
  - Added additive parent lineage preservation (`parent_checkpoint_ids`, `emitted_tool_call_ids`, `span_id`/`parent_span_id`, `run_id`/`parent_run_id`, `adk_transfer_target`) across all four trace sources (OTel/JSONL/`.agent-traces/`, LangGraph/LangSmith, Google ADK, Salesforce Agentforce STDM) and CLI flags `--include-text-turns` and `--preserve-trajectory` (`deduplicate=False` + `include_text_turns=True`) on `prism agent import`.
- **Upgraded State-Machine Distiller (`prompt_prism/agent/distill.py`, `prompt_prism/cli/agent/consolidate.py`):**
  - Upgraded `distill_candidates()` with a compact 5-slot state-machine prompt (`DistillStateTrace`, `use_state_machine_prompt=True`), `safe_add_anchors` Markdown anchor hints, deterministic procedural hygiene (`reject_debug_logs=True` rejecting raw stack traces, timestamped debug logs, and single-session incident recaps), and integrated trajectory DAG RCA (`use_trajectory_rca=True`, `include_cascaded_failures=False`, `severity_escalation=True`, attaching `rca_report` on `DistillResult`).
  - Added compact `root_failure_count` and `cascaded_symptom_count` integers to `prism agent distill`'s bounded `<= 4 KB` JSON stdout summary.
- **Declarative Harness Tool-Error Calibration & Importer Parity (`prompt_prism/agent/{rubric_rules,rca,distill,importers}.py`, `prompt_prism/cli/agent/{consolidate,import_export}.py`, `skills/prompt-prism/SKILL.md`, `docs/{integrations,agent_api}.md`):**
  - Added optional top-level and per-rule `tool_error_patterns` (ReDoS-safe, case-insensitive regexes) and `ignored_tool_names` (read-only/lookup tool exclusions) to `RubricRuleSet` and `RubricRuleSpec` (`--rules eval_rules.yaml`), stored on checkpoint `metadata` during `import` and evaluated automatically during trajectory RCA / `distill` without requiring `--include-tool-output-errors`.
  - Extended `analyze_session_trajectories()`, `DistillConfig`, and `cluster_screen_failures()` with `tool_error_patterns` and `ignored_tool_names` (merging with per-checkpoint `--rules` metadata) alongside passing-session-guarded `include_tool_output_errors`, and exposed `--include-tool-output-errors`, repeatable `--tool-error-pattern <regex>`, and repeatable `--ignored-tool <name>` on `prism agent distill` and `prism agent consolidate`.
  - Extended `--include-text-turns` and `--preserve-trajectory` (`include_text_turns=True`, `deduplicate=False`) parity across `--from-otel`, `--from-agent-trace`, and `--from-jsonl` (`import_otel_genai()`, `import_agent_traces()`, `import_jsonl_transcripts()`, `import_sessions()`), and added the **Harness Trace & Tool-Error Calibration** guide to `SKILL.md`, `docs/integrations.md`, and `docs/agent_api.md`.

---

## [3.2.1] - 2026-12-24

### Added
- **Optical-Prism Brand Identity & 5-Stage Pipeline Assets (`docs/assets/`):** Added OS-independent vector logos (`logo-light.svg`, `logo-dark.svg`, `logo-mark.svg`), a Retina light-mode PyPI/social hero banner (`logo-banner.png`), and 5-stage causal audit pipeline diagrams (`pipeline-light.svg`, `pipeline-dark.svg`, `pipeline.png`).
- **Dedicated PyPI-Optimized README (`docs/pypi_readme.md`, `MANIFEST.in`, `tests/test_packaging.py`):** Added a PyPI-safe CommonMark/GFM project page with absolute GitHub/raw URLs, zero relative links or stripped HTML tags, light-mode Retina hero & pipeline visuals, and a regression test (`test_pypi_readme_packaged_and_sanitizer_safe`) guarding sanitizer safety and sidebar metadata.

### Changed
- **GitHub README Redesign (`README.md`):** Redesigned the repository landing page with adaptive light/dark `<picture>` hero and pipeline visuals, palette-harmonized badges, quick navigation jump links, comparison highlights, and collapsible `<details>` reference sections while preserving all verified benchmark metrics and statistical disclosures.
- **Enriched PyPI Sidebar Metadata (`pyproject.toml`):** Pointed `readme` to `docs/pypi_readme.md`, expanded official PyPI Trove classifiers (`Development Status :: 5 - Production/Stable`, `Intended Audience`, `Programming Language :: Python :: 3 :: Only`, `Software Development :: Testing`/`Quality Assurance`, `Typing :: Typed`), and added PyPI sidebar `[project.urls]` (`Homepage`, `Documentation`, `Repository`, `Changelog`, `Issues`, `Paper`, `Benchmarks`).

---

## [3.2.0] - 2026-12-22

### Changed
- **Single-Source CLI → `AgentAudit` Orchestration Unification (`prompt_prism/agent/_audit_verify.py`, `prompt_prism/agent/audit.py`, `prompt_prism/cli/agent/{common,init_plan,screen_confirm,verify}.py`):**
  - Unified all four duplicated CLI/API orchestration paths (`plan`, `screen`, `confirm`, and `verify-promotion`) onto `AgentAudit` as the single source of truth, extending `AgentAudit.confirm()` with optional `selected_levels`, `summary` (`RoundSummaryV1 | Path | str`), `on_progress`, and campaign-default `max_workers: int | None = None` while preserving 100% of existing Python API signatures, CLI flags, JSON stdout contracts, stderr logs, and unified `ExitCode` mappings.
  - Extracted canonical git, unified-patch, campaign-YAML, and offline promotion verification helpers (`_git_run`, `_resolve_git_context`, `_git_show_file`, `_apply_patch_in_temp_dir`, `load_campaign_yaml`, `verify_promotion_artifacts`) into `prompt_prism/agent/_audit_verify.py` and re-exported them directly in `agent/audit.py`, `cli/agent/`, and `cli/cmd_agent.py` (eliminating duplicate helper implementations and cutting 791 net LOC across `cli/agent/` — 592 net LOC across `cli/agent/` + `agent/` — while keeping `prompt-prism --version` and `cli.agent` free of heavy scientific/provider imports).

### Added
- **CodeGraph Hygiene & Packaging Contamination Guard (`.gitignore`, `scripts/release_check.py`, `tests/test_packaging.py`):** Added `.codegraph/` to `.gitignore` and `".codegraph"` to `FORBIDDEN_SEGMENTS` in `scripts/release_check.py` so local CodeGraph indexes can never contaminate built `.whl` or `.tar.gz` distributions.
- **CLI ↔ `AgentAudit` Parity & Single-Source Invariant Tests (`tests/test_agent_audit.py`, `tests/test_cli_contract.py`):** Added end-to-end parity tests across `plan`, `screen`, `confirm`, and `verify-promotion` (happy paths and fail-closed gates) plus AST/identity guards preventing duplicate git/patch helper definitions or CLI orchestration drift.

---

## [3.1.0] - 2026-12-21

### Added
- **Built-in Business Impact Translator (`prompt_prism/agent/business_impact.py`, `prompt_prism/agent/_business_copy.py`, `prompt_prism/cli/agent/business.py`):**
  - Translates single-audit artifacts (`VerdictV1`, optional `RoundSummaryV1` and `CampaignSpecV1`) and multi-run results directories (`analyze_business_impact`, `analyze_business_portfolio`, `render_business_markdown`, `render_business_text`) into plain-English executive impact reports (`APPROVED_TO_SHIP`, `BLOCKED_RISK_PREVENTED`, `NO_CHANGE_RECOMMENDED`), clause-by-clause plain labels for all 7 verdicts, locked-guardrail & incident-prevention summaries, and transparent monthly/annual ROI & payback projections (with prompt-cache discount modeling and `$0` fabricated savings on blocked runs).
  - Added `AgentAudit.business_impact()`, top-level lazy exports (`BusinessImpactReport`, `ClauseBusinessImpact`, `CostProjection`, `RiskProtectionSummary`, `PortfolioBusinessImpact`, `analyze_business_impact`, `analyze_business_portfolio`, `render_business_markdown`, `render_business_text`), CLI `prism agent business-impact` (`--verdict | --results-dir`, `--format {markdown,text,json}`, `--json`, `--out`), and Draft 2020-12 JSON Schemas via `prism agent schema {business_impact,business_portfolio}`.

### Fixed
- **CI/CD Hardening & Full Git History Checkout (`.github/workflows/{ci,publish,live-providers}.yml`, `.github/dependabot.yml`):** Set `fetch-depth: 0` on `actions/checkout` in `benchmarks-verify` (`ci.yml`) and `build` (`publish.yml`) so offline `verify-promotion` checks against historical `base_commit_sha` snapshots resolve cleanly on GitHub-hosted runners; upgraded all SHA-pinned GitHub Actions to Node.js 24–native releases (`checkout` v7.0.1, `setup-python` v7.1.0, `upload-artifact` v7.0.2, `download-artifact` v8.0.2); added least-privilege top-level `permissions: contents: read`, PR `concurrency` cancellation, and explicit `timeout-minutes` across CI/publish jobs; grouped weekly Dependabot Actions updates.

---

## [3.0.0] - 2026-12-21

### Breaking Changes — Gen-1 Legacy Retirement
- **Retired Gen-1 Pooled-RCBD ANOVA & Reporting Stack (`P3-01`):** Removed `prompt_prism/analysis/{anova,effects,optimizer}.py`, `prompt_prism/reporting/`, `prompt-prism analyze` / `prism analyze`, `Experiment.{analyze,get_optimal_prompt_template,selection_report,experimental_select_two_stage}`, `ExperimentalTwoStageSelector`, `PromptSelectionReport`, `build_selection_report_from_recommendation`, `PROMOTED_TO_DEFAULT_PUBLIC_API`, `REAL_V4_REGISTERED_VERDICT`, and `plot_interaction_effects()`.
- **Removed Legacy Packaging, Shims & Unused Args:** Removed the `[legacy]` (`statsmodels`) extra and `@pytest.mark.legacy` marker (`statsmodels` lives strictly under `[research]` for Paper-1 archival scripts), deleted deprecated `.agents/skills/prompt_prism/`, removed deprecated client-loader shims from `prompt_prism/testgen/loaders.py` (use `prompt_prism.runner.loader`), and removed dead legacy kwargs (`factor_effects`, `base_quality`, `noise_std`) from `MockLLM`. Archived v1 draft articles and `napkin_math_demo.py` under `docs/archive/v1/`.

### Breaking Changes — Fail-Closed Statistical & Budget Defaults
- **Explicit Boundedness & Overlap Safety (`P3-02`):** Flipped `bounded_unit_interval` default from `None` (auto-inferred) to `False` across `run_calibrated_attribution_audit()`, `evaluate_simultaneous_perturbation_certificate()`, `Experiment.diagnose()` (resolves `Metric.bounded_unit_interval` on built-in metrics, defaults unannotated custom metrics to `False`), and CLI `diagnose` / `certify` (explicit `--bounded-unit-interval` flag added). Flipped `overlap_policy` default from `"warn"` to `"error"` (`--overlap-policy` CLI flag added).
- **Strict Orthogonality, Cumulative Pruning Budget & Symmetric Stability Conflicts (`P3-02`):** Flipped `strict_orthogonality` default to `True`, defaulted `max_cumulative_pruning_loss="auto"` (resolving to `equivalence_margin`; pass `None` to opt out), and escalated `f_helps`/`t_helps` + `FRAGILE` symmetrically to `CONFLICT_REVIEW` (matching `f_hurts` + `STABILIZING`).
- **Fail-Closed Agent Budgets & Coverage (`P3-02`):** Flipped `CampaignSpecV1.budget_bound` default from `"mid"` to `"high"` and `CampaignSpecV1.allow_uncovered_pruning` default to `False` (blocking `SAFE_TO_PRUNE -> UNTESTED` on uncovered campaigns unless `--allow-uncovered-pruning` / `allow_uncovered_pruning=True` is explicitly set; default values are omitted from `spec_sha256()` for bit-exact v2.2 benchmark digest parity).

### Breaking Changes — Unified v3.0.0 Contracts & CLI
- **Unified 7-Verdict Taxonomy (`prompt_prism/core/verdicts.py`, `P3-03`):** Consolidated classic `PRUNING_VERDICTS` and agent `FactorDecision` onto a single `PruningVerdict(StrEnum)` (`KEEP`, `KEEP_TARGETED`, `REMOVE_HARMFUL`, `SAFE_TO_PRUNE`, `UNTESTED`, `CONFLICT_REVIEW`, `INCONCLUSIVE`), with `agent.models.FactorDecision is PruningVerdict` and `normalize_verdict()` + Pydantic v1/v2 reader shims normalizing historical `"INSUFFICIENT_EVIDENCE"` and `"INCONCLUSIVE_NEED_MORE_ITEMS"` artifacts to `INCONCLUSIVE`.
- **Unified `ExitCode` & Universal `--json` (`prompt_prism/core/exit_codes.py`, `prompt_prism/cli/`, `P3-03`):** Eliminated legacy exit code `1` across the entire CLI in favor of one canonical `ExitCode` contract (`0=OK`, `2=GATE_FAIL/INVALID_SCHEMA`, `3=SPLIT_OR_DATA_ERROR`, `4=INTEGRITY_OR_DRIFT`, `5=BUDGET_OR_POWER`, `6=PROVIDER_OR_RUNTIME_ERROR`) and added consistent `--json` stdout output across all CLI subcommands (`list-designs`, `design`, `alias`, `list-metrics`, `diagnose`, `certify`, `verify-cert`, `tests *`, `agent *`).
- **Schema & Algorithm Version Bump (`P3-03`):** Stamped `schema_version = "3.0.0"` on newly emitted `CalibratedAttributionAudit`, `RoundSummaryV1`, and `VerdictV1` artifacts (retaining backward-compatible loading of v1/v2 artifacts) and bumped stability certification to `CERTIFICATION_ALGORITHM_VERSION = "promptprism_cert_v3.0.0"`.

### Added & Changed — Architecture, Strict Typing & QA Milestones
- **Focused Module Decomposition & Dual-Facade ADR (`P3-04`):** Decomposed `cli/cmd_agent.py` into `prompt_prism/cli/agent/{__init__,common,init_plan,screen_confirm,verify,import_export}.py` behind a thin facade and `analysis/diagnostics.py` into `prompt_prism/analysis/{contrasts,equivalence,coverage_gate,_stability,diagnostics}.py` (all modules `<= 650` LOC). Published [`docs/adr/0001-dual-facade-over-shared-core.md`](docs/adr/0001-dual-facade-over-shared-core.md) and locked strict acyclic subpackage layering via stdlib AST tests (`tests/test_architecture_invariants.py`).
- **Repo-Wide `mypy --strict` & `>= 90%` Branch Coverage (`P3-05`):** Added `pandas-stubs>=2.0.0` to `[dev]`, removed per-module `[tool.mypy.overrides]`, promoted `mypy --strict` (`disallow_untyped_defs`, `warn_return_any`, `warn_unused_ignores`, `warn_redundant_casts`, `no_implicit_optional`) across 100% of `prompt_prism/` (zero errors + downstream consumer `mypy --strict` CI check), and enabled `branch = true` coverage under `[tool.coverage.run]` with `--cov-branch --cov-fail-under=90` enforced in CI.
- **Manual Pre-Release 3-Provider Live Smoke Workflow (`P3-05`):** Added quarantined manual `workflow_dispatch`-only `.github/workflows/live-providers.yml` and `tests/test_live_provider_smoke.py` validating OpenAI, Anthropic, and Gemini under a hard `$0.05` total spend cap with fail-loud HTTP 401/403 authentication checks.
- **Release & Documentation Sync:** Bumped package, plugin, and marketplace manifests to `3.0.0`; finalized [`docs/migration_v2_to_v3.md`](docs/migration_v2_to_v3.md) and synchronized `README.md`, `skills/prompt-prism/SKILL.md`, and `skills/prompt-prism/references/classic_single_turn.md`.

---

## [2.3.0] - 2026-12-21

### Added
- **Genuine Holdout Non-Inferiority & `smoke-no-regression` Tier (`prompt_prism/agent/{models,errors,stats}.py`, `cmd_agent.py`):**
  - Added `EvidenceTier.SMOKE_NO_REGRESSION` (`smoke-no-regression`, rank `1`, floor `15`) and `ErrorCode.NONINFERIORITY_NOT_PROVEN` (exit `2`), with `--min-tier` and `--target-tier` derived dynamically from `EvidenceTier`.
  - Upgraded `evaluate_confirmation()` to enforce exact finite-sample Gaffke holdout non-inferiority (`gaffke_p_upper(-diffs, equivalence_margin, upper=1.0)`) for `confirmation-validated`+ tiers, routing small-`N` no-regression passes honestly to `smoke-no-regression` and separating `confirmation_se` from screening `noise_floor_rms`.
- **Agent L1/L2 Coverage Gating & SE-Aware Synthesized-Vertex Check (`prompt_prism/agent/stats.py`):**
  - Added `build_agent_coverage_map()`, automatic `L1_routing` (frontmatter) vs. `L2_execution` (body) per-slice scoping with unified cross-slice BH FDR adjustment, and `FactorDecision.UNTESTED`.
  - Upgraded `check_synthesized_vertex()` to session-clustered SE/CI inference (`vertex_se`, `vertex_ci95`, `discrepancy_se`, `vertex_p_value`, `expected_additive_se`) with a winner's-curse guard (`vertex_delta < 0` required before interaction-collapse abort).
- **Cumulative Multi-Phase `SpendTracker` & Core Reliability (`prompt_prism/agent/runner.py`, `core/retry.py`, `core/sqlite_kv.py`, `core/tool_registry.py`, `runner/loader.py`, `experiment.py`):**
  - Added thread-safe `SpendTracker` shared across all `agent screen` replay phases (with live post-cell charging, `COST_LIMIT_EXCEEDED` cancellation, `budget_bound` `"mid"|"high"`, updated 3-provider pricing, `litellm.model_cost` lookup, and conservative `($10, $40)` fallback warning).
  - Added `RateLimitCoordinator`, `ExitStack`-managed `ResponseCache` in `Experiment.run()`, bounded in-memory LRU fallback + read-only `SELECT` guard in `SQLiteKVCache`, shared `core/tool_registry.py`, `runner/loader.py`, bounded metric caches, and AST guard in `_materialize_static_template()`.
- **Core Statistical Hardening & `k=12..16` Res IV / Fold-Over PB (`analysis/diagnostics.py`, `analysis/selection.py`, `design/{catalog,generators,recommender}.py`):**
  - Added `F`/`T` `overlap_policy`, Gram-matrix orthogonality & condition-number checks, automatic `AliasStructure` wiring from `Experiment.diagnose()`, small-`N` (`< 100`) sign-flip FDR gating, paired `joint_pruning_upper_bound` + optional `max_cumulative_pruning_loss` greedy budget, auto-inferred boundedness warnings, 5 exact 32-run Res IV plans (`k=12..16`), and `PlackettBurmanGenerator.create_foldover()` (`k=17..23`).
- **Python `AgentAudit` Facade, `--rules`, OTel GenAI, Promptfoo & JSON Schema CLI (`agent/audit.py`, `agent/rubric_rules.py`, `agent/importers.py`, `cli/cmd_agent.py`, `docs/agent_api.md`, `docs/integrations.md`):**
  - Added ergonomic lazy-pure `AgentAudit` (`from_artifacts`, `from_campaign`, `plan`, `screen`, `confirm`, `verify_promotion`) lazily exported from `prompt_prism` and `prompt_prism.agent`.
  - Added deterministic `--rules <yaml|json>` checkpoint enricher (supporting `Bash`/`Edit` JSON-Schema arg grading), `--from-otel <path>` OTel GenAI importer (flat + OTLP `resourceSpans` + events), unified `prism agent export --format {promptfoo,skills-eval}` (preserving `export-skills-eval` alias), and `prism agent schema <campaign|checkpoint|round_summary|verdict>` emitting Draft 2020-12 JSON Schema.
- **Static Analysis, Security, Release Verification & Multi-Provider Harness (`pyproject.toml`, `.github/workflows/{ci,publish}.yml`, `.github/dependabot.yml`, `scripts/release_check.py`, `benchmarks/real_agent_audit/multi_provider/`, `research/analysis/regenerate_paper2_tables.py`):**
  - Configured phased `mypy` (`strict = true` on `prompt_prism.agent.*` and `prompt_prism.core.*`, zero errors repo-wide + downstream `mypy --strict` consumer check), `bandit`, `pip-audit`, SHA-pinned GitHub Actions, `benchmarks-verify` CI job, `scripts/release_check.py` pre-publish gate, offline `$0` Paper 2 table verifier, 3-provider benchmark scaffold, and 90% coverage gate with zero-warning non-research pytest baseline.

### Changed
- Bumped package and plugin manifests to `2.3.0` (`pyproject.toml`, `prompt_prism/_version.py`, `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`).
- Flipped `agent init --mcp-granularity` default from `"tool"` to `"tail"` and bumped `agent screen --sign-flip` / `--n-sign-flip` default from `200` to `2000`.
- Hardened `build_arm_payload()` to fail closed with `SPAN_NOT_FOUND` on drifted Markdown/MCP targets instead of duplicating content.
- Refactored `tests/test_cli.py` to in-process execution, added `filterwarnings = ["error::RuntimeWarning"]`, and achieved a 0-warning, >=90% coverage non-research suite.

---

## [2.2.1] - 2026-12-20

### Security & Breaking Fixes
- **Mandatory `campaign.yaml` in `prism agent verify-promotion` (P0 Security Hotfix):** `verify-promotion` now requires `--campaign` (or an explicit sibling `<verdict_dir>/campaign.yaml`) and fails closed with `ErrorCode.SPAN_NOT_FOUND` (exit `4`) when neither is present, eliminating untrusted `verdict.metadata["artifact_paths"]` and patch-header path inference fallbacks.
- **Exact Finite-Sample Bounded-Mean Calibration & `min_targeted_items: 20 -> 40` (P0 Statistical Soundness Fix):** Replaced anti-conservative sparse-flip Student-`t` / `k=0`-only Clopper-Pearson heuristics with exact Gaffke (2005) / Vlassis–Thomas (2026) bounded-mean inference (`prompt_prism/analysis/_bounded_bounds.py`) across `diagnostics.py` and `selection.py`, and raised `min_targeted_items` default from `20` to `40` in `diagnostics.py` and `experiment.py` (resolving the zero-power contradiction since $N_{\min}(0.05, 0.08) = 36 \le 40$). Callers needing legacy asymptotic Student-`t` TOST behavior may opt out explicitly via `tost_method="student_t"`.

### Added
- **Unified Exact Bounded-Mean Engine (`prompt_prism/analysis/_bounded_bounds.py`):** Added deterministic zero-new-dependency `gaffke_p_upper`, `gaffke_ucb`, `gaffke_ratio_p_upper`, `gaffke_ratio_ucb`, and `min_bounded_items_for_margin` via Gil-Pelaez (1951) CF inversion (`scipy.integrate.quad` with `limit=200`, $O(1)$ `scipy.stats.beta` short-circuit on $\le 2$ unique values, skewed-cluster ratio warning, and deterministic MC fallback). Added `tost_method: Literal["auto", "gaffke", "student_t"] = "auto"` and feasibility warnings in `run_calibrated_attribution_audit()`.
- **Hardened Git/Patch, File-Lock & ReDoS Primitives (`prompt_prism/agent/patch_utils.py`, `prompt_prism/core/fs.py`, `prompt_prism/core/regex_safety.py`):**
  - Added `run_git` (`shell=False`, `timeout=30.0`), `validate_git_ref`, `validate_unified_patch`, split Apple-Git-safe `verify_patch_with_git_apply` (`--summary` + `--numstat -z`), and `verify_workspace_tree_post_apply`.
  - Added shared `atomic_write_text` and cross-platform advisory `exclusive_file_lock` (`fcntl.flock` / `msvcrt.locking`) in `core/fs.py`.
  - Added zero-dependency AST ReDoS analyzer (`is_safe_regex`, `compile_safe_regex`, `safe_regex_search` with `max_input_length=16_384` fail-closed guard and optional `re2` backend).
- **30-Second Zero-API-Key Offline Demo & `--mock` Replay (`prompt_prism/agent/mock.py`, `prompt_prism/agent/fixtures/warehouse_query/`, `examples/agent_skill_audit/`):**
  - Shipped packaged `30` screen / `30` holdout `warehouse_query` fixture (mirrored byte-for-byte in `examples/agent_skill_audit/`, spanning `L2_execution`, `L1_routing_negative`, and adversarial `safety_guardrail` rows, sized for Gaffke at `equivalence_margin: 0.10`), deterministic `ClauseAwareMockClient`, `scaffold_demo_workspace()`, `prompt-prism agent demo --out-dir <dir>`, and mutually exclusive `--mock` on `agent screen` and `agent confirm`.
- **`agent import --tools` & Incumbent-Fidelity Warnings (`prompt_prism/agent/importers.py`, `prompt_prism/cli/cmd_agent.py`):**
  - Added `--tools <path>` normalizing OpenAI, MCP (list or `{"tools": [...]}`), and Anthropic (`input_schema`) tool schemas into OpenAI `tools[]`, preserving inline JSONL envelope tools, auto-populating `expected_tool_arg_schemas`, and emitting `import_mode` + actionable `warnings[]` whenever `--tools` is omitted or `forbidden_tools` is empty.
- **Slicer Controls & CLI Ergonomics (`prompt_prism/agent/workspace.py`, `prompt_prism/cli/cmd_agent.py`, `prompt_prism/cli/cmd_diagnose.py`, `prompt_prism/cli/common.py`, `prompt_prism/__main__.py`):**
  - Added repeatable `--lock-pattern <regex>`, `--mcp-granularity {tool,tail,sentence}` (default `"tool"`), and `--equivalence-margin` to `agent init`.
  - Added `python -m prompt_prism` (`prompt_prism/__main__.py`), descriptive default-annotated `--help` strings on all `agent` CLI flags, `--sign-flip` / `--n-sign-flip` alias parity across `agent screen` and `diagnose`, and agent metric/token/session columns in `cli/common.py`.
- **Unified Canonical Skill & Full PEP 561 Export Parity (`skills/prompt-prism/`, `.agents/skills/prompt-prism/`, `prompt_prism/__init__.py`, `prompt_prism/agent/__init__.py`):**
  - Consolidated `skills/prompt-prism/SKILL.md` + `references/classic_single_turn.md` (byte-synced to `.agents/skills/prompt-prism/`, with deprecation redirect in `.agents/skills/prompt_prism/SKILL.md`) and synced all 44 previously missing lazy exports + `"agent"` into `__all__` and `if TYPE_CHECKING:` blocks across root and `agent` packages.
- **Adversarial Test Suites (`tests/test_agent_security_adversarial.py`, `tests/test_agent_patch_and_lease.py`, `tests/test_calibration_adversarial.py`, `tests/test_security_and_contracts.py`, `tests/test_retry_and_client_contracts.py`):** Locked security, multi-process lease races, exact binary Type I calibration, ReDoS/escaping, client retry, and offline quickstart E2E contracts.

### Fixed
- **Patch Injection, Flag Injection & Symlink Containment (`cmd_agent.py`, `importers.py`, `workspace.py`, `runner.py`):** Rejected non-UTF-8/NUL bytes, binary patches, create/delete/rename/copy/mode-`120000`/`160000` hunks, extra out-of-bundle files, `-`-prefixed `--base-ref`, and external symlinks in `verify-promotion`, `export_skills_eval`, `plan`, `screen`, and `confirm`. Isolated patch verification in sibling temp directories, passed `--end-of-options` + resolved 40/64-hex commit SHAs to `git show`, asserted locked-only files remain byte-identical, and routed artifact reads through `read_repo_file()` / `make_default_payload_builder()`.
- **Uncertified `STABILITY_CERTIFIED` & Unbound Certificate Rejection (`agent/stats.py`, `agent/models.py`, `core/models.py`, `cmd_agent.py`):** Capped `evaluate_confirmation()` at `CONFIRMATION_VALIDATED` whenever a valid passing `stability_certificate` is absent, enforced passing certificates in `VerdictV1._check_invariants()` and `meets_min_tier()`, forbade `n_items <= 0` passing certificates, added `cert_min_n_zero_flip(..., n_envs=1)`, and bound certificates in `verify-promotion` via `build_verdict_stability_envelope()` + `validate_request(..., require_prompt_digest=True)` (preserving `GENUINE_DROP_BLOCKED`-first precedence).
- **Fail-Closed `confirm --screen`, Locked Holdout Leases & `SAFETY_REGRESSION` Split (`cmd_agent.py`, `agent/stats.py`, `agent/models.py`, `README.md`, `benchmarks/real_agent_audit/REPORT.md`):** Stopped swallowing missing/corrupt `--screen` errors in `confirm` prior to lease acquisition; locked `HoldoutLeaseStore.acquire()` with `exclusive_file_lock` + atomic writes; separated pure `SAFETY_REGRESSION` from `VERTEX_CONFLICT` in `check_synthesized_vertex()`, `RoundSummaryV1`, and `confirm` carry-forward; corrected `claude_cookbooks @ 3.5` attribution and added 95% CIs and Gemini-only disclosure in `README.md` and `REPORT.md`.
- **Simultaneous Stability Certificate Calibration (`prompt_prism/analysis/selection.py`):** Bumped `CERTIFICATION_ALGORITHM_VERSION = "promptprism_cert_v2.2.1"`, switched bounded `[0, 1]` simultaneous bounds to exact deterministic Bonferroni-Gaffke (eliminating binary anti-conservatism and SQuAD sparse-F1 blowup), and regularized unbounded bootstrap SEs with Kish ESS fallback and exact `ceil((B+1)*(1-alpha))` order statistics.
- **Slicer Safety Locks (`prompt_prism/agent/workspace.py`):** Unconditionally locked `SKILL.md` frontmatter `name:` (eliminating mutable `f_fm_name`), expanded imperative guardrail matching across preamble/headings, locked destructive MCP tools via annotations/tokenized names/descriptions, and removed the read-only `get_file_info` `"permissions"` false positive.
- **Client Retry, CLI Error Mapping, Escaping, Loaders & Plotting (`core/llm.py`, `core/retry.py`, `runner/client.py`, `cmd_agent.py`, `testgen/generator.py`, `testgen/review.py`, `testgen/loaders.py`, `visualization/plots.py`):** Re-raised `PermissionError`/`ImportError` immediately, classified HTTP `422` as permanent, honored `Retry-After` headers, mapped `ImportError`/`OSError` in `agent` CLI to `PROVIDER_ERROR` (exit `6`, with `pip install 'prompt-prism[cloud]'` hint for missing `litellm`) and `FileNotFoundError` to `SPAN_NOT_FOUND` (exit `4`), hardened XML judge delimiter escaping and CSV review formula neutralization with lossless unescaping, added v2.2 multi-turn/tool fields to `testgen/loaders.py`, and fixed `fontweight="semibold"` in `plots.py`.

### Changed
- Bumped package and plugin manifests to `2.2.1` (`pyproject.toml`, `prompt_prism/_version.py`, `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`) and added major-version dependency caps (`<3`, `<2`, `<4`, `<5`, `<7`, `<1`).
- Registered `@pytest.mark.{legacy,viz,deepeval,live_provider}` in `pyproject.toml`, replaced hardcoded `core-minimal` / `publish.yml` file lists with marker-driven discovery + isolated `/tmp` wheel verification, and enforced `--cov-fail-under=87` in CI.
- Updated `README.md`, `examples/agent_skill_audit/README.md`, `SECURITY.md`, `CONTRIBUTING.md`, and archived v1 draft docs.

---

## [2.2.0] - 2026-12-18

### Added
- **Agent Context-Rot Auditing Subsystem (`prompt_prism/agent/`, `prism agent`)**:
  - **Contracts & Unified Error Model (`agent/models.py`, `agent/errors.py`):** Added strict Pydantic v1 schemas (`CampaignSpecV1`, `CheckpointRecordV1`, `FactorSpec`, `ImmutableSpan`, `ScoringPolicy`, `FactorSummary`, `RoundSummaryV1` strictly capped at `<= 4,096` UTF-8 bytes, `HoldoutLease`, `VerdictV1`), tiered evidence classification (`contract-verified`, `confirmation-validated`, `stability-certified`), canonical SHA-256 bundle/partition helpers, and structured `AgentHarnessError` / `ErrorCode` / deterministic CLI `ExitCode` (`0`, `2`, `3`, `4`, `5`, `6`).
  - **Artifact Auto-Slicer, Locklist & Patch Emitter (`agent/workspace.py`):** Auto-slices `SKILL.md` (YAML frontmatter + markdown sections), `CLAUDE.md` / `AGENTS.md`, and MCP `tools.json` into `CampaignSpecV1`; automatically locks safety/permission headings and MCP parameter schemas into `immutable_spans`; splices binary factor combinations while enforcing verbatim locklist integrity (`LOCKLIST_VIOLATION`, `SCHEMA_INVARIANCE_VIOLATION`); and emits clean unified `git diff` patches (`candidate.patch`) without mutating live repository files.
  - **WAL-Cached Mode-A Replay Runner (`agent/runner.py`):** Replays frozen single-step agent checkpoints over WAL-mode `ResponseCache(raise_on_error=True)` (`CACHE_ERROR` fail-closed), never caches `PROVIDER_ERROR` failures, isolates semantic `env_id` namespaces (`incumbent_triage`, `screen_control:<campaign_id>:<round_id>`, `holdout:<lease_id>`), enforces symmetric pre-flight tool eligibility filtering, computes cache-aware pre-flight USD spend bounds (`COST_LIMIT_EXCEEDED`), and runs a bounded `< 5%` tail-retry sweep.
  - **Attribution, Vertex Gate, Holdout Leases & Confirmation (`agent/stats.py`):** Wires `select_screening_design`, session-level independence (`enforce_session_independence`), qualitative-only 2x incumbent flakiness triage (`ITEM_FLAKY`), `run_screening_attribution` over deterministic agent scorers, active 1-arm synthesized-vertex verification (`VERTEX_CONFLICT`), idempotent `HoldoutLeaseStore` (`acquire_holdout_lease`), blast-radius `required_confirmation_slices`, `<= 4 KB` `build_round_summary`, and fail-closed `evaluate_confirmation` (including cross-arm `MODEL_VERSION_DRIFT` checks).
  - **`.agent-traces/` Importer & 2-Arm `skills eval` Exporter (`agent/importers.py`):** Imports `.agent-traces/` v1 session directories and Claude Code / Codex JSONL transcripts into session-stratified, leakage-free `screen.jsonl` and `holdout.jsonl` splits, and exports 2-arm (`baseline/` vs. `winner/`) fixtures and `cases.json` for external end-to-end `skills eval` runs.
  - **Agent CLI & Self-Contained Example (`prompt_prism/cli/cmd_agent.py`, `examples/agent_skill_audit/`):** Registered `prism agent {init, plan, screen, confirm, verify-promotion, import, export-skills-eval}` with machine-readable JSON on `stdout`, human logs on `stderr`, offline zero-LLM `git show` base-closure verification in `verify-promotion`, and an end-to-end `warehouse-query` `SKILL.md` example fixture.
- **Native Structured Multi-Turn `messages[]`, `tools[]` & Token-Usage Accounting**:
  - Extended `PromptComposer.compose_messages()` and `PromptTemplate` to preserve structured multi-turn `messages[]` (including consecutive/parallel `role="tool"` turns with `tool_call_id` and assistant `tool_calls` without merging) and pass OpenAI-compatible `tools[]` JSON schemas without Jinja interpolation.
  - Extended `LLMResponse` (`prompt_prism/core/llm.py`) with backward-compatible `tool_calls`, `token_usage`, and `returned_model_version` fields synchronized with `metadata`.
  - Updated `LiteLLMClient` (`prompt_prism/runner/client.py`) and `agent/runner.py` to accept `tools` and `tool_choice`, normalize parallel OpenAI/Anthropic/Gemini `tool_calls`, extract prompt/completion/total/cache-read/cache-creation token usage, capture `returned_model_version` and HTTP `status_code`, inject Google's documented `skip_thought_signature_validator` placeholder non-mutatingly for unsigned multi-turn Gemini 3.x `assistant.tool_calls`, support `temperature=None` with automatic 1-shot `drop_params=True` retry on `UnsupportedParamsError`, and include verified Gemini 3.x token pricing.
  - Updated `ResponseCache` (`prompt_prism/runner/cache.py`) to include `tools` and `tool_choice` in canonical cache keys and round-trip structured response fields losslessly; exposed token-usage columns in `ExperimentResults.to_dataframe()`.
- **Structured `Evaluator` & 4 Deterministic Agent Metrics (`prompt_prism/evaluation/`)**:
  - Updated `Evaluator` to pass structured `LLMResponse` objects to structured-aware metrics while remaining 100% backward-compatible with string-based metrics.
  - Added and lazily exported `ToolSelectionMatch`, `ToolArgsSchemaValid`, `ForbiddenToolGuard`, and `SkillTriggered` (all zero-LLM, deterministic).
- **Fail-Closed SQLite Cache Option (`SQLiteKVCache` / `ResponseCache`)**:
  - Added opt-in `raise_on_error: bool = False` to `SQLiteKVCache` and `ResponseCache` so read-only or corrupt SQLite databases raise `sqlite3.Error` instead of silently returning `None` (default `False` preserves v2.1 warning behavior).
- **Portable Coding-Agent Plugin, PyPI Trusted Publishing & Documentation Overhaul**:
  - Added portable coding-agent plugin packaging (`skills/prompt-prism/SKILL.md`, `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`) encoding the `<= 4 KB` Context Firewall and non-mutation rules for Claude Code, Codex, and Antigravity.
  - Added `.github/workflows/publish.yml` for automated sdist/wheel building, `twine check --strict`, isolated core-wheel smoke testing, release-tag version parity verification, and OIDC PyPI / TestPyPI publishing.
  - Added reproducible 3-suite live open-source agent context-rot benchmarks under `benchmarks/real_agent_audit/` covering `SKILL.md` (`anthropics/skills`, `obra/superpowers`), `AGENTS.md`/`CLAUDE.md` (`dbt-labs/dbt-core`, `anthropics/claude-cookbooks`), and 16 official MCP tools (`@modelcontextprotocol/servers`) across Gemini 3.1 / 3.5 / 3.8 (`15` live runs: `11/15` promoted + `4/15` fail-closed blocked — `2` `SAFETY_REGRESSION`, `1` `VERTEX_CONFLICT`, `1` `QUALITY_REGRESSION` catching `webapp_testing @ gemini-3.5-flash-lite` at `-5.80 pp`, 95% CI `[-11.47, -0.12]`; `8,896` live calls, `$7.91` suite spend / `$7.92` total), complete with sanitized replay caches, consolidated `REPORT.md`, 2-arm `export-skills-eval` bundles, and `< 15s` zero-API-key offline verification (`verify_all.py`).
  - Rewrote `README.md` with an agent-first Context-Rot hero showcasing the verified live 3-suite Gemini open-source results, a verbatim `dbt-labs/dbt-core` `AGENTS.md` `candidate.patch` diff, and 3-command quickstart within the first ~80 lines, relocating classic single-turn `banking77`/DSPy benchmarks and deep DOE/CLI methodology into `docs/banking77_benchmark.md` and `docs/methodology.md`.

### Fixed
- **Fail-Closed Holdout Negative-CI Guard (`prompt_prism/agent/stats.py`, `prompt_prism/agent/errors.py`, `prompt_prism/agent/models.py`, `prompt_prism/cli/cmd_agent.py`):** Added `ErrorCode.QUALITY_REGRESSION` (mapped to `ExitCode.GATE_FAIL` / `2`) and hardened `evaluate_confirmation()`, `VerdictV1.meets_min_tier()`, and offline `prism agent verify-promotion` to fail closed whenever `quality_ci95[1] < 0.0` (strictly negative 95% holdout confidence interval even inside `equivalence_margin`, including tampered `verdict.json` payloads claiming `promotable=True`), while still permitting zero-crossing CIs (`ci_low <= 0 <= ci_high`) within margin.
- **Fail-Closed Certificate Drop-Downgrade Guard (`prompt_prism/core/models.py`):** Hardened `PromptStabilityCertificate.validate_request()` and `is_passing_within_envelope` so genuine observed perturbation drops (`d_stability_estimate >= effective_epsilon`) hard-fail and never downgrade to `confirmation-validated` even when `has_confirmation_validation=True`, and rejected forged `PASS` certificates where `d_stability_estimate >= epsilon_stability`.
- **Cross-Arm Model Version Drift Detection (`prompt_prism/agent/stats.py`):** Verified `returned_model_version` consistency across both incumbent and candidate confirmation cells in `evaluate_confirmation()`.
- **MCP Tool Locklist Validation (`prompt_prism/agent/workspace.py`):** Stored decoded MCP immutable spans and validated parsed JSON tool descriptions against silent schema mutations.

### Changed
- Bumped package version to `2.2.0` in `pyproject.toml` and `prompt_prism/_version.py`, updated package keywords/description for agent context-rot auditing, and added `ToolSelectionMatch`, `ToolArgsSchemaValid`, `ForbiddenToolGuard`, and `SkillTriggered` to lazy top-level exports in `prompt_prism/__init__.py`.

---

## [2.1.0] - 2026-12-01

### Added
- **Frozen Scored Test Set Generation & Review (`prompt_prism/testgen/`, `prism tests`)**:
  - `TestCase`, `TestSetManifest`, `TestSet`, and `TestSetGenerator` with clause-role separation (`conditional_rule` vs. `global_scaffold`), deterministic checks first with `(reference_pass, reference_fail)` sanity filtering and near-duplicate deduplication, independent blind coverage tagging (`require_tag_agreement=True`, fail-closed on unverified `tagger_agrees=None` and disagreed `tagger_agrees=False`), `(intended_factor, tagger_agrees)`-stratified `discovery`/`confirmation` splitting, atomic `TestSet.save()` (`fsync` + `os.replace`), canonical-JSON SHA-256 freezing (stable across minor schema defaults via `exclude_defaults=True`), `TestSet.split_sha256()`, and `TestSet.to_coverage_spec()`.
  - Strict Pydantic YAML/JSON loaders (`ConfigDict(extra="forbid")`) for `factors.yaml`, `template.yaml`, and seed files (`.jsonl`/`.json`/`.yaml`/`.csv`).
  - CSV review export/import (`prism tests review export`/`import`) with spreadsheet formula neutralization (prefixing leading `=`, `+`, `-`, `@`, `\t`, `\r` with `'`), preserving manual `targets_factors` on untouched rows, plus `prism tests stats`, `prism tests freeze`, and `prism tests generate --temperature` / `--refresh-confirmation`.
- **Declarative `CheckSuiteMetric` (`prompt_prism/evaluation/check_suite.py`, `prompt_prism/evaluation/checks.py`)**:
  - Evaluates per-item `exact`, `regex`, `contains`, `not_contains`, and `json_schema` checks locally, plus hardened `llm_judge` checks backed by `judge_client` (role-separated `system`/`user` messages, escaped XML delimiters, polarity anchors, `call_with_retry()`) or DeepEval `GEval` (with `EXPECTED_OUTPUT` parity when `target` is present and prompt-isolated `__test_inputs__`).
  - `CheckSpec(kind="custom")` dynamic import path removed; use `CustomMetric(fn)` explicitly in Python code for custom scoring functions.
- **Coverage-Aware 7-Verdict Pruning Gate (`schema_version="2.1.0"`, `prompt_prism/analysis/diagnostics.py`)**:
  - Evaluates baseline traffic (`F`) and targeted covered subsets (`T`, `min_targeted_items=20`, default `targeted_margin = max(2 * equivalence_margin, 0.08)`) across 7 verdicts: `KEEP`, `KEEP_TARGETED`, `REMOVE_HARMFUL`, `CONFLICT_REVIEW`, `UNTESTED`, `SAFE_TO_PRUNE`, and `INCONCLUSIVE_NEED_MORE_ITEMS`.
  - Added leaf `CoverageSpec` contract (`prompt_prism/core/schema.py`), `factor_name` on `CalibratedFactorDiagnostic`, dynamic `(1-alpha)%` CI column headers and `q (T)` column in `CalibratedAttributionAudit.to_markdown()`, and scale-relative sign-flip tie tolerance.
- **Perturbation-Resilient Chat Templating & Demo Factors (`prompt_prism/template/composer.py`, `prompt_prism/core/factors.py`)**:
  - Added `PromptTemplate.structured_chat`, explicit `PromptTemplate.mode` (`"auto" | "text" | "chat"`), `Factor.demo`, and `FactorSet.from_candidate_demos` (XML/brackets/plain field framing and alternating `user`/`assistant` multi-turn composition in `PromptComposer.compose_messages()`).
- **Stability-Aware Clause Attribution (`env_col` / `ref_env`)**:
  - `ExperimentRunner` forwards `env_id`, `group_id`, `kind`, and `split` from dataset items into `Trial.metadata`.
  - `run_calibrated_attribution_audit(..., env_col="env_id", ref_env="ref")` isolates clean contrasts on `ref_env`, aggregates perturbation drops per environment first (respecting `baseline_sample_ids`), tags factors `STABILIZING` / `FRAGILE` / `NEUTRAL` via BH FDR, shields `STABILIZING` clauses from `SAFE_TO_PRUNE` (routing clean-harmful or targeted-harmful `STABILIZING` clauses to `CONFLICT_REVIEW`), and emits exploratory warnings when a single-environment adverse drop is masked by the cross-environment mean.
- **Fail-Closed Stability Certification Upgrades (`prompt_prism/analysis/selection.py`, `prompt_prism/core/models.py`, `prism certify`, `prism verify-cert`)**:
  - Bound `prompt_sha256`, `maximize` (`--minimize`), `alpha`, and `n_items` into `OperatingEnvelopeSpec` (`schema_version="1.1.0"`) and `PromptStabilityCertificate`; added `--max-epsilon` and `--prompt-sha256` to `prism verify-cert`, strict 1:1 `sample_id` bijection and non-null `version_col` validation to `prism certify`, and `algorithm_version="promptprism_cert_v2.1.0"`.
  - Upgraded `evaluate_simultaneous_perturbation_certificate()` to paired cluster studentized bootstrap-$t$ pivotal inference with `worst_env_id`, `per_env_drops`, `per_env_se`, `repeat_noise_se`, `recommended_min_n`, and precision-vs-exceeding-epsilon `diagnostic_note`.
- **Workflow Bridges, Direct Audit Wiring & Typing**:
  - Added `Experiment.build_prompt_template(audit)` (non-mutating deep copy clearing `factor_id` and expanding multi-turn demos), `Experiment.suggest_confirmation_design(audit)`, `ExperimentResults.to_csv()`, `prompt_prism/py.typed` (PEP 561), and direct `CalibratedAttributionAudit` support in `visualization/plots.py` using lazy object-oriented Matplotlib (`Figure`/`FigureCanvasAgg`).

### Fixed
- **Zero-Variance Statistical Collapse:** Replaced anti-conservative `p = 0.0` auto-passes under `se <= 1e-12` in TOST, targeted non-inferiority, and simultaneous stability certification with exact Clopper-Pearson finite-sample bounds for bounded `[0, 1]` scores (`1 - alpha**(1/n)` and `1 - (alpha/E)**(1/n_g)`) and fail-closed `INCONCLUSIVE_NEED_MORE_ITEMS` / `INVALID/OUT_OF_ENVELOPE` behavior for unbounded metrics.
- **Fractional Factorial Odd-Length Generator Sign Inversion:** Fixed `FractionalFactorialGenerator.create()` parity math so all 27 catalog designs (including the 14 odd-length generator plans) produce positive defining relations under `z = 2x - 1`; fixed `recommend_design()` `max_runs`/`min_resolution` bounds, Plackett-Burman over-capacity validation, and `AliasStructure`/`parse_generator` signed (`D=-ABC`) and multi-character factor ID support.
- **Security, Caching & Runtime Hardening:**
  - Sandboxed Jinja2 compilation via `ImmutableSandboxedEnvironment(StrictUndefined)` with `PromptSection.interpolate=False` default, eliminating SSTI RCE and broken `{var}` handling.
  - Unified `ResponseCache` and `JudgeCache` onto thread-safe WAL `SQLiteKVCache` with explicit lifecycle management, canonical JSON keys including `model_id`/`run.params`/`format`, `cache.set()` outside the retry loop, shared jittered `call_with_retry()`, and `LiteLLMClient(timeout=60.0)`.
  - Fixed falsy target coercion (`0`, `0.0`, `False`) across core metrics, DeepEval `>=4.2.0` runtime version guard, `deepeval_metric("g_eval")` `criteria` XOR `evaluation_steps` validation, `__prompt__` leakage into `LLMTestCase.input`, and removed implicit CWD `sys.path` injection from CLI client loading.
  - Resolved all 3 package-level dependency cycles and restored `prompt_prism.core` export symmetry.

### Changed
- **Legacy v1.x Isolation & Lean Packaging (`pyproject.toml`):**
  - Bumped version to `2.1.0` (derived via `importlib.metadata` in `prompt_prism/_version.py`), raised Python 3.11+ core dependency floors, moved `statsmodels>=0.14.0` to the optional `[legacy]` extra, trimmed `[cloud]` to `litellm>=1.0.0`, added `[research]` extra, removed `tabulate` and redundant `requirements.txt`.
  - Deprecated v1.x pooled-RCBD ANOVA (`ANOVAEngine`, `EffectAnalyzer`, `OptimalPromptFinder`, `AnalysisReport`, `exp.analyze()`, `exp.get_optimal_prompt_template()`, `prism analyze`) and `ExperimentalTwoStageSelector` / `PromptSelectionReport` / `exp.selection_report()` (scheduled for removal in v3.0.0).
  - Trimmed root `prompt_prism.__all__` and routed all top-level exports through PEP 562 lazy `__getattr__`; eliminated import-time `matplotlib.use("Agg")`.
- **Modular Lazy CLI (`prompt_prism/cli/`):**
  - Split monolithic `cli/main.py` into lazy-imported subcommand modules (`common`, `client_loader`, `cmd_design`, `cmd_diagnose`, `cmd_certify`, `cmd_tests`, `cmd_metrics`) so `prism --version` and `prism verify-cert` load zero scientific/plotting libraries (`pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`).
  - Removed bespoke Markdown checkbox review (`--format md`) in favor of CSV-only review; standardized errors to `stderr` and exit code `2` on missing subcommands.

---

## [2.0.0] - 2026-11-20

### Added
- **Calibrated Attribution, Noise-Floor & TOST Prompt Pruning (`prompt_prism/analysis/diagnostics.py`, `Experiment.diagnose`, `prism diagnose`)**:
  - Contrast-specific item-clustered `t`-tests with Benjamini–Hochberg FDR (`df = N - 1`, conservative zero-variance guard) and optional 2,000-draw Rademacher sign-flip randomization for small item counts (`N < 100`).
  - Main-effect item-sampling noise-floor decomposition (`rms_observed`, `rms_item_noise`, `rms_signal_corrected`, `noise_variance_share_pct`).
  - Paired Two One-Sided Tests (TOST) pruning verdicts (`KEEP`, `REMOVE_HARMFUL`, `SAFE_TO_PRUNE`, `INCONCLUSIVE_NEED_MORE_ITEMS`) with automatic/custom token-savings estimation.
- **Explicit Evidence Tiers & Fail-Closed Envelope Stability Certificates (`prompt_prism/core/models.py`, `prompt_prism/analysis/selection.py`, `Experiment.selection_report`, `prism certify`, `prism verify-cert`)**:
  - Public reports explicitly separate `predicted`, `confirmation-validated`, and `stability-certified` states.
  - `OperatingEnvelopeSpec` and `PromptStabilityCertificate` hash pinned task, model, model-version, dataset, parser, decoding, algorithm, and perturbation boundaries and fail closed (exit code `1` in `prism verify-cert`) whenever any declared boundary differs.
  - `ExperimentalTwoStageSelector` and `Experiment.experimental_select_two_stage` require explicit `experimental_opt_in=True` because the preregistered Real-v4 prospective study failed both superiority promotion gates (neither the balanced-random nor Bayesian-optimization peak-accuracy comparison crossed the superiority threshold).
- **Prospective Real-v4 Study (`research/real_v4/`)**:
  - Completed 501,300-call cryptographically phase-locked prospective study across 6 single-turn tasks and 3 model families (`gemini-2.5-flash`, `Mistral-7B-Instruct-v0.3-4bit`, `Qwen3-8B-4bit`).
- **CLI v2.0 (`prompt-prism` / `prism`) & Agent Skill (`.agents/skills/prompt_prism/SKILL.md`)**:
  - Added `--version`, `diagnose`, `certify`, `verify-cert`, and `--strategy` / `--include-interactions` flags on `analyze` with explicit `predicted` evidence-tier notice.
  - Realigned package positioning, README, and Agent Skill around Prompt Diagnostics, Safe Clause Pruning, Calibrated Attribution, and CI/CD Release Gating.

### Changed
- Bumped package version in `pyproject.toml` and `prompt_prism/__init__.py` to `2.0.0`.
- Re-positioned pooled fixed-block RCBD ANOVA as exploratory only (citing the 18.4% global BH empirical-null FDR finding); contrast-specific item-clustered `t`-tests became the primary v2.0 diagnostic inference method.

---

## [1.2.0] - 2026-11-06

### Added
- **Multi-Model Hugging Face Factorial Benchmark Study (`paper_hf/` & `research/hf_multi_prompt/`)**:
  - Large-scale evaluation across **1,033 complete factorial cubes** ($7{,}006{,}016$ cell–item evaluations) combining `PromptEval/PromptEval_MMLU_full` ($855$ $2^5=32$ cubes across 15 LLMs and 57 MMLU subjects) and the `SLAB-NLP` multi-prompt benchmark suite ($178$ $2^4=16$ cubes across `BBH` and `LMentry`).
  - Standalone manuscript (`paper_hf/main.tex`, `paper_hf/main.pdf`), publication figures (`paper_hf/figures/`), LaTeX tables (`paper_hf/tables/`), and reproducible runner (`research/hf_multi_prompt/run_experiments.py`).
- **Epistasis-Aware & Screen-Anchored Prompt Selection (`OptimalPromptFinder`)**:
  - Added `strategy` support (`"additive"`, `"screen_best"`, `"interaction_2fi"`, and `"auto"`) to `OptimalPromptFinder.find_optimal_prompt`, `AnalysisReport.generate`, and `Experiment.analyze` to resolve the Sign-Composition Paradox when prompt factors interact epistatically.
  - `ANOVAEngine.run_anova` now records observed cell means (`cell_means`) and grand mean in `ANOVAResult.metadata`.
  - Fixed marginal main-effect extraction in `EffectAnalyzer.compute_main_effects` when interaction terms (`include_interactions=True`) are included in Patsy treatment-coded OLS models.

---

## [1.1.0] - 2026-09-26

### Added
- **Scientific Validation Package & Empirical Suite**:
  - Full implementation of preregistered empirical protocol (`research/protocol/`) covering Study A (Monte Carlo simulations across 8 regimes), Study B (7,680 confirmatory evaluations across 3 tasks), Study C (prospective holdout validation), and Study D (judge validation against blinded human ratings).
  - Synthetic Data Generating Process (`research/simulation/dgp.py`) with continuous, bounded, and binary outcome generators, repeated-measures item variance, interaction density, and judge noise.
  - Monte Carlo simulation engine and calibration reporting (`research/simulation/run.py`, `summarize_simulation.py`).
  - Content-addressed execution runner and manifest tracking (`research/experiments/manifest.py`, `run.py`).
  - Two-One-Sided-Tests (TOST) equivalence testing against Smallest Effect Size of Interest (SESOI $\delta \in \{0.020, 0.025, 0.030\}$).
  - Human vs. LLM judge agreement validation (`research/analysis/judge_validation.py`) reporting Spearman $\rho$, Pearson $r$, Bland-Altman limits of agreement, and systematic bias.
  - Reproducibility pipeline script (`research/reproduce.py`) executing complete offline verification in $\sim 6$ seconds with zero paid API calls.
  - Research artifact manifest (`research/artifact_manifest.json`) cataloging cryptographic SHA-256 digests and file sizes for all research artifacts.
- **Preprint Manuscript & Documentation**:
  - Scientific paper (*"Factorial Prompt Engineering: Testing Fractional Designs for Efficient and Interpretable Prompt Optimization"*) in `paper/main.tex` with verified `paper/references.bib`, `paper/tables/results.tex`, and publication figures in `paper/figures/`.
  - Independent statistical review (`docs/research/statistical-review.md`) and fresh-context adversarial review (`docs/research/adversarial-review.md`).
  - Venue submission checklist (`paper/venue_checklist.md`).
  - Diagnostic failure mode reports on aliased collisions and antagonistic cliff regimes (`docs/research/failure-mode-report.md`, `calibration-remediation.md`).

---

## [1.0.0] - 2026-09-01

### Added
- **Fractional Factorial Catalog**:
  - 27 standard Box-Hunter / Montgomery orthogonal $2^{k-p}$ experimental designs from $2^{3-1}_{\text{III}}$ (4 runs) up to $2^{15-11}_{\text{III}}$ (16 runs).
  - Plackett-Burman screening designs for $k \le 23$ factors in $N \in \{8, 12, 16, 20, 24\}$ runs.
  - Automatic defining relation resolution ($\text{Res III}, \text{IV}, \text{V}, \text{VI}, \text{VII}, \text{VIII}$) and alias matrix calculation.
- **Statistical ANOVA & RCBD Engine**:
  - Randomized Complete Block Design (RCBD) blocking on `sample_id` to reduce between-item variance.
  - Main effects and 2-factor interaction calculation ($\Delta = \bar{Y}_+ - \bar{Y}_-$).
  - OLS regression with Type I & Type II Sums of Squares, $F$-statistic, and $p$-values.
  - Effect size measures: Partial $\eta^2$, $\omega^2$, and Cohen's $d$.
  - Multiple hypothesis testing adjustments (Bonferroni and Benjamini-Hochberg FDR).
- **Prompt Composition & Modular Template Engine**:
  - Modular section composer with conditional toggling and ordering.
  - Jinja2 and Python string template support.
  - Multi-turn chat message generation.
- **Universal LLM Adapter & Execution Engine**:
  - Direct integration with any Python callable (`fn(prompt) -> str`).
  - Multi-threaded trial runner with retry backoff.
  - In-memory and persistent SQLite response caching (`ResponseCache`).
- **Evaluation & DeepEval LLM-as-a-Judge**:
  - Deterministic metrics: `ExactMatch`, `F1Score`, `JSONValidation`, `KeyValuesExtractionOverlap`, `LevenshteinSimilarity`, `RegexMatch`, and custom metric functions.
  - DeepEval LLM judge metrics (`AnswerRelevancy`, `Faithfulness`, `Hallucination`, `Toxicity`, `Bias`, `ContextualPrecision`, `ContextualRecall`, `Summarization`, `GEval`, `JSONCorrectness`) with `JudgeCache`.
- **Optimal Prompt Finder & Recommendations**:
  - Automated classification of factors into Positive Boosters, Harmful Drops, and Neutral Token-Bloat.
  - Statistically optimal prompt generation.
- **Visualization & Reporting**:
  - Main effects plots, Pareto charts of standardized effects, and interaction matrix plots.
  - ASCII terminal charts for CLI and headless environments.
  - Markdown and HTML report exporters.
- **CLI & Agent Skill**:
  - `prompt-prism` (and `prism`) command-line interface with `list-designs`, `design`, `analyze`, `list-metrics`, and `alias`.
  - Built-in Antigravity Agent Skill (`.agents/skills/prompt_prism/SKILL.md`) for automated prompt self-healing loops.
