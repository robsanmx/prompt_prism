# Changelog

All notable changes to **PromptPrism** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
