# Migrating from PromptPrism v2.x to v3.0.0

PromptPrism v3.0.0 retires the deprecated Gen-1 pooled fixed-block RCBD ANOVA and reporting stack (which emitted `DeprecationWarning` since v2.1.0 and required the optional `prompt-prism[legacy]` / `statsmodels` dependency), consolidating PromptPrism onto a single calibrated statistical engine shared across **Single-Turn Prompt Diagnostics (`Experiment`)** and **Agent Context-Rot Audits (`AgentAudit` / `prompt-prism agent`)**.

> **Why Gen-1 pooled-RCBD ANOVA was retired:** Across 1,033 multi-prompt factorial cubes (7,006,016 outcomes), pooled fixed-block RCBD ANOVA underestimated contrast variance on high-variance formatting clauses and inflated global Benjamini-Hochberg FDR to `18.4%`. Contrast-specific item-clustered `t`-tests with Rademacher sign-flip randomization (`Experiment.diagnose()`) achieve calibrated `4.0%–5.1%` FDR at `N >= 100`, paired with exact finite-sample Gaffke (2005) / Vlassis–Thomas (2026) bounded-mean TOST equivalence and targeted non-inferiority pruning gates.

---

## 1. Removed v1 / `[legacy]` APIs and Direct Replacements

| Removed in v3.0.0 | Replacement | Notes |
| :--- | :--- | :--- |
| `Experiment.analyze()` | `Experiment.diagnose()` | Returns `CalibratedAttributionAudit` (item-clustered `t`-tests, BH FDR, noise floor, Gaffke TOST + targeted NI, 7-verdict pruning gate). |
| `prompt-prism analyze` / `prism analyze` | `prompt-prism diagnose` / `prism diagnose` | Supports `--data`, `--target`, `--tests`, `--prune-margin`, `--output-report`, `--json-out`, and `--minimize`. |
| `Experiment.get_optimal_prompt_template()` | `Experiment.build_prompt_template(audit)` | Returns a deep-copied static `PromptTemplate` without mutating `exp.template`. |
| `Experiment.selection_report()` / `build_selection_report_from_recommendation()` / `PromptSelectionReport` | `Experiment.diagnose()` + `evaluate_simultaneous_perturbation_certificate()` | Validate certificates directly via `cert.validate_request(envelope, has_confirmation_validation=True, require_prompt_digest=True)`. |
| `Experiment.experimental_select_two_stage()` / `ExperimentalTwoStageSelector` / `PROMOTED_TO_DEFAULT_PUBLIC_API` / `REAL_V4_REGISTERED_VERDICT` | `Experiment.diagnose()` + untouched confirmation split + `evaluate_simultaneous_perturbation_certificate()` | For agent surfaces (`SKILL.md`, `CLAUDE.md`/`AGENTS.md`, MCP `tools.json`), use `AgentAudit` or `prompt-prism agent {init,plan,screen,confirm,verify-promotion}`. |
| `prompt_prism.reporting.AnalysisReport` | `audit.to_markdown()` and `audit.model_dump_json(indent=2)` | `CalibratedAttributionAudit` directly serializes human-readable Markdown and machine-readable JSON. |
| `prompt_prism.analysis.anova` (`ANOVAEngine`, `ANOVAResult`, `ANOVARow`) | `prompt_prism.analysis.diagnostics` (`run_calibrated_attribution_audit`, `CalibratedAttributionAudit`) | Paper-1 archival scripts under `research/` use `research._legacy.{anova,optimizer}` with `prompt-prism[research]`. |
| `prompt_prism.analysis.effects` (`EffectAnalyzer`, `FactorEffect`, `InteractionEffect`) | `CalibratedFactorDiagnostic` (`audit.factors`) | Each factor exposes `effect_delta`, `se_item_clustered`, `t_statistic`, `q_value_bh`, `tost_p_value`, `pruning_verdict`, and `stability_verdict`. |
| `prompt_prism.analysis.optimizer` (`OptimalPromptFinder`, `OptimalPromptRecommendation`) | `Experiment.build_prompt_template(audit)` & `Experiment.suggest_confirmation_design(audit)` | Eliminates additive sign-composition extrapolation without equivalence testing. |
| `plot_interaction_effects()` & `ANOVAResult` inputs to visualization helpers | `plot_main_effects(audit)`, `plot_pareto_effects(audit)`, `generate_ascii_pareto(audit)` | All visualization functions now take `CalibratedAttributionAudit` directly. |
| `Experiment.suggest_confirmation_design(report=...)` & `exp.last_report` | `Experiment.suggest_confirmation_design(audit=...)` & `exp.last_audit` | Selects surviving non-pruned factors in deterministic `self.factors` order. |
| `MockLLM(factor_effects=..., base_quality=..., noise_std=...)` | `MockLLM(default_response=..., response_generator=..., latency_ms=..., model_id=...)` | Removed unused legacy constructor kwargs; use `response_generator` for deterministic synthetic responses. |
| `prompt_prism.testgen.loaders.{load_client_from_spec,resolve_cli_client}` | `prompt_prism.runner.loader.{load_client_from_spec,resolve_cli_client}` | Canonical client loader lives in `prompt_prism.runner.loader` (and `prompt_prism.cli.client_loader`). |
| `pip install "prompt-prism[legacy]"` | Removed (`statsmodels` no longer required by `prompt_prism`) | `statsmodels>=0.14.0,<1` is kept only in `prompt-prism[research]` for archival Paper-1 replay scripts. |
| `.agents/skills/prompt_prism/SKILL.md` | `skills/prompt-prism/SKILL.md` & `.agents/skills/prompt-prism/SKILL.md` | Unified canonical hyphenated skill path (classic single-turn docs live in `references/classic_single_turn.md`). |
| `docs/medium_article_*.md` & `examples/napkin_math_demo.py` | Moved to `docs/archive/v1/` | Historical v1.x reference material only; see [`docs/methodology.md`](methodology.md) and [`examples/v2_1_clause_attribution_and_pruning.py`](../examples/v2_1_clause_attribution_and_pruning.py) for current guides. |

---

## 2. Quick Migration Examples

### Python: `Experiment.analyze()` -> `Experiment.diagnose()`

**Before (v2.x legacy):**
```python
report = exp.analyze(target_metric="exact_match")
print(report.to_markdown())
optimal_template = exp.get_optimal_prompt_template(report)
```

**After (v3.0.0):**
```python
audit = exp.diagnose(
    target_metric="exact_match",
    alpha=0.05,
    equivalence_margin=0.02,
    n_sign_flip=2000,
)
print(audit.to_markdown())
pruned_template = exp.build_prompt_template(audit)
```

### CLI: `prism analyze` -> `prism diagnose`

**Before (v2.x legacy):**
```bash
prompt-prism analyze --data screen_results.csv --target exact_match --output-report report.md
```

**After (v3.0.0):**
```bash
prompt-prism diagnose \
  --data screen_results.csv \
  --target exact_match \
  --prune-margin 0.02 \
  --output-report diagnostic_audit.md \
  --json-out diagnostic_audit.json
```

### Client Loader Imports

**Before (v2.x deprecated shim):**
```python
from prompt_prism.testgen.loaders import load_client_from_spec, resolve_cli_client
```

**After (v3.0.0):**
```python
from prompt_prism.runner.loader import load_client_from_spec, resolve_cli_client
```

---

## 3. Fail-Closed Statistical & Budget Defaults (Breaking in v3.0.0)

v3.0.0 flips six previously permissive defaults to fail closed (each was previewed with deprecation warnings in v2.3.0):

| Parameter / Behavior | v2.x Default | **v3.0.0 Default** | How to Opt Out / Migrate |
| :--- | :--- | :--- | :--- |
| `bounded_unit_interval` (`run_calibrated_attribution_audit`, `evaluate_simultaneous_perturbation_certificate`, `diagnose`, `certify`) | `None` (auto-inferred from observed `[0, 1]` sample range) | **`False`** (explicit opt-in; `Experiment.diagnose()` reads `Metric.bounded_unit_interval` on built-in metrics and defaults custom metrics to `False`) | Pass `bounded_unit_interval=True` in Python, set `bounded_unit_interval = True` on custom `Metric` subclasses, or pass `--bounded-unit-interval` to `prompt-prism diagnose` / `certify`. |
| `overlap_policy` (`run_calibrated_attribution_audit`, `Experiment.diagnose`, `diagnose`) | `"warn"` | **`"error"`** (raises `ValueError` whenever baseline `F` and targeted `T` sample sets overlap) | Provide disjoint `baseline_sample_ids`, pass `overlap_policy="exclude_targeted"` / `--overlap-policy exclude_targeted`, or pass `--overlap-policy warn`. |
| `strict_orthogonality` (`run_calibrated_attribution_audit`, `Experiment.diagnose`) | `False` | **`True`** (rejects non-orthogonal design matrices with off-diagonal Gram correlation) | Pass `strict_orthogonality=False` explicitly for observational or imbalanced post-hoc grids. |
| `max_cumulative_pruning_loss` (`run_calibrated_attribution_audit`, `Experiment.diagnose`) | `None` (unbounded) | **`"auto"`** (resolves to `equivalence_margin`, enforcing joint greedy cumulative pruning loss protection) | Pass `max_cumulative_pruning_loss=None` to disable cumulative pruning budget capping, or pass an explicit float ceiling. |
| `f_helps` / `t_helps` + `FRAGILE` stability verdict | Warning only (`KEEP` / `KEEP_TARGETED`) | **`CONFLICT_REVIEW`** (symmetric with `f_hurts` + `STABILIZING`) | Inspect `audit.factors[*].stability_drop_delta` and `audit.warnings`; clauses that help clean accuracy but degrade under perturbation are held for manual review. |
| `CampaignSpecV1.budget_bound` | `"mid"` | **`"high"`** (conservative upper-bound USD pre-flight spend gating) | Set `budget_bound: "mid"` in `campaign.yaml` or `CampaignSpecV1(..., budget_bound="mid")` if mid-estimate gating is desired. |
| `CampaignSpecV1.allow_uncovered_pruning` | `True` (implicit) | **`False`** (uncovered campaigns downgrade `SAFE_TO_PRUNE` -> `UNTESTED`) | Add targeted `surface_tags` / `target_tags` coverage, or pass `--allow-uncovered-pruning` to `prompt-prism agent init` (or `allow_uncovered_pruning=True` in Python) for incumbent-fidelity bloat pruning. |

---

## 4. Unified 7-Verdict Taxonomy & `schema_version = "3.0.0"`

Classic single-turn diagnostics (`PRUNING_VERDICTS`) and agent context-rot screening (`FactorDecision`) now share a single canonical enum: `prompt_prism.core.verdicts.PruningVerdict` (re-exported from `prompt_prism`, `prompt_prism.core`, `prompt_prism.analysis`, and aliased as `prompt_prism.agent.FactorDecision is PruningVerdict`).

| Verdict (`PruningVerdict`) | Action | Meaning Across Classic & Agent Audits |
| :--- | :--- | :--- |
| `KEEP` | Keep (`1`) | Statistically helpful on baseline (`F`) or clean-neutral & `STABILIZING` under perturbations. |
| `KEEP_TARGETED` | Keep (`1`) | Baseline neutral, but statistically helpful on targeted (`T`) checkpoints (`n_T >= min_targeted_items`). |
| `REMOVE_HARMFUL` | Prune (`0`) | Statistically harmful on baseline (with passing targeted NI & non-`STABILIZING`) or harmful on targeted checkpoints. |
| `SAFE_TO_PRUNE` | Prune (`0`) | Baseline TOST equivalent within `equivalence_margin`, passing targeted NI (when covered), not `STABILIZING`, and within cumulative pruning budget. |
| `UNTESTED` | Keep (`1`) | Zero targeted checkpoints exercise the clause (or campaign lacks coverage with `allow_uncovered_pruning=False`). |
| `CONFLICT_REVIEW` | Keep (`1`) | Conflicting baseline/targeted or clean/perturbation evidence (including `f_helps`/`t_helps` + `FRAGILE` and `f_hurts` + `STABILIZING`). |
| `INCONCLUSIVE` | Keep (`1`) | Neither statistically significant nor equivalent/non-inferior (replaces legacy `"INSUFFICIENT_EVIDENCE"` and `"INCONCLUSIVE_NEED_MORE_ITEMS"`). |

- **v1/v2 Reader Compatibility Shim:** Historical `v1` / `v2` JSON artifacts containing `"INSUFFICIENT_EVIDENCE"` or `"INCONCLUSIVE_NEED_MORE_ITEMS"` are automatically normalized to `PruningVerdict.INCONCLUSIVE` via `normalize_verdict()` and Pydantic field validators when loading `CalibratedAttributionAudit`, `RoundSummaryV1`, and `VerdictV1`.
- **Schema & Certification Versions:** Newly emitted `CalibratedAttributionAudit`, `RoundSummaryV1`, and `VerdictV1` objects stamp `schema_version = "3.0.0"`. Stability certification emits `CERTIFICATION_ALGORITHM_VERSION = "promptprism_cert_v3.0.0"`.

---

## 5. Unified CLI Exit Codes (`ExitCode`) & Universal `--json`

v3.0.0 eliminates legacy exit code `1` across every `prompt-prism` / `prism` subcommand (`list-designs`, `design`, `alias`, `list-metrics`, `diagnose`, `certify`, `verify-cert`, `tests *`, and `agent *`) and standardizes on `prompt_prism.core.exit_codes.ExitCode`:

| Exit Code | `ExitCode` Constant(s) | Meaning |
| :---: | :--- | :--- |
| `0` | `OK` | Command or CI promotion/certification gate passed. |
| `2` | `GATE_FAIL`, `INVALID_SCHEMA` | Statistical, safety, threshold (`verify-cert` `FAIL` / `--max-epsilon`), or schema/CLI argument failure. |
| `3` | `SPLIT_OR_DATA_ERROR` (`SPLIT_OR_HOLDOUT_ERROR`) | Data/file loading, pairing, split leakage, holdout lease exhaustion, or import error. |
| `4` | `INTEGRITY_OR_DRIFT` (`INTEGRITY_OR_DRIFT_ERROR`) | Envelope, digest/SHA-256, locklist, missing `campaign.yaml`/span, git base-ref, or model-version drift mismatch. |
| `5` | `BUDGET_OR_POWER` (`BUDGET_OR_POWER_BLOCKED`, `COST_OR_POWER_ERROR`) | Cumulative spend cap exceeded (`COST_LIMIT_EXCEEDED`) or insufficient statistical power. |
| `6` | `PROVIDER_OR_RUNTIME_ERROR` (`PROVIDER_OR_CACHE_ERROR`) | LLM provider/optional-extra import failure, SQLite cache error, OS I/O error, or runtime error. |

- **Universal `--json` Output:** All classic and testgen subcommands (`list-designs`, `design`, `alias`, `list-metrics`, `diagnose`, `certify`, `verify-cert`, `tests generate|stats|freeze|review export|review import`) now accept `--json`, emitting strictly parseable JSON to `stdout` and routing diagnostic messages/errors to `stderr` (matching `prompt-prism agent *`).
