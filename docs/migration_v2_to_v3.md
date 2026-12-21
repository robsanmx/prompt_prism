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

## 3. Upcoming in v3.0.0 (Next Stages)

In addition to Gen-1 legacy retirement above, the full v3.0.0 release will finalize two additional breaking contract upgrades (previewed via warnings in v2.3.0):

1. **Fail-Closed Statistical & Budget Defaults:**
   - `bounded_unit_interval` will default to `False` (requiring explicit `bounded_unit_interval=True` or `Metric.bounded_unit_interval = True` instead of auto-inferring `[0, 1]` bounds from observed sample ranges).
   - `overlap_policy` in `run_calibrated_attribution_audit()` will default to `"error"` (requiring explicit `baseline_sample_ids` or `overlap_policy="exclude_targeted"` whenever `F` and `T` overlap).
   - `strict_orthogonality` will default to `True` (explicit `strict_orthogonality=False` required for non-orthogonal observational design matrices).
   - `max_cumulative_pruning_loss` will default to `equivalence_margin` (enforcing joint cumulative pruning budget protection automatically).
   - `SpendTracker` / pre-flight budget gating will default to `budget_bound="high"` (conservative upper cost bound).
   - `f_helps + FRAGILE` will escalate symmetrically to `CONFLICT_REVIEW`, and `CampaignSpecV1.allow_uncovered_pruning` will default to `False`.
2. **Unified 7-Verdict Taxonomy, Exit Codes, `--json`, and `schema_version = "3.0.0"`:**
   - Classic `PRUNING_VERDICTS` and agent `FactorDecision` will unify onto one 7-verdict vocabulary (`KEEP`, `KEEP_TARGETED`, `REMOVE_HARMFUL`, `SAFE_TO_PRUNE`, `UNTESTED`, `CONFLICT_REVIEW`, `INCONCLUSIVE`) with v1 reader compatibility and `schema_version = "3.0.0"`.
   - All CLI subcommands (`diagnose`, `certify`, `verify-cert`, `agent *`) will share one `ExitCode` contract (`0, 2, 3, 4, 5, 6`) and consistent `--json` stdout output.
