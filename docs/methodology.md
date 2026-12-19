# PromptPrism Statistical Methodology, Classic CLI & API Reference

> Looking for the **v2.2 Agent Context-Rot (`SKILL.md` / `CLAUDE.md` / `AGENTS.md` / MCP tools)** hero quickstart? See [`README.md`](../README.md).
> Looking for the single-turn `banking77` / DSPy `MIPROv2` / SQuAD 2.0 / GSM8K benchmark results? See [`docs/banking77_benchmark.md`](banking77_benchmark.md).

---

## Classic Python Quickstart: Diagnose, Prune, and Gate

```python
from pathlib import Path
from prompt_prism import (
    CallableLLM,
    ExactMatch,
    Experiment,
    F1Score,
    Factor,
    OperatingEnvelopeSpec,
    evaluate_simultaneous_perturbation_certificate,
)

# 1. Define binary (Level 0 vs. Level 1) modular prompt clauses
factors = [
    Factor.binary("specialist_persona", level_0_content="", level_1_content="You are an expert banking intent classifier."),
    Factor.binary("brief_reasoning", level_0_content="", level_1_content="Explain briefly before answering."),
    Factor.binary("few_shot_demos", level_0_content="", level_1_content="Example: 'lost my card' -> lost_or_stolen_card"),
    Factor.binary("strict_output_contract", level_0_content="Answer concisely.", level_1_content="Return only the exact snake_case label."),
    Factor.binary("grounding_guardrail", level_0_content="", level_1_content="Never invent unsupported labels."),
]

# 2. Build a balanced 16-run 2^(5-1) Resolution-V screen (omit `design` to auto-select via `recommend_design`)
# Note: supplying `system_prompt` sets `PromptTemplate.resolved_mode == "chat"`, passing
# `List[Dict[str, Any]]` messages to `client` (pass `PromptTemplate.from_factors(..., mode="text")` for raw `str`).
exp = Experiment.from_factors(
    factors=factors,
    design="2(5-1)V",
    system_prompt="Classify the customer banking request.",
    data_template="Query: {{ query }}",
    metrics=[ExactMatch(), F1Score()],
    target_metric="exact_match",
    title="Banking77 Clause Attribution & Pruning Audit",
)

# screen_dataset: list of dicts with template vars, `target`, and optional `id` (recommended N >= 100)
# Wrap plain callables with `CallableLLM(fn, model_id=...)` so `cache_db` isolates models.
client = CallableLLM(my_chat_llm_fn, model_id="gemini-2.5-flash")
results = exp.run(
    dataset=screen_dataset,
    client=client,
    max_workers=4,
    cache_db="prompt_cache.db",
)
# Export tabular screen results for CLI `prism diagnose` or downstream analysis
results.to_csv("screen_results.csv")

# 3. Attribute clauses (exp retains last_results internally; auto-estimates token deltas via chars/4)
audit = exp.diagnose(alpha=0.05, equivalence_margin=0.02, n_sign_flip=2000)
print(audit.to_markdown())

# Compile a deep-copied static pruned PromptTemplate (never mutates exp.template)
# Retains KEEP / KEEP_TARGETED / CONFLICT_REVIEW / UNTESTED / INCONCLUSIVE; prunes REMOVE_HARMFUL & SAFE_TO_PRUNE
pruned = exp.build_prompt_template(audit)

# 4. Evaluate `pruned` externally on untouched confirmation items and your perturbation transforms
# (`fmt_whitespace`, `word_paraphrase_1`, `temporal_wave_2`) in identical item order, then certify:
envelope = OperatingEnvelopeSpec(
    task_id="banking77_intent",
    model_id="gemini-2.5-flash",
    model_version="gemini-2.5-flash",
    dataset_partition_hash=confirmation_split_sha256,   # e.g. test_set.split_sha256("confirmation")
    parser_hash="sha256_exact_label_parser",            # SHA-256 of your output parser / metric version
    prompt_sha256=pruned.template_sha256(),             # Binds certificate to this exact pruned prompt
    perturbation_env_ids=["fmt_whitespace", "word_paraphrase_1", "temporal_wave_2"],
    decoding_config={"temperature": 0.0, "max_output_tokens": 512, "seed": 42},
)
cert = evaluate_simultaneous_perturbation_certificate(
    envelope=envelope,
    reference_scores=conf_ref_scores,                   # Sequence[float], aligned 1:1 with each env below
    perturbation_scores_by_env={
        "fmt_whitespace": ws_scores,
        "word_paraphrase_1": para_scores,
        "temporal_wave_2": wave2_scores,
    },
    epsilon_stability=0.02,
    n_bootstrap=2000,
)
print(cert.status, cert.d_stability_upper_95_sim, cert.diagnostic_note)

# Persist certificate JSON for offline CI gating via `prism verify-cert`
Path("stability_cert.json").write_text(cert.model_dump_json(indent=2) + "\n", encoding="utf-8")
```

*(See [`examples/`](../examples/) for runnable offline examples, including [`examples/v2_1_clause_attribution_and_pruning.py`](../examples/v2_1_clause_attribution_and_pruning.py).)*

---

## Input Schemas, Client Contracts & Prompt Assembly

### 1. Python `exp.run(dataset=...)` Schema

`dataset` accepts a `Sequence[dict]`, a `pandas.DataFrame`, or a `TestSet`. Each row dictionary contains:

- **Template variables:** Every `{{ var }}` referenced in `data_template`, `PromptTemplate.structured_chat(input_fields=...)`, or `master_template` (avoid keys in `RESERVED_TEST_CASE_KEYS`; see [Scope, Limitations & Security/Scalability Boundaries](#scope-limitations--securityscalability-boundaries)).
- **`target`** *(optional, configurable via `target_col="target"`)*: Ground-truth reference scored by `ExactMatch`, `F1Score`, `LevenshteinSimilarity`, `RegexMatch`, `CheckSuiteMetric`, or structured agent scorers (`ToolSelectionMatch`, `ToolArgsSchemaValid`, `ForbiddenToolGuard`, `SkillTriggered`). Falsy targets (`0`, `0.0`, `False`) are preserved verbatim.
- **`id`** *(optional, configurable via `id_col="id"`)*: Unique item identifier stored as `sample_id` in `ExperimentResults` (falls back to row index if omitted).
- **`targets_factors`** *(optional)*: List or `;`/`,`-separated string of factor IDs or names covered by this item for coverage-gated pruning.
- **Automatic metadata passthrough:** `env_id`, `group_id`, `kind`, and `split` keys are forwarded into `Trial.metadata` (so `exp.diagnose(env_col="env_id", ref_env="ref")` works directly after `exp.run()`).
- **Frozen `TestSet` splits:** `exp.run(test_set, ...)` evaluates `split="discovery"` by default (keeping `confirmation` untouched) and verifies frozen SHA-256 integrity. Pass `split="confirmation"` explicitly for held-out evaluation and call `test_set.split_sha256("confirmation")` for `OperatingEnvelopeSpec.dataset_partition_hash`.

Two `Experiment` constructors are supported: `Experiment.from_factors(factors, design=..., system_prompt=..., data_template=..., metrics=[...], target_metric=...)` builds a `PromptTemplate` automatically, whereas `Experiment(factors, template=..., design=..., evaluator=Evaluator([...]), target_metric=...)` takes an explicit `PromptTemplate` (such as `PromptTemplate.structured_chat`) and `Evaluator`. Run `prism list-metrics` to inspect exact `target_metric` column names (e.g., `exact_match`, `f1_score`, `check_suite`, `tool_selection_match`, `deepeval_faithfulness`).

### 2. LLM Client, Chat vs. Text Mode & Caching Contract

- **`LLMClient` protocol:** Subclass `prompt_prism.core.llm.LLMClient` and implement `generate(self, prompt: str | list[dict[str, Any]], **kwargs) -> LLMResponse` (setting `model_id: Optional[str]` for cache partitioning). Since v2.2.0, `LLMResponse` exposes structured `tool_calls`, `token_usage`, and `returned_model_version` fields alongside `content` and `metadata`.
- **`CallableLLM(fn, model_id=...)`:** Automatically wraps plain callables `fn(prompt, ...) -> str | LLMResponse`. Inspects `fn`'s signature once at initialization so extra `RunConfig.params` kwargs are forwarded only if accepted.
- **`LiteLLMClient(model="gemini/gemini-2.5-flash", temperature=0.0, timeout=60.0)`:** Built-in provider client (`from prompt_prism import LiteLLMClient`; requires `prompt-prism[cloud]`) backed by LiteLLM using standard provider API environment variables (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.). Supports OpenAI/Anthropic/Gemini `tools[]` & `tool_choice`, normalizes parallel `tool_calls`, extracts prompt/completion/cache token usage, and captures `returned_model_version`. Also powers CLI `--model`, `--tagger-model`, and `prism agent screen`/`confirm`.
- **Chat vs. Text rendering (`PromptTemplate.mode`):** `PromptTemplate.mode` defaults to `"auto"`. **Whenever `system_prompt` or any section `role` is set — including `Experiment.from_factors(..., system_prompt=...)` and `PromptTemplate.structured_chat(...)` — `resolved_mode` becomes `"chat"` and `ExperimentRunner` passes `List[Dict[str, Any]]` (`[{"role": "system", ...}, {"role": "user", ...}]`) to `client`, NOT a raw `str`.** Set `mode="text"` explicitly (or omit `system_prompt`/roles) if your callable only accepts `str`. Multi-turn structured `role="tool"` turns (with `tool_call_id`) and assistant `tool_calls` turns are preserved verbatim without merging, and OpenAI-compatible `tools[]` JSON schemas are passed through without Jinja interpolation.
- **Prompt assembly & output parsing:** `PromptTemplate.from_factors()` orders optional `system_prompt` (`role="system"`) first, then each factor in order as a literal (`interpolate=False`) section (omitting empty `level_0_content=""`), then `data_template` (`interpolate=True`, sandboxed Jinja2) at the end. When prompts emit structured prefixes such as `FINAL_ANSWER: <label>`, parse the response inside a `CustomMetric` (or match the prefixed target) and hash your parser code/version into `parser_hash`.
- **Cache-key safety (`ResponseCache`):** `cache_db` uses a thread-safe WAL `SQLiteKVCache` keyed on canonical JSON over `(schema, prompt_format, prompt_content, model_id, run.params, tools, tool_choice)`. Pass `raise_on_error=True` (default `False` for legacy warning compatibility; enabled automatically in `prism agent` replay runs) to fail closed on read-only or corrupt SQLite files. Always set `model_id` on `CallableLLM` (or `LiteLLMClient`) when sharing a cache across models or decoding settings, and omit `cache_db` on stochastic `repeat` perturbation waves so repeat passes invoke the model freshly.

### 3. CLI Configuration, Data & Client File Schemas

- **`factors.yaml` (strict Pydantic schema; top-level list or `factors:` mapping):**
  ```yaml
  factors:
    - name: specialist_persona
      level_0: ""
      level_1: "You are a senior banking classifier."
      clause_role: global_scaffold        # conditional_rule | global_scaffold (optional)
    - name: null_date_rule
      level_0_content: ""
      level_1_content: "If no date is present, set date to null."
      clause_role: conditional_rule
  ```
- **`template.yaml` (strict Pydantic; mutually exclusive shorthand `system_prompt`/`data_template`, `sections:`, or `master_template:`):**
  ```yaml
  system_prompt: "Extract structured JSON from the input."
  data_template: "Document: {{ document }}"
  mode: chat                              # auto (default) | text | chat
  ```
- **`seeds.jsonl` (one JSON object per line; `.json`, `.yaml`, `.csv` also supported):**
  ```json
  {"document": "Invoice #1042 from Acme Corp for $250.", "target": "{\"vendor\":\"Acme Corp\",\"date\":null}"}
  ```
- **`screen_results.csv` (exported by `results.to_csv("screen_results.csv")` for `prism diagnose`):**
  Columns: `run_id`, `sample_id`, binary `{0, 1}` or `{-1, +1}` factor columns, numeric metric column (e.g. `exact_match` or `check_suite`), optional `targets_factors` (JSON list or `;`/`,`-separated factor IDs/names), optional `env_id`, and optional token-usage columns (`prompt_tokens`, `completion_tokens`, `total_tokens`, `cache_read_tokens`, `cache_creation_tokens`). If `--factors` is omitted, `prism diagnose` auto-detects binary numeric columns having exactly 2 distinct values in `{0,1}` or `{-1,1}` while excluding known built-in/DeepEval metric and metadata columns.
- **`stability_wave.csv` (input to `prism certify`):**
  Required columns: `sample_id` (or `--sample-col`), `env_id` (or `--env-col`, containing `ref` plus every perturbation env), and numeric `--target` score column. Optional: `group_id` (`--group-col`, paired cluster bootstrap) and `returned_model_version` (`--version-col`, fail-closed provider-version auditing; nulls rejected). Strict 1:1 `sample_id` bijection is enforced between `ref` and every perturbation environment.
- **`review.csv` (exported by `prism tests review export`, CSV-only):**
  Columns: `id`, `split`, `kind`, `intended_factor`, `intended_factor_name`, `tagger_factors`, `tagger_agrees`, `inputs`, `checks`, `reference_pass`, `reference_fail`, `review`, `accept`. Tagger-disagreed and untagged targeted items are sorted first. Edit `accept` (`yes`/`no`) or `review` (`accepted`/`rejected`/`pending`) and pass the file to `prism tests review import`.
- **CLI `--client module.path:callable` contract:**
  Imports `module.path` strictly from installed packages or `PYTHONPATH` (PromptPrism does not add CWD to `sys.path`). The resolved attribute may be an `LLMClient` instance, an `LLMClient` subclass (instantiated with zero args), or a callable `fn(prompt, ...) -> str | LLMResponse` (wrapped in `CallableLLM`).

---

## Frozen, Coverage-Tagged Test Set Generation (`TestSetGenerator` & `prism tests`)

When you lack `N >= 100` hand-labelled items — or baseline traffic rarely exercises conditional rules (e.g., *"if no date is present, return `null`"* or *"if out of scope, reply `out_of_scope`"*) — `TestSetGenerator` (or `prism tests`) builds a **frozen, scored, split-protected test set**:

- **Clause-role separation:** `conditional_rule` clauses receive targeted edge-case checks; `global_scaffold` clauses (persona, reasoning cue, few-shot demos, self-verification) receive hard/ambiguous inputs scored strictly by the baseline task metric to avoid tautological surface checks. If `metadata={"clause_role": ...}` is omitted, `TestSetGenerator` classifies roles automatically (emitting a warning if it falls back to heuristics).
- **Deterministic checks first:** Prefers `exact`, `regex`, `contains`, `not_contains`, and `json_schema` (filtered by `(reference_pass, reference_fail)` sanity checks and near-duplicate Jaccard deduplication); `llm_judge` is a prompt-isolated fallback (`judge_fallback=True` by default).
- **Blind coverage tagging & fail-closed agreement:** Pass a separate `temperature=0.0` `tagger_client` (omitting `tagger_client` emits a `UserWarning` and falls back to self-tagging with the generator client). Under `require_tag_agreement=True` (default), targeted items where `tagger_agrees is False` or `tagger_agrees is None` are excluded from coverage unless explicitly accepted in review. Cases are stratified by `(intended_factor, tagger_agrees)` into `discovery` / `confirmation` splits and frozen atomically (`cases.jsonl` + `manifest.json`) with canonical-JSON SHA-256 hashes.

```python
from prompt_prism import (
    CheckSuiteMetric,
    Evaluator,
    Experiment,
    Factor,
    JudgeCache,
    PromptTemplate,
    TestSetGenerator,
)

factors = [
    Factor.binary("specialist_persona", "", "You are a senior extraction specialist.", metadata={"clause_role": "global_scaffold"}),
    Factor.binary("brief_reasoning", "", "Explain briefly before outputting JSON.", metadata={"clause_role": "global_scaffold"}),
    Factor.binary("null_date_rule", "", "If the input has no date, set date to null.", metadata={"clause_role": "conditional_rule"}),
    Factor.binary("strict_json_contract", "Return the fields.", "Return ONLY raw JSON with keys vendor, date, total.", metadata={"clause_role": "conditional_rule"}),
]
template = PromptTemplate.from_factors(
    factors,
    system_prompt="Extract structured JSON from the input.",
    data_template="Document: {{ document }}",
)

# 1. Generate, sanity-filter, blind-tag, split (discovery/confirmation), and freeze
# Set temperature ~0.7 on generator_llm for diversity; keep temperature=0.0 on tagger_llm and model_under_test.
gen = TestSetGenerator(
    client=generator_llm,           # Prefer a different model than model_under_test
    tagger_client=tagger_llm,       # Independent blind tagger (temperature=0.0)
    n_baseline_discovery=100,
    n_per_factor_discovery=35,
)
test_set = gen.generate(factors, template, task_description="Structured invoice extraction", freeze=True)
test_set.save("tests/extraction_suite")

# 2. Evaluate on `discovery` split (default; keeps `confirmation` untouched)
# Pass `judge_client` + `judge_cache` if any generated cases use `llm_judge` checks
# (or omit `judge_client` to fall back to DeepEval GEval with `prompt-prism[deepeval]`).
check_metric = CheckSuiteMetric(
    judge_client=judge_llm,
    judge_cache=JudgeCache(db_path="judge_cache.db"),
)
exp = Experiment(
    factors=factors,
    template=template,
    design="2(4-1)IV",              # 4 binary factors in 8 Resolution-IV runs (or design=None for recommend_design)
    evaluator=Evaluator([check_metric]),
    target_metric="check_suite",
)
results = exp.run(test_set, client=model_under_test, cache_db="prompt_cache.db")

# 3. Coverage-gated audit (schema_version="2.1.0", evidence_tier="predicted (synthetic tests)")
audit = exp.diagnose(equivalence_margin=0.02)
print(audit.to_markdown())

# 4. Later, confirm the pruned prompt on untouched `confirmation` items and hash the partition:
pruned = exp.build_prompt_template(audit)
conf_results = exp.run(test_set, client=model_under_test, split="confirmation")
conf_partition_hash = test_set.split_sha256("confirmation")
```

---

## Classic CLI Usage (`prism diagnose`, `prism tests`, `prism certify`, `prism verify-cert`)

For classic single-turn prompt templates, execute screening and perturbation evaluations in Python (exporting `results.to_csv("screen_results.csv")` or your own CSV/JSONL harness), then run `prism diagnose`, `prism certify`, and `prism verify-cert`. Both `prism --version` and `prism verify-cert` load zero scientific/plotting libraries (`pandas`, `numpy`, `scipy`, `matplotlib`). *(For coding-agent `SKILL.md` / `CLAUDE.md` / MCP tool audits, use the end-to-end `prism agent` CLI documented in [`README.md`](../README.md).)*

```bash
prism --version
# prompt-prism 2.2.0

# 1. Inspect available orthogonal plans, aliasing, design matrices, and metric names
prism list-designs --factors 6 --min-resolution 4
prism alias --plan "2(6-2)IV"
prism design --factors 6 --plan "2(6-2)IV" --output design_matrix.csv
prism list-metrics

# 2. Generate, inspect, CSV-review, freeze, and refresh scored test sets
prism tests generate \
  --factors factors.yaml \
  --template template.yaml \
  --task "Classify banking customer intents" \
  --seed-examples seeds.jsonl \
  --n-baseline-discovery 100 \
  --n-per-factor-discovery 35 \
  --temperature 0.7 \
  --client mypkg.clients:generator \
  --tagger-client mypkg.clients:tagger \
  --out tests/banking77/
# Or with optional cloud extra (`pip install "prompt-prism[cloud]"`):
#   --model gemini/gemini-2.5-flash --tagger-model gemini/gemini-2.5-flash

prism tests stats tests/banking77/
prism tests review export tests/banking77/ --out review.csv               # CSV-only (formula-neutralized)
prism tests review import tests/banking77/ review.csv                     # updates changed rows & re-freezes
prism tests freeze tests/banking77/                                       # freeze a --no-freeze draft
# Regenerate ONLY the confirmation split (preserving discovery) after confirmation items are spent:
prism tests generate --factors factors.yaml --template template.yaml \
  --client mypkg.clients:generator --refresh-confirmation tests/banking77/

# 3. Calibrated clause attribution, noise-floor audit & coverage-gated pruning verdicts
#    Add `--env-col env_id --ref-env ref` for STABILIZING / FRAGILE attribution; add `--minimize` for lower-is-better metrics.
prism diagnose \
  --data screen_results.csv \
  --target check_suite \
  --tests tests/banking77/ \
  --sample-col sample_id \
  --prune-margin 0.02 \
  --token-costs specialist_persona=8,brief_reasoning=12,few_shot_demos=63,strict_output_contract=19 \
  --output-report diag.md \
  --json-out diag.json

# 4. Issue a stability certificate on untouched confirmation + perturbation/canary wave
#    Exit code 2 on FAIL or INVALID/OUT_OF_ENVELOPE when --fail-on-error is set.
#    Add `--minimize` for latency/error metrics and `--version-col <col>` for provider version auditing.
#    Re-run `prism certify` on scheduled canary batches to catch silent provider weight drift when model_version does not change.
prism certify \
  --data stability_wave.csv \
  --target score \
  --sample-col sample_id \
  --env-col env_id \
  --ref-env ref \
  --task-id banking77_intent \
  --model-id gemini-2.5-flash \
  --model-version gemini-2.5-flash \
  --dataset-hash sha256_conf_split \
  --parser-hash sha256_exact_label \
  --prompt-sha256 sha256_pruned_prompt \
  --decoding-json '{"temperature":0.0,"max_output_tokens":512,"seed":42}' \
  --epsilon 0.02 \
  --output stability_cert.json \
  --fail-on-error

# 5. Offline CI/CD config gate (zero LLM calls) — catches declared config/prompt/model/parser/env changes.
#    Exits 0 ONLY when cert status is PASS, epsilon <= --max-epsilon, and every declared envelope field matches (exits 1 otherwise).
prism verify-cert \
  --cert stability_cert.json \
  --task-id banking77_intent \
  --model-id gemini-2.5-flash \
  --model-version gemini-2.5-flash \
  --dataset-hash sha256_conf_split \
  --parser-hash sha256_exact_label \
  --prompt-sha256 sha256_pruned_prompt \
  --max-epsilon 0.02 \
  --decoding-json '{"temperature":0.0,"max_output_tokens":512,"seed":42}' \
  --envs fmt_whitespace word_paraphrase_1 temporal_wave_2
```

---

## 7-Verdict Reference & How the Statistics Work

### Coverage- and Stability-Aware Pruning Verdicts (`schema_version = "2.1.0"`)

Let **`F`** denote the primary baseline evaluation set, **`T`** denote the targeted covered subset for clause $j$ (`n_T` paired items, threshold `min_targeted_items = 20`), `s = +1` for `maximize=True` (`-1` for `maximize=False`), `oriented_delta_F = s * delta_F`, and `oriented_delta_T = s * delta_T` (positive means Level 1 helps). When `env_col` is provided, a separate BH-corrected paired test on per-environment drops (`s * (ref - perturbed)`) tags each clause `STABILIZING` (`q_drop < alpha` and `stability_drop_delta < 0`), `FRAGILE` (`q_drop < alpha` and `stability_drop_delta > 0`, emitting an audit warning), or `NEUTRAL`.

| Priority | Verdict | Trigger Condition (`F`, `T`, and `STABILIZING`) | `build_prompt_template()` Default |
|:---:|:---|:---|:---|
| 1 | `CONFLICT_REVIEW` | Baseline helps while targeted hurts (`f_helps` & `t_hurts`); OR baseline hurts with thin/missing coverage (`n_T < min_targeted_items`), targeted benefit (`t_helps`), failed targeted non-inferiority (`p_ni_T >= alpha`), or `STABILIZING`; OR targeted hurts while `STABILIZING`. | Keep Level `1` (manual review) |
| 2 | `KEEP` | Baseline helps (`q_F < alpha`, `oriented_delta_F > 0`, not `t_hurts`); OR clean-neutral and not targeted-harmful/untested with `stability_verdict == "STABILIZING"`. | Keep Level `1` |
| 3 | `REMOVE_HARMFUL` | Baseline hurts (`q_F < alpha`, `oriented_delta_F < 0`) with adequate coverage & passing targeted NI (`p_ni_T < alpha`, not `STABILIZING`); OR targeted hurts (`q_T < alpha`, `oriented_delta_T < 0`, not `STABILIZING`). | Prune to Level `0` |
| 4 | `UNTESTED` | Coverage map supplied, baseline non-significant, and `n_T == 0` (applies to any factor with zero covered items). | Keep Level `1` |
| 5 | `KEEP_TARGETED` | Baseline non-significant, `n_T >= min_targeted_items`, and targeted helps (`q_T < alpha`, `oriented_delta_T > 0`). | Keep Level `1` |
| 6 | `SAFE_TO_PRUNE` | Baseline TOST passes (`tost_p_value < alpha`, `\|delta_F\| < equivalence_margin`), not `STABILIZING`, and (when coverage is present) `n_T >= min_targeted_items` with targeted non-inferiority `p_noninferiority_targeted < alpha` (`H0: oriented_delta_T >= targeted_margin` vs. `H1: oriented_delta_T < targeted_margin`). | Prune to Level `0` |
| 7 | `INCONCLUSIVE_NEED_MORE_ITEMS` | Neither significant nor equivalent/non-inferior (including `0 < n_T < min_targeted_items`). | Keep Level `1` |

### Statistical Methodology & Notation

- **DOE notation (`2^(k-p)`, Resolution, `recommend_design`):** Testing $k$ binary clauses in full requires $2^k$ runs (`FullFactorial`). A $2^{k-p}$ fractional factorial runs $2^{k-p}$ balanced combinations: **Resolution III** (`2(5-2)III`, `PB-12`) confounds main effects with 2-factor interactions (`2FI`, requiring follow-up confirmation); **Resolution IV** (`2(6-2)IV`, `2(8-4)IV`) keeps main effects clear of 2FIs while 2FIs alias each other; **Resolution V+** (`2(5-1)V`, `2(6-1)VI`) keeps main effects and 2FIs unaliased. Use `recommend_design(factors, max_runs=..., min_resolution=...)` (or pass `design=None` to `Experiment`) and inspect confounding with `prism alias --plan <ID>`.
- **Item-clustered `t`-tests vs. pooled RCBD ANOVA:** Across 1,033 multi-prompt cubes (7,006,016 outcomes), pooled fixed-block Randomized Complete Block Design (RCBD) ANOVA underestimated contrast variance on high-variance formatting factors and inflated global BH FDR to **18.4%**. PromptPrism computes contrast-specific per-item paired differences (`df = N - 1`), achieving **4.0%–5.1% FDR at `N >= 100`**, paired with a 2,000-draw **Rademacher sign-flip randomization test** for smaller `N`.
- **Noise-floor decomposition (`audit.noise_floor`):** Across our benchmark suite, **79%–85%** of apparent per-task higher-order variance is item-sampling noise. `audit.noise_floor` exposes `rms_observed` ($\sqrt{\frac{1}{k}\sum \hat{\Delta}_j^2}$, shown as `RMS_obs`), `rms_item_noise` ($\sqrt{\frac{1}{k}\sum \mathrm{SE}_j^2}$, shown as `RMS_noise`), `rms_signal_corrected` ($\sqrt{\max(0, \mathrm{RMS}_{\text{obs}}^2 - \mathrm{RMS}_{\text{noise}}^2)}$, shown as `RMS_signal_corr`), and `noise_variance_share_pct`.
- **Zero-variance finite-sample bounds:** When paired variance collapses (`se <= 1e-12`), PromptPrism never auto-passes TOST, targeted non-inferiority, or stability certification on small `N`. Bounded `[0, 1]` scores use exact Clopper-Pearson finite-sample bounds (`1 - alpha**(1/n)` for TOST/NI and `1 - (alpha / E)**(1/n_g)` across $E$ perturbation environments); unbounded metrics (e.g., `latency_ms`) fail closed to `INCONCLUSIVE_NEED_MORE_ITEMS` / `INVALID/OUT_OF_ENVELOPE`.
- **Coverage-aware pruning calibration:** In Monte Carlo calibration (`2(6-2)IV`, `N_base = 100`, `sigma_c in {0.08, 0.11, 0.15}`), baseline-only TOST falsely deleted real conditional rules at **18%–95%** when trigger frequency `p in {0.02, 0.05}`. Adding targeted non-inferiority (`min_targeted_items = 20`, default `targeted_margin = max(2 * equivalence_margin, 0.08)`) reduced real-rule false prunes to **0.0%** across the tested true targeted effect sizes **`tau_T in {0.15, 0.25}`** while retaining **94%–100%** targeted non-inferiority pruning power on null clauses at `n_per_factor_discovery = 35`.
- **Simultaneous perturbation certificates (`PASS` / `FAIL` / `INVALID/OUT_OF_ENVELOPE`):** `evaluate_simultaneous_perturbation_certificate()` computes a paired cluster studentized bootstrap-$t$ simultaneous 95% upper bound `U95_sim` (`cert.d_stability_upper_95_sim`) across all registered perturbation environments (supporting both `maximize=True` and `maximize=False` / `--minimize`).
  - **`PASS`**: all envelope and pairing checks succeed and `U95_sim < epsilon_stability`.
  - **`FAIL`**: envelope and pairing checks succeed, but `U95_sim >= epsilon_stability` — `cert.diagnostic_note` distinguishes a **margin-exceeding drop** (`d_stability_estimate >= epsilon_stability`) from a **precision-limited `FAIL`** (`d_stability_estimate < epsilon_stability`, reporting `recommended_min_n`). In `PromptStabilityCertificate.validate_request()` (and `is_passing_within_envelope`), genuine observed perturbation drops (`d_stability_estimate >= effective_epsilon`) hard-fail and never downgrade to `confirmation-validated` even when `has_confirmation_validation=True`, and forged `PASS` certificates with `d_stability_estimate >= epsilon_stability` are rejected.
  - **`INVALID/OUT_OF_ENVELOPE`**: failed closed due to missing or unregistered environments, unpaired or non-finite scores, provider `model_version` drift, fewer than `min_paired_groups` (default `20`) paired groups, empty `perturbation_env_ids`, or zero variance on an unbounded metric.
- **Evidence tiers (`evidence_tier` vs. `evidence_state`):** `CalibratedAttributionAudit.evidence_tier` reports `"predicted"` (real/human items) or `"predicted (synthetic tests)"` (`TestSet` synthetic/mixed items). `EnvelopeValidationResult.evidence_state` (and legacy `PromptSelectionReport`) tracks promotion from `"predicted"` to `"confirmation-validated"` to `"stability-certified"`. In the v2.2 `prism agent` subsystem, `EvidenceTier` formalizes `contract-verified` (Tier 0), `confirmation-validated` (Tier 1, `>= 15` unique holdout sessions), and `stability-certified` (Tier 2, `>= 30` unique holdout sessions + multi-repeat stability certificate).

---

## Scope, Limitations & Security/Scalability Boundaries

1. **Binary 2-level factors in `diagnose()` & coupled clauses:**
   `2^(k-p)` fractional factorial designs, Plackett-Burman designs, and `exp.diagnose()` / `run_calibrated_attribution_audit()` / `prism diagnose` operate **strictly on binary 2-level factors (`{0, 1}` or `{-1, +1}`)**; >2-level columns raise `ValueError`. Independent on/off ablation assumes each clause can be toggled without breaking prompt coherence. For interdependent rules or coupled tool schemas, bundle coupled instructions into an intact **Level-0 vs. Level-1** alternative block. Multi-level (>2 levels) exploration requires `FullFactorialGenerator` paired with the deprecated `[legacy]` `exp.analyze()` workflow.
2. **Simultaneous Multi-Factor Pruning Hazard:**
   Marginal TOST (`|delta_j| < margin`) certifies removing clause $j$ *while the remaining prompt scaffolds stay intact* — it does **not** certify deleting all marginally neutral formatting anchors simultaneously onto an unobserved all-off corner. In `2(6-2)IV` screening on `gemini-2.5-flash`, deleting all 6 marginally `SAFE_TO_PRUNE` anchors at once dropped GSM8K accuracy by **`-8.33 pp`** (`95.83% -> 87.50%`, `p = 7.0e-5`) and caused SQuAD 2.0 to ramble to **`469.2` output tokens** (`-2.57 pp` perturbation drop). **Hold structural framing scaffolds** (e.g., `xml_multiturn` and strict output contracts) **fixed**, prune optional clauses/demos, and **always re-confirm on untouched confirmation items** after multi-clause deletion. In `prism agent screen`, an active 1-arm synthesized-vertex check (`VERTEX_CONFLICT`) guards against unobserved corner cliffs before holdout confirmation.
3. **Single-turn & single-step checkpoint replay scope:**
   Empirical validation covers single-turn tasks (classification, extraction, grounded QA, math, code) and **isolated single-step agent checkpoints** (Mode-A replay of frozen conversation histories + tool definitions at a decision point, such as skill activation, tool selection, argument schema adherence, or forbidden-tool refusal). Running `N >= 100` paired items × 16 runs × perturbations over open-ended live multi-turn agent trajectories is costly and high-variance; use `prism agent export-skills-eval` to run a final 2-arm (baseline vs. winner) end-to-end check after Mode-A screening and confirmation.
4. **Security & Scalability Boundaries:**
   - **Design & runtime limits:** The built-in catalog provides **27** `2^(k-p)` designs (`k = 3..15`, up to 128 runs); Plackett-Burman supports up to **`k = 23`** factors (`N <= 24` runs); unconstrained `recommend_design(max_runs=None)` caps `FullFactorial` fallback at **`k <= 10`** (`1,024` runs). `ExperimentRunner` schedules `R x N` trials in-memory via `ThreadPoolExecutor` backed by WAL-mode `SQLiteKVCache` (`max_memory_entries=10_000`).
   - **Security containment:** `PromptSection.interpolate` defaults to `False` (literal text for clauses, error-mined demos, and OpenAI/MCP `tools[]` schemas), interpolated sections and `master_template` use `ImmutableSandboxedEnvironment(StrictUndefined)` (blocking Jinja2 SSTI), `CheckSpec(kind="custom")` dynamic imports are removed, CSV review exports neutralize leading `=+-@\t\r`, `prism agent` enforces `immutable_spans` locklists and fail-closed `git show` base closure, and CLI `--client` never mutates `sys.path` with CWD. See [`SECURITY.md`](../SECURITY.md).
   - **Reserved input keys (`RESERVED_TEST_CASE_KEYS`):** Avoid using these names as template data variables in `TestSet` / `TestSetGenerator`: `id`, `target`, `checks`, `targets_factors`, `intended_factor`, `tagger_factors`, `tagger_agrees`, `kind`, `split`, `source`, `review`, and internal `__*` keys (`__prompt__`, `__run_id__`, `__sample_id__`, `__test_inputs__`).

---

## LLM-as-a-Judge & DeepEval Integration

PromptPrism integrates with **DeepEval `>= 4.2.0, < 5`** (enforced at runtime) for reference-based (`g_eval`, `contextual_recall`, `contextual_precision`, `json_correctness`) and reference-free (`answer_relevancy`, `faithfulness`, `hallucination`, `toxicity`, `bias`, `contextual_relevancy`, `summarization`) scoring with SQLite `JudgeCache`.

Configure the judge model via `model=...` (e.g., `"gpt-4o-mini"` or a DeepEval `DeepEvalBaseLLM`) and its provider API key env var (e.g., `OPENAI_API_KEY`). Dataset keys auto-map to DeepEval fields (`input`/`question`/`query` -> `input` without ever leaking `__prompt__`; `target`/`expected_output`/`ground_truth`/`gold_answer` -> `expected_output`; `context`/`documents` -> `context`; `retrieval_context`/`context`/`documents` -> `retrieval_context`, all overridable via `*_key` kwargs). Note that `deepeval_metric("g_eval", ...)` accepts **either** `criteria` **or** `evaluation_steps` (mutually exclusive):

```python
from prompt_prism import deepeval_metric, JudgeCache

judge_cache = JudgeCache(db_path="judge_cache.db")
factual_geval = deepeval_metric(
    "g_eval",
    name="factual_accuracy",
    evaluation_steps=[
        "Check that key facts and numbers in actual output match expected output.",
        "Penalize fabricated or contradictory claims.",
    ],
    evaluation_params=["INPUT", "ACTUAL_OUTPUT", "EXPECTED_OUTPUT"],
    model="gpt-4o-mini",
    cache=judge_cache,
)
faithfulness = deepeval_metric("faithfulness", model="gpt-4o-mini", cache=judge_cache)
```

> **Score direction (`deepeval >= 4.2.0`):** Under `deepeval >= 4.2.0`, every metric is higher-is-better (`1.0` = pass / no hallucination / no toxicity; `0.0` = fail). `deepeval <= 4.1.10` inverted `hallucination`, `toxicity`, and `bias`, so PromptPrism enforces `>= 4.2.0` at runtime. `Experiment.diagnose()` infers direction from `Metric.higher_is_better` (defaulting `latency_ms` to `maximize=False`); pass `--minimize` in CLI `diagnose`, `certify`, and `verify-cert` for lower-is-better metrics.

---

## Legacy & Deprecated APIs

- **v1.x Pooled-RCBD ANOVA & Reporting (`[legacy]` extra, deprecated in v2.1.0, scheduled for removal in v3.0.0):** `ANOVAEngine`, `EffectAnalyzer`, `OptimalPromptFinder`, `AnalysisReport`, `exp.analyze()`, `exp.get_optimal_prompt_template()`, and `prism analyze` require `pip install "prompt-prism[legacy]"` (`statsmodels>=0.14.0`). Prefer `exp.diagnose()` and `exp.build_prompt_template(audit)`.
- **Deprecated selection helpers:** `ExperimentalTwoStageSelector`, `exp.experimental_select_two_stage(..., experimental_opt_in=True)`, `PromptSelectionReport`, and `exp.selection_report()` are deprecated in v2.1.0 and scheduled for removal in v3.0.0; call `exp.diagnose()` and `evaluate_simultaneous_perturbation_certificate()` directly.
