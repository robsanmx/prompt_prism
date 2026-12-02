---
name: prompt_prism
description: >-
  PromptPrism 2.1 framework for LLM prompt diagnostics, binary clause attribution, coverage-aware
  safe prompt pruning (item-clustered contrast t-tests + TOST equivalence + targeted non-inferiority),
  frozen scored test set generation, noise-floor auditing, and fail-closed CI/CD release gating. Use
  whenever the user wants to generate scored test sets for prompt clauses, measure which prompt
  clauses help or hurt, prune dead prompt bloat without deleting untested edge-case rules, separate
  real prompt deltas from eval noise, or gate prompt releases and canary drift checks in CI/CD.
---

# PromptPrism 2.1: Prompt Diagnostics, Coverage-Gated Pruning, Test Generation & Release Gating

Use this skill whenever you or the user need to:
- **Generate a frozen, scored, coverage-tagged test set (`prism tests` / `TestSetGenerator`)** when lacking `N >= 100` hand-labelled items or when baseline traffic rarely exercises conditional rules. Separates `conditional_rule` vs. `global_scaffold` clauses (avoiding tautological surface checks), prefers deterministic checks with `(reference_pass, reference_fail)` sanity filtering, runs independent blind coverage tagging (`require_tag_agreement=True`, failing closed on unverified/disagreed tags), stratifies by `(intended_factor, tagger_agrees)` into `discovery`/`confirmation`, and freezes atomically with canonical-JSON SHA-256.
- **Attribute modular binary prompt clauses** across 3 to 23 **binary 2-level** factors (persona, few-shot examples, reasoning cues, output contracts, guardrails, delimiters) using balanced `2^(k-p)` fractional factorial (27 catalog plans, `k = 3..15`) or Plackett-Burman (`k <= 23`, `N <= 24`) designs — achieving **35.38% lower** 6-factor main-effect RMSE prospectively (`17/18` cells), **1.01x–1.09x** (MMLU 5-factor) / **1.40x** (Cohort-2 4-factor) lower main-effect RMSE retrospectively, and **4.11x** in-sample (**2.64x** held-out) lower MMLU 5-factor 2FI-product RMSE.
- **Remove harmful clauses & prune redundant bloat with coverage and stability gates (`KEEP`, `KEEP_TARGETED`, `REMOVE_HARMFUL`, `CONFLICT_REVIEW`, `UNTESTED`, `SAFE_TO_PRUNE`, `INCONCLUSIVE_NEED_MORE_ITEMS`)** — reducing instruction interference / attention dilution, latency and uncached output-token drag, maintenance overhead, and uncached/dynamic input tokens, while blocking `SAFE_TO_PRUNE` on unexercised or stabilizing clauses. Requires baseline TOST equivalence (`|delta_F| < equivalence_margin`), non-`STABILIZING` status, and (when coverage is supplied) `n_T >= min_targeted_items` (`20`) plus one-sided targeted non-inferiority (`oriented_delta_T < targeted_margin`, default `max(2 * equivalence_margin, 0.08)`).
- **Separate signal from item-sampling noise** using `audit.noise_floor` (`rms_observed`, `rms_item_noise`, `rms_signal_corrected`, `noise_variance_share_pct`) and calibrated contrast-specific item-clustered `t`-tests (`4.0%–5.1%` BH FDR at `N >= 100`) plus 2,000-draw Rademacher sign-flip randomization for small `N`, instead of deprecated pooled fixed-block RCBD ANOVA (`18.4%` FDR).
- **Gate production releases & detect behavioral drift in CI/CD:**
  - **`prism verify-cert` (offline CI gate, zero LLM calls, zero scientific-stack imports):** Fails closed whenever any declared `OperatingEnvelopeSpec` boundary differs (`task_id`, `model_id`, `model_version`, `dataset_partition_hash`, `parser_hash`, `prompt_sha256`, `maximize`, `decoding_config`, `algorithm_version`, `perturbation_env_ids`, `--max-epsilon`).
  - **Scheduled `prism certify` canary runs (behavioral drift check):** Providers can update weights without changing `model_version`. Re-run `prism certify` periodically on a fresh perturbation/canary batch to test `U95_sim < epsilon` (paired cluster studentized bootstrap-$t$).

> **Scope & Empirical Calibration:**
> - **Peak accuracy vs. black-box search & budget scope:** Do **not** claim PromptPrism beats equal-budget random or Bayesian search on peak clean accuracy or claim equivalence from non-significant `p`-values. Across the 1,033-cube retrospective audit (7,006,016 outcomes: `+0.013 pp` MMLU, `-0.327 pp` Cohort 2 BBH/LMentry) and 501,300-call prospective Real-v4 study (which did not cross either preregistered superiority gate: `+0.22 pp` vs. balanced random, `p = 0.161`; `+0.14 pp` vs. Bayesian optimization, `p = 0.244`), there was **no statistically significant peak-accuracy difference**. Budget parity applies strictly to **screening attribution, baseline TOST equivalence, and noise-floor auditing** computed from the screening matrix; `TestSetGenerator`, targeted edge-case items, untouched confirmation splits, and multi-environment `certify` waves require additional LLM calls.
> - **Binary 2-level `diagnose()` & coupled clauses:** `2^(k-p)`, Plackett-Burman, and `exp.diagnose()` / `prism diagnose` operate **strictly on binary 2-level factors (`{0, 1}` or `{-1, +1}`)** (>2-level factors raise `ValueError`). Bundle interdependent rules or coupled tool schemas into an intact **Level-0 vs. Level-1** binary alternative block. Only use >2-level `Factor(levels=[...])` with `FullFactorialGenerator` + deprecated `[legacy]` `exp.analyze()`.
> - **Single-turn scope & single-model DSPy benchmarks:** All empirical benchmarks cover single-turn tasks; for multi-turn agents, ablate isolated single-step nodes or replayed state snapshots. DSPy `MIPROv2` vs. PromptPrism-Native benchmarks are scoped to pinned `gemini-2.5-flash` (`N = 240` confirmation): auditing DSPy pruned `-39.2%` (Banking77) and `-57.0%` (SQuAD 2.0) prompt tokens with `PASS` certificates; standalone Native Scaffold-held tied DSPy on Banking77 (`96.25%` vs. `95.83%`, `p = 0.656`), edged GSM8K (`95.83%` vs. `94.58%`, outer `PASS`, inner precision-limited `FAIL` `U95_sim = 0.0242`), trailed DSPy on SQuAD 2.0 clean reading comprehension (`92.62%` vs. `95.25%`, `-2.63 pp`, `p = 0.0047`), and rescued `17/20 (85%)` out-of-scope Banking77 queries where DSPy scored `0/20`.

---

## When to Use Which Design

Use `recommend_design(factors, max_runs=..., min_resolution=...)` (or pass `design=None` to `Experiment`) to pick a valid design within budget. `2^(k-p)` tests $k$ binary clauses in $2^{k-p}$ runs.

| Scenario | Binary Factors (`k`) | Recommended Design | Runs (`n`) | Resolution | Aliasing & Attribution Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Quick Bloat Screening** | 5 – 23 | `2(5-2)III`, `2(7-4)III`, `2(11-7)III`, `2(15-11)III`, or `PB-8..24` | 8 – 24 | **Res III** | Main effects alias 2-factor interactions (`2FI`). Always confirm survivors (`suggest_confirmation_design(audit)`). |
| **Main-Effect Attribution** | 4 – 11 | `2(4-1)IV`, `2(6-2)IV`, `2(7-3)IV`, `2(8-4)IV`, `2(10-5)IV` | 8 – 64 | **Res IV** | Main effects clear of 2FIs; 2FIs alias in pairs. Cuts 6-factor main-effect RMSE by **35.38% prospectively** (`17/18` cells) and **1.40x** retrospectively on Cohort-2 4-factor cubes (`177/178` cubes). |
| **Interaction Audits** | 5 – 11 | `2(5-1)V`, `2(6-1)VI`, `2(8-2)V`, `2(10-3)V`, `2(11-4)V` | 16 – 128 | **Res V+** | Main effects and 2FIs mutually unaliased (`kappa = 1.0`, avoiding the 55.2% rank-deficiency rate of 16-run random screens). Cuts MMLU 5-factor 2FI-product RMSE by **4.11x** in-sample (**2.64x** held-out; main-effect RMSE **1.01x–1.09x**). |
| **Small Factor Sets** | 2 – 3 | `FullFactorial` (`2^k`) | 4 – 8 | **Full (VIII)** | Evaluates all `2^k` combinations (unconstrained `recommend_design` caps `FullFactorial` fallback at `k <= 10`). |

---

## Input Schemas & Client Contracts

- **`exp.run(dataset=...)` item schema:** Accepts `Sequence[dict]`, `pandas.DataFrame`, or `TestSet`. Include all template variable keys (avoid `RESERVED_TEST_CASE_KEYS`: `id`, `target`, `checks`, `targets_factors`, `intended_factor`, `tagger_factors`, `tagger_agrees`, `kind`, `split`, `source`, `review`, and `__*`), optional `target` (`target_col`), optional `id` (`id_col`, mapped to `sample_id`), optional `targets_factors` (list or `;`/`,`-separated factor IDs/names), and optional passthrough keys (`env_id`, `group_id`, `kind`, `split` forwarded into `Trial.metadata`). Passing a `TestSet` defaults to `split="discovery"`; pass `split="confirmation"` explicitly for held-out evaluation.
- **Chat vs. Text `LLMClient` contract:** `PromptTemplate.mode` defaults to `"auto"`. **Supplying `system_prompt=...` to `Experiment.from_factors()` / `PromptTemplate.from_factors()`, or using `PromptTemplate.structured_chat()`, switches `resolved_mode` to `"chat"` and passes `List[Dict[str, str]]` chat messages (`[{"role": "system", ...}, {"role": "user", ...}]`) to `client`, NOT raw `str`!** Pass `mode="text"` explicitly if your callable only accepts `str`. Wrap plain functions with `CallableLLM(fn, model_id=...)` so `ResponseCache` partitions by `(schema=2, format, prompt, model_id, run.params)`, or use `LiteLLMClient(model="...", timeout=60.0)` (`prompt-prism[cloud]`).
- **CLI YAML / CSV / `--client` schemas:**
  - `factors.yaml`: list or `factors:` mapping (strict Pydantic `extra="forbid"`) with `name`, `level_0`/`level_0_content`, `level_1`/`level_1_content`, optional `clause_role: conditional_rule | global_scaffold`, `id`, `position`.
  - `template.yaml`: strict Pydantic; mutually exclusive shorthand (`system_prompt` + `data_template`), `sections:`, or `master_template:`, plus optional `mode: auto | text | chat`.
  - `seeds.jsonl`: one JSON object per line with template vars + optional `target`.
  - `screen_results.csv`: exported via `results.to_csv("screen_results.csv")` (`run_id`, `sample_id`, binary `{0,1}`/`{-1,+1}` factor columns, target metric column, optional `targets_factors` and `env_id`).
  - `stability_wave.csv`: required `sample_id`, `env_id` (`ref` + perturbation envs), and numeric `--target` column; optional `group_id` and `returned_model_version` (`--version-col`, no nulls); strict 1:1 `sample_id` bijection required.
  - `--client module.path:callable`: resolves from installed packages or `PYTHONPATH` (no CWD `sys.path` mutation); accepts an `LLMClient` instance, `LLMClient` subclass, or callable.

---

## Step-by-Step v2.1 Agent Workflow

### Step 1: Decompose Modular Clauses into Binary Factors
Isolate modular binary clauses (Level 0 = Off / baseline block, Level 1 = On / candidate block). Bundle coupled instructions into one intact Level-0 vs. Level-1 binary alternative. For perturbation-resilient prompts with in-domain demos (or compiled DSPy demos), use `Factor.demo(...)` / `FactorSet.from_candidate_demos(..., field_style="xml", multi_turn=True)` with `PromptTemplate.structured_chat(..., field_style="xml"|"brackets")`:

```python
from prompt_prism import Factor

factors = [
    Factor.binary(
        name="specialist_persona",
        level_0_content="",
        level_1_content="You are a senior domain expert and principal auditor.",
        metadata={"clause_role": "global_scaffold"},
    ),
    Factor.binary(
        name="few_shot_demos",
        level_0_content="",
        level_1_content="Example 1:\nInput: ...\nOutput: ...",
        metadata={"clause_role": "global_scaffold"},
    ),
    Factor.binary(
        name="brief_reasoning",
        level_0_content="",
        level_1_content="Decompose the problem briefly before answering.",
        metadata={"clause_role": "global_scaffold"},
    ),
    Factor.binary(
        name="strict_output_contract",
        level_0_content="Return plain text.",
        level_1_content="OUTPUT FORMAT: Return a valid JSON object matching the schema.",
        metadata={"clause_role": "conditional_rule"},
    ),
    Factor.binary(
        name="grounding_guardrail",
        level_0_content="",
        level_1_content="Rule: Never extrapolate or fabricate facts not in the context.",
        metadata={"clause_role": "conditional_rule"},
    ),
]
```

### Step 2: Configure Deterministic Metrics or Cached LLM Judges (`deepeval >= 4.2.0`)
Prefer deterministic metrics when ground truth exists (`ExactMatch`, `F1Score`, `JSONValidation`, `KeyValuesExtractionOverlap`, `LevenshteinSimilarity`, `RegexMatch`, `CustomMetric`); attach `JudgeCache` whenever using LLM judges. In `deepeval >= 4.2.0` (enforced at runtime), **every metric is higher-is-better** (`1.0` = pass / no hallucination / no toxicity). For `deepeval_metric("g_eval", ...)`, pass **either** `criteria` **or** `evaluation_steps` (never both):

```python
from prompt_prism import ExactMatch, F1Score, JSONValidation, deepeval_metric, JudgeCache

deterministic_metrics = [ExactMatch(), F1Score(), JSONValidation()]

judge_cache = JudgeCache(db_path="judge_cache.db")
factual_geval = deepeval_metric(
    "g_eval",
    name="factual_accuracy",
    evaluation_steps=[
        "Check that key policy rules, numbers, and deadlines match expected output.",
        "Penalize contradictory or fabricated statements.",
    ],
    evaluation_params=["INPUT", "ACTUAL_OUTPUT", "EXPECTED_OUTPUT"],
    model="gpt-4o-mini",
    cache=judge_cache,
)
faithfulness = deepeval_metric("faithfulness", model="gpt-4o-mini", cache=judge_cache)
```

### Step 3: Build or Generate a Frozen, Coverage-Tagged Eval Set & Execute Screening
Keep splits separated: **Discovery** (attribution/pruning), **Untouched Confirmation** (`split="confirmation"`), and **Perturbation/Temporal Canary Wave** (`certify`).

If you lack `N >= 100` paired, coverage-tagged items, generate and freeze a `TestSet` first (note: omitting `tagger_client` emits a `UserWarning` and falls back to self-tagging):

```python
from prompt_prism import (
    CallableLLM,
    CheckSuiteMetric,
    Evaluator,
    Experiment,
    JudgeCache,
    PromptTemplate,
    TestSetGenerator,
)

template = PromptTemplate.from_factors(
    factors,
    system_prompt="Execute the task adhering strictly to guidelines.",
    data_template="Context:\n{{ policy_context }}\n\nQuestion:\n{{ user_question }}",
)

# 1. Generate, sanity-filter, blind-tag, split (discovery/confirmation) & freeze
# Use temperature ~0.7 on generator_llm; temperature=0.0 on tagger_llm and model_under_test.
gen = TestSetGenerator(
    client=generator_llm,           # Prefer a different model than model_under_test
    tagger_client=tagger_llm,       # Independent blind coverage tagger (temperature=0.0)
    n_baseline_discovery=100,
    n_baseline_confirmation=40,
    n_per_factor_discovery=35,
    n_per_factor_confirmation=20,
)
test_set = gen.generate(factors, template, task_description="...", freeze=True)
test_set.save("tests/my_suite")

# 2. Execute orthogonal screen on discovery split (default; keeps confirmation untouched)
# Supplying system_prompt puts template in chat mode (client receives List[Dict[str, str]]).
# Pass judge_client + judge_cache if any cases include llm_judge checks.
exp = Experiment(
    factors=factors,
    template=template,
    design="2(5-1)V",               # 5 binary factors in 16 Resolution-V runs
    evaluator=Evaluator([
        CheckSuiteMetric(judge_client=judge_llm, judge_cache=JudgeCache("judge_cache.db"))
    ]),
    target_metric="check_suite",
    title="Production Prompt Attribution & Pruning Audit",
)
results = exp.run(
    test_set,                       # Defaults to split="discovery"; verifies frozen SHA-256
    client=CallableLLM(call_chat_llm, model_id="gemini-2.5-flash"),
    max_workers=4,
    cache_db="prompt_cache.db",
)
results.to_csv("screen_results.csv")
```

*(With an existing hand-labelled `screen_dataset`, pass it directly to `exp.run(dataset=screen_dataset, ...)` with a `targets_factors` field on items — or pass `coverage={factor: set(sample_ids)}` / `coverage_spec=...` to `exp.diagnose()` — and optional `env_id` for stability attribution.)*

### Step 4: Run Calibrated Attribution, Noise Floor & Coverage/Stability-Gated Audit (`exp.diagnose`)
Use `exp.diagnose()` (or `prism diagnose --tests <dir>`), which runs contrast-specific item-clustered `t`-tests (`4.0%–5.1%` FDR at `N >= 100`), exact Clopper-Pearson finite-sample bounds on zero-variance `[0, 1]` scores (failing closed on unbounded metrics), `audit.noise_floor` (`rms_observed`, `rms_item_noise`, `rms_signal_corrected`, `noise_variance_share_pct`), 2,000-draw sign-flip checks, and the **v2.1.0 coverage- and stability-aware pruning gate** (`F` = baseline items, `T` = targeted covered items, `oriented_delta_T = s * delta_T` tested against `targeted_margin = max(2 * equivalence_margin, 0.08)` with `min_targeted_items = 20`, calibrated across `tau_T in {0.15, 0.25}`):

```python
audit = exp.diagnose(
    alpha=0.05,
    equivalence_margin=0.02,        # |delta_F| < 2.0 pp on baseline + oriented_delta_T < 0.08 on targeted
    min_targeted_items=20,          # Minimum paired targeted items before SAFE_TO_PRUNE / REMOVE_HARMFUL
    n_sign_flip=2000,               # Randomization check (important when N < 100)
    # Optional when dataset includes ref + perturbed envs:
    # env_col="env_id",
    # ref_env="ref",
)
print(audit.to_markdown())

for f in audit.factors:
    print(f.factor_name or f.factor_id, f.pruning_verdict, f.stability_verdict, f"delta_F={f.effect_delta:+.4f}", f"n_T={f.n_targeted}")

# Build a deep-copied static pruned template (never mutates exp.template; keeps structural scaffolds if desired)
pruned = exp.build_prompt_template(audit)
```

**7-Verdict Reference Table (including `STABILIZING` / `FRAGILE` transitions):**

| Priority | Verdict | Trigger Condition (`F`, `T`, and `env_col` Stability) | Action |
|:---:|:---|:---|:---|
| 1 | `CONFLICT_REVIEW` | `f_helps` & `t_hurts`; OR `f_hurts` with `n_T < min_targeted_items`, `t_helps`, failed targeted NI (`p_ni_T >= alpha`), or `STABILIZING`; OR `t_hurts` & `STABILIZING`. | Retain (`build_prompt_template` keeps Level `1`); inspect manually. |
| 2 | `KEEP` | `f_helps` (not `t_hurts`); OR clean-neutral and not targeted-harmful/untested with `stability_verdict == "STABILIZING"`. | Keep Level `1`. |
| 3 | `REMOVE_HARMFUL` | `f_hurts` with adequate coverage & passing targeted NI (not `STABILIZING`); OR `t_hurts` (not `STABILIZING`). | Prune to Level `0`. |
| 4 | `UNTESTED` | Coverage supplied, baseline non-significant, and `n_T == 0`. | Keep Level `1`; add targeted tests before pruning. |
| 5 | `KEEP_TARGETED` | Baseline non-significant, `n_T >= min_targeted_items`, and `t_helps` (`q_T < alpha`, `oriented_delta_T > 0`). | Keep Level `1` (rare rule protection). |
| 6 | `SAFE_TO_PRUNE` | `tost_p_value < alpha`, not `STABILIZING`, and (if coverage present) `n_T >= min_targeted_items` with `p_noninferiority_targeted < alpha`. | Prune to Level `0` (watch Simultaneous Multi-Factor Pruning Hazard). |
| 7 | `INCONCLUSIVE_NEED_MORE_ITEMS` | Neither significant nor equivalent/non-inferior (or `0 < n_T < min_targeted_items`). | Keep Level `1` or collect more paired items. |

*(When `stability_verdict == "FRAGILE"` — `q_drop < alpha` and `stability_drop_delta > 0` — PromptPrism appends a warning to `audit.warnings`. Single-environment adverse drops masked by the cross-environment mean also emit an exploratory warning.)*

### Step 5: Confirm on Untouched Confirmation Data & Gate Releases (`certify` / `verify-cert`)
Evaluate `pruned` on untouched `confirmation` items plus externally constructed perturbation waves (`fmt_whitespace`, `fmt_delimiter`, `word_paraphrase_1`, `word_paraphrase_2`, `repeat_r2`, `temporal_wave_2`) in strict 1:1 item alignment, bind `prompt_sha256` and `dataset_partition_hash` into `OperatingEnvelopeSpec`, and verify offline:

```python
from pathlib import Path
from prompt_prism import (
    OperatingEnvelopeSpec,
    evaluate_simultaneous_perturbation_certificate,
)

envelope = OperatingEnvelopeSpec(
    task_id="banking77_intent",
    model_id="gemini-2.5-flash",
    model_version="gemini-2.5-flash",
    dataset_partition_hash=test_set.split_sha256("confirmation"),
    parser_hash="sha256_exact_label_parser",
    prompt_sha256=pruned.template_sha256(),
    perturbation_env_ids=["fmt_whitespace", "word_paraphrase_1", "temporal_wave_2"],
    decoding_config={"temperature": 0.0, "max_output_tokens": 512, "seed": 42},
)

cert = evaluate_simultaneous_perturbation_certificate(
    envelope=envelope,
    reference_scores=conf_ref_scores,
    perturbation_scores_by_env={
        "fmt_whitespace": ws_scores,
        "word_paraphrase_1": para_scores,
        "temporal_wave_2": wave2_scores,
    },
    group_ids=conf_group_ids,
    maximize=True,                  # Set False (and envelope.maximize=False) for latency/error metrics
    epsilon_stability=0.02,
    n_bootstrap=2000,
)
# cert.status: "PASS" (U95_sim < epsilon), "FAIL" (margin-exceeding vs. precision-limited via diagnostic_note),
# or "INVALID/OUT_OF_ENVELOPE" (missing/unregistered envs, unpaired/non-finite scores, drift, < min_paired_groups).
Path("stability_cert.json").write_text(cert.model_dump_json(indent=2) + "\n", encoding="utf-8")

# Offline fail-closed validation in Python:
validation = cert.validate_request(envelope, max_epsilon=0.02, strict=False)
print(validation.valid, validation.evidence_state, validation.badge_label)
```

*(Legacy note: `exp.analyze()`, `exp.get_optimal_prompt_template()`, `exp.selection_report()`, `ExperimentalTwoStageSelector`, and `prism analyze` are deprecated in v2.1.0, scheduled for removal in v3.0.0, and require `prompt-prism[legacy]` (`statsmodels`).)*

---

## CLI Quick Reference (`prompt-prism` / `prism`)

```bash
prism --version
# prompt-prism 2.1.0

# 1. Design discovery, aliasing, matrix export & metric names
prism list-designs --factors 6 --min-resolution 4
prism alias --plan "2(6-2)IV"
prism design --factors 6 --plan "2(6-2)IV" --output design_matrix.csv
prism list-metrics

# 2. Scored test set generation, coverage stats, CSV-only review & freezing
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
  --out tests/my_suite/
# Or with prompt-prism[cloud]: --model gemini/gemini-2.5-flash --tagger-model gemini/gemini-2.5-flash

prism tests stats tests/my_suite/
prism tests review export tests/my_suite/ --out review.csv               # CSV-only (formula-neutralized)
prism tests review import tests/my_suite/ review.csv                     # updates changed rows & re-freezes
prism tests freeze tests/my_suite/                                       # freeze a --no-freeze draft
prism tests generate --factors factors.yaml --template template.yaml \
  --client mypkg.clients:generator --refresh-confirmation tests/my_suite/ # refreshes confirmation split only

# 3. Calibrated attribution, noise floor & coverage/stability-gated TOST pruning
#    Add `--env-col env_id --ref-env ref` for STABILIZING/FRAGILE; add `--minimize` for lower-is-better metrics.
prism diagnose \
  --data screen_results.csv \
  --target check_suite \
  --tests tests/my_suite/ \
  --sample-col sample_id \
  --prune-margin 0.02 \
  --token-costs specialist_persona=8,brief_reasoning=12,few_shot_demos=63,strict_output_contract=19 \
  --output-report diagnostic_audit.md \
  --json-out diagnostic_audit.json

# 4. Issue stability certificate on untouched confirmation + perturbation/canary data
#    Exit code 2 on FAIL or INVALID/OUT_OF_ENVELOPE with --fail-on-error. Add --minimize for lower-is-better metrics.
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

# 5. Offline CI/CD config gate (zero LLM calls) — exits 0 ONLY when PASS, epsilon <= --max-epsilon, and every declared field matches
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

## Critical Methodological Guardrails for Agents

1. **Do Not Gate Significance on Pooled Fixed-Block RCBD ANOVA:** Use `exp.diagnose()` / `prism diagnose` (contrast-specific item-clustered `t`-tests + BH FDR; plus `n_sign_flip >= 2000` when `N < 100`). Pooled RCBD (`[legacy]` `analyze`) inflates global BH FDR to `18.4%`.
2. **Guard Against the Simultaneous Multi-Factor Pruning Hazard:** Marginal TOST certifies removing one clause while remaining scaffolds stay intact — not deleting all formatting anchors simultaneously onto an unobserved all-off corner (which dropped GSM8K `-8.33 pp` and caused SQuAD 2.0 to ramble `469.2` tokens). Hold structural framing scaffolds (`xml_multiturn`, output contract) fixed, prune optional clauses/demos, and re-confirm on untouched confirmation items after multi-clause deletion.
3. **Require Targeted Coverage Before Pruning Conditional Rules:** Without a coverage map, baseline TOST falsely prunes rare conditional rules `18%–95%` of the time at trigger fractions `p in {0.02, 0.05}`. Always pass a frozen `TestSet` (`--tests`) or per-clause `coverage` / `targets_factors`, and treat `UNTESTED` and `CONFLICT_REVIEW` as hard stops against auto-deletion.
4. **Keep `global_scaffold` Checks Non-Tautological:** Only `conditional_rule` clauses define behavioral/format checks; `global_scaffold` clauses (persona, reasoning cue, few-shot demos, self-verification) must be scored strictly by baseline task correctness so harmful scaffolds cannot flip to `KEEP`.
5. **Respect Binary 2-Level `diagnose()` & Single-Step Agent Scope:** `2^(k-p)`, Plackett-Burman, and `diagnose()` accept only binary 2-level factors (`{0, 1}` / `{-1, +1}`). Bundle interdependent instructions as intact Level-0 vs. Level-1 binary alternatives (use >2-level `Factor(levels=[...])` only with `FullFactorialGenerator` + `[legacy]` `analyze()`). For multi-turn agents, ablate isolated single-step nodes or replayed state snapshots.
6. **Freeze Before Testing, Protect Confirmation Splits & Security Boundaries:** Freeze test sets (`prism tests freeze`) before running experiments, keep `split="discovery"` separate from `confirmation`, watch for split-leakage and generator-equals-model warnings, avoid `RESERVED_TEST_CASE_KEYS` in template inputs, and note that `CheckSpec(kind="custom")` is removed in v2.1.0 (use `CustomMetric(fn)` explicitly in Python code).
7. **Inspect the Noise Floor Before Interpreting Small Swings:** On small per-task benchmarks (~100 items), `79%–85%` of apparent higher-order variance is item-sampling noise. Inspect `audit.noise_floor.noise_variance_share_pct` before acting on marginal deltas.
8. **Never Equate `p >= 0.05` with Safe Deletion:** Only prune when `pruning_verdict == "SAFE_TO_PRUNE"` (baseline TOST + targeted non-inferiority both pass at `alpha`, and `stability_verdict != "STABILIZING"`). If `INCONCLUSIVE_NEED_MORE_ITEMS`, keep the clause or collect more paired items.
9. **Separate Declared Config Gates from Behavioral Drift Canaries:** `prism verify-cert` checks declared config/prompt/model/parser/env boundaries offline at zero LLM cost; catching silent provider weight updates requires periodic `prism certify` re-runs on fresh canary waves.
10. **Validate Composed Prompts & Cache Correctly:** Never deploy unvalidated additive sign extrapolation under interactions (8.74 pp regret on Cohort 2) — confirm on untouched confirmation items and preserve `"predicted (synthetic tests)"` for synthetic suites. Always pass `cache_db` with an explicit `model_id` on `CallableLLM` / `LiteLLMClient` (omit `cache_db` on stochastic `repeat` perturbation waves) and pass `JudgeCache` to judge metrics (`temperature=0.0`).
