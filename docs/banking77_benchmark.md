# Classic Single-Turn Benchmarks & DSPy `MIPROv2` Audit (`banking77`, `SQuAD 2.0`, `GSM8K`)

> Looking for the **v2.2 Agent Context-Rot (`SKILL.md` / `CLAUDE.md` / `AGENTS.md` / MCP tools)** workflow? Return to [`README.md`](../README.md).

This guide preserves the classic single-turn PromptPrism empirical audit examples, DSPy `MIPROv2` comparison benchmarks, and retrospective/prospective evaluation summaries on pinned `gemini-2.5-flash`.

---

## Why PromptPrism Instead of Black-Box Prompt Search?

> **No statistically significant peak-accuracy difference vs. equal-budget random or Bayesian clause search — plus clause attribution, baseline TOST equivalence, and noise-floor auditing from the exact same screening matrix.** *(Generating synthetic test sets with `TestSetGenerator`, evaluating targeted edge-case items, running untouched confirmation splits, and running multi-environment `certify` waves require additional LLM calls.)*

Across our 1,033-cube retrospective audit (7,006,016 outcomes) and 501,300-call prospective benchmark, PromptPrism's balanced orthogonal screens showed **no statistically significant peak-accuracy difference** relative to equal-budget balanced random search (`+0.013 pp` on MMLU, `-0.327 pp` on Cohort 2 BBH/LMentry, `+0.22 pp` on prospective Real-v4, `p = 0.161`) or Bayesian optimization (`+0.14 pp` on prospective Real-v4, `p = 0.244`), while lowering attribution error:

- **Prospective 6-factor main-effect RMSE:** **35.38% lower** (winning `17/18` task–model cells).
- **Retrospective main-effect RMSE:** **1.01x–1.09x** lower on MMLU 5-factor screens and **1.40x** lower on Cohort-2 4-factor screens (`177/178` cubes).
- **Retrospective 2-factor interaction (2FI) RMSE:** **4.11x** lower in-sample per task (**2.64x** held-out) on MMLU 5-factor 2FI models, avoiding the `55.2%` rank-deficiency rate of 16-run balanced random screens.

From the screening matrix itself you also get:

- **Per-clause causal attribution:** identify which clauses help and which hurt, rather than only an opaque winning prompt.
- **Calibrated inference & noise-floor diagnostics:** contrast-specific item-clustered `t`-tests achieve `4.0%–5.1%` BH FDR at `N >= 100` (vs. `18.4%` for pooled fixed-block RCBD ANOVA).
- **Coverage-aware pruning & fail-closed gating (with additional testgen/confirmation/perturbation calls):** protect rare guardrails (`KEEP_TARGETED`, `UNTESTED`, `CONFLICT_REVIEW`) and gate production deployments (`prism verify-cert` / `prism certify`).

*(Scope boundary: PromptPrism audits and optimizes **discrete modular binary prompt clauses** that you define — it does not synthesize free-form wording rewrites. To optimize wording automatically, pair a prompt compiler such as DSPy `MIPROv2` with PromptPrism to audit, prune, and certify the compiled prompt.)*

---

## Real Output Example (`banking77` on `gemini-2.5-flash`)

Below is an audit excerpt from a live 1,920-call run on `banking77_intent` (`N = 120` paired eval items × 16 balanced prompt runs on `gemini-2.5-flash`, equivalence margin `|delta| < 0.02`, measured input-token deltas), formatted as emitted by `CalibratedAttributionAudit.to_markdown()` including the no-coverage warning and evidence-tier footer:

```markdown
# PromptPrism Calibrated Attribution & Token-Pruning Audit (`exact_match`)

- **Optimization Direction:** `maximize`
- **Primary Inference:** Contrast-specific item-clustered `t`-test + Benjamini-Hochberg FDR (`alpha=0.05`)
- **Pruning Gate:** TOST practical equivalence (`|delta| < 0.0200`)
- **Paired Benchmark Items (`N`):** `120` across `16` experimental runs
- **Main-Effect Noise Floor:** `RMS_obs=0.0238`, `RMS_noise=0.0088`, `RMS_signal_corr=0.0221` (item noise accounts for **13.7%** of observed variance)
- **Estimated Safe Token Savings (`SAFE_TO_PRUNE`):** `8` tokens/prompt
- **Warning:** No coverage map provided: SAFE_TO_PRUNE does not imply the clause was exercised.

| Factor | Lvl 0 | Lvl 1 | Δ (L1-L0) | SE (Clust.) | 95% Interval | p (Clust.) | q (BH) | p (Flip) | TOST p | Verdict | Tokens |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|:---:|
| **self_verification** | 0.9208 | 0.8979 | -0.0229 | 0.0063 | [-0.0353, -0.0105] | 0.0003867 | 0.001904 | 0.0009995 | 0.6786 | `REMOVE_HARMFUL` | 15 |
| **brief_reasoning** | 0.9271 | 0.8917 | -0.0354 | 0.0102 | [-0.0555, -0.0153] | 0.0006889 | 0.001904 | 0.0004998 | 0.9341 | `REMOVE_HARMFUL` | 12 |
| **grounding_guardrail** | 0.9229 | 0.8958 | -0.0271 | 0.0080 | [-0.0429, -0.0113] | 0.0009519 | 0.001904 | 0.001499 | 0.8114 | `REMOVE_HARMFUL` | 19 |
| **strict_output_contract** | 0.8979 | 0.9208 | +0.0229 | 0.0072 | [+0.0086, +0.0373] | 0.00198 | 0.00297 | 0.001999 | 0.656 | `KEEP` | 19 |
| **few_shot_demos** | 0.9000 | 0.9187 | +0.0187 | 0.0123 | [-0.0055, +0.0430] | 0.1287 | 0.1545 | 0.1459 | 0.4595 | `INCONCLUSIVE_NEED_MORE_ITEMS` | 63 |
| **specialist_persona** | 0.9083 | 0.9104 | +0.0021 | 0.0075 | [-0.0128, +0.0170] | 0.7828 | 0.7828 | 0.8841 | 0.009549 | `SAFE_TO_PRUNE` | 8 |

> **Evidence Tier:** `predicted` (attribution diagnostic on evaluated items only; validate any pruned or selected prompt on untouched confirmation items and issue a hashed `OperatingEnvelopeSpec` certificate before claiming perturbation stability).
```

**Reading the audit:**

- **Three clauses degraded accuracy** by `-2.29` to `-3.54 pp` (`brief_reasoning`, `grounding_guardrail`, `self_verification`; `q < 0.002`). Removing harmful clauses improves accuracy and cuts uncached output tokens — though for `grounding_guardrail`, note the no-coverage warning above: verify out-of-scope behavior with targeted tests before deleting a safety guardrail.
- **`specialist_persona`** passes baseline TOST equivalence within `+/-2 pp` (`TOST p = 0.0095`, `SAFE_TO_PRUNE`).
- **`strict_output_contract`** has a significant positive effect (`+2.29 pp`, `q = 0.003`, `KEEP`).
- **`few_shot_demos`** has `p = 0.129`, but its 95% interval `[-0.55 pp, +4.30 pp]` crosses the `+/-2 pp` margin, so it is flagged **`INCONCLUSIVE_NEED_MORE_ITEMS`** rather than `SAFE_TO_PRUNE`.

---

## Perturbation-Resilient Prompting & DSPy Audit

Flat single-user prompts with plain-text delimiter headers (e.g., `[QUERY]`) are more sensitive to formatting and paraphrase shifts than native multi-turn chat templates with structured field tags and in-domain demos. PromptPrism provides four stability primitives that work standalone **or** to audit compiled DSPy `MIPROv2` prompts (unpack a compiled DSPy program's instruction and bootstrapped demos into `Factor.binary` + `FactorSet.from_candidate_demos`, run a `2^(k-p)` screen, prune `SAFE_TO_PRUNE` pieces with `exp.build_prompt_template(audit)`, and certify):

1. **Multi-turn chat framing (`PromptTemplate.structured_chat`):** `PromptComposer.compose_messages()` merges only consecutive same-role text sections (never merging structured `role="tool"` or assistant `tool_calls` turns), preserving alternating `user`/`assistant` demo turns and framing inputs with `xml` (`<query>...</query>`), `brackets` (`[[ ## query ## ]]`), or `plain` (`query: ...`) delimiters (`mode="chat"`).
2. **In-domain demos as binary DOE factors (`Factor.demo` / `FactorSet.from_candidate_demos`):** Convert candidate or DSPy-bootstrapped demos into binary factors so TOST keeps only demos that earn their tokens.
3. **Stability-aware attribution (`diagnose(..., env_col="env_id", ref_env="ref")`):** Isolates clean main effects on `ref_env`, aggregates paired perturbation drops (`ref - perturbed`, oriented by `maximize`) per environment first with BH FDR, tags clauses `STABILIZING` / `FRAGILE` / `NEUTRAL`, blocks `STABILIZING` clauses from `SAFE_TO_PRUNE`, and appends an exploratory warning if a single-environment adverse drop is masked by the cross-environment mean.
4. **Precision-vs-margin certificate diagnostics (`evaluate_simultaneous_perturbation_certificate` / `prism certify`):** Reports `worst_env_id`, `per_env_drops`, `per_env_se`, `repeat_noise_se`, `recommended_min_n`, and `diagnostic_note` separating margin-exceeding drops (`max_drop >= epsilon`) from precision-limited `FAIL` results (`max_drop < epsilon` but `U95_sim >= epsilon`).

```python
from prompt_prism import (
    CustomMetric,
    Evaluator,
    Experiment,
    Factor,
    FactorSet,
    PromptTemplate,
)

fset = FactorSet.from_candidate_demos(
    demos=[
        {"query": "My card is stuck in the ATM", "target": "card_swallowed"},
        {"query": "Transfer still not showing up", "target": "balance_not_updated_after_bank_transfer"},
    ],
    input_fields=["query"],
    output_key="target",
    field_style="xml",
    output_prefix="FINAL_ANSWER: ",
    multi_turn=True,
    extra_factors=[
        Factor.binary("strict_contract", "Answer briefly.", "Return ONLY FINAL_ANSWER: <label>."),
    ],
)
template = PromptTemplate.structured_chat(
    fset,
    system_prompt="Classify the banking support query.",
    input_fields=["query"],
    field_style="xml",
)

def exact_prefixed_label(pred: str, target: str) -> float:
    cleaned = pred.split("FINAL_ANSWER:", 1)[-1].strip()
    return float(cleaned.lower() == str(target).strip().lower())

# 3 binary factors -> design=None selects 8-run FullFactorial via recommend_design()
exp = Experiment(
    factors=fset,
    template=template,
    design=None,
    evaluator=Evaluator([CustomMetric(exact_prefixed_label, name="label_acc")]),
    target_metric="label_acc",
)
# multi_env_dataset includes rows with env_id="ref" and perturbation envs (e.g. "fmt_whitespace", "word_paraphrase_1")
results = exp.run(multi_env_dataset, client=chat_client, cache_db="prompt_cache.db")
audit = exp.diagnose(equivalence_margin=0.02, env_col="env_id", ref_env="ref")
```

---

## Live Benchmark (`gemini-2.5-flash`, `N = 240` Confirmation)

All live DSPy and PromptPrism-Native results below are scoped to pinned **`gemini-2.5-flash`** (`temperature=0.0`, `thinkingBudget=0`, `N = 240` untouched confirmation items across 5 perturbation environments: `repeat_r2`, `fmt_whitespace`, `fmt_delimiter`, `word_paraphrase_1`, `word_paraphrase_2`).

**Definitions:** `U95_sim` (`cert.d_stability_upper_95_sim`) is the simultaneous 95% upper bound on worst-case drop (`< 0.02` required for `PASS`), recomputed deterministically offline under exact Bonferroni-Gaffke bounded-mean inference (`promptprism_cert_v2.2.1`) from archived `research/results/dspy_benchmark/*/confirmation_scores.json` (verify via `python research/analysis/regenerate_paper2_tables.py --check`); *inner-field* perturbations modify text inside framed fields (DSPy parity), whereas *harsh outer-shell* perturbations alter outer prompt delimiters/framing; *Pro Proposer Calls* counts `gemini-2.5-pro` compilation calls used by DSPy `MIPROv2`; *Scaffold-held* keeps `xml_multiturn` + `strict_contract` fixed while pruning optional demos. Rows marked `†` lack archived raw per-item `confirmation_scores.json` arrays and retain their original `v2.1` bootstrap-`t` summary bounds.

| Task | Variant | Clean (`ref`) | Max Perturb. Drop | `U95_sim` (`< 0.02`) | Cert | Prompt / Out Tok | Pro Proposer Calls |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Banking77** | Flat single-user PromptPrism *(generic demos)* | `95.42%` | `2.92 pp` (`fmt_delimiter`) | `0.0654` | `FAIL` | `290` / `9.5` | `0` |
| **Banking77** | DSPy `MIPROv2` Full *(inner-field)* | `95.83%` | `0.42 pp` (`fmt_delimiter`) | `0.0316` | `FAIL`*(prec.)* | `1,182` / `17.7` | `11` |
| **Banking77** | DSPy → PromptPrism Pruned *(TOST `2(5-1)V`)* | `95.83%` | `0.00 pp` (`repeat_r2`) | `0.0190` | `PASS` | `719` (`-39.2%`) / `17.7` | `11` |
| **Banking77** | PromptPrism-Native Stabilized *(inner / outer)*† | `96.25%` / `95.42%` | `0.00 pp` / `0.00 pp` | `0.0178`† / `0.0018`† | `PASS`† / `PASS`† | `717`–`729` / `9.5` | `0` |
| **SQuAD 2.0** | DSPy `MIPROv2` Full *(inner-field)* | `95.25%` | `0.05 pp` | `0.0196` | `PASS` | `1,191` / `17.5` | `11` |
| **SQuAD 2.0** | DSPy → PromptPrism Pruned *(TOST `2(5-1)V`)* | `94.77%` | `0.39 pp` | `0.0240` | `FAIL`*(prec.)* | `512` (`-57.0%`) / `17.8` | `11` |
| **SQuAD 2.0** | PromptPrism-Native Scaffold-held *(inner / outer)*† | `92.62%` / `93.10%` | `-0.18 pp` / `-0.14 pp` | `0.0169`† / `0.0150`† | `PASS`† / `PASS`† | `308`–`327` / `9.3`–`9.8` | `0` |
| **GSM8K** | DSPy `MIPROv2` Full *(inner-field)* | `94.58%` | `0.42 pp` | `0.0316` | `FAIL`*(prec.)* | `317` / `224.8` | `11` |
| **GSM8K** | PromptPrism-Native Scaffold-held *(inner / outer)*† | `95.83%` / `94.17%` | `0.42 pp` / `-1.25 pp` | `0.0242`† / `0.0062`† | `FAIL`*(prec.)*† / `PASS`† | `105`–`124` / `162.4`–`177.6` | `0` |

- **Tradeoffs across tasks (`gemini-2.5-flash`):** On Banking77, pruning DSPy with PromptPrism retains `95.83%` at `-39.2%` prompt tokens and upgrades the exact `promptprism_cert_v2.2.1` certificate from `0.0316` precision-limited `FAIL` to `0.0190 PASS`, while Native Stabilized† ties DSPy Full (`+0.42 pp`, paired `p = 0.656`) with `-39%` prompt tokens and zero proposer calls. On SQuAD 2.0, PromptPrism-Native Scaffold-held† cuts `-74%` prompt tokens and passes both legacy inner and outer stability, **but trails DSPy Full on clean reading comprehension (`92.62%` vs. `95.25%`, `-2.63 pp`, `p = 0.0047`)** — whereas auditing DSPy Full with PromptPrism retains `94.77%` (`-0.48 pp`, `p = 0.394`) at `-57.0%` tokens with `0.39 pp` max drop (`U95_sim = 0.0240` precision-limited `FAIL`, `recommended_min_n = 306` under exact Bonferroni-Gaffke). On GSM8K, Scaffold-held† (`0` demos) reaches `95.83%` (`+1.25 pp`, `p = 0.258`, `-67%` prompt tokens), passes legacy harsh outer-shell stability (`U95_sim = 0.0062`†), and has `0.42 pp` max drop (`0.0000` repeat-pass noise) on inner-field with a **precision-limited `FAIL` (`U95_sim = 0.0242`†, `recommended_min_n = 383`)**.
- **Out-of-scope Banking77 guardrail:** On `N = 20` held-out out-of-scope Banking77 queries, both DSPy Full and un-gated PromptPrism scored **`0/20 (0%)`**, while enabling the coverage-rescued guardrail (`KEEP_TARGETED`) passed **`17/20 (85%)`**.

See the full manuscript in [`docs/paper/Auditing_Pruning_and_Stabilizing_Compiled_Prompts.pdf`](paper/Auditing_Pruning_and_Stabilizing_Compiled_Prompts.pdf) and the statistical reference in [`docs/methodology.md`](methodology.md).
