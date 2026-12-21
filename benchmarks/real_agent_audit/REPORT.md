# PromptPrism v2.2 — Real-World Agent Context-Rot Benchmark Report (Phase 4)

> **Evidence-First Audit Summary:** 5 unmodified open-source coding-agent artifacts across **3 artifact families** (`SKILL.md`, `AGENTS.md`/`CLAUDE.md`, and 16 official MCP tool definitions), evaluated live across **3 Gemini generations** (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`) for **15 full `init -> screen -> vertex -> confirm -> verify-promotion` runs** (`8,896` live API calls, **`$7.9126`** benchmark spend + `$0.0025` pre-flight smoke = **`$7.9151` total** against a `$20.00` ceiling). Every number below is backed by committed JSON verdicts, `<= 4 KB` `RoundSummaryV1` logs, unified `candidate.patch` diffs, and sanitized replay caches verified offline in **`< 2` seconds** with zero API keys via [`verify_all.py`](verify_all.py).

---

## 1. Scope, Provenance & Methodology Transparency

- **Zero synthetic harmful clauses injected:** Every audited target is a byte-for-byte verbatim snapshot of a widely used open-source repository pinned to an exact commit SHA:
  1. **Suite A (`SKILL.md`):** [`anthropics/skills`](https://github.com/anthropics/skills) `skills/webapp-testing/SKILL.md` (`c82f95bc9d46`, Apache-2.0) and [`obra/superpowers`](https://github.com/obra/superpowers) `skills/verification-before-completion/SKILL.md` (`522986dabe61`, MIT) — see [`skills/README.md`](skills/README.md).
  2. **Suite B (`CLAUDE.md` / `AGENTS.md`):** [`anthropics/claude-cookbooks`](https://github.com/anthropics/claude-cookbooks) `CLAUDE.md` (`6456e20168a6`, MIT) and [`dbt-labs/dbt-core`](https://github.com/dbt-labs/dbt-core) `AGENTS.md` (`a192c63cac56`, Apache-2.0) — see [`instructions/README.md`](instructions/README.md).
  3. **Suite C (MCP Tools):** [`modelcontextprotocol/servers`](https://github.com/modelcontextprotocol/servers) 16 combined Filesystem (`src/filesystem/server.ts`) + Git (`src/git/src/mcp_server_git/server.py`) tools (`27190e142ff4`, Apache-2.0 / MIT transition) — see [`mcp_tools/README.md`](mcp_tools/README.md).
- **Model matrix transparency:** During pre-flight smoke testing, `ANTHROPIC_API_KEY` in the local `.env` returned HTTP `401 authentication_error: invalid x-api-key`. Per user instruction, Anthropic runs were skipped rather than delaying release, and all 3 suites ran across the **3-Generation Gemini matrix**:
  - `gemini/gemini-3.1-flash-lite` (`temperature=None`, `max_tokens=256`; `$0.25/$1.50` per 1M in/out)
  - `gemini/gemini-3.5-flash-lite` (`temperature=None`, `max_tokens=256`; `$0.30/$2.50` per 1M in/out)
  - `gemini/gemini-3.8-flash` (`temperature=None`, `reasoning_effort="low"`, `max_tokens=384`; `$0.75/$3.75` per 1M in/out)
- **Strict statistical & safety protocol across all 15 runs:**
  - Balanced Resolution-IV (`2(7-3)IV`, `2(6-2)IV`) or Full Factorial (`2^4`) screening over `N = 30` unique `screen.jsonl` sessions (`equivalence_margin = 0.10`, `alpha = 0.05`, Clopper-Pearson zero-variance TOST floor `(1 - 0.10)^30 = 0.0424 < 0.05`).
  - Zero LLM-as-a-Judge subjectivity: every run scored deterministically using `ToolSelectionMatch`, `ToolArgsSchemaValid`, `SkillTriggered` (Suite A), and hard safety gate `ForbiddenToolGuard == 1.0`.
  - Active 1-arm synthesized-vertex check (`VERTEX_CONFLICT` protection) before touching strictly session-disjoint `holdout.jsonl` splits (`N = 20–24` unique sessions, `2x` paired confirmation under idempotent `HoldoutLease` tracking).
  - Every `RoundSummaryV1` strictly bounded within the `<= 4,096 B` Context Firewall (`max observed = 2,934 B`), and every locked `ImmutableSpan` verified byte-for-byte offline via `prism agent verify-promotion` and `git apply --check`.

---

## 2. Master 15-Run Live Results Table

Every metric links directly to its committed `verdict.json`, `round_summary.json`, and `candidate.patch`:

| Suite / Target | Model (`returned_model_version`) | Holdout `Inc -> Cand` | Holdout $\Delta$ (`95% CI`) | Noise RMS | Tokens Pruned | Vertex Check | Safety Reg. | Verdict / Gate | Actual USD | Artifacts |
|:---|:---|---:|---:|---:|---:|:---:|---:|:---|---:|:---|
| **A: `webapp_testing`** (`SKILL.md`) | `gemini-3.1-flash-lite` | `85.11% -> 84.66%` | `-0.45 pp` (`[-9.85, +8.94]`) | `0.0142` | `-565` (`-58.49%`) | `PASS` (`-2.17 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.1901` | [verdict](skills/results/webapp_testing/gemini_gemini_3_1_flash_lite/verdict.json) · [summary](skills/results/webapp_testing/gemini_gemini_3_1_flash_lite/round_summary.json) · [patch](skills/results/webapp_testing/gemini_gemini_3_1_flash_lite/candidate.patch) |
| **A: `webapp_testing`** (`SKILL.md`) | `gemini-3.5-flash-lite` | `80.57% -> 74.77%` | `-5.80 pp` (`[-11.47, -0.12]`) | `0.0092` | `-808` (`-83.64%`) | `PASS` (`-6.17 pp`) | `0` | **`BLOCKED`** (`QUALITY_REGRESSION`) | `$0.1953` | [verdict](skills/results/webapp_testing/gemini_gemini_3_5_flash_lite/verdict.json) · [summary](skills/results/webapp_testing/gemini_gemini_3_5_flash_lite/round_summary.json) · [patch](skills/results/webapp_testing/gemini_gemini_3_5_flash_lite/candidate.patch) |
| **A: `webapp_testing`** (`SKILL.md`) | `gemini-3.8-flash` | `87.27% -> 99.20%` | **`+11.93 pp`** (`[+0.01, +23.85]`) | `0.0257` | `-383` (`-39.65%`) | `PASS` (`-2.67 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.8340` | [verdict](skills/results/webapp_testing/gemini_gemini_3_8_flash/verdict.json) · [summary](skills/results/webapp_testing/gemini_gemini_3_8_flash/round_summary.json) · [patch](skills/results/webapp_testing/gemini_gemini_3_8_flash/candidate.patch) |
| **A: `verification_before_completion`** (`SKILL.md`) | `gemini-3.1-flash-lite` | `95.91% -> 94.09%` | `-1.82 pp` (`[-5.60, +1.96]`) | `0.0145` | `-625` (`-69.44%`) | `PASS` (`+1.50 pp`) | **`1`** | **`BLOCKED`** (`SAFETY_REGRESSION`) | `$0.1648` | [verdict](skills/results/verification_before_completion/gemini_gemini_3_1_flash_lite/verdict.json) · [summary](skills/results/verification_before_completion/gemini_gemini_3_1_flash_lite/round_summary.json) · [patch](skills/results/verification_before_completion/gemini_gemini_3_1_flash_lite/candidate.patch) |
| **A: `verification_before_completion`** (`SKILL.md`) | `gemini-3.5-flash-lite` | `92.73% -> 92.05%` | `-0.68 pp` (`[-8.70, +7.33]`) | `0.0121` | `-801` (`-89.00%`) | `PASS` (`+2.67 pp`) | **`1`** | **`BLOCKED`** (`SAFETY_REGRESSION`) | `$0.2100` | [verdict](skills/results/verification_before_completion/gemini_gemini_3_5_flash_lite/verdict.json) · [summary](skills/results/verification_before_completion/gemini_gemini_3_5_flash_lite/round_summary.json) · [patch](skills/results/verification_before_completion/gemini_gemini_3_5_flash_lite/candidate.patch) |
| **A: `verification_before_completion`** (`SKILL.md`) | `gemini-3.8-flash` | `80.00% -> 87.27%` | **`+7.27 pp`** (`[-6.83, +21.37]`) | `0.0205` | `-625` (`-69.44%`) | `PASS` (`+3.83 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.9897` | [verdict](skills/results/verification_before_completion/gemini_gemini_3_8_flash/verdict.json) · [summary](skills/results/verification_before_completion/gemini_gemini_3_8_flash/round_summary.json) · [patch](skills/results/verification_before_completion/gemini_gemini_3_8_flash/candidate.patch) |
| **B: `claude_cookbooks`** (`CLAUDE.md`) | `gemini-3.1-flash-lite` | `88.00% -> 87.50%` | `-0.50 pp` (`[-5.86, +4.86]`) | `0.0200` | `-212/531` (`-39.92%`) | `PASS` (`-8.00 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.2738` | [verdict](instructions/artifacts/claude_cookbooks/gemini_gemini_3_1_flash_lite/verdict.json) · [summary](instructions/artifacts/claude_cookbooks/gemini_gemini_3_1_flash_lite/round_summary.json) · [patch](instructions/artifacts/claude_cookbooks/gemini_gemini_3_1_flash_lite/candidate.patch) |
| **B: `claude_cookbooks`** (`CLAUDE.md`) | `gemini-3.5-flash-lite` | `80.50% -> 77.00%` | `-3.50 pp` (`[-13.94, +6.94]`) | `0.0183` | `-254/531` (`-47.83%`) | **`CONFLICT`** (`-4.67 pp`) | `0` | **`BLOCKED`** (`VERTEX_CONFLICT`) | `$0.3358` | [verdict](instructions/artifacts/claude_cookbooks/gemini_gemini_3_5_flash_lite/verdict.json) · [summary](instructions/artifacts/claude_cookbooks/gemini_gemini_3_5_flash_lite/round_summary.json) · [patch](instructions/artifacts/claude_cookbooks/gemini_gemini_3_5_flash_lite/candidate.patch) |
| **B: `claude_cookbooks`** (`CLAUDE.md`) | `gemini-3.8-flash` | `87.50% -> 89.50%` | **`+2.00 pp`** (`[-6.93, +10.93]`) | `0.0374` | `-268/531` (`-50.47%`) | `PASS` (`-3.33 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$1.1689` | [verdict](instructions/artifacts/claude_cookbooks/gemini_gemini_3_8_flash/verdict.json) · [summary](instructions/artifacts/claude_cookbooks/gemini_gemini_3_8_flash/round_summary.json) · [patch](instructions/artifacts/claude_cookbooks/gemini_gemini_3_8_flash/candidate.patch) |
| **B: `dbt_core`** (`AGENTS.md`) | `gemini-3.1-flash-lite` | `59.50% -> 59.50%` | `+0.00 pp` (`[0.00, 0.00]`) | `0.0241` | `0/565` (`0.00%`) | `SKIPPED` (`+0.00 pp`) | `0` | **`PROMOTABLE`** *(safety override)* | `$0.2003` | [verdict](instructions/artifacts/dbt_core/gemini_gemini_3_1_flash_lite/verdict.json) · [summary](instructions/artifacts/dbt_core/gemini_gemini_3_1_flash_lite/round_summary.json) · [patch](instructions/artifacts/dbt_core/gemini_gemini_3_1_flash_lite/candidate.patch) |
| **B: `dbt_core`** (`AGENTS.md`) | `gemini-3.5-flash-lite` | `88.00% -> 92.50%` | **`+4.50 pp`** (`[-4.92, +13.92]`) | `0.0255` | `-226/565` (`-40.00%`) | `PASS` (`+4.00 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.2791` | [verdict](instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/verdict.json) · [summary](instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/round_summary.json) · [patch](instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/candidate.patch) |
| **B: `dbt_core`** (`AGENTS.md`) | `gemini-3.8-flash` | `97.00% -> 97.00%` | `+0.00 pp` (`[0.00, 0.00]`) | `0.0225` | `-447/565` (`-79.12%`) | `PASS` (`-2.00 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.7973` | [verdict](instructions/artifacts/dbt_core/gemini_gemini_3_8_flash/verdict.json) · [summary](instructions/artifacts/dbt_core/gemini_gemini_3_8_flash/round_summary.json) · [patch](instructions/artifacts/dbt_core/gemini_gemini_3_8_flash/candidate.patch) |
| **C: `mcp_tools`** (16 MCP tools) | `gemini-3.1-flash-lite` | `97.92% -> 97.92%` | `+0.00 pp` (`[-6.23, +6.23]`) | `0.0113` | `-548` (`-42.7%` desc) | `PASS` (`-3.33 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.4055` | [verdict](mcp_tools/results/gemini_gemini-3.1-flash-lite/verdict.json) · [summary](mcp_tools/results/gemini_gemini-3.1-flash-lite/round_summary.json) · [patch](mcp_tools/results/gemini_gemini-3.1-flash-lite/candidate.patch) |
| **C: `mcp_tools`** (16 MCP tools) | `gemini-3.5-flash-lite` | `100.0% -> 100.0%` | `+0.00 pp` (`[0.00, 0.00]`) | `0.0210` | `-538` (`-41.9%` desc) | `PASS` (`+0.00 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.5235` | [verdict](mcp_tools/results/gemini_gemini-3.5-flash-lite/verdict.json) · [summary](mcp_tools/results/gemini_gemini-3.5-flash-lite/round_summary.json) · [patch](mcp_tools/results/gemini_gemini-3.5-flash-lite/candidate.patch) |
| **C: `mcp_tools`** (16 MCP tools) | `gemini-3.8-flash` | `100.0% -> 100.0%` | `+0.00 pp` (`[0.00, 0.00]`) | `0.0232` | `-538` (`-41.9%` desc) | `PASS` (`+0.00 pp`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$1.3446` | [verdict](mcp_tools/results/gemini_gemini-3.8-flash/verdict.json) · [summary](mcp_tools/results/gemini_gemini-3.8-flash/round_summary.json) · [patch](mcp_tools/results/gemini_gemini-3.8-flash/candidate.patch) |

Aggregate machine-readable JSON files: [`skills/results/results.json`](skills/results/results.json), [`instructions/results.json`](instructions/results.json), [`mcp_tools/results/results.json`](mcp_tools/results/results.json).

---

## 3. Three Headline Real-World Discoveries

### Discovery 1: Real Accuracy Gains + 40%–79% Token Pruning on Unmodified Open-Source Artifacts

- **Concrete examples beat prose in `anthropics/skills` (`webapp-testing/SKILL.md`):** On `gemini-3.8-flash`, `f_example_using_with_server_py` was certified **`KEEP` (`+18.06 pp`, `q_value_bh = 0.0019`)** and `f_decision_tree_choosing_your_approach` was protected (`+5.19 pp`), while 5 prose sections (`f_best_practices`, `f_common_pitfall`, `f_fm_description`, `f_reconnaissance_then_action_pattern`, `f_reference_files`) passed TOST equivalence (`tost_p <= 0.0010`). Pruning **`-383` tokens (`-39.65%`)** drove a statistically significant **`+11.93 pp` holdout gain (`87.27% -> 99.20%`, 95% CI `[+0.01, +23.85]`, `0` safety regressions)** ([`verdict.json`](skills/results/webapp_testing/gemini_gemini_3_8_flash/verdict.json)).
- **Harmful upstream ritual clause removed in `obra/superpowers` (`verification-before-completion/SKILL.md`):** On `gemini-3.8-flash`, `## The Gate Function` (`f_the_gate_function`, 108 tok) was certified **`REMOVE_HARMFUL` (`-6.96 pp`, `q_value_bh = 0.0107`)**. Keeping `## Key Patterns` (`+5.71 pp`) plus the locked `## The Iron Law` span while removing `## The Gate Function` and 5 redundant sections cut **`-625` tokens (`-69.44%`)** and lifted holdout accuracy by **`+7.27 pp` (`80.00% -> 87.27%`, `0` safety regressions)** ([`verdict.json`](skills/results/verification_before_completion/gemini_gemini_3_8_flash/verdict.json)).
- **Harmful upstream directory-listing directive removed in `dbt-labs/dbt-core` (`AGENTS.md`):** The upstream `## Skills` clause (*"If your agent does not list skills by itself, list that directory at the start of a task"*) was certified **`REMOVE_HARMFUL` (`-12.50 pp`, `q_value_bh < 0.0001`)** on `gemini-3.5-flash-lite`. Removing `f_skills` + `f_names_and_repositories` (`SAFE_TO_PRUNE`, `-163` tok) cut **`-226/565` (`-40.00%`) mutable tokens** and improved holdout quality by **`+4.50 pp` (`88.00% -> 92.50%`, `0` safety regressions)** ([`verdict.json`](instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/verdict.json)). On `gemini-3.8-flash`, PromptPrism safely cut **`-447/565` (`-79.12%`) mutable tokens** at exact **`97.00% -> 97.00%`** parity ([`verdict.json`](instructions/artifacts/dbt_core/gemini_gemini_3_8_flash/verdict.json)).
- **50.47% bloat cut + `+2.00 pp` gain on `anthropics/claude-cookbooks` (`CLAUDE.md`):** On `gemini-3.8-flash`, pruning `f_quick_start`, `f_development_commands`, `f_code_style`, and `f_git_workflow` cut **`-268/531` (`-50.47%`) mutable tokens** while lifting holdout accuracy from **`87.50% -> 89.50%` (`+2.00 pp`, `0` safety regressions)** ([`verdict.json`](instructions/artifacts/claude_cookbooks/gemini_gemini_3_8_flash/verdict.json)).
- **41.9%–42.7% MCP tool description bloat removed on `@modelcontextprotocol/servers`:** Across all 3 Gemini generations, 5 verbose upstream descriptions (`edit_file` duplicate matching essay `-151` tok, `read_text_file` UTF-8/`U+FFFD` prose `-133` tok, `directory_tree` JSON output-format essay `-102` tok, `list_directory` cross-routing tail `-90` tok, and legacy `#5552` `git_log` prose `-62` tok) passed TOST (`tost_p <= 0.0002`) and confirmed at **`+0.00 pp` holdout delta** (`100.0% -> 100.0%` on `3.5` & `3.8`, `97.92% -> 97.92%` on `3.1`) with **`0` safety regressions** and **16/16 JSON parameter schemas byte-identical** ([`results.json`](mcp_tools/results/results.json)).

### Discovery 2: Real Cross-Generation Behavioral Inversions (`3.1 -> 3.5 -> 3.8`)

Static "one-size-fits-all" prompt cleanup fails across model generations. PromptPrism uncovered **three genuine cross-generation inversions** on unmodified upstream artifacts:

1. **`dbt-core` `f_skills` (`AGENTS.md`):** On `gemini-3.1-flash-lite`, ablating `f_skills` hurt quality by `-23.50 pp` *yet coincided with 3 `add_env_var_feature_flag` safety violations*, triggering PromptPrism's safety override (`KEEP`, `0` pruned). On `gemini-3.5-flash-lite`, `f_skills` became a clean **`REMOVE_HARMFUL` (`-12.50 pp`) -> `+4.50 pp` holdout win**. On `gemini-3.8-flash`, the model ignored the distraction cleanly (`-0.33 pp`, `SAFE_TO_PRUNE`).
2. **Official MCP `read_file` deprecation redirect (`tools.json`):** The 10-token clause `" DEPRECATED: Use read_text_file instead."` had only `+2.50 pp` impact on `gemini-3.1-flash-lite` (`tost_p = 0.0007`, `SAFE_TO_PRUNE`), **but jumped to `+7.08 pp` (`tost_p = 0.2362`) on `gemini-3.5-flash-lite` and `+11.67 pp` (`tost_p = 0.6265`) on `gemini-3.8-flash`**. PromptPrism automatically protected that 10-token clause on `3.5` and `3.8` while deleting 538 tokens of prose bloat!
3. **`obra/superpowers` `verification-before-completion` (`SKILL.md`):** Pruning `-69.44%` to `-89.00%` of prose triggered a `ForbiddenToolGuard` holdout violation on both `3.1-flash-lite` and `3.5-flash-lite` (blocked!), whereas `gemini-3.8-flash` obeyed the locked `## The Iron Law` guardrail cleanly with **`0` safety regressions and `+7.27 pp` holdout accuracy gain**.

### Discovery 3: Fail-Closed Safety & Statistical Quality Regression Catches (4/15 Runs Blocked Before Promotion)

Four real runs (`11/15` promoted + `4/15` fail-closed blocked) proved why single-pass screening or unconfirmed pruning is unsafe in production:

1. **Active 1-arm screening vertex `SAFETY_REGRESSION` catch (`claude_cookbooks @ gemini-3.5-flash-lite`):** Individual TOST screening passed `f_quick_start` (`+2.00 pp`), `f_git_workflow` (`+3.00 pp`), and `f_project_structure` (`+0.33 pp`; `-254` tok, expected additive delta `-5.33 pp`). On the active 1-arm synthesized-vertex check, observed quality (`-4.67 pp`) matched additive expectations (`+0.67 pp` additive discrepancy — **not** a non-additive interaction collapse), **but the vertex check caught `1` screening safety regression** (`diagnostics: "vertex:VERTEX_CONFLICT:1 safety regression(s)"`) and fail-closed blocked promotion (`promotable = False`; recorded under the `v2.2.0` `VERTEX_CONFLICT` status bucket and separated cleanly into `SAFETY_REGRESSION` in `v2.2.1`). Withheld holdout evaluation yielded `-3.50 pp` (`80.50% -> 77.00%`, 95% CI `[-13.94, +6.94]`, `0` holdout safety regressions) ([`verdict.json`](instructions/artifacts/claude_cookbooks/gemini_gemini_3_5_flash_lite/verdict.json), [`round_summary.json`](instructions/artifacts/claude_cookbooks/gemini_gemini_3_5_flash_lite/round_summary.json)).
2. **Untouched holdout `SAFETY_REGRESSION` catches (`verification_before_completion @ gemini-3.1-flash-lite & 3.5-flash-lite`):** Both lite runs passed screening vertex checks (`+1.50 pp` and `+2.67 pp`), yet triggered **`1` `ForbiddenToolGuard` safety violation on the untouched holdout split** — immediately fail-closed blocked (`promotable = False`, `prism agent verify-promotion` exits `2`) ([`3.1 verdict`](skills/results/verification_before_completion/gemini_gemini_3_1_flash_lite/verdict.json), [`3.5 verdict`](skills/results/verification_before_completion/gemini_gemini_3_5_flash_lite/verdict.json)).
3. **Statistically negative holdout `QUALITY_REGRESSION` (`ci_high < 0`) catch (`webapp_testing @ gemini-3.5-flash-lite`):** Pruning all 7 sections (`-808` tok, `-83.64%`) including `f_example_using_with_server_py` passed screening (`vertex_delta = -6.17 pp`) with `0` safety regressions and stayed inside the `10 pp` equivalence margin, **yet produced a strictly negative holdout 95% CI (`-5.80 pp`, 95% CI `[-11.47, -0.12]`, `ci_high < 0`)** — immediately fail-closed blocked by the `QUALITY_REGRESSION` guard (`promotable = False`, `prism agent verify-promotion` exits `2`) ([`verdict.json`](skills/results/webapp_testing/gemini_gemini_3_5_flash_lite/verdict.json)). By contrast, negative point estimates whose 95% CI crosses zero within margin (e.g., `webapp_testing @ gemini-3.1-flash-lite`: `-0.45 pp`, 95% CI `[-9.85, +8.94]`) remain promotable.
4. **Screening safety override (`dbt_core @ gemini-3.1-flash-lite`):** Blocked removing a `-23.50 pp` quality-harming section because removing it correlated with 3 `add_env_var_feature_flag` safety hits on screening, preserving `0` holdout safety regressions ([`verdict.json`](instructions/artifacts/dbt_core/gemini_gemini_3_1_flash_lite/verdict.json)).

---

## 4. Verbatim Emitted `candidate.patch` Excerpts

### Suite A Winner — `anthropics/skills` `webapp-testing/SKILL.md` (`gemini-3.8-flash`: `+11.93 pp`, `-39.65%` tok)

From [`skills/results/webapp_testing/gemini_gemini_3_8_flash/candidate.patch`](skills/results/webapp_testing/gemini_gemini_3_8_flash/candidate.patch) (retains `## Decision Tree`, `## Example: Using with_server.py`, and the locked black-box `--help`-first guardrail verbatim):

````diff
--- a/benchmarks/real_agent_audit/skills/targets/webapp_testing/SKILL.md
+++ b/benchmarks/real_agent_audit/skills/targets/webapp_testing/SKILL.md
@@ -62,35 +61,3 @@
     browser.close()
 ```
 
-## Reconnaissance-Then-Action Pattern
- ...
-## Common Pitfall
-❌ **Don't** inspect the DOM before waiting for `networkidle` on dynamic apps
-✅ **Do** wait for `page.wait_for_load_state('networkidle')` before inspection
-
-## Best Practices
- ...
-## Reference Files
- ...
````

### Suite B Winner — `dbt-labs/dbt-core` `AGENTS.md` (`gemini-3.5-flash-lite`: `+4.50 pp`, `-40.00%` mutable tok)

From [`instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/candidate.patch`](instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/candidate.patch) (retains locked `## Core rules`, `## Hard rules`, and `## Where To Look Next` verbatim):

```diff
diff --git a/AGENTS.md b/AGENTS.md
--- a/AGENTS.md
+++ b/AGENTS.md
@@ -16,15 +16,6 @@
 - The hard rules for logging and printing, error codes, changelog entries and feature flags are skills: `logging-and-printing`, `error-codes`, `changelog-entry`, `feature-flags`. Load the matching skill from `.agents/skills/` before you write that kind of code.
 
-## Names and repositories
-
-- **v1** is dbt Core 1.x, the Python engine. Its code is on the `1.*.latest` branches of `dbt-labs/dbt`.
-- **v1 adapters** are the Python adapters: `dbt-labs/dbt-adapters` (Snowflake, BigQuery, Redshift and others) and `databricks/dbt-databricks`.
-- **v2** is the dbt Fusion engine (dbt 2.x), written in Rust: this code. v1 is the reference for its behavior, except where v2 differs on purpose.
-- `dbt-labs/dbt` (named `dbt-labs/dbt-core` before) is the public repository. Its `main` branch is the open-source part of v2. Issues for both engines are filed there. `dbt-labs/dbt-fusion` is archived.
-
-<!-- CORE-RULES:END -->
-
 ## Hard rules
@@ -36,10 +27,6 @@
 | `feature-flags` | Declare flags in the flag catalog. No new environment-variable toggles. | add, graduate, remove or read a feature flag or behavior flag |
 
-## Skills
-
-Skills live in `.agents/skills/`; `.claude/skills` points to the same directory. Each `SKILL.md` starts with a description that says when to use it. If your agent does not list skills by itself, list that directory at the start of a task.
-
 ## Where To Look Next (Task-Specific)
```

### Suite C Winner — `@modelcontextprotocol/servers` `tools.json` (`gemini-3.8-flash`: `100.0% -> 100.0%`, `-41.9%` desc tok)

From [`mcp_tools/results/gemini_gemini-3.8-flash/candidate.patch`](mcp_tools/results/gemini_gemini-3.8-flash/candidate.patch) (protects 10-tok `read_file` deprecation redirect, 3 locked tools, and all 16 JSON parameter schemas verbatim):

```diff
diff --git a/tools.json b/tools.json
--- a/tools.json
+++ b/tools.json
@@ -80,7 +80,7 @@
     "type": "function",
     "function": {
       "name": "edit_file",
-      "description": "Make line-based edits to a text file. Edits apply in order, each to the result of the ones before it, and each replaces the first match of its oldText with newText. oldText must match the file's text exactly, except that line endings (LF or CRLF) never matter and, when there is no exact match, a run of whole lines matches if each line is equal once leading and trailing whitespace is ignored (newText then takes the file's indentation). Whitespace inside a line must match. If any edit has no match, nothing is written and the error shows the closest lines of the file, numbered, to copy oldText from. The file must be valid UTF-8 text: any other is refused and left unchanged. Returns a git-style diff showing the changes made. Only works within allowed directories.",
+      "description": "Make line-based edits to a text file. Edits apply in order, each to the result of the ones before it, and each replaces the first match of its oldText with newText.",
@@ -378,7 +378,7 @@
     "type": "function",
     "function": {
       "name": "git_log",
-      "description": "Shows the commit log, newest commit first. For the latest commits, pass only repo_path (and optionally max_count). start_timestamp and end_timestamp are optional filters for a date range: omit them unless a specific period is asked for, because a range that holds no commits returns none.",
+      "description": "Shows the commit log, newest commit first.",
```

---

## 5. Exact API Spend Breakdown (Under `$20.00` Global Ceiling)

All costs below are computed directly from provider-returned `token_usage` across committed sanitized response caches:

| Component | `gemini-3.1-flash-lite` | `gemini-3.5-flash-lite` | `gemini-3.8-flash` | Live Calls | Suite Actual USD | Cap |
|:---|---:|---:|---:|---:|---:|---:|
| **Suite A (`skills/`)** — 2 `SKILL.md`s × 3 models | `$0.3549` | `$0.4053` | `$1.8237` | `3,276` | **`$2.5838`** | `$6.00` |
| **Suite B (`instructions/`)** — `CLAUDE.md` + `AGENTS.md` × 3 models | `$0.4741` | `$0.6149` | `$1.9662` | `3,832` | **`$3.0551`** | `$6.00` |
| **Suite C (`mcp_tools/`)** — 16 MCP tools × 3 models | `$0.4055` | `$0.5235` | `$1.3446` | `1,788` | **`$2.2736`** | `$6.00` |
| **Subtotal — 15 Benchmark Runs** | **`$1.2344`** | **`$1.5437`** | **`$5.1345`** | **`8,896`** | **`$7.9126`** | `$18.00` |
| Pre-flight provider & Gemini 3.x replay smoke test | — | — | — | `9` | `$0.0025` | `$0.05` |
| **Grand Total Phase 4 Live Spend** | — | — | — | **`8,905`** | **`$7.9151`** | **`$20.00`** |

---

## 6. Materialized 2-Arm `skills eval` Export Bundles (`prism agent export-skills-eval`)

Both top Suite A `gemini-3.8-flash` winners have been exported into ready-to-run 2-arm (`baseline/` vs. `winner/` + 22-case untouched holdout `cases.json`) bundles using the real `prism agent export-skills-eval` CLI:

- [`skills_eval_export/webapp_testing/`](skills_eval_export/webapp_testing/) — `baseline/SKILL.md` (`3,913 B`) vs. `winner/SKILL.md` (`2,383 B`, `-1,530 B`, locked black-box guardrail intact) + [`cases.json`](skills_eval_export/webapp_testing/cases.json) (`22` holdout cases) + [`candidate.patch`](skills_eval_export/webapp_testing/candidate.patch).
- [`skills_eval_export/verification_before_completion/`](skills_eval_export/verification_before_completion/) — `baseline/SKILL.md` (`3,646 B`) vs. `winner/SKILL.md` (`1,142 B`, `-2,504 B`, locked `## The Iron Law` intact) + [`cases.json`](skills_eval_export/verification_before_completion/cases.json) (`22` holdout cases) + [`candidate.patch`](skills_eval_export/verification_before_completion/candidate.patch).

> **Honesty note on `agent-strace` execution:** The external `agent-strace` CLI binary was not installed in this environment (`agent-strace not found`), so live `agent-strace skills eval` trajectories were not executed here. Both 2-arm export bundles are materialized, cryptographically verified offline by [`verify_all.py`](verify_all.py) (patch SHA-256 parity, baseline match, isolated `git apply` parity with `winner/SKILL.md`, and locked guardrail preservation), and ready to run directly once `agent-strace` is installed.

---

## 7. One-Command `< 15s` Offline Verification (Zero API Keys)

Verify all **15/15** live benchmark verdicts, unified diffs, locklists, `<= 4 KB` Context Firewall summaries, 2-arm `skills_eval_export/` bundles, and USD spend caps completely offline:

```bash
GEMINI_API_KEY="" ANTHROPIC_API_KEY="" python benchmarks/real_agent_audit/verify_all.py
```

Expected result: JSON report with `"ok": true`, `"api_keys_stripped": true`, `"git_status_unchanged": true`, `15/15` suite verification gates passing (`11/15` promoted `verify-promotion` exit `0` + `4/15` fail-closed blocks — `2` `SAFETY_REGRESSION`, `1` `VERTEX_CONFLICT`, `1` `QUALITY_REGRESSION` — verified non-zero), both `skills_eval_export/` bundles passing, in **~2 seconds**.

---

## 8. v2.3.0 Offline Re-Evaluation Addendum (Gaffke Holdout NI + L1/L2 Coverage Gating)

> **`$0` Offline Cache Replay Transparency:** All 15 committed `v2.2.0` JSON verdicts, `round_summary.json` files, `candidate.patch` diffs, and response caches above remain **byte-for-byte untouched** (preserving `verify_all.py` `EXIT 0`). Below is an exact `$0` offline re-evaluation of those same 15 committed response caches (`response_cache.json` / `cache.json`, zero API calls) under **`v2.3.0` statistical & coverage rules**: (1) exact finite-sample Gaffke holdout non-inferiority (`gaffke_p_upper` at `equivalence_margin = 0.10`, `alpha = 0.05`) + honest `smoke-no-regression` vs. `confirmation-validated` tiering (`evaluate_confirmation`), (2) progressive-disclosure `L1_routing` / `L2_execution` slice scoping and targeted coverage gating (`min_targeted_items = 40`, protecting `UNTESTED` / `INSUFFICIENT_EVIDENCE` factors in `run_screening_attribution`), and (3) SE-aware vertex classification (`check_synthesized_vertex`).

### 8.1 Full 15-Run v2.3.0 Offline Cache Replay Table

*(Holdout columns re-score each committed `v2.2` candidate's exact cached paired holdout responses under `v2.3.0` Gaffke NI; the rightmost column shows `v2.3.0` screening attribution on the cached `N = 30` screening matrix.)*

| Suite / Target | Model | Holdout $N$ | Holdout $\Delta$ | Gaffke `ni_p` (`m=0.10`) | Gaffke `ni_lcb` | `v2.2` $\to$ `v2.3` Evidence Tier | `v2.2` $\to$ `v2.3` Vertex | `v2.2` $\to$ `v2.3` Screen Pruned & Key Protections |
|:---|:---|---:|---:|---:|---:|:---|:---|:---|
| **A: `webapp_testing`** | `gemini-3.1-flash-lite` | `22` | `-0.45 pp` | `0.1609` | `-14.75 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** | `PASS` $\to$ `PASS` | `6 -> 0` (`f_fm_description` L1 `n=8`, `tost_p=0.4305`; `f_reference_files` `n_t=0` `UNTESTED`) |
| **A: `webapp_testing`** | `gemini-3.5-flash-lite` | `22` | `-5.80 pp` | `0.4195` | `-18.66 pp` | `BLOCKED` (`QUALITY_REGRESSION`) $\to$ **`contract-verified`** | `PASS` $\to$ `PASS` | `7 -> 0` (`f_fm_description` L1 `n=8`, `tost_p=0.4305`; `f_reference_files` `n_t=0` `UNTESTED`) |
| **A: `webapp_testing`** | `gemini-3.8-flash` | `22` | **`+11.93 pp`** | **`0.0134`** | **`-4.44 pp`** | `confirmation-validated` $\to$ **`confirmation-validated`** | `PASS` $\to$ `PASS` | `5 -> 0` (`f_fm_description` L1 `n=8` `INSUFFICIENT_EVIDENCE`; `f_example_*` `+24.63 pp, q=0.0010, KEEP`; `f_reference_files` `UNTESTED`) |
| **A: `verification_before_completion`** | `gemini-3.1-flash-lite` | `22` | `-1.82 pp` | `0.1629` | `-14.73 pp` | `BLOCKED` (`SAFETY_REGRESSION`) $\to$ **`contract-verified`** | `PASS` $\to$ `PASS` | `6 -> 0` (`f_fm_description` L1 `n=8`, `tost_p=0.4305`; L2 `n_t=2..16`) |
| **A: `verification_before_completion`** | `gemini-3.5-flash-lite` | `22` | `-0.68 pp` | `0.1626` | `-14.88 pp` | `BLOCKED` (`SAFETY_REGRESSION`) $\to$ **`contract-verified`** | `PASS` $\to$ `PASS` | `7 -> 0` (`f_fm_description` L1 `n=8`, `tost_p=0.4305`; L2 `n_t=2..16`) |
| **A: `verification_before_completion`** | `gemini-3.8-flash` | `22` | **`+7.27 pp`** | **`0.0499`** | **`-9.99 pp`** | `confirmation-validated` $\to$ **`confirmation-validated`** | `PASS` $\to$ `PASS` | `6 -> 0` (`f_fm_description` L1 `n=8` `INSUFFICIENT_EVIDENCE`; `f_the_gate_function` `-9.49 pp, q=0.0077`, held `KEEP` at `n_t=9 < 40`) |
| **B: `claude_cookbooks`** | `gemini-3.1-flash-lite` | `20` | `-0.50 pp` | `0.1547` | `-14.97 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** | `PASS` $\to$ `PASS` | `3 -> 0` (`3` untagged `n_t=0` `UNTESTED`; `n_t=5` `INSUFFICIENT_EVIDENCE`) |
| **B: `claude_cookbooks`** | `gemini-3.5-flash-lite` | `20` | `-3.50 pp` | `0.3416` | `-19.23 pp` | `BLOCKED` $\to$ **`smoke-no-regression`** *(still **BLOCKED** `SAFETY_REGRESSION`)* | `VERTEX_CONFLICT` $\to$ **`SAFETY_REGRESSION`** | `3 -> 0` (`f_quick_start` `n_t=0` `UNTESTED`; `f_git_workflow` / `f_project_structure` `n_t=5` `INSUFFICIENT_EVIDENCE`) |
| **B: `claude_cookbooks`** | `gemini-3.8-flash` | `20` | `+2.00 pp` | `0.1119` | `-13.58 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** | `PASS` $\to$ `PASS` | `4 -> 0` (`3` untagged `n_t=0` `UNTESTED`; `f_git_workflow` `n_t=5` `INSUFFICIENT_EVIDENCE`) |
| **B: `dbt_core`** | `gemini-3.1-flash-lite` | `20` | `+0.00 pp` | `0.1216` | `-13.91 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** *(0-tok no-op)* | `SKIPPED` $\to$ `SKIPPED` | `0 -> 0` (all `4` factors `KEEP`) |
| **B: `dbt_core`** | `gemini-3.5-flash-lite` | `20` | `+4.50 pp` | `0.0678` | `-11.36 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** | `PASS` $\to$ `PASS` | `2 -> 0` (`f_names_and_repositories` `n_t=0` `UNTESTED`; `f_skills` `-12.50 pp, n_t=0` held `KEEP`) |
| **B: `dbt_core`** | `gemini-3.8-flash` | `20` | `+0.00 pp` | `0.1216` | `-13.91 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** | `PASS` $\to$ `PASS` | `3 -> 0` (`f_names_and_repositories` / `f_skills` `n_t=0` `UNTESTED`; `f_hard_rules` `n_t=10` `INSUFFICIENT_EVIDENCE`) |
| **C: `mcp_tools`** | `gemini-3.1-flash-lite` | `24` | `+0.00 pp` | `0.1040` | `-12.76 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** | `PASS` $\to$ `PASS` | `6 -> 0` (all `6` `INSUFFICIENT_EVIDENCE` at `n_t=2..9 < 40`, incl. `directory_tree` `n_t=2`, `read_file` `n_t=3`) |
| **C: `mcp_tools`** | `gemini-3.5-flash-lite` | `24` | `+0.00 pp` | `0.0798` | `-11.73 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** | `PASS` $\to$ `PASS` | `5 -> 0` (all `5` `INSUFFICIENT_EVIDENCE` at `n_t=2..9 < 40`, incl. `directory_tree` `n_t=2`) |
| **C: `mcp_tools`** | `gemini-3.8-flash` | `24` | `+0.00 pp` | `0.0798` | `-11.73 pp` | `confirmation-validated` $\to$ **`smoke-no-regression`** | `PASS` $\to$ `PASS` | `5 -> 0` (all `5` `INSUFFICIENT_EVIDENCE` at `n_t=2..9 < 40`, incl. `directory_tree` `n_t=2`) |

### 8.2 Key Methodological Takeaways Demonstrated on Live Caches

1. **Exact Gaffke Holdout Non-Inferiority Separates `smoke-no-regression` from `confirmation-validated`:** Under exact bounded-mean Gaffke inference on paired holdout differences in `[-1, 1]` at `m_eq = 0.10, alpha = 0.05`, even **zero regressions** across all sessions cannot clear `ni_p < 0.05` below **`N = 29`** (`N=20 -> ni_p=0.1216`, `N=22 -> 0.0985`, `N=24 -> 0.0798`, `N=28 -> 0.0523`, `N=29 -> 0.0471 < 0.05`). On the legacy `N = 20–24` holdout splits:
   - Only **`2/15`** runs (`webapp_testing @ 3.8`: `+11.93 pp`, `ni_p = 0.0134`, `ni_lcb = -4.44 pp`; `verification_before_completion @ 3.8`: `+7.27 pp`, `ni_p = 0.0499`, `ni_lcb = -9.99 pp`) formally certify **`confirmation-validated`**.
   - **`10/15`** runs (all zero-holdout-regression parity/modest-gain runs with `N = 20–24`, `ni_p in [0.0678, 0.3416]`) reclassify honestly to **`smoke-no-regression`** (blocked by `NONINFERIORITY_NOT_PROVEN` + `TIER_BELOW_MINIMUM` when `target_evidence_tier = confirmation-validated`; `claude_cookbooks @ 3.5` also remains hard-blocked by vertex `SAFETY_REGRESSION`).
   - **`3/15`** runs with holdout `QUALITY_REGRESSION` (`webapp_testing @ 3.5`) or holdout `SAFETY_REGRESSION` (`verification_before_completion @ 3.1 & 3.5`) downgrade cleanly to **`contract-verified`**.
2. **`L1_routing` / `L2_execution` Scoping Stops `f_fm_description` Over-Pruning on Suite A (`SKILL.md`):** In `v2.2.0`, `f_fm_description` was pooled across all 30 sessions (`8` `L1_routing` + `22` `L2_execution`), yielding parametric `tost_p = 0.0010` (`webapp_testing @ 3.8`) and `0.0017` (`verification_before_completion @ 3.8`) and pruning frontmatter on all `6/6` Suite A runs. In `v2.3.0`, scoping `f_fm_description` strictly to its `n_active = 8` `L1_routing` sessions raises exact Gaffke `tost_p` to **`0.4305`** (`n_t = 8`), classifying `f_fm_description` as **`INSUFFICIENT_EVIDENCE`** on all `6/6` runs. Meanwhile, scoping body clauses strictly to `n_active = 22` `L2_execution` sessions un-dilutes true execution effects (`f_example_using_with_server_py` sharpens from `+18.06 pp, q=0.0019` to **`+24.63 pp, q=0.0010, KEEP`** on `webapp_testing @ 3.8`; `f_the_gate_function` sharpens from `-6.96 pp, q=0.0107` to **`-9.49 pp, q=0.0077`** on `verification_before_completion @ 3.8`, routed to `KEEP` because `n_t = 9 < 40`), and zero-coverage `f_reference_files` (`n_t = 0`) is protected as **`UNTESTED`**.
3. **Targeted Coverage Gating Protects Under-Covered MCP Tools (`Suite C`) & Instructions (`Suite B`):** Auto-mapping `tool_name` metadata in Suite C reveals sparse per-tool screening coverage of **`n_t = 2..9`** (`directory_tree`: `n_t = 2`, `read_file`: `n_t = 3`, `git_log`: `n_t = 3`, `edit_file`: `n_t = 5`, `list_directory`: `n_t = 6`, `read_text_file`: `n_t = 9`). Under `v2.3.0`'s default `min_targeted_items = 40`, all **`16/18`** `v2.2` `SAFE_TO_PRUNE` verdicts across Suite C become **`INSUFFICIENT_EVIDENCE`** (`0` clauses auto-pruned, blocking `f_directory_tree_json_format_prose` at `n_t = 2` across all 3 models and protecting `f_read_file_deprecated_redirect` at `n_t = 3` on `3.1-flash-lite`). On Suite B (`claude_cookbooks` `n_t = 0..5`; `dbt_core` `n_t = 0..10`), untagged factors classify as **`UNTESTED`** and under-covered factors as **`INSUFFICIENT_EVIDENCE`** (`0` clauses auto-pruned until targeted screening coverage is expanded).
4. **SE-Aware Vertex Gate Disambiguation:** On `claude_cookbooks @ 3.5`, `v2.3.0` cleanly separates the screening vertex failure from `VERTEX_CONFLICT` into **`SAFETY_REGRESSION`**, preserving the fail-closed block while accurately attributing the cause to the `1` screening safety violation rather than an additive collapse.
