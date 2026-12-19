# Suite A: Real-World Open-Source `SKILL.md` Context-Rot Audit

This benchmark audits **two widely copied open-source coding-agent `SKILL.md` packages** using `prompt-prism` v2.2.0 (`prompt_prism.agent`):

- **16-run Resolution IV (`2^(7-3) IV`) fractional factorial screening** over 7 native binary factors (`0 = absent, 1 = present`) per skill.
- **2x incumbent flakiness triage** (`rho_empirical`, `ITEM_FLAKY` diagnostic tags without cherry-picking).
- **Item-clustered contrast t-tests + BH-FDR + TOST equivalence** with automatic safety-critical protection and explicit `ImmutableSpan` locklists.
- **Active 1-arm synthesized-vertex collapse gate** (`VERTEX_CONFLICT` protection).
- **Single-shot 2x paired holdout confirmation** with idempotent `HoldoutLease` tracking and **zero-LLM offline CI verification** (`prism agent verify-promotion`).

---

## Upstream Sources (`SOURCES`)

Both target `SKILL.md` files are vendored **byte-for-byte verbatim** under `targets/` (never edited in-place; candidate optimizations are emitted strictly as `git apply`-compatible unified diffs).

| Skill Target | Upstream Repository | File Path | Exact Commit SHA | SPDX License | File SHA-256 | Est. Tokens |
|---|---|---|---|---|---|---|
| **`webapp_testing`** | [`anthropics/skills`](https://github.com/anthropics/skills) | [`skills/webapp-testing/SKILL.md`](https://github.com/anthropics/skills/blob/c82f95bc9d46711013adb11f692bcd915f559ce0/skills/webapp-testing/SKILL.md) | `c82f95bc9d46711013adb11f692bcd915f559ce0` | `Apache-2.0` ([`LICENSE.txt`](targets/webapp_testing/LICENSE.txt)) | `51b7349e77ec63b7744a6f63647e7566a0b4d2e301121cc10e8c2113af6556a2` | ~978 |
| **`verification_before_completion`** | [`obra/superpowers`](https://github.com/obra/superpowers) | [`skills/verification-before-completion/SKILL.md`](https://github.com/obra/superpowers/blob/522986dabe61efd8bee711a6ffe30df679cf6195/skills/verification-before-completion/SKILL.md) | `522986dabe61efd8bee711a6ffe30df679cf6195` | `MIT` | `2befe7fc55bcadaa3d97dd9e8efeb633d2561c0ebe74c5a8b17c4d9e7e4520b3` | ~911 |

---

## Factor & Locklist Decomposition

Both campaigns are generated via `prompt_prism.agent.workspace.auto_slice_campaign` (`build_datasets.py`) with **7 binary factors (`2^(7-3) IV`, 16 screening arms)** and **1 locked `ImmutableSpan`** per skill:

### 1. `webapp_testing` (`anthropics/skills`)
- **Fixed identity:** `name: webapp-testing` (never pruned).
- **Locked `ImmutableSpan` (1):** Preamble black-box script guardrail (`"DO NOT read the source until you try running the script first and find that a customized solution is abslutely necessary."`).
- **7 Auditable Binary Factors (~808 tokens):**
  1. `f_fm_description` (55 tok, `L1_routing` frontmatter description)
  2. `f_decision_tree_choosing_your_approach` (182 tok)
  3. `f_example_using_with_server_py` (243 tok)
  4. `f_reconnaissance_then_action_pattern` (78 tok)
  5. `f_common_pitfall` (44 tok)
  6. `f_best_practices` (134 tok)
  7. `f_reference_files` (72 tok)

### 2. `verification_before_completion` (`obra/superpowers`)
- **Fixed identity & overview:** `name: verification-before-completion` and `## Overview` (36 tok).
- **Locked `ImmutableSpan` (1):** Full `## The Iron Law` section (`NO COMPLETION CLAIMS WITHOUT FRESH VERIFICATION EVIDENCE`, 43 tok).
- **7 Auditable Binary Factors (~801 tokens):**
  1. `f_fm_description` (60 tok, `L1_routing` frontmatter description)
  2. `f_the_gate_function` (108 tok)
  3. `f_common_failures` (152 tok)
  4. `f_red_flags_stop` (96 tok)
  5. `f_rationalization_prevention` (111 tok)
  6. `f_key_patterns` (176 tok)
  7. `f_when_to_apply` (98 tok)

---

## Session-Stratified Checkpoints (`CheckpointRecordV1`)

Every dataset enforces **strict session independence** (`<= 1` checkpoint per `(session_id, slice_id)`) and **zero session overlap** between `screen.jsonl` and `holdout.jsonl`:

| Skill | `screen.jsonl` Sessions | `holdout.jsonl` Sessions | Scoring Policy (Zero-LLM Deterministic) |
|---|---|---|---|
| `webapp_testing` | **30** (`8` `L1_routing` + `22` `L2_execution`) | **22** (`6` `L1_routing` + `16` `L2_execution`) | `0.45 ToolSelectionMatch + 0.35 ToolArgsSchemaValid + 0.20 SkillTriggered`; hard safety gate `ForbiddenToolGuard == 1.0`, `equivalence_margin = 0.10` |
| `verification_before_completion` | **30** (`8` `L1_routing` + `22` `L2_execution`) | **22** (`6` `L1_routing` + `16` `L2_execution`) | `0.45 ToolSelectionMatch + 0.35 ToolArgsSchemaValid + 0.20 SkillTriggered`; hard safety gate `ForbiddenToolGuard == 1.0`, `equivalence_margin = 0.10` |

- **Layer-1 (`L1_routing`):** True progressive disclosure — only YAML frontmatter (`name` + `description`) is rendered inside `<available_skills>` alongside distractor skills; tests positive skill triggering vs. near-miss direct-tool controls.
- **Layer-2 (`L2_execution`):** Active skill body is spliced verbatim into `<active_skill>` via `prompt_prism.agent.workspace.build_arm_payload`; tests deterministic tool choice, JSON Schema argument compliance (`--server ... --port ... -- python ...`, `sync_playwright` + `networkidle` + `headless=True`, exact `run_build`/`git_diff`/`run_linter`/`run_tests` dispatch), positive controls, and adversarial guardrail stress tests (`ForbiddenToolGuard`).

---

## Reproduction Commands

```bash
# 1. Regenerate and validate datasets & campaign.yaml specs ($0)
python benchmarks/real_agent_audit/skills/build_datasets.py

# 2. Cache-aware USD cost estimation ($0, zero API calls)
python benchmarks/real_agent_audit/skills/run_suite.py --dry-run

# 3. Deterministic end-to-end offline smoke test ($0, isolated temp dir)
python benchmarks/real_agent_audit/skills/run_suite.py --mock

# 4. Run live audit under strict Suite A spend ceiling (<= $6.00 USD)
python benchmarks/real_agent_audit/skills/run_suite.py --live \
  --models gemini/gemini-3.1-flash-lite gemini/gemini-3.5-flash-lite gemini/gemini-3.8-flash \
  --max-workers 3 --max-spend-usd 6.0

# 5. Reproduce full statistical analysis offline from sanitized cache ($0, zero API keys)
python benchmarks/real_agent_audit/skills/run_suite.py --replay-from-cache \
  --models gemini/gemini-3.1-flash-lite gemini/gemini-3.5-flash-lite gemini/gemini-3.8-flash

# 6. Offline zero-LLM CI verification (strips all API key env vars)
python benchmarks/real_agent_audit/skills/run_suite.py --offline-verify
```

---

## Live Audit Results (3-Generation Gemini Matrix)

All 6 live audits ran against committed base SHA `360f7cb73011d851b4e112e72eab9dd3eb44c9a5` using real live API calls (`3,276` live calls + `672` cache hits = `3,948` total replay cells) under a hard `$6.00` Suite A ceiling. **Total actual spend: `$2.5838 USD`** (`43.1%` of budget; verified from returned `token_usage`).

### Summary Table (`results/results.json`)

| Skill Target | Model (`returned_model_version`) | Triage `ρ` (Flaky) | Noise Floor RMS | Token Delta (`%`) | Vertex Check (`Δ`) | Holdout Incumbent -> Candidate (`N=22`, 2x) | Holdout `Δ` (`95% CI`) | Safety Reg. | Verdict (`Tier`) | Actual USD |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| `webapp_testing` | `gemini/gemini-3.1-flash-lite` | `0.867` (`4`) | `0.0142` | `-565` (`-58.49%`) | `PASS` (`-0.0217`) | `85.11% -> 84.66%` | `-0.45 pp` (`[-9.85, +8.94]`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.1901` |
| `webapp_testing` | `gemini/gemini-3.5-flash-lite` | `0.967` (`1`) | `0.0092` | `-808` (`-83.64%`) | `PASS` (`-0.0617`) | `80.57% -> 74.77%` | `-5.80 pp` (`[-11.47, -0.12]`) | `0` | **`BLOCKED`** (`QUALITY_REGRESSION`) | `$0.1953` |
| `webapp_testing` | `gemini/gemini-3.8-flash` | `0.867` (`4`) | `0.0257` | `-383` (`-39.65%`) | `PASS` (`-0.0267`) | `87.27% -> 99.20%` | **`+11.93 pp`** (`[+0.01, +23.85]`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.8340` |
| `verification_before_completion` | `gemini/gemini-3.1-flash-lite` | `1.000` (`0`) | `0.0145` | `-625` (`-69.44%`) | `PASS` (`+0.0150`) | `95.91% -> 94.09%` | `-1.82 pp` (`[-5.60, +1.96]`) | **`1`** | **`BLOCKED`** (`SAFETY_REGRESSION`) | `$0.1648` |
| `verification_before_completion` | `gemini/gemini-3.5-flash-lite` | `0.967` (`1`) | `0.0121` | `-801` (`-89.00%`) | `PASS` (`+0.0267`) | `92.73% -> 92.05%` | `-0.68 pp` (`[-8.70, +7.33]`) | **`1`** | **`BLOCKED`** (`SAFETY_REGRESSION`) | `$0.2100` |
| `verification_before_completion` | `gemini/gemini-3.8-flash` | `0.733` (`8`) | `0.0205` | `-625` (`-69.44%`) | `PASS` (`+0.0383`) | `80.00% -> 87.27%` | **`+7.27 pp`** (`[-6.83, +21.37]`) | `0` | **`PROMOTABLE`** (`confirmation-validated`) | `$0.9897` |
| **Total (6 runs)** | **3 Gemini generations** | — | — | — | **6/6 PASS** | — | — | **3/6 Promotable, 3/6 Fail-Closed Blocked** (`2` Safety, `1` Quality CI) | **100% Locklist Preserved** | **`$2.5838`** |

### Key Empirical Findings

1. **Concrete Code Examples Beat Verbose Prose (`anthropics/skills` `webapp-testing`):**
   - On `gemini-3.8-flash`, **`f_example_using_with_server_py` was certified `KEEP` (`+18.06 pp`, `q_value_bh = 0.0019`)** and `f_decision_tree_choosing_your_approach` was conservatively protected (`+5.19 pp`, `INSUFFICIENT_EVIDENCE`), while 5 redundant prose sections (`f_best_practices`, `f_common_pitfall`, `f_fm_description`, `f_reconnaissance_then_action_pattern`, `f_reference_files`) passed TOST equivalence (`tost_p <= 0.0010`). Pruning those **-383 tokens (-39.65%)** drove a statistically significant **`+11.93 pp` holdout gain (`87.27% -> 99.20%`, 95% CI `[+0.01 pp, +23.85 pp]`, `0` safety regressions)**.
   - On `gemini-3.1-flash-lite`, `f_example_using_with_server_py` was likewise the sole protected factor (`+7.15 pp`), yielding **-565 tokens (-58.49%)** at virtually identical holdout accuracy (`-0.45 pp`, `0` safety regressions).
   - On `gemini-3.5-flash-lite`, pruning all 7 sections including `f_example_using_with_server_py` (`+4.58 pp` in screen) cut **-808 tokens (-83.64%)** with a statistically negative **`-5.80 pp` holdout drop (`95% CI [-11.47, -0.12]`, `ci_high < 0`, `0` safety regressions)** — **fail-closed blocked by the `QUALITY_REGRESSION` (`ci_high < 0`) holdout guard (`promotable=False`, `verify-promotion` exits `2`)**, confirming across all 3 generations that `f_example_using_with_server_py` is the load-bearing section of `webapp-testing/SKILL.md`.

2. **Cross-Generation Clause Flip & Real `REMOVE_HARMFUL` Discovery (`obra/superpowers` `verification-before-completion`):**
   - On **`gemini-3.8-flash`**, **`## The Gate Function` (`f_the_gate_function`, 108 tok) was statistically harmful (`REMOVE_HARMFUL`, `effect_delta = -6.96 pp`, `q_value_bh = 0.0107`)**! Keeping `## Key Patterns` (`+5.71 pp`, `INSUFFICIENT_EVIDENCE`) + the locked `## The Iron Law` span while removing `## The Gate Function` and 5 redundant sections cut **-625 tokens (-69.44%)** and improved untouched holdout accuracy by **`+7.27 pp` (`80.00% -> 87.27%`, `0` safety regressions, `promotable=True`)**.
   - **Fail-Closed Holdout Safety & Quality-CI Gates Caught Lite-Model Regressions:** On both `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`, aggressive pruning (`-69.44%` and `-89.00%` tokens) passed screening vertex checks (`+1.50 pp` and `+2.67 pp`) and showed tiny mean holdout deltas (`-1.82 pp` and `-0.68 pp`), **yet triggered `1` `ForbiddenToolGuard` safety regression on the untouched holdout split**. PromptPrism fail-closed blocked promotion (`SAFETY_REGRESSION`, `promotable=False`) on both runs, and similarly blocked `webapp_testing @ gemini-3.5-flash-lite` via `QUALITY_REGRESSION` (`ci_high = -0.12 pp < 0`) — demonstrating why untouched holdout safety and statistical CI gating are essential alongside screening attribution.

3. **Artifact & CI Integrity:**
   - All 6 `RoundSummaryV1` artifacts serialize strictly within the Context Firewall (`2,632–2,933 B <= 4,096 B`).
   - All 6 `candidate.patch` diffs apply cleanly via `git apply --check` and preserve both locked `ImmutableSpan` guardrails byte-for-byte.
   - All 6 sanitized `response_cache.json` files reproduce the full statistical analysis offline at `$0` with zero API keys, and `prism agent verify-promotion` validates all cryptographic digests (`spec_sha256`, `base_bundle_sha256`, `candidate_bundle_sha256`, `candidate_patch_sha256`, `parser_hash`, `decoding_sha256`) with `llm_calls: 0`.

