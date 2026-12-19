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
  --models gemini/gemini-3.1-flash-lite gemini/gemini-3.5-flash-lite \
  --max-spend-usd 6.0

# 5. Reproduce full statistical analysis offline from sanitized cache ($0, zero API keys)
python benchmarks/real_agent_audit/skills/run_suite.py --replay-from-cache \
  --models gemini/gemini-3.1-flash-lite gemini/gemini-3.5-flash-lite

# 6. Offline zero-LLM CI verification (strips all API key env vars)
python benchmarks/real_agent_audit/skills/run_suite.py --offline-verify
```

---

## Live Audit Results

_Pending live execution after coordinator model-ID broadcast._
