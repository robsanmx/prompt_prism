![PromptPrism — A profiler and git bisect for Agent Context Rot](https://raw.githubusercontent.com/robsanmx/prompt_prism/main/docs/assets/logo-banner.png)

[![PyPI version](https://img.shields.io/pypi/v/prompt-prism?color=4F46E5&label=PyPI)](https://pypi.org/project/prompt-prism/)
[![CI](https://github.com/robsanmx/prompt_prism/actions/workflows/ci.yml/badge.svg)](https://github.com/robsanmx/prompt_prism/actions/workflows/ci.yml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-E11D48.svg)](https://github.com/robsanmx/prompt_prism/blob/main/docs/paper/Auditing_Pruning_and_Stabilizing_Compiled_Prompts.pdf)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0284C7.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669.svg)](https://github.com/robsanmx/prompt_prism/blob/main/LICENSE)
[![Typing: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-4F46E5.svg)](https://github.com/robsanmx/prompt_prism/blob/main/pyproject.toml)

Coding-agent prompt stacks grow append-only: contradictory skill rules hijack tool routing, dead prose bloats every turn, and safety lines get edited by guesswork. **PromptPrism** slices real `SKILL.md`, `CLAUDE.md`/`AGENTS.md`, system prompts, and MCP `tools.json` definitions into binary clauses, auto-locks safety spans, attributes causal impact via balanced fractional-factorial replay, confirms on strictly disjoint holdout sessions, and emits a minimal, SHA-256 verified `git diff`.

---

## How It Works

![PromptPrism 5-Stage Causal Audit Pipeline](https://raw.githubusercontent.com/robsanmx/prompt_prism/main/docs/assets/pipeline.png)

### Why PromptPrism?

| Capability | What PromptPrism Guarantees |
|:---|:---|
| **Causal Clause Attribution** | Balanced fractional-factorial DoE (`2^(k-p)` Resolution IV & fold-over Plackett–Burman) with Benjamini–Hochberg FDR, exact finite-sample Gaffke bounded-mean equivalence testing, and a unified 7-verdict taxonomy (`PruningVerdict`, `schema_version = "3.0.0"`). |
| **Auto-Locked Safety & Non-Mutation** | Safety headings, `SKILL.md` frontmatter `name:`, destructive MCP tools, custom `--lock-pattern` regexes, and MCP tool JSON argument schemas are locklist-enforced. Live repository files are never edited during `init`, `plan`, `screen`, or `confirm` — changes are emitted strictly as `candidate.patch`. |
| **Disjoint Holdout Gate & Offline CI** | Confirmation runs on untouched, session-disjoint holdout trajectories under an exclusive-locked idempotent `holdout_ledger.json` lease. Any safety regression or statistically negative holdout 95% CI (`ci_high < 0`) is fail-closed blocked, and `verify-promotion` runs offline with zero LLM calls in CI. |
| **`<= 4 KB` Context Firewall & ROI Reports** | Built to be operated by coding agents (Claude Code, Codex, Antigravity): `agent screen` caps `RoundSummaryV1` JSON at 4,096 UTF-8 bytes on `stdout`, and `AgentAudit.business_impact()` translates verdicts into plain-English ROI, token savings, and risk-protection reports. |

---

## 30-Second Offline Quickstart (Zero API Keys)

Try the full `demo -> init -> screen -> confirm -> verify-promotion` workflow locally with zero API keys or external Git setup using the packaged 30-screen / 30-holdout `warehouse-query` fixture and deterministic `--mock` client:

```bash
pip install prompt-prism   # or zero-install CLI: uvx prompt-prism agent --help

# 1. Materialize the packaged 30/30 warehouse-query fixture into an initialized Git repo
prompt-prism agent demo --out-dir ./prism_demo

# 2. Auto-slice SKILL.md into campaign.yaml (frontmatter name: & safety heading auto-locked)
prompt-prism agent init --repo ./prism_demo --artifacts SKILL.md \
  --screen ./prism_demo/screen.jsonl \
  --holdout ./prism_demo/holdout.jsonl \
  --equivalence-margin 0.10 --allow-uncovered-pruning --out ./prism_demo/audit/campaign.yaml

# 3. Screen clauses offline with --mock -> <= 4 KB RoundSummaryV1 JSON + candidate.patch
prompt-prism agent screen --campaign ./prism_demo/audit/campaign.yaml \
  --repo ./prism_demo --out-dir ./prism_demo/audit --mock

# 4. Confirm on untouched holdout.jsonl (--mock) and verify offline in CI
prompt-prism agent confirm --campaign ./prism_demo/audit/campaign.yaml \
  --repo ./prism_demo --out-dir ./prism_demo/audit --mock && \
  prompt-prism agent verify-promotion --repo ./prism_demo --base-ref HEAD \
    --verdict ./prism_demo/audit/verdict.json \
    --campaign ./prism_demo/audit/campaign.yaml
```

> **CLI Alias:** Both `prompt-prism` (canonical) and `prism` (short alias) are installed. Prefer `prompt-prism` if Stoplight Prism already occupies `prism` on your `PATH`.

### Live LLM Audit (Gemini, OpenAI, or Anthropic)

```bash
pip install "prompt-prism[cloud]"
export GEMINI_API_KEY="your-key"
# Or use OpenAI / Anthropic by exporting the provider key and passing --model to `init`:
# export OPENAI_API_KEY="your-key"      # --model openai/gpt-4o-mini
# export ANTHROPIC_API_KEY="your-key"   # --model anthropic/claude-3-5-haiku-latest

prompt-prism agent init --repo ./my_repo --artifacts SKILL.md \
  --screen ./splits/screen.jsonl --holdout ./splits/holdout.jsonl \
  --equivalence-margin 0.10 --allow-uncovered-pruning --out ./audit/campaign.yaml
prompt-prism agent screen --campaign ./audit/campaign.yaml --repo ./my_repo --out-dir ./audit
prompt-prism agent confirm --campaign ./audit/campaign.yaml --repo ./my_repo --out-dir ./audit && \
  prompt-prism agent verify-promotion --repo ./my_repo --base-ref HEAD \
    --verdict ./audit/verdict.json --campaign ./audit/campaign.yaml
```

---

## Real Emitted Patch (`dbt-labs/dbt-core` `AGENTS.md`)

From [`benchmarks/real_agent_audit/instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/candidate.patch`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/candidate.patch):

```diff
diff --git a/AGENTS.md b/AGENTS.md
--- a/AGENTS.md
+++ b/AGENTS.md
@@ -16,15 +16,6 @@
 - Avoid context pollution: keep passing output quiet, prefer LLM-friendly JSONL output and short excerpts, and keep failure output complete.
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
 
 Each row is a hard rule. Its full text is the skill in `.agents/skills/<name>/SKILL.md`.
@@ -36,10 +27,6 @@
 | `changelog-entry` | Create changelog entries with `changie new`. Never write the YAML by hand. | need a changelog entry |
 | `feature-flags` | Declare flags in the flag catalog. No new environment-variable toggles. | add, graduate, remove or read a feature flag or behavior flag |
 
-## Skills
-
-Skills live in `.agents/skills/`; `.claude/skills` points to the same directory. Each `SKILL.md` starts with a description that says when to use it. If your agent does not list skills by itself, list that directory at the start of a task.
-
 ## Where To Look Next (Task-Specific)
 
 - Respect author preferences (optional/local): `AGENTS.local.md`
```

*Auto-locked `## Core rules` and essential `## Hard rules` stay byte-identical; `python benchmarks/real_agent_audit/verify_all.py` re-verifies all 15 verdicts, patches, and locklists offline with `GEMINI_API_KEY=""` in `< 15s`.*

---

## Live Open-Source Agent Benchmarks (Gemini-Only Validation: 3.1 / 3.5 / 3.8)

Audited verbatim across **5 real open-source targets** (`15` live runs — `11/15` promoted + `4/15` fail-closed blocked, `8,896` live calls, **`$7.91` suite spend / `$7.92` total**; full 15-run evidence in [`benchmarks/real_agent_audit/REPORT.md`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/REPORT.md)).

> **Validation Scope & Statistical Candor:** All `15` live runs evaluated **Google Gemini models only** (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`; the ready-to-run 9-run OpenAI/Anthropic/Gemini harness in [`benchmarks/real_agent_audit/multi_provider/`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/multi_provider/README.md) is `--dry-run` and `--mock` verified offline with `$0` spend, with live paid execution pending). The table highlights the top model per target (see [`REPORT.md`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/REPORT.md) for all 15 runs): **`1/15`** runs (`webapp-testing @ 3.8`) achieved a statistically significant holdout gain (`95% CI` strictly `> 0`), `10/15` confirmed token cuts at statistically indistinguishable quality (including `dbt-core @ 3.1`, a **`0`-token no-op** safety-override pass), and `4/15` were fail-closed blocked before promotion.

| Upstream Target | Surface & Model | Holdout Score (`Δ`, 95% CI) | Tokens Pruned | Key Discovery & Fail-Closed Gate |
|:---|:---|:---:|:---:|:---|
| [`anthropics/skills`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/skills/README.md) (`webapp-testing/SKILL.md`) | `SKILL.md` @ `gemini-3.8-flash` | `87.27% → 99.20%` (**`+11.93 pp`**, `[+0.01, +23.85]`) | **`-39.65%`** (`-383`) | Only (`1/15`) statistically significant holdout gain; kept `f_example_using_with_server_py` (`+18.06 pp`, `q=0.0019`); `ci_high < 0` `QUALITY_REGRESSION` blocked `3.5` (`-5.80 pp`) |
| [`obra/superpowers`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/skills/README.md) (`verification-before-completion`) | `SKILL.md` @ `gemini-3.8-flash` | `80.00% → 87.27%` (`+7.27 pp`, `[-6.83, +21.37]`) | **`-69.44%`** (`-625`) | `f_the_gate_function` `REMOVE_HARMFUL` (`-6.96 pp`); holdout `SAFETY_REGRESSION` blocked `3.1` & `3.5` |
| [`dbt-labs/dbt-core`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/instructions/README.md) (`AGENTS.md`) | `AGENTS.md` @ `gemini-3.5-flash-lite` | `88.00% → 92.50%` (`+4.50 pp`, `[-4.92, +13.92]`) | **`-40.00%`** (`-226`) | `f_skills` `REMOVE_HARMFUL` (`-12.50 pp`, `q<0.0001`); safety gate overrode removal on `3.1` (`0`-token no-op pass, `0/565` pruned) |
| [`anthropics/claude-cookbooks`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/instructions/README.md) (`CLAUDE.md`) | `CLAUDE.md` @ `gemini-3.8-flash` | `87.50% → 89.50%` (`+2.00 pp`, `[-6.93, +10.93]`) | **`-50.47%`** (`-268`) | `0` safety reg (`confirmation-validated`); on `3.5`, 1-arm screening vertex check caught `1` safety regression (`+0.67 pp` additive discrepancy, NOT non-additive collapse; separated as `SAFETY_REGRESSION` in `v2.2.1`) |
| [`@modelcontextprotocol/servers`](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/mcp_tools/README.md) (`16` tools) | MCP `tools.json` @ `gemini-3.8-flash` | `100.0% → 100.0%` (`+0.00 pp`, `[0.00, 0.00]`) | **`-41.9%`** desc (`-538`) | Protected 10-tok `read_file` deprecation redirect (`+11.67 pp`); `16/16` JSON schemas invariant |

---

## Installation & Optional Extras

Requires **Python >= 3.11** (ships PEP 561 `py.typed` metadata with repo-wide `mypy --strict`). Core diagnostics, agent slicing/scoring, and offline promotion gates require zero `litellm`, `statsmodels`, or `matplotlib` dependencies.

| Extra | Command | What It Adds |
|:---|:---|:---|
| **Core** | `pip install prompt-prism` | Full CLI (`prompt-prism` / `prism`), `AgentAudit` & `Experiment` APIs, offline `--mock` walkthroughs, deterministic agent scorers, and zero-LLM CI promotion verification. |
| **`[cloud]`** | `pip install "prompt-prism[cloud]"` | Live LLM screening & confirmation via LiteLLM (`litellm>=1.0.0,<2`) for Gemini, OpenAI, and Anthropic. |
| **`[viz]`** | `pip install "prompt-prism[viz]"` | Lazy OO Matplotlib main-effects and Pareto diagnostic plots (`matplotlib>=3.3.0,<4`). |
| **`[deepeval]`** | `pip install "prompt-prism[deepeval]"` | DeepEval LLM-as-a-Judge metric adapter (`deepeval>=4.2.0,<5`). |

Zero-install CLI execution via `uvx`:

```bash
uvx prompt-prism agent --help
uvx --from "prompt-prism[cloud]" prompt-prism agent screen --help
```

---

## Python `AgentAudit` API (10-Line Workflow)

Orchestrate the full `from_artifacts -> plan -> screen -> confirm -> verify_promotion -> business_impact` lifecycle in Python with lazy-pure imports (see [`docs/agent_api.md`](https://github.com/robsanmx/prompt_prism/blob/main/docs/agent_api.md)):

```python
from prompt_prism import AgentAudit
from prompt_prism.agent import scaffold_demo_workspace

repo = scaffold_demo_workspace("./prism_demo")
audit = AgentAudit.from_artifacts(repo, ["SKILL.md"], equivalence_margin=0.10, allow_uncovered_pruning=True)
plan = audit.plan(repo / "screen.jsonl", holdout=repo / "holdout.jsonl")
scr = audit.screen(repo / "screen.jsonl", mock=True, out_dir=repo / "audit")
verdict = audit.confirm(repo / "holdout.jsonl", patch=scr.patch, mock=True, screen=repo / "screen.jsonl", out_dir=repo / "audit")
verified = audit.verify_promotion(verdict, scr.patch)
impact = audit.business_impact(verdict, summary=scr.summary, monthly_requests=250_000)
print(verified.verified, verdict.token_delta, impact.headline)
```

---

## Business Impact & Ecosystem Interop

PromptPrism integrates with real agent trace formats, evaluation harnesses, JSON Schema tooling, and classic single-turn prompt diagnostics (see [`docs/integrations.md`](https://github.com/robsanmx/prompt_prism/blob/main/docs/integrations.md)):

- **Trace Importers & Deterministic `--rules`:** Ingest `.agent-traces/` v1 sessions, Claude Code / Codex JSONL logs, or OpenTelemetry GenAI spans (`--from-otel`) into session-disjoint `screen.jsonl` and `holdout.jsonl` splits, enriched deterministically with `--rules eval_rules.yaml` (including `Bash`/`Edit` JSON-Schema arg grading).
- **2-Arm Eval Exporters:** Export `baseline/` vs. `winner/` fixtures for **Promptfoo** (`promptfooconfig.yaml`) or external **`skills-eval`** (`cases.json`).
- **Built-in Business Impact Translator (`v3.1+`):** Convert any `verdict.json` or multi-audit `--results-dir` into plain-English executive ROI, cache-aware token savings, payback period, and locked-guardrail risk protection reports (with `$0` fabricated savings on blocked runs).
- **Draft 2020-12 JSON Schemas & Portable Agent Skill:** Emit Pydantic JSON Schemas for all agent contracts (`prompt-prism agent schema <contract>`), and install [`skills/prompt-prism/SKILL.md`](https://github.com/robsanmx/prompt_prism/blob/main/skills/prompt-prism/SKILL.md) for Claude Code, Codex, or Google Antigravity.
- **Classic Single-Turn Prompt Diagnostics & Stability Certification:** Run `Experiment.from_factors`, `exp.diagnose()`, `exp.build_prompt_template(audit)`, and fail-closed simultaneous perturbation certification (`prism certify` / `prism verify-cert`, `promptprism_cert_v3.0.0`).

```bash
# Import traces & enrich deterministically with --rules
prompt-prism agent import --from-agent-trace .agent-traces/ --tools tools.json --rules eval_rules.yaml --out-dir audit/splits
prompt-prism agent import --from-otel otel_spans.jsonl --rules eval_rules.yaml --out-dir audit/splits

# Export 2-arm Promptfoo or skills-eval bundles
prompt-prism agent export --format promptfoo --repo ./my_repo --patch audit/candidate.patch --checkpoints audit/splits/holdout.jsonl --out-dir audit/promptfoo_eval

# Generate plain-English ROI & risk-protection report
prompt-prism agent business-impact --verdict audit/verdict.json --summary audit/round_summary.json --campaign audit/campaign.yaml --monthly-requests 250000

# Emit Draft 2020-12 JSON Schema for any agent contract
prompt-prism agent schema verdict
```

---

## Documentation & Research Paper

- **[Python `AgentAudit` API Guide](https://github.com/robsanmx/prompt_prism/blob/main/docs/agent_api.md)** — lifecycle reference, typed result models, and fail-closed error codes.
- **[Ecosystem Integrations Guide](https://github.com/robsanmx/prompt_prism/blob/main/docs/integrations.md)** — `--rules` enrichment, OpenTelemetry GenAI (`--from-otel`), Promptfoo export, and JSON Schema contracts.
- **[Live Agent Benchmark Report (`REPORT.md`)](https://github.com/robsanmx/prompt_prism/blob/main/benchmarks/real_agent_audit/REPORT.md)** — all 15 live runs, holdout CIs, and offline verifier.
- **[Classic Benchmarks & DSPy `MIPROv2` Audit](https://github.com/robsanmx/prompt_prism/blob/main/docs/banking77_benchmark.md)** — Banking77, SQuAD 2.0, and GSM8K results (`-39.2%` to `-57.0%` token cuts at matched accuracy).
- **[Statistical Methodology, Schemas & DeepEval](https://github.com/robsanmx/prompt_prism/blob/main/docs/methodology.md)** — exact Gaffke inference, 7-verdict truth table, stability certificates, and DeepEval integration.
- **[v2 to v3 Migration Guide](https://github.com/robsanmx/prompt_prism/blob/main/docs/migration_v2_to_v3.md)** — fail-closed v3 defaults, unified `PruningVerdict`, and unified `ExitCode` contracts.
- **[Dual-Facade Architecture ADR](https://github.com/robsanmx/prompt_prism/blob/main/docs/adr/0001-dual-facade-over-shared-core.md)** — `Experiment` + `AgentAudit` over shared core primitives.
- **[Canonical Agent Skill (`SKILL.md`)](https://github.com/robsanmx/prompt_prism/blob/main/skills/prompt-prism/SKILL.md)** & **[Runnable Skill Audit Example](https://github.com/robsanmx/prompt_prism/blob/main/examples/agent_skill_audit/README.md)**
- **[Research Paper (PDF)](https://github.com/robsanmx/prompt_prism/blob/main/docs/paper/Auditing_Pruning_and_Stabilizing_Compiled_Prompts.pdf)** — *Auditing, Pruning, and Stabilizing Compiled Prompts: Coverage-Aware Equivalence Testing and Perturbation Stability Certification for LLMs* ([Paper README & BibTeX](https://github.com/robsanmx/prompt_prism/blob/main/docs/paper/README.md)).
- **[Changelog](https://github.com/robsanmx/prompt_prism/blob/main/CHANGELOG.md)** · **[Contributing](https://github.com/robsanmx/prompt_prism/blob/main/CONTRIBUTING.md)** · **[Security Policy](https://github.com/robsanmx/prompt_prism/blob/main/SECURITY.md)** · **[MIT License](https://github.com/robsanmx/prompt_prism/blob/main/LICENSE)**
