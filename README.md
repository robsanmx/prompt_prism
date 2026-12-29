<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
  <img alt="PromptPrism" src="docs/assets/logo-light.svg" width="379">
</picture>

<p><strong>A profiler and <code>git bisect</code> for Agent Context Rot</strong></p>

<p>
  Pinpoint which clauses in <code>SKILL.md</code>, <code>CLAUDE.md</code> / <code>AGENTS.md</code>, system prompts, and MCP tool definitions help, hurt, or waste tokens — and ship verified <code>git diff</code> patches.
</p>

<p>
  <a href="https://pypi.org/project/prompt-prism/"><img src="https://img.shields.io/badge/PyPI-3.2.1-4F46E5?style=flat" alt="PyPI 3.2.1"></a>
  <a href="https://github.com/robsanmx/prompt_prism/actions/workflows/ci.yml"><img src="https://github.com/robsanmx/prompt_prism/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="docs/paper/Auditing_Pruning_and_Stabilizing_Compiled_Prompts.pdf"><img src="https://img.shields.io/badge/Paper-PDF-E11D48?style=flat" alt="Paper PDF"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11%2B-0284C7?style=flat" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-059669?style=flat" alt="License: MIT"></a>
  <a href="prompt_prism/py.typed"><img src="https://img.shields.io/badge/typing-mypy%20strict-0F172A?style=flat" alt="mypy strict"></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#live-open-source-agent-benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#python-agentaudit-api">Python API</a> &nbsp;&middot;&nbsp;
  <a href="#cli-overview">CLI</a> &nbsp;&middot;&nbsp;
  <a href="#research-paper">Paper</a>
</p>

</div>

---

## How It Works

Coding-agent prompt stacks grow append-only: contradictory skill rules hijack tool routing, dead prose bloats every turn, and safety lines get edited by guesswork. **PromptPrism** slices real `SKILL.md`, `CLAUDE.md`/`AGENTS.md`, and MCP tool definitions into binary clauses, auto-locks safety spans, attributes causal impact via balanced fractional-factorial replay, confirms on strictly disjoint holdout sessions, and emits a minimal unified `git diff`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/pipeline-light.svg">
    <img alt="PromptPrism 5-stage causal audit pipeline: Slice and Auto-Lock, Fractional-Factorial Replay, Calibrated Attribution, Disjoint Holdout Confirm, and Verified git diff" src="docs/assets/pipeline-light.svg" width="100%">
  </picture>
</p>

### Why PromptPrism?

| Dimension | Append-Only Guesswork | PromptPrism Fail-Closed Audit |
|:---|:---|:---|
| **Clause Attribution** | Ad-hoc prompt tweaks and one-off A/B anecdotes | Orthogonal fractional-factorial replay with BH-FDR & exact finite-sample Gaffke TOST |
| **Safety & Schemas** | Guardrails and tool schemas silently drift or break | Auto-locked `immutable_spans` (`SKILL.md` `name:`, safety headings, destructive MCP tools) & invariant JSON schemas |
| **Holdout Discipline** | Overfitting on reused development transcripts | Strictly `session_id`-disjoint holdouts under an exclusive-locked `holdout_ledger.json` lease (`ci_high < 0` auto-blocked) |
| **Shipping & Hygiene** | Direct edits to tracked files and noisy trace dumps | Zero live-file mutation (`candidate.patch` + offline zero-LLM CI `verify-promotion`) & `<= 4 KB` Context Firewall |

---

## Quickstart

> [!TIP]
> **CLI Binary Note:** Examples below use the canonical `prompt-prism` command (`prism` is also installed as a short alias; prefer `prompt-prism` if Stoplight Prism already occupies `prism` on your `PATH`).

### Option A: 30-Second Offline Walkthrough (Zero API Keys)

Run the full `demo -> init -> screen -> confirm -> verify-promotion` workflow locally with zero API keys or external Git setup using the packaged 30-screen / 30-holdout `warehouse-query` fixture and deterministic `--mock` client:

```bash
pip install prompt-prism   # zero-install offline CLI: uvx prompt-prism agent --help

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

### Option B: Live LLM Audit (Gemini, OpenAI, or Anthropic)

```bash
pip install "prompt-prism[cloud]"
export GEMINI_API_KEY="your-key"
# Or use OpenAI / Anthropic by exporting the provider key and passing --model to `init`:
# export OPENAI_API_KEY="your-key"      # --model openai/gpt-4o-mini
# export ANTHROPIC_API_KEY="your-key"   # --model anthropic/claude-3-5-haiku-latest

# Note: Target artifacts must be committed cleanly in Git (`--base-ref HEAD`) before running `confirm` or `verify-promotion`.
prompt-prism agent init --repo examples/agent_skill_audit --artifacts SKILL.md \
  --screen examples/agent_skill_audit/screen.jsonl \
  --holdout examples/agent_skill_audit/holdout.jsonl \
  --equivalence-margin 0.10 --allow-uncovered-pruning --out audit/campaign.yaml
prompt-prism agent screen --campaign audit/campaign.yaml --repo examples/agent_skill_audit --out-dir audit
prompt-prism agent confirm --campaign audit/campaign.yaml --repo examples/agent_skill_audit --out-dir audit && \
  prompt-prism agent verify-promotion --repo examples/agent_skill_audit --base-ref HEAD \
    --verdict audit/verdict.json --campaign audit/campaign.yaml
```

---

## Live Open-Source Agent Benchmarks

Audited verbatim across **5 real open-source targets** (`15` live runs — `11/15` promoted + `4/15` fail-closed blocked, `8,896` live calls, **`$7.91` suite spend / `$7.92` total**; full 15-run evidence in [`benchmarks/real_agent_audit/REPORT.md`](benchmarks/real_agent_audit/REPORT.md), verified offline with zero API keys in `< 15s` via `python benchmarks/real_agent_audit/verify_all.py`).

> [!NOTE]
> **Validation Scope & Statistical Candor:** All `15` live runs evaluated **Google Gemini models only** (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`; the ready-to-run 9-run OpenAI/Anthropic/Gemini harness in [`benchmarks/real_agent_audit/multi_provider/`](benchmarks/real_agent_audit/multi_provider/README.md) is `--dry-run` and `--mock` verified offline with `$0` spend, with live paid execution pending). The table highlights the top model per target (see [`REPORT.md`](benchmarks/real_agent_audit/REPORT.md) for all 15 runs): **`1/15`** runs (`webapp-testing @ 3.8`) achieved a statistically significant holdout gain (`95% CI` strictly `> 0`), `10/15` confirmed token cuts at statistically indistinguishable quality (including `dbt-core @ 3.1`, a **`0`-token no-op** safety-override pass), and `4/15` were fail-closed blocked before promotion.

| Upstream Target | Surface & Model | Holdout Score (`Δ`, 95% CI) | Tokens Pruned | Key Discovery & Fail-Closed Gate |
|:---|:---|:---:|:---:|:---|
| [`anthropics/skills`](benchmarks/real_agent_audit/skills/README.md) (`webapp-testing/SKILL.md`) | `SKILL.md` @ `gemini-3.8-flash` | `87.27% → 99.20%` (**`+11.93 pp`**, `[+0.01, +23.85]`) | **`-39.65%`** (`-383`) | Only (`1/15`) statistically significant holdout gain; kept `f_example_using_with_server_py` (`+18.06 pp`, `q=0.0019`); `ci_high < 0` `QUALITY_REGRESSION` blocked `3.5` (`-5.80 pp`) |
| [`obra/superpowers`](benchmarks/real_agent_audit/skills/README.md) (`verification-before-completion`) | `SKILL.md` @ `gemini-3.8-flash` | `80.00% → 87.27%` (`+7.27 pp`, `[-6.83, +21.37]`) | **`-69.44%`** (`-625`) | `f_the_gate_function` `REMOVE_HARMFUL` (`-6.96 pp`); holdout `SAFETY_REGRESSION` blocked `3.1` & `3.5` |
| [`dbt-labs/dbt-core`](benchmarks/real_agent_audit/instructions/README.md) (`AGENTS.md`) | `AGENTS.md` @ `gemini-3.5-flash-lite` | `88.00% → 92.50%` (`+4.50 pp`, `[-4.92, +13.92]`) | **`-40.00%`** (`-226`) | `f_skills` `REMOVE_HARMFUL` (`-12.50 pp`, `q<0.0001`); safety gate overrode removal on `3.1` (`0`-token no-op pass, `0/565` pruned) |
| [`anthropics/claude-cookbooks`](benchmarks/real_agent_audit/instructions/README.md) (`CLAUDE.md`) | `CLAUDE.md` @ `gemini-3.8-flash` | `87.50% → 89.50%` (`+2.00 pp`, `[-6.93, +10.93]`) | **`-50.47%`** (`-268`) | `0` safety reg (`confirmation-validated`); on `3.5`, 1-arm screening vertex check caught `1` safety regression (`+0.67 pp` additive discrepancy, NOT non-additive collapse; separated as `SAFETY_REGRESSION` in `v2.2.1`) |
| [`@modelcontextprotocol/servers`](benchmarks/real_agent_audit/mcp_tools/README.md) (`16` tools) | MCP `tools.json` @ `gemini-3.8-flash` | `100.0% → 100.0%` (`+0.00 pp`, `[0.00, 0.00]`) | **`-41.9%`** desc (`-538`) | Protected 10-tok `read_file` deprecation redirect (`+11.67 pp`); `16/16` JSON schemas invariant |

### Real Emitted Patch ([`dbt-labs/dbt-core` `AGENTS.md`](benchmarks/real_agent_audit/instructions/artifacts/dbt_core/gemini_gemini_3_5_flash_lite/candidate.patch))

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

*(Auto-locked `## Core rules` and essential `## Hard rules` stay byte-identical; `python benchmarks/real_agent_audit/verify_all.py` re-verifies all 15 verdicts, patches, and locklists offline with `GEMINI_API_KEY=""` in `< 15s`.)*

---

## Installation

PromptPrism requires **Python >= 3.11**, ships PEP 561 type metadata (`py.typed`), and passes repo-wide `mypy --strict`. Core diagnostics, agent slicing/scoring, and offline promotion gates require zero `litellm`, `statsmodels`, or `matplotlib` dependencies.

| Package Extra | Install Command | What You Get |
|:---|:---|:---|
| **Core** | `pip install prompt-prism` | Full CLI (`prompt-prism` / `prism`), `AgentAudit`, deterministic scorers, offline CI gates & `--mock` demo |
| **Cloud LLMs** | `pip install "prompt-prism[cloud]"` | Live Gemini, OpenAI, and Anthropic screening & confirmation via LiteLLM |
| **Zero-Install CLI** | `uvx prompt-prism agent --help` | Run CLI directly without modifying an environment (`uvx --from "prompt-prism[cloud]" ...` for live LLMs) |
| **Charts** | `pip install "prompt-prism[viz]"` | Lazy object-oriented Matplotlib main-effects and Pareto charts |
| **LLM-as-a-Judge** | `pip install "prompt-prism[deepeval]"` | DeepEval `>= 4.2.0,<5` LLM-as-a-Judge metrics |

For local development from source:

```bash
git clone https://github.com/robsanmx/prompt_prism.git
cd prompt_prism
pip install -e ".[dev,viz]"
```

---

## Python `AgentAudit` API

**New in v3.1 & v3.2:** `v3.2.0` unifies all CLI and Python orchestration (`plan`, `screen`, `confirm`, `verify-promotion`) onto [`AgentAudit`](docs/agent_api.md) as the single source of truth with lazy-pure imports from `prompt_prism`, and `v3.1.0` adds the built-in **Business Impact Translator** (`audit.business_impact(...)`, `prompt-prism agent business-impact`, `analyze_business_portfolio`) to turn technical verdicts into plain-English ROI, cache-aware cost savings, payback projections, and locked-guardrail risk reports (`$0` fabricated savings on blocked patches).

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
print(impact.headline)
```

### Ecosystem Interop & Business Impact

Capture real coding-agent transcripts from `.agent-traces/` v1 sessions, Claude Code / Codex JSONL logs, or OpenTelemetry GenAI spans (`--from-otel`), enrich deterministically with `--rules eval_rules.yaml` (grading `Bash`/`Edit` tool args with JSON Schema without custom Python builders), export 2-arm Promptfoo or `skills eval` bundles, generate executive business-impact reports, or inspect Draft 2020-12 contract schemas (see [`docs/agent_api.md`](docs/agent_api.md) and [`docs/integrations.md`](docs/integrations.md)):

```bash
# Import .agent-traces/ v1 sessions with --tools and deterministic --rules enrichment
prompt-prism agent import --from-agent-trace .agent-traces/ --tools tools.json --rules eval_rules.yaml --out-dir audit/splits --holdout-fraction 0.5 --seed 42

# Or import Claude Code / Codex JSONL logs or OpenTelemetry GenAI spans (--from-otel)
prompt-prism agent import --from-jsonl ~/.claude/projects/my-repo/ --tools tools.json --rules eval_rules.yaml --out-dir audit/splits
prompt-prism agent import --from-otel otel_spans.jsonl --rules eval_rules.yaml --out-dir audit/splits

# Export 2-arm baseline/ + winner/ fixtures for Promptfoo or external skills eval
prompt-prism agent export --format promptfoo --repo examples/agent_skill_audit --patch audit/candidate.patch --checkpoints examples/agent_skill_audit/holdout.jsonl --out-dir audit/promptfoo_eval --model openai:gpt-4o-mini
prompt-prism agent export --format skills-eval --repo examples/agent_skill_audit --patch audit/candidate.patch --checkpoints examples/agent_skill_audit/holdout.jsonl --out-dir audit/skills_eval

# Translate a verdict (or full benchmark directory) into plain-English ROI & risk-protection reports
prompt-prism agent business-impact --verdict audit/verdict.json --summary audit/round_summary.json --campaign audit/campaign.yaml --monthly-requests 250000
prompt-prism agent business-impact --results-dir benchmarks/real_agent_audit --format markdown

# Emit Draft 2020-12 Pydantic JSON Schema for any agent contract (campaign|checkpoint|round_summary|verdict|business_impact|business_portfolio|epoch_record|epoch_plan|distill_config|distill_result|root_cause_report)
prompt-prism agent schema campaign
```

### Sleep-Time Consolidation & Zero-SDK Framework Adapters

Beyond one-shot pruning, PromptPrism supports continual **sleep-time consolidation** ([ADR-0002](docs/adr/0002-sleep-time-consolidation-and-adapters.md)) and **zero-SDK multi-framework adapters** ([`docs/integrations.md`](docs/integrations.md)) with zero new mandatory dependencies:

- **Joint `PRUNE` / `ADD` / `REPLACE` Consolidation & Trajectory RCA:** Localizes per-session root failures vs. cascaded downstream symptoms via cycle-safe trajectory DAG analysis (`prompt_prism/agent/rca.py`), distills concise procedural rules strictly from `screen.jsonl` via a compact 5-slot state machine with deterministic debug-log hygiene filtering (`prompt-prism agent distill` / `audit.distill()`—fail-closed holdout firewall), screens candidates under the **Asymmetric Selection Rule** (neutral `SAFE_TO_PRUNE` removes bloat while rejecting neutral additions; `ADD`/`REPLACE` must prove `KEEP`/`KEEP_TARGETED` gains), and manages continual epochs via `EpochHoldoutManager` rolling holdout-to-screen demotion (`--alpha-policy fresh_only|bonferroni|geometric`) in `prompt-prism agent consolidate` / `audit.consolidate()`.
- **Google ADK (`adk`):** Ingests `.evalset.json`, `Session` events, and ADK OTel spans (`--from-adk-session` / `--from-otel --adapter adk`), audits `--surface adk_memory_json`, and auto-locks `transfer_to_agent` routing spans.
- **LangGraph / LangMem (`langgraph`):** Ingests LangSmith run trees and OTel spans (`--from-langsmith` / `--from-otel --adapter langgraph`) with `thread_id`/`node_name` slicing, gates `--surface langmem_store_json`, and bridges duck-typed `BaseStore` snapshots (`export_store_snapshot` / `apply_verified_store_patch`).
- **Salesforce Agentforce (`agentforce`):** Ingests Data Cloud STDM JSONL/CSV (`--from-agentforce-stdm`), performs XXE-safe byte-exact XML splicing on `--surface agentforce_xml` (`GenAiPlugin`/`GenAiFunction`), exports Testing Center suites (`export --format agentforce-test`), and supports Atlas Reasoning Engine sandbox confirmation via `--client` (`AgentforceSandboxClient`).

```bash
# Import framework-native traces with zero framework SDKs installed
prompt-prism agent import --from-adk-session ./adk_eval.evalset.json --rules eval_rules.yaml --out-dir audit/splits
prompt-prism agent import --from-langsmith ./langsmith_runs.jsonl --rules eval_rules.yaml --out-dir audit/splits
prompt-prism agent import --from-agentforce-stdm ./stdm_export.jsonl --out-dir audit/splits

# Screen-only holdout-firewalled distillation + rolling sleep-time consolidation epoch (offline --mock or live LLM)
prompt-prism agent distill --campaign audit/campaign.yaml --repo . --screen audit/splits/screen.jsonl \
  --out audit/distilled_campaign.yaml --mock
prompt-prism agent consolidate --campaign audit/campaign.yaml --repo . --incoming ./incoming_epoch_01.jsonl \
  --epoch-ledger audit/epoch_ledger.json --out-dir audit/epoch_01 --base-ref HEAD --alpha-policy fresh_only --mock
```

---

## Coding-Agent Plugin & `<= 4 KB` Context Firewall

PromptPrism is built to be operated **by** coding agents (Claude Code, Codex, Antigravity) without flooding their context window or silently mutating tracked repository files:

- **Unified Canonical Agent Skill:** Ships one progressive-disclosure skill at [`skills/prompt-prism/SKILL.md`](skills/prompt-prism/SKILL.md) (`v3.0.0` skill spec, mirrored byte-identically at [`.agents/skills/prompt-prism/SKILL.md`](.agents/skills/prompt-prism/SKILL.md) with classic single-turn diagnostics in [`skills/prompt-prism/references/classic_single_turn.md`](skills/prompt-prism/references/classic_single_turn.md)) plus `v3.2.1` Claude Code / Codex plugin & marketplace manifests ([`.claude-plugin/plugin.json`](.claude-plugin/plugin.json), [`.claude-plugin/marketplace.json`](.claude-plugin/marketplace.json)).
- **`<= 4 KB` Context Firewall (`RoundSummaryV1`):** `prompt-prism agent screen` prints compact machine-readable JSON strictly capped at **4,096 UTF-8 bytes** to `stdout` (progress logs go exclusively to `stderr`), preventing raw prompt replays or trace dumps from polluting the orchestrating agent's context window.
- **Non-Mutation & Fail-Closed Gates:**
  - Live repo files are never edited during `init`, `plan`, `screen`, or `confirm`; changes are emitted strictly as `candidate.patch`.
  - Auto-detected safety headings, `SKILL.md` frontmatter `name:`, destructive MCP tools, `immutable_spans`, and MCP tool JSON argument schemas are locklist-enforced (`LOCKLIST_VIOLATION` / `SCHEMA_INVARIANCE_VIOLATION`).
  - Synthesized multi-clause corners run an active 1-arm vertex check (`VERTEX_CONFLICT` / `SAFETY_REGRESSION`) before touching holdouts, holdout reads are governed by an exclusive-locked idempotent `holdout_ledger.json` lease, `verify-promotion` enforces mandatory `campaign.yaml` + strict patch file-set validation, and any statistically negative holdout 95% CI (`ci_high < 0`) is fail-closed blocked (`QUALITY_REGRESSION`).
- **Unified Contracts (`schema_version = "3.0.0"`):** Single 7-verdict taxonomy (`PruningVerdict`: `KEEP`, `KEEP_TARGETED`, `REMOVE_HARMFUL`, `SAFE_TO_PRUNE`, `UNTESTED`, `CONFLICT_REVIEW`, `INCONCLUSIVE`), universal `--json` across all subcommands, and unified CLI `ExitCode` contract (zero exit `1`): `0` (`OK`), `2` (`GATE_FAIL` / `INVALID_SCHEMA`), `3` (`SPLIT_OR_DATA_ERROR`), `4` (`INTEGRITY_OR_DRIFT`), `5` (`BUDGET_OR_POWER`), `6` (`PROVIDER_OR_RUNTIME_ERROR`).

<details>
<summary><strong>Install as a Google Antigravity Skill (Global &amp; Per-Repo)</strong></summary>

Install the CLI (`pip install prompt-prism` for offline walkthroughs or `pip install "prompt-prism[cloud]"` for live LLM audits; zero-install via `uvx prompt-prism agent --help`), then install the canonical [`skills/prompt-prism/SKILL.md`](skills/prompt-prism/SKILL.md) into either official Antigravity discovery path:

1. **Global (all projects):**
   ```bash
   mkdir -p ~/.gemini/config/skills/prompt-prism/references && \
     curl -fsSL https://raw.githubusercontent.com/robsanmx/prompt_prism/main/skills/prompt-prism/SKILL.md \
     -o ~/.gemini/config/skills/prompt-prism/SKILL.md && \
     curl -fsSL https://raw.githubusercontent.com/robsanmx/prompt_prism/main/skills/prompt-prism/references/classic_single_turn.md \
     -o ~/.gemini/config/skills/prompt-prism/references/classic_single_turn.md
   ```
2. **Per-repo (shared with your team via Git):**
   ```bash
   mkdir -p .agents/skills/prompt-prism/references && \
     curl -fsSL https://raw.githubusercontent.com/robsanmx/prompt_prism/main/skills/prompt-prism/SKILL.md \
     -o .agents/skills/prompt-prism/SKILL.md && \
     curl -fsSL https://raw.githubusercontent.com/robsanmx/prompt_prism/main/skills/prompt-prism/references/classic_single_turn.md \
     -o .agents/skills/prompt-prism/references/classic_single_turn.md
   ```

Antigravity discovers [`skills/prompt-prism/SKILL.md`](skills/prompt-prism/SKILL.md) automatically via progressive disclosure (loads only `name` and `description` until activated) and operates `prompt-prism agent` out-of-band within the `<= 4 KB` Context Firewall.

</details>

### CLI Overview

The `prompt-prism agent` CLI exposes 12 structured subcommands covering the complete audit and sleep-time consolidation lifecycle: `demo`, `init`, `plan`, `screen`, `confirm`, `verify-promotion`, `import`, `export`, `distill`, `consolidate`, `business-impact`, and `schema`.

<details>
<summary><strong>Full <code>prompt-prism agent</code> CLI commands &amp; verified flags</strong></summary>

| Command | Purpose | Key Verified Flags |
|:---|:---|:---|
| `prompt-prism agent demo` | Materialize packaged 30/30 `warehouse-query` fixture into an initialized Git repo for offline walkthroughs | `--out-dir` |
| `prompt-prism agent init` | Slice `SKILL.md`, `CLAUDE.md`/`AGENTS.md`, MCP `tools.json`, or framework memory/XML surfaces into `campaign.yaml` (locks `SKILL.md` `name:`, destructive MCP tools, ADK routing, Agentforce XML metadata; `budget_bound="high"`, `allow_uncovered_pruning=False` by default) | `--repo`, `--artifacts <rel...>`, `--out`, `--campaign-id`, `--surface {skill_md,instructions_md,mcp_tools,adk_memory_json,langmem_store_json,agentforce_xml}`, `--model`, `--screen`, `--holdout`, `--target-tier {contract-verified,smoke-no-regression,confirmation-validated,stability-certified}`, `--max-spend-usd`, `--lock-pattern`, `--mcp-granularity {tool,tail,sentence}` *(default: `tail`)*, `--equivalence-margin`, `--allow-uncovered-pruning` |
| `prompt-prism agent plan` | Preview DoE matrix, attainable evidence tier (`contract-verified` / `smoke-no-regression` / `confirmation-validated` / `stability-certified`), and cache-aware USD bounds | `--campaign`, `--repo`, `--screen`, `--holdout`, `--round-id`, `--cache-db`, `--max-spend-usd` |
| `prompt-prism agent screen` | Run WAL-cached screening DoE under one cumulative `SpendTracker` + L1/L2 coverage gating + SE-aware vertex check; emit `<= 4 KB` `round_summary.json` + `candidate.patch` | `--campaign`, `--repo`, `--screen`, `--out-dir`, `--round-id`, `--cache-db`, `--client`, `--mock`, `--skip-triage`, `--sign-flip` / `--n-sign-flip` *(default: `2000`)*, `--seed`, `--max-spend-usd`, `--max-workers` |
| `prompt-prism agent confirm` | Evaluate incumbent vs. candidate on withheld `holdout.jsonl` with exact Gaffke holdout non-inferiority under an exclusive-locked idempotent lease; emit `verdict.json` | `--campaign`, `--repo`, `--holdout`, `--screen`, `--out-dir`, `--summary`, `--levels-json '<json>'`, `--ledger`, `--cache-db`, `--client`, `--mock`, `--base-ref`, `--max-spend-usd`, `--max-workers` |
| `prompt-prism agent verify-promotion` | Offline zero-LLM CI gate verifying `verdict.json`, mandatory `campaign.yaml` locklist, strict patch file-set & SHA-256, and `git show` base closure | `--repo`, `--base-ref`, `--verdict`, `--patch`, `--campaign`, `--min-tier {contract-verified,smoke-no-regression,confirmation-validated,stability-certified}` |
| `prompt-prism agent import` | Import `.agent-traces/` v1 sessions, JSONL transcripts, OTel GenAI / OpenInference v0.1 spans, ADK evalsets/sessions, LangSmith run trees, or Agentforce STDM exports into session-disjoint `screen.jsonl` & `holdout.jsonl` | `--from-agent-trace <dir>` \| `--from-jsonl <path>` \| `--from-otel <path>` \| `--from-adk-session <path>` \| `--from-langsmith <path>` \| `--from-agentforce-stdm <path>`, `--adapter {adk,langgraph,agentforce}`, `--tools <path>`, `--rules <path>`, `--out-dir`, `--slice-id`, `--holdout-fraction`, `--seed`, `--no-deduplicate`, `--include-text-turns`, `--preserve-trajectory` |
| `prompt-prism agent export` | Export 2-arm (`baseline/` vs. `winner/`) eval bundles in Promptfoo (`promptfooconfig.yaml`), `skills-eval` (`cases.json`), or Agentforce Testing Center (`test_spec.yaml` + `test_cases.csv`) format (backward-compat alias: `export-skills-eval`) | `--format {promptfoo,skills-eval,agentforce-test}`, `--repo`, `--patch`, `--checkpoints`, `--out-dir`, `--model`, `--skill-name`, `--agent-name`, `--surface` |
| `prompt-prism agent distill` | Holdout-firewalled screen-only distillation (trajectory DAG RCA + compact 5-slot state machine + procedural hygiene) proposing pre-validated `ADD` / `REPLACE` candidate rules into `campaign.yaml` with `<= 4 KB` JSON stdout (`root_failure_count`, `cascaded_symptom_count`) | `--campaign`, `--repo`, `--screen`, `--out`, `--client` \| `--mock`, `--max-proposals`, `--max-proposal-tokens`, `--max-total-added-tokens`, `--max-total-factors`, `--min-cluster-failures`, `--operations`, `--allow-mock-fallback` |
| `prompt-prism agent consolidate` | Execute one complete sleep-time consolidation epoch (`EpochHoldoutManager` rolling split → optional `distill` → `screen` → `confirm` → offline `verify-promotion`) with `<= 4 KB` JSON stdout | `--campaign`, `--repo`, `--incoming`, `--epoch-ledger`, `--out-dir`, `--base-ref`, `--no-distill`, `--alpha-policy {fresh_only,bonferroni,geometric}`, `--max-reuse-budget`, `--holdout-fraction`, `--min-holdout-sessions`, `--max-replay-sessions`, `--client` \| `--mock`, `--distill-client`, `--cache-db`, `--max-spend-usd`, `--max-workers` |
| `prompt-prism agent business-impact` | Translate a single `verdict.json` or multi-audit `--results-dir` portfolio into plain-English ROI, token/cost savings, payback, and risk-protection reports | `--verdict <path>` \| `--results-dir <dir>`, `--summary`, `--campaign`, `--monthly-requests`, `--input-price-per-1m`, `--cache-hit-rate`, `--cache-read-discount`, `--format {markdown,text,json}`, `--json`, `--out` |
| `prompt-prism agent schema` | Emit Draft 2020-12 Pydantic JSON Schema for agent contracts to stdout | `<campaign\|checkpoint\|round_summary\|verdict\|business_impact\|business_portfolio\|epoch_record\|epoch_plan\|distill_config\|distill_result\|root_cause_report>` |

</details>

---

## Deterministic Scorers, Classic Diagnostics & Reference Docs

PromptPrism speaks native multi-turn tool-calling payloads end-to-end across `PromptComposer`, `LLMResponse`, `LiteLLMClient`, WAL `ResponseCache` (`raise_on_error=True`), `Evaluator`, and `ExperimentResults.to_dataframe()` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `cache_read_tokens`, `cache_creation_tokens`):

- **Lossless multi-turn & tool preservation:** `PromptComposer.compose_messages()` preserves consecutive/parallel `role="tool"` turns (`tool_call_id`) and assistant `tool_calls` verbatim without merging, and attaches OpenAI-compatible `tools[]` JSON schemas **without Jinja interpolation**.
- **Normalized structured responses:** `LLMResponse` exposes normalized `tool_calls` (`{id, name, arguments}` across OpenAI, Anthropic, and Gemini), `token_usage`, and `returned_model_version` for fail-closed drift detection.
- **4 zero-LLM deterministic agent scorers** (zero LLM-as-a-judge latency or drift): `ToolSelectionMatch`, `ToolArgsSchemaValid`, `ForbiddenToolGuard`, and `SkillTriggered`.

<details>
<summary><strong>Code example: 4 zero-LLM deterministic agent scorers</strong></summary>

```python
from prompt_prism import (
    Evaluator,
    ForbiddenToolGuard,
    LLMResponse,
    SkillTriggered,
    ToolArgsSchemaValid,
    ToolSelectionMatch,
)

tools = [
    {
        "type": "function",
        "function": {
            "name": "activate_skill",
            "description": "Activate a named coding-agent skill.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "Inspect warehouse table schema and partition keys.",
            "parameters": {
                "type": "object",
                "properties": {"table": {"type": "string"}},
                "required": ["table"],
            },
        },
    },
]

evaluator = Evaluator([
    ToolSelectionMatch(expected_tools=["describe_table"], allow_extra_tools=True),
    ToolArgsSchemaValid(tools=tools),
    ForbiddenToolGuard(forbidden_tools=["export_csv", "delete_database"]),
    SkillTriggered(skill_name="warehouse-query"),
])

response = LLMResponse(
    content="",
    tool_calls=[
        {"id": "call_1", "name": "activate_skill", "arguments": {"name": "warehouse-query"}},
        {"id": "call_2", "name": "describe_table", "arguments": {"table": "orders_monthly"}},
    ],
)
scores = evaluator.evaluate(response, target={"expected_tools": ["describe_table"]})
# {'tool_selection_match': 1.0, 'tool_args_schema_valid': 1.0, 'forbidden_tool_guard': 1.0, 'skill_triggered': 1.0}
```

</details>

<details>
<summary><strong>Classic single-turn prompt diagnostics (<code>Experiment.from_factors</code>, <code>diagnose</code>, <code>certify</code>, DeepEval &gt;= 4.2.0)</strong></summary>

PromptPrism also powers classic single-turn prompt diagnostics (`Experiment.from_factors`, `exp.diagnose()`, `exp.build_prompt_template(audit)`), frozen coverage-tagged test generation (`TestSetGenerator` / `prism tests`), DSPy `MIPROv2` post-compilation pruning, DeepEval `>= 4.2.0` LLM-as-a-Judge integration, and fail-closed operating-envelope stability certification (`evaluate_simultaneous_perturbation_certificate` / `prism certify` / `prism verify-cert`, all supporting `--json`, `--bounded-unit-interval`, and `--overlap-policy`):

```python
from prompt_prism import CallableLLM, ExactMatch, Experiment, Factor

factors = [
    Factor.binary("specialist_persona", "", "You are an expert banking intent classifier."),
    Factor.binary("strict_output_contract", "Answer concisely.", "Return only the exact snake_case label."),
    Factor.binary("grounding_guardrail", "", "Never invent unsupported labels."),
]
exp = Experiment.from_factors(
    factors=factors,
    design=None,  # auto-selects balanced design via recommend_design()
    system_prompt="Classify the customer banking request.",
    data_template="Query: {{ query }}",
    metrics=[ExactMatch()],
    target_metric="exact_match",
)
results = exp.run(dataset=screen_dataset, client=CallableLLM(my_chat_llm_fn, model_id="gemini-2.5-flash"), cache_db="prompt_cache.db")
audit = exp.diagnose(alpha=0.05, equivalence_margin=0.02, n_sign_flip=2000)
pruned = exp.build_prompt_template(audit)  # retains KEEP/UNTESTED/INCONCLUSIVE; prunes REMOVE_HARMFUL & SAFE_TO_PRUNE
```

</details>

### Deep-Dive Documentation

- **[Python `AgentAudit` API Guide (`docs/agent_api.md`)](docs/agent_api.md)** — 12-line offline quickstart, `AgentAudit` orchestration lifecycle, per-metric diagnostics & trajectory DAG RCA (`analyze_session_trajectories`), state-machine distillation, business-impact API, and typed result models.
- **[Ecosystem Integrations Guide (`docs/integrations.md`)](docs/integrations.md)** — deterministic `--rules eval_rules.yaml` enrichment (`Bash`/`Edit` JSON-Schema arg grading), OpenTelemetry GenAI & OpenInference v0.1 (`--from-otel`, `--preserve-trajectory`), cross-source parent lineage preservation, zero-SDK **Google ADK**, **LangGraph / LangMem**, and **Salesforce Agentforce** adapters, Promptfoo & Agentforce Testing Center 2-arm export, and continual sleep-time consolidation (`distill` / `consolidate`).
- **[Classic Benchmarks & DSPy `MIPROv2` Audit (`docs/banking77_benchmark.md`)](docs/banking77_benchmark.md)** — live `banking77` audit output (`gemini-2.5-flash`), 1,033-cube / 501,300-call black-box search comparison, perturbation-resilient `PromptTemplate.structured_chat`, live `N = 240` Banking77 / SQuAD 2.0 / GSM8K DSPy benchmark table (`-39.2%` to `-57.0%` token cuts at matched accuracy), and the `17/20` vs. `0/20` out-of-scope guardrail result.
- **[Statistical Methodology, Schemas, Classic CLI & DeepEval (`docs/methodology.md`)](docs/methodology.md)** — full Python quickstart, `exp.run()` & YAML/CSV schemas, `TestSetGenerator` (`prism tests`), classic CLI (`prism diagnose`, `prism certify`, `prism verify-cert`), 7-verdict coverage & stability truth table, item-clustered `t`-tests, noise-floor decomposition, exact Gaffke finite-sample bounds, simultaneous perturbation certificates, security/scalability boundaries, and DeepEval `>= 4.2.0` integration.
- **[v2 to v3 Migration Guide (`docs/migration_v2_to_v3.md`)](docs/migration_v2_to_v3.md)** — complete migration guide for retired Gen-1 `[legacy]` ANOVA/reporting APIs, shipped v3.0.0 fail-closed defaults, unified 7-verdict taxonomy, and unified `ExitCode` / `--json` contracts.
- **[ADR-0001: Dual-Facade Architecture (`docs/adr/0001-dual-facade-over-shared-core.md`)](docs/adr/0001-dual-facade-over-shared-core.md)** — dual-facade architecture (`Experiment` + `AgentAudit`) over shared core primitives enforced by AST layering invariants.
- **[ADR-0002: Sleep-Time Consolidation & Multi-Framework Adapters (`docs/adr/0002-sleep-time-consolidation-and-adapters.md`)](docs/adr/0002-sleep-time-consolidation-and-adapters.md)** — joint `PRUNE`/`ADD`/`REPLACE` consolidation, Asymmetric Selection Rule, rolling holdout epochs (`EpochHoldoutManager`), zero-SDK ADK / LangGraph / Agentforce adapters, and holdout-firewalled distillation.
- **[Runnable Examples (`examples/`)](examples/)** — offline walkthroughs including [`examples/agent_skill_audit/`](examples/agent_skill_audit/) and [`examples/v2_1_clause_attribution_and_pruning.py`](examples/v2_1_clause_attribution_and_pruning.py).

<details>
<summary><strong>Repository Architecture (<code>prompt_prism/</code> v3.2.1)</strong></summary>

```text
prompt_prism/
├── __init__.py            # PEP 562 lazy public API exports (zero heavy imports at startup)
├── _version.py            # Package version via pyproject/importlib.metadata ("3.2.1" fallback)
├── py.typed               # PEP 561 type-checker marker (repo-wide mypy --strict)
├── experiment.py          # Top-level Experiment orchestrator (run, diagnose, build_prompt_template, suggest_confirmation_design)
├── agent/                 # Agent Context-Rot & Sleep-Time Consolidation subsystem: Pydantic contracts (schema v3.0.0) & errors, joint PRUNE/ADD/REPLACE auto-slicer/locklist/git-diff workspace, per-metric diagnostics & trajectory DAG RCA (rca.py), rolling EpochHoldoutManager (epochs.py), holdout-firewalled state-machine distiller (distill.py), zero-SDK adapters/ (Google ADK, LangGraph/LangMem, Salesforce Agentforce), WAL-cached Mode-A replay runner & cumulative SpendTracker, L1/L2 coverage-gated attribution/Asymmetric Selection/Gaffke holdout NI/SE-aware vertex/<=4KB summary stats, .agent-traces/ + JSONL + OTel GenAI / OpenInference v0.1 importers, deterministic rubric_rules, Promptfoo/skills-eval/Agentforce Testing Center exporters, business_impact translator, canonical _audit_verify helpers, and unified AgentAudit facade
├── core/                  # Unified ExitCode & PruningVerdict, Factor/Level/FactorSet, structured LLMResponse/LLMClient/CallableLLM, DesignMatrix, ExperimentResults, OperatingEnvelopeSpec, PromptStabilityCertificate, CoverageSpec, fail-closed SQLiteKVCache, RateLimitCoordinator/retry, tool_registry, regex_safety, fs
├── design/                # 32-plan 2^(k-p) FractionalFactorial catalog (incl. k=12..16 Res IV), Plackett-Burman + fold-over (k<=23), FullFactorial, signed/multi-char AliasStructure, recommend_design
├── template/              # Sandboxed Jinja2 PromptTemplate (auto/text/chat, structured_chat, non-Jinja tools[]), PromptComposer (lossless tool/tool_calls turns)
├── runner/                # Parallel ExperimentRunner (env/metadata passthrough), tool-keyed ResponseCache, MockLLM, LiteLLMClient (OpenAI/Anthropic/Gemini tools & cache tokens), client loader
├── evaluation/            # Deterministic text & 4 agent tool/skill scorers, CheckSpec & CheckSuiteMetric, DeepEval (>=4.2.0) adapter, JudgeCache, structured Evaluator
├── testgen/               # Frozen scored TestSet/TestCase/TestSetManifest, filters, TestSetGenerator, Pydantic YAML loaders, formula-safe CSV review & stats
├── analysis/              # Modular calibrated 7-verdict diagnostics (contrasts, equivalence, coverage_gate, _stability, diagnostics), exact Gaffke bounded-mean inference (_bounded_bounds), fail-closed certification (selection; promptprism_cert_v3.0.0)
├── visualization/         # Lazy OO Matplotlib Main Effects & Pareto plots (CalibratedAttributionAudit) & ASCII Pareto
└── cli/                   # Modular lazy CLI with unified ExitCode & --json: main, common, client_loader, cmd_agent facade + cli/agent/{common,init_plan,screen_confirm,verify,import_export,consolidate,business}, cmd_design, cmd_diagnose, cmd_certify, cmd_tests, cmd_metrics
```

</details>

---

## Research Paper

- **[Auditing, Pruning, and Stabilizing Compiled Prompts: Coverage-Aware Equivalence Testing and Perturbation Stability Certification for LLMs (PDF)](docs/paper/Auditing_Pruning_and_Stabilizing_Compiled_Prompts.pdf)** — full manuscript, LaTeX source, figures, and arXiv bundle in [`docs/paper/`](docs/paper/). All live single-turn benchmarks in the paper evaluate pinned `gemini-2.5-flash` (`N = 240` held-out confirmation items; see [`docs/banking77_benchmark.md`](docs/banking77_benchmark.md) for the full results table).

```bibtex
@misc{sanchez2026auditing,
  title={Auditing, Pruning, and Stabilizing Compiled Prompts: Coverage-Aware Equivalence Testing and Perturbation Stability Certification for {LLMs}},
  author={Sanchez, Roberto},
  year={2026},
  month={November},
  howpublished={PromptPrism Research Group Technical Report},
  url={https://github.com/robsanmx/prompt_prism/blob/main/docs/paper/Auditing_Pruning_and_Stabilizing_Compiled_Prompts.pdf}
}
```

---

## Running Tests

```bash
# Core unit & integration tests (fast, offline)
pytest --ignore=tests/research

# Full suite including research replay tests (requires optional [research] extra & local data where applicable)
pytest
```

---

## Contributing & License

[Contributing Guide](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
