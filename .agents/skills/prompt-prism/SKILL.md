---
name: prompt-prism
description: >-
  Canonical PromptPrism v3.0.0 agent context-rot auditor and prompt diagnostics skill for
  SKILL.md files, CLAUDE.md/AGENTS.md instructions, MCP tools.json definitions, and classic
  single-turn prompts. Use whenever the user wants to diagnose which skill, instruction, MCP
  tool, or prompt clauses help, conflict, or add dead token bloat, import .agent-traces/,
  JSONL transcripts, or OTel GenAI spans with --rules into session-stratified splits, run safe
  pruning under locked safety spans, run the offline demo, export 2-arm Promptfoo or skills
  eval bundles, emit contract JSON schemas, or gate PRs offline in CI.
---

# PromptPrism Agent Context-Rot Auditor (v3.0.0)

Diagnose and prune **Agent Context Rot** across `SKILL.md`, `CLAUDE.md`/`AGENTS.md`, and MCP `tools.json` using orthogonal fractional-factorial screening, L1/L2 coverage gating, deterministic tool-call scorers, exact finite-sample Gaffke holdout non-inferiority (`smoke-no-regression` vs. `confirmation-validated`), conservative `budget_bound="high"` multi-phase `SpendTracker` budgets, unified 7-verdict `PruningVerdict` (`schema_version = "3.0.0"`), and hash-bound Git promotion diffs.

For classic single-turn prompt diagnostics (`Experiment`, `TestSetGenerator`, 7-verdict `diagnose`, `certify` / `verify-cert`, DeepEval `>=4.2.0`), see [`references/classic_single_turn.md`](references/classic_single_turn.md). For Python orchestration (`AgentAudit`) and OTel/Promptfoo/`--rules` guides, see [`docs/agent_api.md`](../../docs/agent_api.md) and [`docs/integrations.md`](../../docs/integrations.md).

## Context Firewall & Safety Rules

1. **Run out-of-band via CLI only:** Invoke `prism agent ...` (canonical binary `prompt-prism agent ...` or zero-install `uvx prompt-prism agent ...`; use `prompt-prism` if Stoplight Prism occupies `prism` on `PATH`). Do not write ad-hoc inline evaluation scripts inside chat.
2. **Consume only bounded summaries (`<= 4 KB`):** Read **only** the `<= 4,096`-byte `RoundSummaryV1` JSON returned on stdout / `round_summary.json`, plus `verdict.json`. **Never** open or dump raw trial logs, SQLite WAL caches (`cache.db`), or raw `holdout.jsonl` payloads into conversation context.
3. **Never overwrite live repo files:** `prism agent` emits a unified diff (`candidate.patch`) without mutating tracked repository files. Present `candidate.patch` + `verdict.json` for human PR review (`git apply` / `git revert`).
4. **Preserve locked safety spans:** Review `immutable_spans` auto-locked in `campaign.yaml` (`SKILL.md` frontmatter `name:`, safety/permission/guardrail clauses, destructive MCP tools) before spending tokens. Never bypass or delete locked spans.

## Core Out-of-Band Workflow

### 0. (Optional) Zero-API-Key Offline Demo (`demo`)

Materialize the packaged 30-screen / 30-holdout `warehouse-query` fixture into an initialized Git workspace and run the full pipeline offline with `--mock`:

```bash
prism agent demo --out-dir /tmp/prism_demo
```

### 1. (Optional) Import `.agent-traces/`, JSONL Transcripts, or OTel GenAI Spans (`import`)

Convert recorded sessions into strictly `session_id`-disjoint `screen.jsonl` and `holdout.jsonl` splits; pass `--tools` (OpenAI/MCP/Anthropic JSON) and `--rules` (deterministic YAML/JSON rubric rules grading `Bash`/`Edit` args) to enrich checkpoints:

```bash
prism agent import \
  --from-agent-trace .agent-traces \
  --tools tools.json \
  --rules eval_rules.yaml \
  --out-dir /tmp/prism_audit/splits \
  --holdout-fraction 0.5 \
  --seed 42
```

For Claude Code / Codex JSONL transcripts pass `--from-jsonl <path>`, or for OpenTelemetry GenAI spans pass `--from-otel <path>` (optional flags: `--tools <path>`, `--rules <path>`, `--slice-id <id>`, `--no-deduplicate`). Review any `warnings[]` emitted when `--tools` is omitted or `forbidden_tools` is empty (raw imports are incumbent-fidelity bloat pruning only).

### 2. Auto-Slice Target Artifacts (`init`)

Slice `SKILL.md` (YAML frontmatter `description` + H2/H3 sections; `name:` always locked), `CLAUDE.md`/`AGENTS.md`, or MCP `tools.json` (destructive tools auto-locked; `--mcp-granularity` defaults to `tail`) into binary factors (`0 = absent, 1 = present`) with safety sections auto-locked into `immutable_spans` (`allow_uncovered_pruning=False` and `budget_bound="high"` fail-closed defaults):

```bash
prism agent init \
  --repo . \
  --artifacts SKILL.md \
  --surface skill_md \
  --model gemini/gemini-2.5-flash \
  --screen /tmp/prism_audit/splits/screen.jsonl \
  --holdout /tmp/prism_audit/splits/holdout.jsonl \
  --target-tier confirmation-validated \
  --max-spend-usd 50.0 \
  --out /tmp/prism_audit/campaign.yaml
```

Inspect `campaign.yaml` and confirm locked `immutable_spans` before proceeding (optional flags: `--campaign-id <id>`, repeatable `--lock-pattern <regex>`, `--mcp-granularity {tool,tail,sentence}`, `--equivalence-margin <float>`, `--allow-uncovered-pruning` for incumbent-fidelity bloat pruning on uncovered checkpoints). `--target-tier` supports `contract-verified`, `smoke-no-regression`, `confirmation-validated`, and `stability-certified`.

### 3. Dry-Run Design & Pre-Flight Cost Gate (`plan`)

Inspect the selected DoE matrix, dropped tool-conflicted checkpoints, attainable tier, and cache-aware USD bounds before making any API call:

- `k <= 3`: Exact `FullFactorial` (`2^k` runs).
- `4 <= k <= 8`: Resolution IV (`8–16` runs; main effects clear of 2-factor interactions).
- `9 <= k <= 16`: Automatic Resolution III (`16` runs) or 32-run Resolution IV (`k=12..16`) catalog plans; confirm survivors when aliasing exists.
- `k > 16`: Fold-over Plackett-Burman (`k <= 23`) or finer slicing / factor grouping.

```bash
prism agent plan \
  --campaign /tmp/prism_audit/campaign.yaml \
  --repo . \
  --round-id round_01 \
  --cache-db /tmp/prism_audit/cache.db \
  --max-spend-usd 50.0
```

### 4. Orthogonal Screening (`screen`)

Run WAL-cached Mode-A screening under one cumulative `SpendTracker` budget, 2x incumbent flakiness triage (diagnostic-only), L1/L2 coverage-gated Gaffke attribution (`--sign-flip 2000` default), and the SE-aware 1-arm synthesized-vertex gate:

```bash
prism agent screen \
  --campaign /tmp/prism_audit/campaign.yaml \
  --repo . \
  --out-dir /tmp/prism_audit \
  --round-id round_01 \
  --cache-db /tmp/prism_audit/cache.db \
  --sign-flip 2000 \
  --seed 42 \
  --max-spend-usd 50.0 \
  --max-workers 4
```

Optional screening flags: `--screen <path>`, `--spec <path>`, `--client <module:callable>`, `--mock`, `--n-sign-flip <n>`, `--skip-triage`.

Read **only** the `<= 4,096`-byte `RoundSummaryV1` JSON from stdout (also written to `round_summary.json`, `schema_version = "3.0.0"`, unified `PruningVerdict` taxonomy):
- `KEEP` / `KEEP_TARGETED` — Essential clause on baseline or targeted checkpoints; keep (`level = 1`).
- `REMOVE_HARMFUL` — Hurts tool selection or schema validity; remove (`level = 0`).
- `SAFE_TO_PRUNE` — Statistically negligible token bloat (within coverage & cumulative pruning budget); safe to prune (`level = 0`).
- `UNTESTED` — Zero targeted checkpoints exercise this clause (or campaign lacks coverage without `--allow-uncovered-pruning`); keep (`level = 1`) and add targeted coverage.
- `CONFLICT_REVIEW` — Conflicting baseline/targeted or stability evidence; keep (`level = 1`) and review manually.
- `INCONCLUSIVE` — Neither significant nor equivalent/non-inferior (replaces legacy `INSUFFICIENT_EVIDENCE`); keep (`level = 1`) until more sessions are available.
- Stop and consult the user if `vertex_status` is `"VERTEX_CONFLICT"` or `"SAFETY_REGRESSION"`, or if `safety_regressions > 0`.

### 5. Withheld Confirmation & Offline CI Gate (`confirm` -> `verify-promotion`)

Evaluate incumbent vs. synthesized candidate on untouched `holdout.jsonl` with exact Gaffke holdout non-inferiority (`confirmation-validated` requires `ni_passed`; smaller no-regression passes route to `smoke-no-regression`) under a locked idempotent holdout lease:

```bash
prism agent confirm \
  --campaign /tmp/prism_audit/campaign.yaml \
  --repo . \
  --out-dir /tmp/prism_audit \
  --base-ref HEAD \
  --ledger /tmp/prism_audit/holdout_ledger.json \
  --cache-db /tmp/prism_audit/cache.db
```

Optional confirmation flags: `--holdout <path>`, `--screen <path>`, `--summary <path>`, `--levels-json '<json>'`, `--client <module:callable>`, `--mock`, `--max-spend-usd <usd>`, `--max-workers <n>`.

Verify `verdict.json` + `candidate.patch` offline (zero LLM calls) before PR review (`--campaign` or sibling `campaign.yaml` is mandatory; missing `campaign.yaml` fails closed with `SPAN_NOT_FOUND`, exit `4`):

```bash
prism agent verify-promotion \
  --repo . \
  --base-ref HEAD \
  --verdict /tmp/prism_audit/verdict.json \
  --patch /tmp/prism_audit/candidate.patch \
  --campaign /tmp/prism_audit/campaign.yaml \
  --min-tier confirmation-validated
```

### 6. (Optional) Business Impact & ROI Reports (`business-impact`), Eval Exports (`export`), and Schemas (`schema`)

Translate a single `verdict.json` (with optional `--summary` / `--campaign`) or an entire `--results-dir` portfolio into jargon-free Markdown, plain text, or JSON executive ROI and risk-protection reports (zero savings fabricated when `promotable=False`), export 2-arm Promptfoo / `skills eval` bundles, or emit Draft 2020-12 JSON Schema (`campaign`, `checkpoint`, `round_summary`, `verdict`, `business_impact`, `business_portfolio`):

```bash
prism agent business-impact \
  --verdict /tmp/prism_audit/verdict.json \
  --summary /tmp/prism_audit/round_summary.json \
  --campaign /tmp/prism_audit/campaign.yaml \
  --monthly-requests 100000 \
  --format markdown \
  --out /tmp/prism_audit/business_impact.md

prism agent business-impact \
  --results-dir /tmp/prism_audits \
  --cache-hit-rate 0.5 \
  --json

prism agent export \
  --format promptfoo \
  --repo . \
  --patch /tmp/prism_audit/candidate.patch \
  --checkpoints /tmp/prism_audit/splits/holdout.jsonl \
  --out-dir /tmp/prism_audit/promptfoo_eval \
  --model openai:gpt-4o-mini

prism agent export-skills-eval \
  --repo . \
  --patch /tmp/prism_audit/candidate.patch \
  --checkpoints /tmp/prism_audit/splits/holdout.jsonl \
  --out-dir /tmp/prism_audit/skills_eval \
  --skill-name my-skill

prism agent schema business_impact
```

## Unified CLI Exit Codes (`ExitCode` — Zero Exit `1`)

| Exit Code | `ExitCode` | Meaning |
| :---: | :--- | :--- |
| `0` | `OK` | Success / promotion or certification gate passed |
| `2` | `GATE_FAIL` / `INVALID_SCHEMA` | Schema/argument error, safety regression, quality regression (`ci_high < 0`), non-inferiority not proven, vertex conflict, genuine drop, or tier below minimum |
| `3` | `SPLIT_OR_DATA_ERROR` | Data/file loading error, split leakage, holdout budget exhausted, uncovered slice blast radius, or import error |
| `4` | `INTEGRITY_OR_DRIFT` | Missing `campaign.yaml`/span (`SPAN_NOT_FOUND`), locklist violation, stale base ref, patch/bundle hash mismatch, unbound stability certificate, or model drift |
| `5` | `BUDGET_OR_POWER` | Cumulative spend cap exceeded (`COST_LIMIT_EXCEEDED`) or insufficient statistical power |
| `6` | `PROVIDER_OR_RUNTIME_ERROR` | Provider/import failure (`litellm` missing), filesystem permission error, SQLite cache error, or runtime/grid error |
