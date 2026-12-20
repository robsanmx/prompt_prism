---
name: prompt-prism
description: >-
  Canonical PromptPrism v2.2.1 agent context-rot auditor and prompt diagnostics skill for
  SKILL.md files, CLAUDE.md/AGENTS.md instructions, MCP tools.json definitions, and classic
  single-turn prompts. Use whenever the user wants to diagnose which skill, instruction, MCP
  tool, or prompt clauses help, conflict, or add dead token bloat, import .agent-traces/ or
  JSONL transcripts into session-stratified splits, run safe pruning under locked safety spans,
  run the offline demo, export 2-arm skills eval bundles, or gate PRs offline in CI.
---

# PromptPrism Agent Context-Rot Auditor (v2.2.1)

Diagnose and prune **Agent Context Rot** across `SKILL.md`, `CLAUDE.md`/`AGENTS.md`, and MCP `tools.json` using orthogonal fractional-factorial screening, deterministic tool-call scorers, exact finite-sample Gaffke bounded-mean equivalence testing, and hash-bound Git promotion diffs.

For classic single-turn prompt diagnostics (`Experiment`, `TestSetGenerator`, 7-verdict `diagnose`, `certify` / `verify-cert`, DeepEval `>=4.2.0`), see [`references/classic_single_turn.md`](references/classic_single_turn.md).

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

### 1. (Optional) Import `.agent-traces/` or JSONL Transcripts (`import`)

Convert recorded sessions into strictly `session_id`-disjoint `screen.jsonl` and `holdout.jsonl` splits; pass `--tools` (OpenAI/MCP/Anthropic JSON) to attach normalized `tools[]` and populate `expected_tool_arg_schemas`:

```bash
prism agent import \
  --from-agent-trace .agent-traces \
  --tools tools.json \
  --out-dir /tmp/prism_audit/splits \
  --holdout-fraction 0.5 \
  --seed 42
```

For Claude Code or Codex JSONL transcripts, pass `--from-jsonl <path>` (optional flags: `--tools <path>`, `--slice-id <id>`, `--no-deduplicate`). Review any `warnings[]` emitted when `--tools` is omitted or `forbidden_tools` is empty (raw imports are incumbent-fidelity bloat pruning only).

### 2. Auto-Slice Target Artifacts (`init`)

Slice `SKILL.md` (YAML frontmatter `description` + H2/H3 sections; `name:` always locked), `CLAUDE.md`/`AGENTS.md`, or MCP `tools.json` (destructive tools auto-locked) into binary factors (`0 = absent, 1 = present`) with safety sections auto-locked into `immutable_spans`:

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

Inspect `campaign.yaml` and confirm locked `immutable_spans` before proceeding (optional flags: `--campaign-id <id>`, repeatable `--lock-pattern <regex>`, `--mcp-granularity {tool,tail,sentence}`, `--equivalence-margin <float>`).

### 3. Dry-Run Design & Pre-Flight Cost Gate (`plan`)

Inspect the selected DoE matrix, dropped tool-conflicted checkpoints, attainable tier, and cache-aware USD bounds before making any API call:

- `k <= 3`: Exact `FullFactorial` (`2^k` runs).
- `4 <= k <= 8`: Resolution IV (`8–16` runs; main effects clear of 2-factor interactions).
- `9 <= k <= 15`: Automatic Resolution III fallback (`16` runs; warn on 2FI aliasing — confirm survivors or reduce factor count).
- `k > 15`: Exceeds the 16-run fractional catalog — recommend finer slicing or grouping factors.

```bash
prism agent plan \
  --campaign /tmp/prism_audit/campaign.yaml \
  --repo . \
  --round-id round_01 \
  --cache-db /tmp/prism_audit/cache.db \
  --max-spend-usd 50.0
```

### 4. Orthogonal Screening (`screen`)

Run WAL-cached Mode-A screening, 2x incumbent flakiness triage (diagnostic-only), calibrated Gaffke attribution, and the active 1-arm synthesized-vertex gate:

```bash
prism agent screen \
  --campaign /tmp/prism_audit/campaign.yaml \
  --repo . \
  --out-dir /tmp/prism_audit \
  --round-id round_01 \
  --cache-db /tmp/prism_audit/cache.db \
  --sign-flip 200 \
  --seed 42 \
  --max-spend-usd 50.0 \
  --max-workers 4
```

Optional screening flags: `--screen <path>`, `--spec <path>`, `--client <module:callable>`, `--mock`, `--n-sign-flip <n>`, `--skip-triage`.

Read **only** the `<= 4,096`-byte `RoundSummaryV1` JSON from stdout (also written to `round_summary.json`):
- `KEEP` — Essential clause; keep (`level = 1`).
- `REMOVE_HARMFUL` — Hurts tool selection or schema validity; remove (`level = 0`).
- `SAFE_TO_PRUNE` — Statistically negligible token bloat; safe to prune (`level = 0`).
- `INSUFFICIENT_EVIDENCE` — Keep (`level = 1`) until more sessions are available.
- Stop and consult the user if `vertex_status` is `"VERTEX_CONFLICT"` or `"SAFETY_REGRESSION"`, or if `safety_regressions > 0`.

### 5. Withheld Confirmation & Offline CI Gate (`confirm` -> `verify-promotion`)

Evaluate incumbent vs. synthesized candidate on untouched `holdout.jsonl` under a locked idempotent holdout lease (`--screen` must be readable and strictly session-disjoint):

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

Verify `verdict.json` + `candidate.patch` offline (zero LLM calls) before PR review. In v2.2.1, `--campaign` (or an explicit sibling `campaign.yaml`) is **mandatory** — missing `campaign.yaml` fails closed with `SPAN_NOT_FOUND` (exit `4`):

```bash
prism agent verify-promotion \
  --repo . \
  --base-ref HEAD \
  --verdict /tmp/prism_audit/verdict.json \
  --patch /tmp/prism_audit/candidate.patch \
  --campaign /tmp/prism_audit/campaign.yaml \
  --min-tier confirmation-validated
```

### 6. (Optional) Export 2-Arm `agent-strace skills eval` Bundle

Materialize unmodified `baseline/` vs. patched `winner/` fixtures plus `cases.json` for live end-to-end verification:

```bash
prism agent export-skills-eval \
  --repo . \
  --patch /tmp/prism_audit/candidate.patch \
  --checkpoints /tmp/prism_audit/splits/holdout.jsonl \
  --out-dir /tmp/prism_audit/skills_eval \
  --skill-name my-skill
```

## Deterministic CLI Exit Codes

| Exit Code | Meaning |
| :---: | :--- |
| `0` | Success / promotion gate passed |
| `2` | Schema error, safety regression, quality regression (`ci_high < 0`), vertex conflict, genuine drop, or tier below minimum |
| `3` | Split leakage, holdout budget exhausted, uncovered slice blast radius, or import error |
| `4` | Missing `campaign.yaml`/span (`SPAN_NOT_FOUND`), locklist violation, stale base ref, patch/bundle hash mismatch, unbound stability certificate, or model drift |
| `5` | Pre-flight cost cap exceeded or insufficient evidence |
| `6` | Provider/import failure (`litellm` missing), filesystem permission error, SQLite cache error, or unbalanced grid |
