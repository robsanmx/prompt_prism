---
name: prompt-prism
description: >-
  Out-of-band PromptPrism v2.2 agent context-rot auditor for SKILL.md files, CLAUDE.md/AGENTS.md
  instructions, and MCP tools.json definitions. Use whenever the user wants to diagnose which
  skill, instruction, or MCP tool clauses help, conflict, or add dead token bloat, import
  .agent-traces/ or JSONL coding-agent transcripts into session-stratified splits, run safe
  pruning under locked safety spans, export 2-arm agent-strace skills eval bundles, or gate
  skill/prompt pull requests offline in CI.
---

# PromptPrism Agent Context-Rot Auditor

Diagnose and prune **Agent Context Rot** across `SKILL.md`, `CLAUDE.md`/`AGENTS.md`, and MCP `tools.json` using orthogonal fractional-factorial screening, deterministic tool-call scorers, and hash-bound Git promotion diffs.

## Context Firewall & Safety Rules

1. **Run out-of-band via CLI only:** Invoke `prism agent ...` (or `uvx prompt-prism agent ...`). Do not write ad-hoc inline evaluation scripts inside chat.
2. **Consume only bounded summaries (`<= 4 KB`):** Read **only** the `<= 4,096`-byte `RoundSummaryV1` JSON returned on stdout / `round_summary.json`, plus `verdict.json`. **Never** open or dump raw trial logs, SQLite WAL caches (`cache.db`), or raw `holdout.jsonl` payloads into conversation context.
3. **Never overwrite live repo files:** `prism agent` emits a unified diff (`candidate.patch`) without mutating tracked repository files. Present `candidate.patch` + `verdict.json` for human PR review (`git apply` / `git revert`).
4. **Preserve locked safety spans:** Review the `immutable_spans` auto-locked in `campaign.yaml` with the user before spending tokens. Never delete or bypass locked safety, permission, secret, or destructive-command spans.

## Core Out-of-Band Workflow

### 1. (Optional) Import `.agent-traces/` or JSONL Transcripts

Convert recorded sessions into strictly `session_id`-disjoint `screen.jsonl` and `holdout.jsonl` splits:

```bash
prism agent import \
  --from-agent-trace .agent-traces \
  --out-dir /tmp/prism_audit/splits \
  --holdout-fraction 0.5 \
  --seed 42
```

For Claude Code or Codex JSONL transcripts, pass `--from-jsonl <path>` (optional flags: `--slice-id <id>`, `--no-deduplicate`).

### 2. Auto-Slice Target Artifacts (`init`)

Slice `SKILL.md` (YAML frontmatter + H2/H3 sections), `CLAUDE.md`/`AGENTS.md`, or `tools.json` into native-polarity binary factors (`0 = absent, 1 = present`) with safety sections auto-locked into `immutable_spans`:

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

Inspect `campaign.yaml` (optional `--campaign-id <id>`) and confirm locked `immutable_spans` before proceeding.

### 3. Dry-Run Design & Pre-Flight Cost Gate (`plan`)

Inspect the selected DoE matrix (`FullFactorial` for `k <= 3`, `<= 16`-run Res IV for `k >= 4`), dropped tool-conflicted checkpoints, attainable tier, and cache-aware USD bounds before making any API call:

```bash
prism agent plan \
  --campaign /tmp/prism_audit/campaign.yaml \
  --repo . \
  --round-id round_01 \
  --cache-db /tmp/prism_audit/cache.db \
  --max-spend-usd 50.0
```

### 4. Orthogonal Screening (`screen`)

Run cached Mode-A screening, 2x incumbent flakiness triage (diagnostic-only), calibrated attribution, and the active 1-arm synthesized-vertex gate:

```bash
prism agent screen \
  --campaign /tmp/prism_audit/campaign.yaml \
  --repo . \
  --out-dir /tmp/prism_audit \
  --round-id round_01 \
  --cache-db /tmp/prism_audit/cache.db \
  --n-sign-flip 200 \
  --seed 42 \
  --max-spend-usd 50.0 \
  --max-workers 4
```

Optional screening flags: `--screen <path>`, `--spec <path>`, `--client <module:callable>`, `--skip-triage`.

Read **only** the `<= 4,096`-byte `RoundSummaryV1` JSON from stdout (also written to `round_summary.json`):
- `KEEP` — Essential clause; keep (`level = 1`).
- `REMOVE_HARMFUL` — Hurts tool selection or schema validity; remove (`level = 0`).
- `SAFE_TO_PRUNE` — Statistically negligible token bloat; safe to prune (`level = 0`).
- `INSUFFICIENT_EVIDENCE` — Keep (`level = 1`) until more sessions are available.
- Stop and consult the user if `vertex_status == "VERTEX_CONFLICT"` or `safety_regressions > 0`.

### 5. Withheld Confirmation & Offline CI Gate (`confirm` -> `verify-promotion`)

Evaluate incumbent vs. synthesized candidate on untouched `holdout.jsonl` using an idempotent holdout lease:

```bash
prism agent confirm \
  --campaign /tmp/prism_audit/campaign.yaml \
  --repo . \
  --out-dir /tmp/prism_audit \
  --base-ref HEAD \
  --ledger /tmp/prism_audit/holdout_ledger.json \
  --cache-db /tmp/prism_audit/cache.db
```

Optional confirmation flags: `--holdout <path>`, `--screen <path>`, `--summary <path>`, `--levels-json '<json>'` (inline JSON object, e.g. `'{"factor_id": 0}'`), `--client <module:callable>`, `--max-spend-usd <usd>`, `--max-workers <n>`.

Verify `verdict.json` + `candidate.patch` offline (zero LLM calls) before presenting the diff for PR review:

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
| `4` | Missing/ambiguous span, locklist violation, stale base ref, hash mismatch, or model drift |
| `5` | Pre-flight cost cap exceeded or insufficient evidence |
| `6` | Provider failure, SQLite cache error, or unbalanced grid |
