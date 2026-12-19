# Real-World Agent Context-Rot Benchmarks (`prompt-prism` v2.2)

Self-contained, reproducible open-source benchmark suite evaluating **PromptPrism v2.2** across 5 real upstream coding-agent artifacts (`SKILL.md`, `CLAUDE.md`/`AGENTS.md`, and 16 official MCP tool definitions) and **3 Gemini generations** (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`) for **`$7.9151` total live spend** (`8,896` benchmark calls + `9` smoke calls).

## Quick Verification (`< 15s`, Zero API Keys)

```bash
GEMINI_API_KEY="" ANTHROPIC_API_KEY="" python benchmarks/real_agent_audit/verify_all.py
```

Runs all 3 suites' offline promotion/locklist/diff verifiers (`15/15` runs: `11/15` promoted + `4/15` fail-closed blocked — `2` `SAFETY_REGRESSION`, `1` `VERTEX_CONFLICT`, `1` `QUALITY_REGRESSION`), verifies both 2-arm `skills_eval_export/` bundles, validates `<= 4 KB` Context Firewall compliance across all 15 `round_summary.json` files, checks aggregate spend (`$7.9126 <= $20.00`), and verifies `git status` remains untouched.

## Directory Index

| Path | Description | Live Spend | Runs |
|:---|:---|---:|---:|
| [`REPORT.md`](REPORT.md) | Consolidated evidence-first benchmark report with 15-run master table, cross-generation inversions, fail-closed catches, and verbatim `candidate.patch` diffs | — | `15` |
| [`verify_all.py`](verify_all.py) | Single-command `< 15s` zero-API-key offline verification gate covering Suites A, B, C, and both `skills_eval_export/` bundles | `$0.00` | `15 + 2` |
| [`skills/`](skills/README.md) | **Suite A (`SKILL.md`)** — `anthropics/skills` (`webapp-testing`) + `obra/superpowers` (`verification-before-completion`) | `$2.5838` | `6` |
| [`instructions/`](instructions/README.md) | **Suite B (`CLAUDE.md` / `AGENTS.md`)** — `anthropics/claude-cookbooks` (`CLAUDE.md`) + `dbt-labs/dbt-core` (`AGENTS.md`) | `$3.0551` | `6` |
| [`mcp_tools/`](mcp_tools/README.md) | **Suite C (MCP Tools)** — `@modelcontextprotocol/servers` (16 combined Filesystem + Git tools) | `$2.2736` | `3` |
| [`skills_eval_export/`](skills_eval_export/webapp_testing/cases.json) | Materialized 2-arm (`baseline/` vs. `winner/` + 22-case `cases.json`) exports from `prism agent export-skills-eval` for the two Suite A `gemini-3.8-flash` winners ([`webapp_testing`](skills_eval_export/webapp_testing/), [`verification_before_completion`](skills_eval_export/verification_before_completion/)) | `$0.00` | `2` |
