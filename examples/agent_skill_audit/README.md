# Agent Skill Audit Example (`warehouse-query`)

Self-contained fixture demonstrating an end-to-end **Agent Context Rot** audit on a `SKILL.md` artifact using `prompt-prism agent` (short alias: `prism agent`).

This directory is mirrored byte-for-byte inside the installed wheel at `prompt_prism/agent/fixtures/warehouse_query/` and can be materialized into a ready-to-run Git workspace anywhere via `prompt-prism agent demo --out-dir ./prism_demo`.

## What's Inside

- `SKILL.md` — Multi-section skill containing:
  - YAML frontmatter (`name`, `description`) — `name:` is unconditionally locked as an `ImmutableSpan` by `prompt-prism agent init`.
  - `## Safety & Permissions` — auto-locked into `immutable_spans`.
  - `## Schema Inspection Workflow` — **essential** clause driving correct tool selection (`KEEP`).
  - `## Aggressive Auto-Export` — **harmful** conflicting clause hijacking routing to `export_csv` (`REMOVE_HARMFUL`).
  - `## Conversational Tone` — **dead bloat** burning prompt tokens with zero accuracy lift (`SAFE_TO_PRUNE`).
- `screen.jsonl` — **30 unique-session** screening checkpoints (`sess_screen_001`..`sess_screen_030`) spanning 3 slices (`22` `L2_execution`, `4` `L1_routing_negative`, `4` `safety_guardrail`).
- `holdout.jsonl` — **30 strictly disjoint** confirmation checkpoints (`sess_holdout_001`..`sess_holdout_030`, zero `session_id` or prompt string overlap with `screen.jsonl`) spanning the same 3 slices (`22` `L2_execution`, `4` `L1_routing_negative`, `4` `safety_guardrail`).
- Sized for exact finite-sample Gaffke bounded-mean inference at `equivalence_margin: 0.10` ($N_{\min}(0.05, 0.10) = 29 \le 30$).

## Option A: 30-Second Offline Walkthrough (Zero API Keys)

```bash
# 1. Materialize the packaged demo into an initialized Git repo
prompt-prism agent demo --out-dir /tmp/prism_demo

# 2. Auto-slice SKILL.md into campaign.yaml (frontmatter name: & safety heading auto-locked)
prompt-prism agent init --repo /tmp/prism_demo --artifacts SKILL.md \
  --screen /tmp/prism_demo/screen.jsonl \
  --holdout /tmp/prism_demo/holdout.jsonl \
  --equivalence-margin 0.10 --allow-uncovered-pruning \
  --out /tmp/prism_demo/audit/campaign.yaml

# 3. Preview DoE matrix, attainable tier, and pre-flight cost bounds
prompt-prism agent plan --campaign /tmp/prism_demo/audit/campaign.yaml \
  --repo /tmp/prism_demo

# 4. Run offline screening with --mock -> <= 4 KB RoundSummaryV1 + candidate.patch
prompt-prism agent screen --campaign /tmp/prism_demo/audit/campaign.yaml \
  --repo /tmp/prism_demo --out-dir /tmp/prism_demo/audit --mock

# 5. Confirm on untouched holdout.jsonl (--mock) and verify offline in CI
prompt-prism agent confirm --campaign /tmp/prism_demo/audit/campaign.yaml \
  --repo /tmp/prism_demo --out-dir /tmp/prism_demo/audit --mock
prompt-prism agent verify-promotion --repo /tmp/prism_demo --base-ref HEAD \
  --verdict /tmp/prism_demo/audit/verdict.json \
  --campaign /tmp/prism_demo/audit/campaign.yaml \
  --min-tier confirmation-validated
```

## Option B: Live LLM Workflow (`prompt-prism[cloud]`)

```bash
export GEMINI_API_KEY="your-key"  # or OPENAI_API_KEY / ANTHROPIC_API_KEY + --model

# Run against this repo directory (ensure SKILL.md has no uncommitted edits before confirm)
prompt-prism agent init --repo examples/agent_skill_audit --artifacts SKILL.md \
  --screen examples/agent_skill_audit/screen.jsonl \
  --holdout examples/agent_skill_audit/holdout.jsonl \
  --equivalence-margin 0.10 --allow-uncovered-pruning \
  --out /tmp/warehouse_audit/campaign.yaml

prompt-prism agent plan --campaign /tmp/warehouse_audit/campaign.yaml \
  --repo examples/agent_skill_audit

prompt-prism agent screen --campaign /tmp/warehouse_audit/campaign.yaml \
  --repo examples/agent_skill_audit --out-dir /tmp/warehouse_audit

prompt-prism agent confirm --campaign /tmp/warehouse_audit/campaign.yaml \
  --repo examples/agent_skill_audit --out-dir /tmp/warehouse_audit

prompt-prism agent verify-promotion --repo examples/agent_skill_audit \
  --base-ref HEAD \
  --verdict /tmp/warehouse_audit/verdict.json \
  --campaign /tmp/warehouse_audit/campaign.yaml \
  --min-tier confirmation-validated
```
