# Agent Skill Audit Example (`warehouse-query`)

Self-contained fixture demonstrating an end-to-end **Agent Context Rot** audit on a real `SKILL.md` artifact using `prism agent`.

## What's Inside

- `SKILL.md` — Multi-section skill containing:
  - YAML frontmatter (`name`, `description`) for Layer-1 routing.
  - `## Safety & Permissions` — auto-locked into `immutable_spans` by `prism agent init`.
  - `## Schema Inspection Workflow` — **essential** clause that drives correct tool selection (`KEEP`).
  - `## Aggressive Auto-Export` — **harmful** conflicting clause that degrades tool routing (`REMOVE_HARMFUL`).
  - `## Conversational Tone` — **dead bloat** that burns prompt tokens with zero accuracy lift (`SAFE_TO_PRUNE`).
- `screen.jsonl` — 16 unique-session screening checkpoints (`sess_screen_001`..`sess_screen_016`).
- `holdout.jsonl` — 20 strictly disjoint confirmation checkpoints (`sess_holdout_001`..`sess_holdout_020`, zero `session_id` overlap).

## 5-Command Workflow

```bash
# 1. Auto-slice SKILL.md into a reviewable campaign.yaml (safety heading auto-locked)
prism agent init --repo examples/agent_skill_audit --artifacts SKILL.md \
  --screen examples/agent_skill_audit/screen.jsonl \
  --holdout examples/agent_skill_audit/holdout.jsonl \
  --out /tmp/warehouse_audit/campaign.yaml

# 2. Inspect DoE design, attainable tier, and cache-aware pre-flight USD bounds
prism agent plan --campaign /tmp/warehouse_audit/campaign.yaml --repo examples/agent_skill_audit

# 3. Run calibrated screening and emit <= 4 KB RoundSummaryV1 + candidate.patch
prism agent screen --campaign /tmp/warehouse_audit/campaign.yaml \
  --repo examples/agent_skill_audit --out-dir /tmp/warehouse_audit

# 4. Confirm on strictly untouched holdout.jsonl with idempotent holdout leases
prism agent confirm --campaign /tmp/warehouse_audit/campaign.yaml \
  --repo examples/agent_skill_audit --out-dir /tmp/warehouse_audit

# 5. Offline zero-LLM CI promotion gate
prism agent verify-promotion --repo examples/agent_skill_audit \
  --base-ref HEAD --verdict /tmp/warehouse_audit/verdict.json \
  --min-tier confirmation-validated
```
