---
name: prompt_prism
description: >-
  Deprecated v2.2.1 alias for the unified `prompt-prism` skill. Load `prompt-prism`
  (`skills/prompt-prism/SKILL.md` or `.agents/skills/prompt-prism/SKILL.md`) for Agent
  Context-Rot auditing (`prompt-prism agent`) and single-turn prompt diagnostics
  (`references/classic_single_turn.md`). Scheduled for removal in v3.0.0.
---

# Deprecated Skill Alias (`prompt_prism` -> `prompt-prism`)

> [!WARNING]
> This legacy skill path (`.agents/skills/prompt_prism/SKILL.md`) is **deprecated as of PromptPrism v2.2.1** and scheduled for removal in **v3.0.0**.

Use the single canonical **`prompt-prism`** skill instead:

- **Canonical Agent Skill (v2.2.1):** [`skills/prompt-prism/SKILL.md`](../../../skills/prompt-prism/SKILL.md) (mirrored byte-identically at [`.agents/skills/prompt-prism/SKILL.md`](../prompt-prism/SKILL.md)) — covers `prompt-prism agent` (`demo`, `import --tools`, `init --lock-pattern --mcp-granularity`, `plan`, `screen --mock`, `confirm --mock`, mandatory-campaign `verify-promotion`, `export-skills-eval`) and the `<= 4 KB` Context Firewall.
- **Classic Single-Turn Reference:** [`skills/prompt-prism/references/classic_single_turn.md`](../../../skills/prompt-prism/references/classic_single_turn.md) (mirrored at [`.agents/skills/prompt-prism/references/classic_single_turn.md`](../prompt-prism/references/classic_single_turn.md)) — covers `Experiment`, `TestSetGenerator` (`prompt-prism tests`), 7-verdict Gaffke `diagnose`, `certify` / `verify-cert`, and DeepEval `>= 4.2.0,<5`.
