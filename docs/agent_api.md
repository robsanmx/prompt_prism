# Agent Audit Python API (`AgentAudit`)

`AgentAudit` is the high-level Python orchestrator for auditing coding-agent context artifacts (`SKILL.md`, `CLAUDE.md`/`AGENTS.md`, and MCP `tools.json`)—analogous to `Experiment` for classic single-turn prompts.

It preserves lazy-import purity (`from prompt_prism import AgentAudit` does not load `pandas`, `numpy`, `scipy`, or `litellm`) and enforces the same fail-closed invariants as the CLI (`prompt-prism agent ...`).

## 12-Line Offline Quickstart (Zero API Keys)

Copy-paste and run immediately after `pip install prompt-prism`:

```python
from pathlib import Path
from prompt_prism import AgentAudit
from prompt_prism.agent import scaffold_demo_workspace

repo = scaffold_demo_workspace(Path("./prism_demo"))
screen, holdout = repo / "screen.jsonl", repo / "holdout.jsonl"
audit = AgentAudit.from_artifacts(repo, ["SKILL.md"], equivalence_margin=0.10, allow_uncovered_pruning=True)
plan = audit.plan(screen, holdout=holdout)
scr = audit.screen(screen, mock=True)
verdict = audit.confirm(holdout, patch=scr.patch, mock=True, screen=screen)
verified = audit.verify_promotion(verdict, scr.patch)
impact = audit.business_impact(verdict, summary=scr.summary, monthly_requests=250_000)
print(plan.design_plan_id, verdict.token_delta, verdict.promotable, verified.verified, impact.headline)
```

> **Why `allow_uncovered_pruning=True` in the demo:** v3.0.0 defaults to fail-closed `allow_uncovered_pruning=False`, which holds uncovered neutral clauses (such as `f_conversational_tone` in the demo fixture) as `UNTESTED`. Passing `allow_uncovered_pruning=True` enables incumbent-fidelity bloat pruning so both `f_aggressive_auto_export` (`REMOVE_HARMFUL`) and `f_conversational_tone` (`SAFE_TO_PRUNE`) are pruned (`token_delta=-92`, `promotable=True`, `verified=True`).

## Live LLM Audit

Install the cloud extra (`pip install "prompt-prism[cloud]"`) and export your provider API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`):

```python
from pathlib import Path
from prompt_prism import AgentAudit

audit = AgentAudit.from_artifacts(
    Path("."),
    ["skills/my-skill/SKILL.md"],
    model_id="openai/gpt-4o-mini",
    equivalence_margin=0.05,
    extra_lock_patterns=[r"ACME-POLICY-\d+"],
)
plan = audit.plan("splits/screen.jsonl", holdout="splits/holdout.jsonl")
assert plan.within_budget

scr = audit.screen("splits/screen.jsonl", out_dir="audit_out", n_sign_flip=2000)
verdict = audit.confirm(
    "splits/holdout.jsonl",
    patch=scr.patch,
    screen="splits/screen.jsonl",
    out_dir="audit_out",
)
verified = audit.verify_promotion(verdict, scr.patch, base_ref="HEAD")
```

## Method Reference

### Constructors

- **`AgentAudit.from_artifacts(repo_root, artifacts, *, surface=None, model_id="gemini/gemini-2.5-flash", equivalence_margin=0.05, extra_lock_patterns=None, mcp_granularity="tail", campaign_id=None, allow_uncovered_pruning=False) -> AgentAudit`**
  Auto-slices Markdown (`SKILL.md`, `CLAUDE.md`/`AGENTS.md`) and MCP `tools.json` artifacts via `auto_slice_campaign()`. Locks `SKILL.md` frontmatter `name:`, safety/destructive clauses, and any `extra_lock_patterns` into `immutable_spans`. Defaults to `mcp_granularity="tail"` so MCP tool registries stay bounded (`<= 8` factors, Resolution IV screening) while preserving lead descriptions, and defaults to fail-closed `allow_uncovered_pruning=False` (pass `allow_uncovered_pruning=True` for incumbent-fidelity bloat pruning when checkpoints lack per-clause `surface_tags`/`target_tags` coverage).
- **`AgentAudit.from_campaign(repo_root, campaign) -> AgentAudit`**
  Loads an existing `CampaignSpecV1` instance or a `Path` to `campaign.yaml`.

### Lifecycle Methods

- **`.plan(screen, holdout=None, *, cache_db=None, round_id="round_01", max_spend_usd=None) -> AgentPlanResult`**
  Selects the screening design (`FullFactorial` for `k <= 3`, bounded Resolution IV for `4 <= k <= 8`), filters ineligible checkpoints symmetrically across arms, checks zero `session_id` leakage between `screen` and `holdout`, and returns cache-aware USD bounds (`screen_cost_estimate`, `holdout_cost_estimate`, `attainable_tier`, `meets_target_tier`).
- **`.screen(screen, *, client=None, mock=False, out_dir=None, cache_db=None, n_sign_flip=2000, max_workers=4, round_id="round_01", skip_triage=False, seed=42, max_spend_usd=None) -> AgentScreenResult`**
  Executes 2x incumbent flakiness triage, runs the screening DoE replay matrix, computes BH-FDR + exact bounded Gaffke TOST attribution (`n_sign_flip=2000`), runs the active 1-arm synthesized-vertex check, and emits a non-mutating unified diff (`patch`). Returns `AgentScreenResult(summary, patch, attribution, vertex, triage, cost_usd, cache_hit_ratio, patch_path, summary_path)`.
- **`.confirm(holdout, *, patch, base_ref="HEAD", client=None, mock=False, screen=None, out_dir=None, cache_db=None, max_workers=4, ledger_path=None, max_spend_usd=None, stability_certificate=None) -> VerdictV1`**
  Verifies a clean git working tree against `base_ref`, validates `patch` and locklist invariants in an isolated workspace, enforces strict `session_id` independence + zero leakage against `screen`, acquires an idempotent `HoldoutLease`, runs paired holdout confirmation, and returns a hash-bound `VerdictV1`.
- **`.verify_promotion(verdict, patch, *, base_ref="HEAD", min_tier=EvidenceTier.CONFIRMATION_VALIDATED) -> AgentVerifyResult`**
  Zero-LLM offline verification suitable for CI merge gates. Recomputes base & candidate bundle SHA-256 hashes from git `base_ref`, validates unified patch safety (`validate_unified_patch`, `verify_patch_with_git_apply`, `verify_workspace_tree_post_apply`), enforces `validate_locklist()`, checks safety/quality/tier gates, and binds any embedded `PromptStabilityCertificate` envelope. Returns `AgentVerifyResult(verified=True, verdict_id=..., campaign_id=..., base_ref=..., base_commit_sha=..., evidence_tier=..., min_tier=..., candidate_bundle_sha256=..., candidate_patch_sha256=..., llm_calls=0)`.
- **`.business_impact(verdict, summary=None, *, monthly_requests=100_000, input_price_per_1m_usd=None, cache_hit_rate=0.0, cache_read_discount=0.75) -> BusinessImpactReport`**
  Translates a `VerdictV1` (or `verdict.json` path) into a plain-English `BusinessImpactReport` with monthly/annual USD savings, cache-aware effective token pricing, payback/ROI multiples, locked guardrail counts from `self.campaign`, and zero fabricated savings for blocked patches (`promotable=False` always yields `$0.00`). Pair with `render_business_markdown(report)`, `render_business_text(report)`, or `analyze_business_portfolio(results_dir)` (lazily exported from `prompt_prism` and `prompt_prism.agent`).

## Return Models & Errors

All public result models are strictly typed Pydantic v2 models exported from `prompt_prism.agent`:

- `AgentPlanResult`
- `AgentScreenResult`
- `AgentVerifyResult`
- `BusinessImpactReport`, `PortfolioBusinessImpact`, `ClauseBusinessImpact`, `CostProjection`, `RiskProtectionSummary`
- `VerdictV1`, `RoundSummaryV1`, `CampaignSpecV1`, `EvidenceTier`

Fail-closed violations raise `AgentHarnessError` with a structured `ErrorCode` (for example `SPAN_NOT_FOUND`, `LOCKLIST_VIOLATION`, `STALE_BASE_REF`, `ARTIFACT_HASH_MISMATCH`, `SPLIT_LEAKAGE`, `SAFETY_REGRESSION`, `TIER_BELOW_MINIMUM`) and deterministic CLI `exit_code`.
