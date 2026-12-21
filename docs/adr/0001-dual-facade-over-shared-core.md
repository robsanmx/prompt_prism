# ADR-0001: Dual Facade Architecture Over a Shared Acyclic Core

## Status

Accepted

## Date

2026-12-21

## Context

PromptPrism supports two distinct prompt-engineering and auditing workflows that share the same experimental design (fractional-factorial / Plackett-Burman DoE), paired attribution, bounded-mean non-inferiority, caching, and LLM execution foundations, yet operate on fundamentally different input artifacts:

1. **Single-Turn Structured Prompts (`Experiment` + `PromptTemplate` + `TestSet`):**
   - Composes parameterized single-turn or structured chat prompts from discrete `Factor` levels via sandboxed Jinja2 rendering (`prompt_prism/template/composer.py`).
   - Evaluates curated or generated `TestSet` datasets (`prompt_prism/testgen/`) against deterministic or rubric-based `Metric` suites (`prompt_prism/evaluation/`).
   - Runs balanced DoE grids (`prompt_prism/runner/runner.py`) and produces calibrated clause-attribution audits and perturbation stability certificates (`prompt_prism/experiment.py`, `prompt_prism/analysis/`).

2. **Verbatim Repository Agent Surfaces (`AgentAudit` + `prompt_prism.agent`):**
   - Audits live, version-controlled repository agent surfaces — `SKILL.md` (frontmatter + body), `CLAUDE.md` / `AGENTS.md` instructions, and MCP `tools.json` schemas.
   - Slices verbatim spans with explicit locklists (`ImmutableSpan`), splices binary factor combinations while preserving surrounding bytes verbatim (`prompt_prism/agent/workspace.py`), and emits `git diff` unified patches verified through isolated `git apply` checks (`prompt_prism/agent/patch_utils.py`).
   - Replays multi-turn tool-use checkpoints (`CheckpointRecordV1`) under session-clustered Mode-A evaluation (`prompt_prism/agent/runner.py`, `prompt_prism/agent/stats.py`) and emits cryptographically bound `VerdictV1` promotion proofs (`AgentAudit.verify_promotion` / `prism agent verify-promotion`).

As PromptPrism matured from Gen-1 ANOVA (now retired in `v3.0.0`) through Gen-2 clause attribution and Gen-3 agent context-rot auditing, two architectural risks emerged:

- **Infrastructure duplication:** Parallel retry loops, ad-hoc file locks, duplicated ReDoS regex guards, divergent skill/read tool-name lists, separate SQLite cache wrappers, inconsistent bounded-mean inference, and a `cli -> testgen` layering inversion for LLM client loading.
- **Forced abstraction mismatch:** Attempting to funnel verbatim repository file-splicing through Jinja2 `PromptTemplate` rendering, where real repo files routinely contain literal `{{ ... }}`, `{% ... %}`, `${{ ... }}`, YAML frontmatter, and JSON schemas that must stay byte-identical for `git apply` and cryptographic SHA-256 verification.

## Decision

Formalize **two thin, ergonomic facades over one shared, strictly acyclic core**, with **zero duplicated infrastructure** across the two facades.

### 1. Dual Public Facades

| Facade | Entry Point | Surface Representation | Primary Use Case |
|---|---|---|---|
| **Single-Turn Prompt Facade** | `prompt_prism.Experiment` (`prompt_prism/experiment.py`) + `PromptTemplate` + `TestSet` | Parameterized Jinja2 templates + tabular/JSONL test cases | Structured prompt clause attribution, token pruning, and stability certification |
| **Repository Agent Facade** | `prompt_prism.AgentAudit` (`prompt_prism/agent/audit.py`) + `prompt_prism.agent` | Verbatim repository files (`SKILL.md`, `AGENTS.md`, `tools.json`) + `git diff` patches + tool-use checkpoints | Offline-verifiable agent context-rot auditing, locklist enforcement, and holdout promotion gating |

### 2. One Shared Core (Zero Duplicated Infrastructure)

Both facades delegate all cross-cutting mechanics to single canonical modules:

| Concern | Canonical Module | Shared Consumers |
|---|---|---|
| Retry, jitter, `Retry-After`, 4xx fast-fail & shared RPM/429 backoff | `prompt_prism/core/retry.py` (`call_with_retry`, `RateLimitCoordinator`, `is_retryable_response`, `extract_response_retry_after`) | `runner/runner.py`, `runner/client.py`, `agent/runner.py`, `evaluation/check_suite.py`, `testgen/generator.py` |
| Cross-platform atomic writes & advisory file locks | `prompt_prism/core/fs.py` (`atomic_write_text`, `exclusive_file_lock`, `fsync_directory`) | `agent/stats.py` (`HoldoutLeaseStore`), artifact writers |
| Zero-dep AST ReDoS safety analyzer | `prompt_prism/core/regex_safety.py` (`is_safe_regex`, bounded regex execution) | `evaluation/check_suite.py`, `evaluation/metrics.py`, `testgen/filters.py` |
| Canonical skill/read tool-name & arg-key registry | `prompt_prism/core/tool_registry.py` (`DEFAULT_SKILL_TOOL_NAMES`, `DEFAULT_READ_TOOL_NAMES`, `SKILL_NAME_ARG_KEYS`, `READ_PATH_ARG_KEYS`) | `evaluation/metrics.py` (`SkillTriggered`), `agent/importers.py` |
| Thread-safe WAL SQLite KV store with bounded in-memory LRU fallback | `prompt_prism/core/sqlite_kv.py` (`SQLiteKVCache`) | `runner/cache.py` (`ResponseCache`), `evaluation/judge_cache.py` (`JudgeCache`) |
| Exact finite-sample bounded-mean inference (Gaffke 2005 / Vlassis–Thomas 2026 via Gil-Pelaez 1951) | `prompt_prism/analysis/_bounded_bounds.py` (`gaffke_p_upper`, `gaffke_ucb`, `gaffke_ratio_p_upper`, `gaffke_ratio_ucb`) | `analysis/diagnostics.py`, `analysis/selection.py`, `agent/stats.py` |
| Canonical LLM client & `--model` resolution | `prompt_prism/runner/loader.py` (`load_client_from_spec`, `resolve_cli_client`) | `cli/client_loader.py`, `cli/cmd_agent.py`, `cli/cmd_tests.py` |
| Operating-envelope binding for stability certificates | `prompt_prism/core/models.py` (`OperatingEnvelopeSpec`) + `prompt_prism/agent/stats.py` (`build_verdict_stability_envelope`) | `analysis/selection.py`, `agent/stats.py`, `agent/audit.py`, `cli/cmd_agent.py` |

### 3. Strictly Acyclic Subpackage Layering

Subpackage dependencies across `prompt_prism/` MUST form a directed acyclic graph (DAG):

```text
Layer 4 (CLI):         cli ──► agent, analysis, design, evaluation, runner, testgen, core
                                (client loading strictly via cli/client_loader.py -> runner/loader.py)
                         │
Layer 3 (Facades/UI):  agent ──► analysis, design, evaluation, runner, core   (never template/testgen/cli)
                       testgen ──► runner, evaluation, template, core         (never analysis/agent/cli)
                       visualization ──► analysis                             (never runner/agent/testgen/cli)
                       experiment.py (root facade) ──► analysis, design, evaluation, runner, template, testgen, core
                         │
Layer 2 (Engines):     analysis ──► design, core                              (never runner/agent/testgen/cli)
                       runner ──► evaluation, template, core                  (never analysis/agent/testgen/cli)
                         │
Layer 1 (Primitives):  design ──► core                                        (never runner/analysis/agent/testgen/cli)
                       template ──► core                                      (never runner/analysis/agent/testgen/cli)
                       evaluation ──► core                                    (never runner/analysis/agent/testgen/cli)
                         │
Layer 0 (Foundation):  core ──► (stdlib + core data models only; ZERO imports from higher subpackages)
```

Key architectural invariants:

- `core` imports **zero** higher subpackages (and never imports `prompt_prism.experiment`).
- `design`, `template`, and `evaluation` depend only on `core`; they never import `runner`, `analysis`, `visualization`, `testgen`, `agent`, or `cli`.
- `agent` never depends on `template`, `testgen`, `visualization`, `cli`, or `prompt_prism.experiment`, keeping repository-surface splicing cleanly decoupled from Jinja2 prompt composition.
- `cli` never imports `testgen` for LLM client loading; all `--client` and `--model` resolution flows through `prompt_prism/cli/client_loader.py` -> `prompt_prism/runner/loader.py`.
- Gen-1 legacy modules (`prompt_prism.analysis.{anova,effects,optimizer}`, `prompt_prism.reporting`) and `statsmodels` are permanently retired from `prompt_prism/`.

## Alternatives Considered

### 1. Force Verbatim File-Splicing into Jinja2 `PromptTemplate` (Rejected)

- **Why considered:** Would reduce the number of prompt-construction engines from two (`template/composer.py` and `agent/workspace.py`) to one.
- **Why rejected:** Real `SKILL.md`, `AGENTS.md`, and MCP `tools.json` files frequently embed literal `{{ var }}`, `{% block %}`, `${{ secrets.* }}`, Helm snippets, and nested JSON strings. Parsing repository files as Jinja2 templates introduces syntax collisions, template-escaping hazards, and whitespace drift that breaks `git diff` / `git apply` byte-exactness and cryptographic `candidate_bundle_sha256` / `ImmutableSpan` locklist verification. Verbatim span splicing in `agent/workspace.py` is structurally simpler, safer, and auditable.

### 2. Split `prompt_prism.agent` into a Separate Package / Repository (Rejected)

- **Why considered:** Stronger physical isolation between classic prompt optimization and agent auditing.
- **Why rejected:** Both workflows rely on the exact same DoE generators (`design/`), Gaffke bounded-mean math (`analysis/_bounded_bounds.py`), WAL `ResponseCache` / `LiteLLMClient` (`runner/`), deterministic tool metrics (`evaluation/metrics.py`), and `OperatingEnvelopeSpec` (`core/models.py`). Splitting packages for a lean maintainer team would multiply release coordination, break atomic refactors, and invite version skew.

### 3. Leave Gen-2 and Gen-3 as Parallel Stacks with Local Utilities (Rejected)

- **Why considered:** Minimal upfront refactoring cost.
- **Why rejected:** Directly produced historical defects (4 diverged `_is_retryable*` implementations, `read_skill`/`cat` tool-registry drift between `importers.py` and `metrics.py`, `cli -> testgen` client-loading inversion, and inconsistent bounded-mean calibration). Sharing one acyclic core removes entire classes of regressions permanently.

## Consequences

### Positive

- **Zero infrastructure drift:** Bug fixes to retry/backoff, ReDoS protection, WAL caching, Gaffke math, tool matching, or provider payload extraction take effect simultaneously across both `Experiment` and `AgentAudit`.
- **Byte-exact agent patches:** `agent/workspace.py` preserves literal repo syntax and locklists without Jinja2 escaping edge cases.
- **Fast, clean cold-start and packaging:** Acyclic layering preserves `core-minimal` import purity (zero eager `litellm`, `matplotlib`, `deepeval`, or `statsmodels` imports) and supports strict static typing (`mypy`).
- **Focused ergonomics:** Single-turn users interact with `Experiment` without agent-git concepts; agent maintainers interact with `AgentAudit` and `prism agent` without Jinja2 template boilerplate.

### Trade-offs

- Contributors adding shared utilities must place them in the lowest appropriate layer (`core/` or `runner/` or `analysis/`) rather than importing sideways or upward across subpackages.
- `Experiment` and `AgentAudit` each maintain their own thin orchestration layer; cross-cutting policy changes (such as verdict taxonomy or exit codes) must be anchored in shared `core/` contracts so the two facades never diverge.

## Enforcement

Architecture boundaries are enforced automatically on every PR and wheel build via static AST inspection in [`tests/test_architecture_invariants.py`](../../tests/test_architecture_invariants.py) (stdlib `ast` only, zero optional dependencies, executed in `core-minimal` CI):

1. **Zero subpackage import cycles:** Computes Tarjan strongly connected components (SCCs) and Kahn topological sort over every `.py` file in `prompt_prism/` (including nested packages and relative imports).
2. **Strict layering boundaries:** Fails CI if `core` imports any higher subpackage, if `design`/`template`/`evaluation` import `runner`/`analysis`/`agent`/`testgen`/`cli`, if `agent` imports `cli`/`template`/`testgen`, or if `cli` imports `testgen` for client loading.
3. **Zero retired Gen-1 / `statsmodels` imports:** Fails CI if `statsmodels` or retired `prompt_prism.analysis.{anova,effects,optimizer}` / `prompt_prism.reporting` modules are imported anywhere in `prompt_prism/`.
4. **Zero duplicate retryability helpers:** Fails CI if any `def _is_retryable*` / `def is_retryable*` function is defined outside `prompt_prism/core/retry.py`.
