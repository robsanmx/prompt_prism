# PromptPrism UI/UX Strategy & Architecture Research

> **Branch:** `ux/ux`  
> **Target Version:** PromptPrism 2.1+  
> **Status:** Research & Architecture Proposal

---

## 1. Executive Summary & Product Thesis

**PromptPrism is not a generic prompt playground or response-grid viewer.** Tools like Promptfoo, Langfuse, Phoenix, and Braintrust center their UX around comparing raw LLM outputs across prompt variants. PromptPrism solves a narrower, higher-rigor engineering problem:

> **Statistical prompt diagnostics, coverage-aware safe clause pruning, noise-floor auditing, and fail-closed CI/CD release gating.**

Accordingly, PromptPrism's UI/UX should be designed as a **precision scientific instrument** rather than a generic SaaS dashboard. Every interaction should make advanced statistical guarantees (item-clustered contrasts, TOST equivalence, targeted non-inferiority, item-sampling noise floors, and SHA-256-pinned operating envelopes) **immediately legible in 5 seconds**—while making it structurally impossible for a user to misinterpret `p >= 0.05` as "safe to delete" or to mistake an unverified/out-of-envelope prompt for a certified one.

### Recommended Strategy at a Glance

Adopt a **Two-Tier Local-First Hybrid Architecture** powered by a single shared **React + TypeScript + Vite** frontend codebase:

1. **Tier 1 — Zero-Server Self-Contained HTML Reports & Notebook Previews (Core Package, Zero New Python Dependencies):**
   - Compile a lightweight read-only report shell via `vite-plugin-singlefile` (~150–250 KB self-contained HTML) bundled inside `prompt_prism`.
   - Python injects validated Pydantic JSON (`CalibratedAttributionAudit`, `PromptStabilityCertificate`, `TestSet` stats) directly into the HTML shell for `audit.to_html()`, `cert.to_html()`, `prism diagnose --html-out`, `prism certify --html-out`, and Jupyter `_repr_html_()`.
   - Works 100% offline in GitHub PR artifacts, CI logs, Slack attachments, and notebooks with no server and no external CDN calls.
2. **Tier 2 — Local Interactive Workbench (`prism ui`, Optional Extra `pip install "prompt-prism[ui]"`):**
   - A thin, loopback-only **FastAPI + Uvicorn** server serving the compiled SPA and calling PromptPrism's existing Python modules directly.
   - Unlocks stateful, high-friction workflows that static reports cannot handle: **keyboard-first `TestSet` review & freezing**, **paired-item discordance drill-down**, **interactive clause/template + DoE design authoring**, **live `verify-cert` envelope checking**, and **cache/run inspection**.
3. **Files-as-Source-of-Truth Invariant:**
   - Never introduce a proprietary UI database. Every UI action reads and writes PromptPrism's existing disk artifacts (`factors.yaml`, `template.yaml`, `cases.jsonl`, `manifest.json`, `screen_results.csv`, `diag.json`, `stability_cert.json`, `prompt_cache.db`, `judge_cache.db`) so developers, Git diffs, CI pipelines, and AI coding agents stay 100% interoperable.

---

## 2. Audit of Current UX Gaps in PromptPrism 2.0 / 2.1

Inspecting the current codebase reveals five concrete user-experience bottlenecks where a UI adds immediate, measurable leverage:

| Area | Current Implementation in Codebase | User Friction / Gap |
| :--- | :--- | :--- |
| **v2.0/2.1 Audit Reporting** | `prompt_prism/analysis/diagnostics.py` (`CalibratedAttributionAudit.to_markdown()`) outputs up to a 16-column Markdown table. `prompt_prism/reporting/reporter.py` (`AnalysisReport.to_html()`) only supports legacy 1.x `ANOVAResult` and wraps raw Markdown inside `<pre>`. | Hard to scan 7 verdicts, 95% CIs, TOST bounds, targeted coverage (`n_targeted`), and stability flags (`STABILIZING`/`FRAGILE`) simultaneously; no shareable interactive HTML artifact for PRs/CI. |
| **Statistical Visualization** | `prompt_prism/visualization/plots.py` renders static Matplotlib PNGs (`plot_main_effects`, `plot_pareto_effects`, `plot_interaction_effects`) exclusively for 1.x `ANOVAResult`. | Zero visual charts exist for v2.0/2.1 core primitives: TOST equivalence zones, targeted non-inferiority bounds, item-sampling noise-floor share, or `PromptStabilityCertificate` per-env drops (`U95_sim` vs `epsilon`). |
| **TestSet Human Review** | `prompt_prism/testgen/review.py` (`prism tests review export` / `import`) exports escaped JSON strings (`inputs`, `checks`, `reference_pass`, `reference_fail`) to CSV or Markdown for manual editing before re-importing and re-freezing. | Highest daily human friction in v2.1. Reviewers must parse escaped JSON by eye without seeing the corresponding clause text, live deterministic check behavior, or live impact on `min_targeted_items` coverage readiness. |
| **Root-Cause Debugging of Factor Effects** | `ExperimentResults` + CSV/JSONL contain all per-item trial outputs, latencies, and `judge_reasons.*`, while `diagnose` only reports aggregate contrasts. | When `brief_reasoning` hurts by `-3.54 pp`, engineers cannot click the factor to inspect the exact paired items where `L0` passed and `L1` failed side by side. |
| **Authoring & Release Gating** | `factors.yaml` / `template.yaml` authoring, `prism list-designs` / `prism alias`, and `prism certify` / `verify-cert` are purely text/CLI workflows. | Hard to preview multi-turn `PromptTemplate.structured_chat` rendering, visualize fractional factorial alias chains, estimate LLM/judge call costs upfront, or inspect 8-field `OperatingEnvelopeSpec` diffs and temporal canary drift over time. |

### Subtle Codebase Constraints Discovered During Audit
1. **`.gitignore` ignores `*.html` globally** (line 65). Any bundled static HTML shell or SPA build placed under `prompt_prism/` requires explicit `.gitignore` negations (e.g., `!prompt_prism/reporting/static/report_shell.html` and `!prompt_prism/ui/static/**`) or CI-time generation.
2. **`pyproject.toml` keeps core dependencies lean** (`pandas`, `numpy`, `scipy`, `statsmodels`, `pydantic`, `jinja2`, `tabulate`, `pyyaml`, `jsonschema`) and isolates heavy extras (`[viz]`, `[cloud]`, `[deepeval]`, `[dev]`). A `[ui]` extra fits this pattern naturally without bloating CI installs (`prism verify-cert`, `prism diagnose`).
3. **`.github/workflows/publish.yml` runs a pure-Python wheel build** (`python -m build` + `twine check --strict` + wheel smoke test). The packaging plan must explicitly account for how frontend assets enter the wheel cleanly without breaking `pip install git+https://github.com/robsanmx/prompt_prism.git`.
4. **`CalibratedFactorDiagnostic` currently exposes `ci95_low` / `ci95_high`, not `ci90_low` / `ci90_high`:** Because a two-sided `alpha = 0.05` TOST test corresponds mathematically to the **90% confidence interval** (`1 - 2*alpha`) falling strictly inside `[-equivalence_margin, +equivalence_margin]`, Phase 0 should expose exact `ci90_low` / `ci90_high` (using `df = N - 1`) and the one-sided targeted non-inferiority upper bound so visual plots match the Python verdict 100% of the time.

---

## 3. Target Personas & Core Workflows

| Persona | Primary Context | Key Jobs to Be Done | Primary Surface |
| :--- | :--- | :--- | :--- |
| **ML / AI / Prompt Engineer** | Local dev machine + notebooks | Decompose prompts into modular clauses, pick a resolution-safe DoE plan, inspect TOST pruning verdicts, drill into failing paired items, export the pruned prompt. | Tier 2 Local Studio (`prism ui`) + Jupyter `_repr_html_()` |
| **Domain / QA Reviewer** | Local dev or shared branch | Quickly triage tagger-disagreed synthetic test cases (`tagger_agrees == False`), verify checks against `reference_pass` / `reference_fail`, maintain `>= 20` targeted items per clause, re-freeze `TestSet`. | Tier 2 TestSet Review Studio |
| **Tech Lead / Release Approver** | GitHub PRs, CI artifacts, Slack | Review audit evidence tier (`predicted` vs `stability-certified`), verify noise floor is low enough, confirm no `UNTESTED`/`CONFLICT_REVIEW` clause was pruned, check `PromptStabilityCertificate` pass/fail. | Tier 1 Standalone HTML Report |
| **Coding Agent (CLI / Skill)** | Headless terminal / CI | Run `prism tests generate`, `prism diagnose --json-out --html-out`, `prism certify`, `prism verify-cert`; hand off interactive HTML reports or open `prism ui` for human sign-off. | CLI + Shared Disk Artifacts |

---

## 4. Architecture Options Evaluation

We evaluated five candidate architectures used across modern Python ML and LLM-evaluation ecosystems (benchmarking against Inspect AI `inspect view`, Optuna Dashboard, Arize Phoenix, Promptfoo, Streamlit, Gradio, and Textual):

| Architecture | Core Pkg Bloat | Zero-Server CI/PR Reports | Statistical Viz & Matrix UX | Keyboard Review Queue | Offline / Air-Gapped | Maintenance & Packaging Effort | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A. Streamlit / Gradio** (`[ui]` extra) | High (~150MB+ transitive deps; frequent protobuf/altair conflicts) | None (requires live server) | Medium (script rerun model causes flicker; rigid layouts) | Poor (no clean keyboard triage / virtualized diff) | Good | Low initial, high ceiling friction | **Reject** — cannot deliver Tier 1 static reports or precision statistical charts cleanly. |
| **B. FastAPI + Jinja2 + HTMX + Alpine/Plotly** | Low | Partial (needs separate template/Plotly bundle) | Medium (complex linked state turns into JS spaghetti) | Fair | Good | Low (no Node toolchain) | **Fallback only** — weak for linked forest-plot ↔ paired-item drill-down and shared SPA/HTML components. |
| **C. Terminal UI (Textual / Rich)** | Low | None (terminal only) | Poor (cannot render dual-CI forest plots or rich multi-turn prompt diffs) | Good | Excellent | Low | **Complement only** — useful to polish CLI output, not a replacement for visual UI. |
| **D. Hosted SaaS / Electron App** | N/A | Requires hosting/accounts | High | High | Poor (cloud/binary friction) | Very High | **Reject** — violates local-first MIT library & enterprise privacy ethos. |
| **E. Two-Tier Hybrid: React + TS + Vite SPA + Thin FastAPI (`[ui]`) + `vite-plugin-singlefile` Report Shell** | **Zero in core; Low in `[ui]`** (`fastapi`, `uvicorn`) | **Excellent** (single self-contained HTML + Jupyter `_repr_html_()`) | **Excellent** (custom SVG/D3 TOST plots, virtualized TanStack tables, rich diffs) | **Excellent** (instant client state + optimistic saves to disk) | **Excellent** (zero CDN calls) | Medium (Node build in dev/CI; clean separation) | **Recommended** — matches Inspect AI, Optuna Dashboard, and Arize Phoenix gold standard while adding Tier 1 static reports. |

### Why Strategy E Wins Specifically for PromptPrism
1. **One Frontend, Two Delivery Modes:** The exact same React/TypeScript components (`TostForestPlot`, `NoiseFloorGauge`, `CoverageMatrix`, `PrunedPromptDiff`, `StabilityCertificateCard`) power **both** the zero-server Tier 1 HTML report (injected JSON mode) and the live Tier 2 `prism ui` studio (FastAPI REST/SSE mode).
2. **Zero Bloat for CI & Core Library Users:** `pip install prompt-prism` adds **zero** Python dependencies (not even FastAPI) and still gets Tier 1 `audit.to_html()`, `cert.to_html()`, `prism diagnose --html-out`, and Jupyter `_repr_html_()`. Users who want the interactive workbench run `pip install "prompt-prism[ui]"` and `prism ui`.
3. **Future IDE & Agent Extensibility:** Because the SPA communicates over typed JSON contracts, the same bundle can be embedded inside a VS Code webview extension (mirroring Inspect AI) or an MCP App side-pane with minimal glue code.

---

## 5. Recommended Technical Architecture (Deep Dive)

### 5.1 System Overview

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                       Local Workspace (Source of Truth)                    │
│  factors.yaml │ template.yaml │ tests/<suite>/{cases.jsonl,manifest.json}  │
│  screen_results.csv │ diag.json │ stability_cert.json │ *.db (SQLite)      │
└───────────────────────────────┬───────────────────────────────┬────────────┘
                                │                               │
            ┌───────────────────▼───────────────────┐           │
            │    Tier 1: Core Package (No Server)   │           │
            │  • audit.to_html() / _repr_html_()    │           │
            │  • cert.to_html()  / _repr_html_()    │           │
            │  • prism diagnose --html-out          │           │
            │  • prism certify  --html-out          │           │
            │  Injects JSON into report_shell.html  │           │
            │  (vite-plugin-singlefile, 0 CDN deps) │           │
            └───────────────────────────────────────┘           │
                                                                │
            ┌───────────────────────────────────────────────────▼────────────┐
            │        Tier 2: Local Studio (`pip install prompt-prism[ui]`)   │
            │                    `prism ui [workspace_dir]`                  │
            │  ┌───────────────────────────┐   ┌──────────────────────────┐  │
            │  │ FastAPI + Uvicorn         │   │ Bundled React + TS SPA   │  │
            │  │ (127.0.0.1 loopback only) │◄─►│ (prompt_prism/ui/static) │  │
            │  │ • /api/workspace          │   │ • Audit & TOST Explorer  │  │
            │  │ • /api/audit/*            │   │ • TestSet Review Queue   │  │
            │  │ • /api/testsets/*         │   │ • Clause & DoE Planner   │  │
            │  │ • /api/designs/*          │   │ • Cert & Canary Gate     │  │
            │  │ • /api/certificates/*     │   │ • Run Monitor & Caches   │  │
            │  │ • /api/runs/stream (SSE)  │   └──────────────────────────┘  │
            │  └───────────────────────────┘                                 │
            └────────────────────────────────────────────────────────────────┘
```

### 5.2 Frontend Stack (`web/`)
- **Framework:** React 19 + TypeScript (strict mode) + Vite 6.
- **Styling:** Tailwind CSS v4 with CSS custom properties for light/dark themes (no heavy component runtime lock-in; lightweight headless primitives like Radix/Base UI for accessible dialogs, popovers, and keyboard focus).
- **Visualizations:**
  - **Custom SVG + lightweight `d3-scale` / `d3-axis`** for statistical plots (Dual-Zone TOST Forest Plot, Stability Drop Intervals, Noise-Floor Gauge, Alias Matrix). *Why not Plotly/ECharts?* Custom SVG with `d3-scale` keeps the Tier 1 single-file HTML bundle under ~200 KB (vs. ~3–4 MB for Plotly), gives pixel-exact alignment of 90% vs. 95% CIs, truncated-axis indicators, and full screen-reader accessibility.
  - **TanStack Table** for virtualized, sortable trial/item tables and paired discordance inspection.
- **Type Safety Across the Boundary:** Export JSON Schemas directly from PromptPrism's Pydantic v2 models (`CalibratedAttributionAudit`, `PromptStabilityCertificate`, `OperatingEnvelopeSpec`, `TestCase`, `TestSetManifest`, `DesignMatrix`) and generate `web/src/types/schema.ts` via `json-schema-to-typescript` (or `openapi-typescript` from FastAPI's `/openapi.json`) as a checked CI step so Python and TypeScript schemas never drift.
- **Two Vite Build Entries (One Shared Component Library):**
  1. `vite.report.config.ts` (uses `vite-plugin-singlefile`) → builds `prompt_prism/reporting/static/report_shell.html` (read-only Audit + Certificate + TestSet Stats viewers; reads `<script id="prism-data" type="application/json">`).
  2. `vite.studio.config.ts` → builds `prompt_prism/ui/static/` (full multi-view workbench talking to `/api/*`).

### 5.3 Backend API Surface (`prompt_prism/ui/`)
Keep the FastAPI layer ultra-thin—pure validation, serialization, and workspace file discovery delegating 100% of statistical and template logic to existing `prompt_prism` modules:

| Endpoint Group | Key Routes | Underlying PromptPrism Module |
| :--- | :--- | :--- |
| **Workspace** | `GET /api/workspace/discover`, `POST /api/workspace/select` | Discovers `factors.yaml`, `template.yaml`, `tests/*`, `*.csv`/`*.jsonl`, `diag*.json`, `*cert*.json`, `*.db` in the target directory. |
| **Diagnostics & Drill-Down** | `POST /api/audit/run`, `GET /api/audit/file`, `GET /api/audit/discordant-items`, `POST /api/audit/pruned-prompt` | `analysis.diagnostics.run_calibrated_attribution_audit`, `template.composer.PromptComposer` |
| **TestSet Review & Freeze** | `GET /api/testsets/{id}/stats`, `GET /api/testsets/{id}/cases`, `PATCH /api/testsets/{id}/cases/{case_id}`, `POST /api/testsets/{id}/check-preview`, `POST /api/testsets/{id}/freeze` | `testgen.models.TestSet`, `testgen.review.compute_testset_stats`, `evaluation.check_suite.CheckSuiteMetric` |
| **Clauses & DoE Planner** | `GET/PUT /api/config/factors`, `GET/PUT /api/config/template`, `POST /api/template/preview`, `GET /api/designs/recommend`, `GET /api/designs/{plan_id}/alias` | `testgen.loaders`, `template.composer`, `design.catalog`, `design.recommender`, `design.aliasing` |
| **Certificates & Gates** | `GET /api/certificates`, `POST /api/certificates/verify`, `POST /api/certificates/certify` | `core.models.PromptStabilityCertificate`, `analysis.selection.evaluate_simultaneous_perturbation_certificate` |
| **Runs & Caches** | `GET /api/caches/summary`, `GET /api/caches/entries`, `POST /api/runs/estimate`, `POST /api/runs/start`, `GET /api/runs/{run_id}/events` (SSE) | `runner.cache.ResponseCache`, `evaluation.judge_cache.JudgeCache`, `experiment.Experiment` |

### 5.4 Packaging, `.gitignore`, and CI/CD Strategy

To preserve frictionless `pip install prompt-prism`, `pip install "prompt-prism[ui]"`, and `pip install git+https://github.com/robsanmx/prompt_prism.git`:

1. **Optional Extra in `pyproject.toml`:**
   ```toml
   [project.optional-dependencies]
   ui = [
       "fastapi>=0.115.0",
       "uvicorn>=0.30.0",
   ]

   [tool.setuptools.package-data]
   prompt_prism = [
       "reporting/static/*.html",
       "ui/static/**/*",
   ]
   ```
2. **CLI Entrypoint Behavior (`prism ui`):**
   - Check for `fastapi` / `uvicorn` lazily inside the `ui` subcommand handler; if absent, exit cleanly with:
     `Install the UI extra to run PromptPrism Studio: pip install "prompt-prism[ui]"`
   - Flags: `prism ui [WORKSPACE_DIR] --host 127.0.0.1 --port 8765 --no-open --audit diag.json --tests tests/suite/ --cert cert.json`.
3. **Frontend Asset Strategy for Wheels & Git Installs:**
   - **Recommended:** Keep `web/` as clean TypeScript source, build both bundles in `.github/workflows/publish.yml` (add `actions/setup-node` + `npm ci && npm run build:all` right before `python -m build`), **and** commit only the small minified `prompt_prism/reporting/static/report_shell.html` (or build-on-release with a helpful fallback error in editable dev mode if `npm run build` hasn't been run).
   - **Why:** Committing only the compact single-file `report_shell.html` guarantees that even `pip install git+https://...` works for Tier 1 HTML reports with zero Node.js required on the user's machine, while keeping Git diffs clean (or using a dedicated release commit / CI step for the Tier 2 SPA bundle).
   - Add explicit negations to `.gitignore` below `*.html`:
     ```gitignore
     !prompt_prism/reporting/static/report_shell.html
     !prompt_prism/ui/static/**
     ```
4. **Security & Local Trust Boundaries:**
   - Bind strictly to `127.0.0.1` by default (never `0.0.0.0` unless user explicitly passes `--host` + confirmation warning).
   - Enforce `Origin` / `Host` header validation and a per-session random CSRF token injected into the served HTML for all mutating `POST`/`PUT`/`PATCH` endpoints (preventing DNS rebinding or cross-site local requests from modifying local YAML/TestSet files).
   - Restrict all filesystem reads/writes strictly to resolved paths inside `workspace_dir` (reject path traversal `..`).
   - Escape `<` as `\u003c` when embedding JSON inside `<script type="application/json">` in Tier 1 HTML reports to eliminate any XSS vector from untrusted LLM outputs.
   - Preserve PromptPrism's existing security invariant: never enable `allow_custom_checks=True` for synthetic test cases from the UI.
   - Require an explicit **Cost & Call Budget Confirmation Modal** (`estimate_judge_calls()` + `n_runs * N` LLM calls) before any UI button can trigger live LLM API requests.

---

## 6. Information Architecture & Flagship UX Modules

PromptPrism Studio is organized around the **exact 5-step scientific lifecycle** documented in PromptPrism's methodology, with top-level navigation following the natural progression from authoring to gating:

```text
[1. Clauses & Design] → [2. TestSet Review] → [3. Run & Cache] → [4. Attribution Audit] → [5. Stability Gate]
```

Users can jump straight into **any** stage by passing existing files (e.g., `prism ui --audit diag.json` lands directly on **4. Attribution Audit**; `prism ui --tests tests/banking77/` lands directly on **2. TestSet Review**).

---

### Module 1 (Flagship): Calibrated Attribution & TOST Pruning Explorer
*Replaces the 16-column Markdown table and ships in both Tier 1 HTML reports and Tier 2 Studio.*

1. **Top Summary & Honesty Strip:**
   - **Evidence Tier Pill** (`PREDICTED`, `PREDICTED (SYNTHETIC TESTS)`, `CONFIRMATION-VALIDATED`, `STABILITY-CERTIFIED`) with exact tooltip explaining what is and isn't proven yet.
   - **Noise-Floor Signal/Noise Gauge:** Visual split bar of `noise_variance_share_pct` alongside `RMS_obs`, `RMS_noise`, and `RMS_signal_corrected`. Turns amber with a clear banner whenever `small_sample_warning == True` or item noise exceeds 50% of observed variance (*"High item noise: collect more paired items before tuning small deltas"*).
   - **Safe Token Savings Summary:** Shows exact prunable tokens from `SAFE_TO_PRUNE` + `REMOVE_HARMFUL` clauses separately (never counting `UNTESTED`, `CONFLICT_REVIEW`, or `INCONCLUSIVE_NEED_MORE_ITEMS`).
   - **Inline Warning Rail:** Surfaces `audit.warnings` prominently (generator-equals-model bias, high LLM-judge share, split mismatches).

2. **Signature Visualization — Dual-Zone TOST & Coverage Forest Plot:**
   ```text
   Equivalence Zone [-0.02, +0.02] (shaded band)         Targeted Coverage (n_T >= 20)   Stability   Verdict
   ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
   strict_output_contract     ┆     ┆       ●━━━[━■━]━━━   n_T=35/20  Δ_T=+0.04          NEUTRAL    [✓ KEEP]
   null_date_rule             ┆  [━■━]  ┆                  n_T=35/20  Δ_T=+0.41 (p<.001) NEUTRAL    [★ KEEP_TARGETED]
   specialist_persona         ┆  [■]    ┆                  n_T=35/20  NI p=0.004         NEUTRAL    [✂ SAFE_TO_PRUNE · 8t]
   few_shot_demos             ┆   ━━[━━━■━━━]━━            n_T=35/20  NI p=0.46          STABILIZ.  [? INCONCLUSIVE · 63t]
   brief_reasoning       ━━━[━■━]━━━┆   ┆                  n_T=35/20  Δ_T=-0.02          NEUTRAL    [✕ REMOVE_HARMFUL · 12t]
   escalation_guardrail       ┆  [━■━]  ┆                  n_T=0/20   (no coverage)      —          [⊘ UNTESTED]
   ```
   - **Nested Intervals:** Inner thicker bar = **90% CI** (exact visual check for `alpha=0.05` TOST: fits strictly inside the shaded `[-margin, +margin]` band iff `tost_p < 0.05`); outer thinner whiskers = **95% CI** (exact visual check for two-sided significance against zero).
   - **Colorblind-Safe Shape + Icon + Color Encoding:** Every verdict has a unique icon, border style, and accessible palette color (never green/red alone).
   - **Expandable Row Detail:** Clicking a row opens exact `Lvl 0 / Lvl 1` means, `SE (Clust.)`, `p (Clust.)`, `q (BH)`, `p (Flip)`, `TOST p`, targeted `Δ_T` + `NI p (T)`, stability `Δ Drop` + `q_stab`, and plain-English explanation of *why* this verdict fired.
   - **Exploratory Margin Sensitivity Slider (Tier 2 & Tier 1):** Dragging `±margin` dynamically shifts the shaded equivalence zone so engineers see how sensitive verdicts are to margin choice—while displaying a persistent **`EXPLORATORY — NOT PREREGISTERED`** pill whenever the slider differs from the recorded audit margin.

3. **Paired-Item Discordance Drill-Down (Killer Feature in Tier 2; Top-K Snapshot Optional in Tier 1):**
   - Click **"Inspect Failing / Divergent Items"** on any factor row (e.g., `brief_reasoning`, `Δ = -0.0354`).
   - Displays a virtualized table sorted by largest paired item contrast `|mean(score | L1) - mean(score | L0)|`, filtering by `L0 > L1 (Factor Hurt)` vs `L1 > L0 (Factor Helped)` vs `Targeted Only`.
   - Clicking any item shows a **side-by-side paired diff**: input payload, rendered `L0` vs `L1` responses, exact check pass/fail or `judge_reasons.*`, latency, and token delta.

4. **One-Click Pruned Prompt Diff & Recipe Exporter:**
   - Synthesizes the recommended next prompt directly from `factors.yaml` + `template.yaml` + `audit`:
     - Auto-checks `REMOVE_HARMFUL` and `SAFE_TO_PRUNE` for removal (visually highlighted in red/amber diff).
     - Locks `KEEP` and `KEEP_TARGETED` on.
     - **Hard-locks `UNTESTED`, `CONFLICT_REVIEW`, and `INCONCLUSIVE_NEED_MORE_ITEMS`** (with a tooltip explaining why PromptPrism blocks auto-pruning and a one-click *"Jump to TestSet Coverage"* link for `UNTESTED` clauses).
   - Exports updated `factors.pruned.yaml`, clean rendered prompt text/messages, or a copy-pasteable `prism certify` confirmation command.

---

### Module 2: Keyboard-First TestSet Review & Coverage Studio
*Eliminates manual editing of escaped JSON inside CSV/Markdown files for `prism tests review`.*

1. **Left Rail — Per-Factor Coverage Readiness & Split Lock:**
   - Displays `discovery` vs `confirmation` split counts, `frozen` / `draft` badge, `cases_sha256`, `active_cases_sha256`, and `judge_scored_fraction` warning if `> 50%`.
   - Live progress bar per factor (`discovery_covered / min_targeted_items`, default `20`), highlighting `THIN` or `0` factors and showing `tagger_disagreed` counts as actionable pills.
2. **Center Workspace — High-Speed Triage Queue:**
   - Defaults to `sort_cases_for_review()` order (tagger-disagreed first, then untagged targeted, then remaining).
   - Keyboard shortcuts: `j`/`k` next/prev, `a` accept, `r` reject, `p` pending, `d` filter disagreed-only, `⌘S` / `Ctrl+S` save & re-freeze.
   - **Contextual Case Card:**
     - Shows `intended_factor` **with its actual clause text and `clause_role`** side-by-side against `tagger_factors` (making disagreement triage take 3 seconds instead of 30).
     - Formatted JSON/text view of `inputs`.
     - Structured `checks` list (`exact`, `regex`, `contains`, `not_contains`, `json_schema`, `llm_judge`) with **live pass/fail preview badges** evaluated against `reference_pass` and `reference_fail`!
3. **Audit-Safe Save & Re-Freeze:**
   - Rejecting a case retains it in `cases.jsonl` with `review="rejected"` (preserving exact `review.py` audit semantics), updates `effective_targets_factors()`, updates live coverage meters immediately, and provides one-click **Save & Re-Freeze** (`ts.freeze(force=True)`).

---

### Module 3: Modular Prompt & DoE Design Workbench
*Lowers the onboarding barrier for new PromptPrism users.*

1. **Clause & Template Editor:**
   - Create/edit binary (`Factor.binary`) or multi-level (`Factor(levels=[...])`) clauses and demo factors (`Factor.demo`), writing directly to `factors.yaml` and `template.yaml`.
   - Explicit `clause_role` selector (`conditional_rule` vs `global_scaffold`) with concise inline guidance explaining why global scaffolds should not have surface-form checks, and a tip to bundle tightly coupled instructions into multi-level factors.
   - **Live Composed Prompt Preview:** Interactive toggle switches for every factor (`0`/`1`/level) displaying the exact composed prompt (`single-user` or multi-turn `structured_chat` XML/brackets message list via `PromptComposer.compose_messages()`) plus per-clause token count estimates.
2. **Interactive DoE Design & Alias Explorer:**
   - Inputs: number of factors `k`, desired min resolution (`III` / `IV` / `V` / `Full`), eval item count `N`, optional LLM-judge toggle.
   - Compares recommended plans (`recommend_design`, `list_available_plans`) side-by-side: total runs `n`, total LLM calls (`n × N`), estimated judge calls, resolution badge, and **Visual Alias Chain Viewer** (`AliasStructure.defining_relation` and which 2FIs alias with main effects or each other).
   - Exports `design_matrix.csv`, `factors.yaml`, `template.yaml`, or starter Python script.

---

### Module 4: Fail-Closed Stability Certificate & Canary Drift Dashboard
*Visualizes `PromptStabilityCertificate`, `OperatingEnvelopeSpec`, and `verify-cert`.*

1. **Strict Fail-Closed Hero Banner:**
   - Visual status is bound strictly to `cert.is_passing_within_envelope` and `EnvelopeValidationResult.can_display_passing_stability_badge`.
   - If `status != "PASS"`, `missing_cells_count > 0`, `len(drift_events) > 0`, or any envelope field mismatches, the UI displays a high-contrast **`NOT CERTIFIED` / `OUT-OF-ENVELOPE`** banner—never a green badge.
2. **Simultaneous Stability Bullet Chart (`U95_sim` vs `epsilon_stability`):**
   - Plots `d_stability_estimate` and `d_stability_upper_95_sim` against the red vertical threshold `epsilon_stability`.
   - Below it, plots a horizontal dot-and-whisker chart of `per_env_drops` ± `per_env_se` across every perturbation environment (`fmt_whitespace`, `fmt_delimiter`, `word_paraphrase_1`, `repeat_r2`, `temporal_wave_2`), highlighting `worst_env_id` and displaying `repeat_noise_se`.
   - **Precision-Limited vs. Genuine Failure Diagnostic Callout:** Surfaces `recommended_min_n` and `diagnostic_note` prominently so teams know immediately whether a `FAIL` means *"your prompt broke under delimiter formatting"* vs. *"point drop is 0.004, just widen confirmation N to ≥ 240 for tighter SE"*.
3. **Interactive 8-Field Envelope Diff (`verify-cert` in the Browser):**
   - Side-by-side comparison of pinned certificate envelope vs. live deployment config (`task_id`, `model_id`, `model_version`, `dataset_partition_hash`, `parser_hash`, `perturbation_env_ids`, `algorithm_version`, `decoding_config`), displaying `envelope_sha256` and `certificate_sha256`, with exact `mismatch_reasons` highlighted in red.
4. **Temporal Canary Drift Timeline (Tier 2):**
   - When multiple certificate JSON files exist in a folder (e.g., weekly scheduled `prism certify` runs), plots `reference_mean`, worst-env drop, and `U95_sim` across timestamps to spot silent provider weight drift even when `model_version` hasn't changed.

---

### Module 5: Experiment Run Monitor & Cache Inspector (Phase 4)
- **Budget-Gated Run Launcher:** Computes exact LLM calls and `estimate_judge_calls()` (subtracting already-cached hits in `ResponseCache` / `JudgeCache`!) before requesting confirmation.
- **Live SSE Progress Stream:** Real-time run × item progress grid, cache hit ratio, latency histogram, and live error inspection.
- **SQLite Cache Browser:** Inspect `ResponseCache` (`prompt_cache.db`) and `JudgeCache` (`judge_cache.db`) entries, hit counts, token usage, and stale entries without writing raw SQL.

---

## 7. Visual Design System & Statistical Honesty Invariants

### 7.1 Aesthetic Direction: "Scientific Instrument"
- **Tone:** Crisp, high-density, low-chrome editorial precision (inspired by Edward Tufte, Linear, and Observable Plot—avoiding flashy gradients, neon AI clichés, or oversized marketing cards).
- **Theme:** Light-first default (matches printed/PDF papers, notebooks, and GitHub light mode) with clean dark mode toggle (`prefers-color-scheme` aware).
- **Typography:** Neutral sans-serif UI (`Inter` / system sans) + monospace with `font-variant-numeric: tabular-nums` for every metric, CI bound, p-value, token count, and SHA-256 prefix so columns align vertically to the pixel.

### 7.2 Accessible Semantic Verdict System (Colorblind-Safe + Redundant Encoding)

Never rely on color alone. Every verdict carries a distinct **hue (Okabe-Ito inspired high-contrast tokens)**, **shape/icon**, and **plain-text label**:

| Verdict / State | Visual Role | Icon / Shape | Light-Mode Accent | Auto-Prune Allowed? |
| :--- | :--- | :---: | :--- | :---: |
| `KEEP` | Statistically helpful on baseline | `✓` Filled circle | Deep Teal `#0F766E` | No (Locked ON) |
| `KEEP_TARGETED` | Protects rare conditional edge cases | `★` Filled diamond | Royal Blue `#1D4ED8` | No (Locked ON) |
| `SAFE_TO_PRUNE` | Proven equivalent + targeted non-inferior | `✂` Hollow circle | Warm Slate `#475569` | Yes (Opt-in/Default) |
| `REMOVE_HARMFUL` | Significantly degrades accuracy | `✕` Filled square | Vermilion `#B91C1C` | Yes (Recommended) |
| `CONFLICT_REVIEW` | Baseline vs targeted/stability conflict | `⚠` Warning triangle | Burnt Amber `#B45309` | **Blocked** (Human review) |
| `UNTESTED` | Zero targeted coverage (`n_T = 0`) | `⊘` Dashed hollow | Violet `#6D28D9` | **Blocked** (Add tests) |
| `INCONCLUSIVE_NEED_MORE_ITEMS` | Underpowered / CI crosses margin | `?` Open bracket | Muted Ochre `#A16207` | **Blocked** (Need more N) |

Stability tags (`STABILIZING` shield badge in blue, `FRAGILE` crack badge in vermilion, `NEUTRAL` subtle dash) appear in a dedicated adjacent column so stability protection is never confused with clean accuracy deltas.

### 7.3 Non-Negotiable UI Honesty Invariants
These map 1:1 to PromptPrism's methodological guardrails and should be tested in automated frontend unit tests:

1. **90% CI for TOST, 95% CI for Significance:** Forest plots must clearly distinguish the 90% TOST interval (`1 - 2*alpha`) from the 95% two-sided CI so users visually see *why* `tost_p < 0.05` holds iff the 90% CI lies completely inside `[-margin, +margin]`.
2. **Never Equate `p >= 0.05` with Safe-to-Delete:** Any factor with `p >= 0.05` whose 90% CI crosses `±margin` must visually render as `INCONCLUSIVE_NEED_MORE_ITEMS` (never muted/dismissed as "zero effect").
3. **Hard Visual Locks on Uncovered/Conflicting Clauses:** The Pruned Prompt Diff exporter must prevent one-click deletion of `UNTESTED` and `CONFLICT_REVIEW` clauses unless the user explicitly clicks a deliberate override confirmation noting the risk.
4. **Evidence-Tier Honesty:** Single-stage screening audits and synthetic test set audits must always carry their exact `evidence_tier` (`predicted` / `predicted (synthetic tests)`) and must never render a "Certified" badge.
5. **Fail-Closed Certificate Rendering:** A passing stability badge may render **only** when `can_display_passing_stability_badge === true` from `EnvelopeValidationResult` (or `cert.is_passing_within_envelope` when viewing a standalone cert with explicit envelope summary).
6. **Preregistered vs. Exploratory Margin Labeling:** Interactive margin sliders must visibly banner any modified margin as *Exploratory* and provide a one-click reset to the audited margin.

---

## 8. Minimal Backend Enrichments Needed (Phase 0)

Before building the frontend views, four small, backwards-compatible Python additions will make the UI clean and mathematically exact:

1. **Add Exact TOST & Targeted NI Visual Bounds to `CalibratedFactorDiagnostic` (`prompt_prism/analysis/diagnostics.py`):**
   - Optional fields (default `None`, preserving full v2.1.0 backward compatibility):
     - `ci90_low: Optional[float] = None` and `ci90_high: Optional[float] = None` (paired `1 - 2*alpha` `t`-interval with `df = N - 1`, exact counterpart of `tost_p_value`).
     - `ni_upper_targeted: Optional[float] = None` (one-sided `1 - alpha` upper bound on `oriented_effect_targeted`, exact counterpart of `p_noninferiority_targeted` vs `targeted_margin`).
     - `factor_name: Optional[str] = None` and `clause_role: Optional[str] = None` (optional human-friendly display enrichment when `Experiment` or `TestSet` metadata is available).
2. **Add `.to_html()` and `._repr_html_()` to v2.0/2.1 Result Models:**
   - `CalibratedAttributionAudit.to_html(save_path=None, paired_samples=None)` + `_repr_html_()`
   - `PromptStabilityCertificate.to_html(save_path=None)` + `_repr_html_()`
   - Wire `--html-out` flags onto `prism diagnose` and `prism certify`, and upgrade legacy `AnalysisReport.to_html()` to render real HTML instead of `<pre>` raw Markdown.
3. **Add Paired Discordance Extractor Helper (`prompt_prism/analysis/diagnostics.py`):**
   - A small pure-Python helper `extract_paired_discordant_items(df, factor_id, target_col, sample_col="sample_id", top_k=25)` returning top items ranked by `|mean_L1 - mean_L0|` along with sample metadata, raw responses, and judge reasons—reusable by both Tier 1 optional snapshots and Tier 2 drill-down API.
4. **JSON Schema Export Script (`scripts/export_ui_schemas.py`):**
   - Emits canonical JSON Schemas from Pydantic models to drive TypeScript codegen in `web/`.

---

## 9. Phased Implementation Roadmap

| Phase | Scope & Deliverables | Target Artifacts | Exit Criteria / Verification |
| :--- | :--- | :--- | :--- |
| **Phase 0: Contracts & Scaffolding** | Add `ci90_low/high`, `ni_upper_targeted`, `extract_paired_discordant_items`; initialize `web/` (Vite + React + TS + Tailwind + Vitest); add Pydantic → TS schema generation; update `.gitignore` and `pyproject.toml` `[ui]` extra. | `diagnostics.py`, `web/`, `pyproject.toml`, `.gitignore` | Existing 310+ pytest suite passes; new unit tests verify exact `ci90` ↔ `tost_p` equivalence; `npm run build` succeeds. |
| **Phase 1: Tier 1 Standalone HTML Reports & Jupyter** | Build `report_shell.html` (`vite-plugin-singlefile`) with Dual-Zone TOST Forest Plot, Noise-Floor Gauge, Warnings Rail, Exploratory Margin Slider, Pruned Diff preview, and Stability Certificate Card. Add `--html-out` to `prism diagnose` & `prism certify`, plus `_repr_html_()`. | `prompt_prism/reporting/static/report_shell.html`, `reporting/html_report.py`, `cli/main.py` | Generated HTML opens cleanly with zero network requests (verified offline in Playwright); zero new core Python dependencies; CI wheel smoke test passes. |
| **Phase 2: Tier 2 Studio MVP (`prism ui`) — Audit + TestSet Review** | Implement loopback FastAPI server (`prompt_prism/ui/`) + `prism ui` CLI command. Ship Workspace Discoverer, full Audit Explorer with **Paired-Item Discordance Drill-Down** and Pruned YAML Exporter, and **Keyboard-First TestSet Review & Freeze Studio** with live check preview + coverage meter. | `prompt_prism/ui/`, `web/src/pages/{Audit,Review}*` | FastAPI `TestClient` API tests + Playwright E2E test covering accept/reject → live coverage update → re-freeze SHA-256 verification; security tests for path traversal & CSRF. |
| **Phase 3: Clause/Template Workbench & DoE Planner** | Interactive `factors.yaml` / `template.yaml` editor with `clause_role` hints, live `PromptComposer` (`structured_chat` XML/brackets) preview, token counts, interactive `2^(k-p)` / PB recommender, and visual `AliasStructure` matrix. | `web/src/pages/{Builder,Design}*`, `prompt_prism/ui/routers/design.py` | Round-trip YAML save/load matches `load_factors_file` / `load_template_file` byte-validly; design & alias views match CLI output. |
| **Phase 4: Canary Drift Timeline, Run Monitor & Cache Browser** | Multi-wave `PromptStabilityCertificate` trend view, interactive `verify-cert` envelope diff checker, budget-gated SSE experiment runner, and SQLite `ResponseCache` / `JudgeCache` inspector. Update `publish.yml` with Node frontend build step. | `web/src/pages/{Stability,Runs,Caches}*`, `.github/workflows/publish.yml` | End-to-end mock-LLM run via SSE; fail-closed badge invariant tests across all mismatch types; full wheel build + `twine check --strict` passes. |

---

## 10. Open Decisions to Confirm Before Phase 0 Implementation

1. **Tier 2 Static Assets in Git vs. CI-Only Build:**
   - *Option A (Recommended for `pip install git+...` users):* Commit the tiny Tier 1 `report_shell.html` (~180 KB) in Git; build the full Tier 2 SPA in CI (`publish.yml`) for PyPI wheels (with a clear dev message if someone installs Tier 2 from raw Git without running `npm run build`).
   - *Option B:* Commit both compiled bundles on release commits (simpler `git+https://` install for `[ui]`, slightly larger repo history).
2. **CLI Command Name:** `prism ui` (short, matches `prism tests`, `prism diagnose`) vs. `prism studio` vs. `prism view` (mirrors `inspect view`).
3. **First Implementation Priority:** Ship **Phase 0 + Phase 1 (Tier 1 HTML Reports + TOST Forest Plot)** first for immediate value in PRs/notebooks/demos, or jump straight into **Phase 2 (`TestSet` Review Studio)** if human test-case triage is the most urgent bottleneck right now?
