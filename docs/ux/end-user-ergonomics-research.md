# PromptPrism Studio: End-User UX/UI Ergonomics Research

> **Branch:** `ux/ux`  
> **Companion Document:** [UI/UX Strategy & Architecture Research](ui-ux-strategy.md)  
> **Focus:** Tier 2 Local Studio (`prism ui` / `prism studio`) designed for end users who have **zero background** in Design of Experiments (DoE), TOST equivalence testing, or PromptPrism's Python API.

---

## 1. The Core UX Reframe: From "Statistical Dashboard" to "Prompt X-Ray"

Most experimentation and ML evaluation tools fail non-expert users for one structural reason: **they expose the library's internal abstractions instead of the user's mental model.**

- **PromptPrism's internal mental model:** `Factor.binary`, `2(6-2)IV` Resolution IV design, `clause_role="conditional_rule"`, paired item-clustered contrast `t`-tests, BH FDR `q`-values, TOST `|delta| < 0.02`, targeted non-inferiority `oriented_delta_T < 0.08`, `RMS_noise`, and SHA-256-hashed `OperatingEnvelopeSpec`.
- **The end user's actual mental model:** *"I have a messy 500-word prompt. Tell me which sentences are helping, which ones are hurting, which ones I can safely delete—show me real examples so I believe you—and give me the cleaner prompt to ship."*

### The Three Ergonomic Pillars

1. **Prompt-First, Not Table-First ("Prompt X-Ray" Paradigm):**
   Borrow the proven ergonomics of **Grammarly, Hemingway, and code-coverage overlays**. The primary object on screen is **the user's actual prompt text**, highlighted inline by verdict. Statistical tables and forest plots live one click away, never as the entry wall.
2. **Two-Layer Progressive Disclosure ("Guided Mode" Default + "Lab Mode" Toggle):**
   Borrow the pattern pioneered by modern experimentation platforms (**Statsig, Eppo, GrowthBook**):
   - **Guided Mode (Default):** Plain-English verdicts, real before/after LLM output examples, smart presets, and mistake-proofed defaults. Zero statistical jargon on screen 1.
   - **Lab Mode (Top-Bar Toggle):** Unlocks the full statistical instrument—Dual-Zone 90%/95% TOST Forest Plot, 16-column attribution table, `2^(k-p)` alias structure, and raw `OperatingEnvelopeSpec` SHA-256 fields.
   - *Critical invariant:* Both modes run the **exact same PromptPrism 2.1 statistical engine**. Simplifying the interface never weakens the math.
3. **Poka-Yoke (Mistake-Proofing by Default):**
   Make the **easiest path** automatically the **statistically valid path**. Instead of warning a user *after* they delete an untested guardrail or run a noisy 20-item test, design controls so bad statistical actions are prevented or gracefully redirected before they happen.

---

## 2. Complete Jargon Translation Matrix

Every internal PromptPrism concept has a plain-English counterpart for **Guided Mode**, a contextual hover definition ("knowledge in the world"), and its exact **Lab Mode** label:

| PromptPrism Internal Concept | Guided Mode Copy (Default) | Hover Micro-Explanation | Lab Mode Label |
| :--- | :--- | :--- | :--- |
| `Factor.binary` | **Testable Rule / Block** | "A piece of your prompt that we can turn on or off cleanly to measure its effect." | Binary Factor (`L0` / `L1`) |
| `Factor(levels=[...])` | **Alternative Versions (A vs B)** | "Use this when two rules depend on each other so they're tested as intact options." | Multi-level Factor |
| `clause_role: global_scaffold` | **Applies to every input** | "General guidance (persona, tone, reasoning, examples) judged by overall accuracy." | `global_scaffold` |
| `clause_role: conditional_rule` | **Only triggers on specific cases** | "An edge-case or guardrail rule; we'll make sure targeted tests exercise it before ever suggesting removal." | `conditional_rule` |
| `2(5-2)III` / `2(6-2)IV` / `2(5-1)V` | **Quick Check / Balanced (Recommended) / Deep Check** | "Tests smart combinations of your rules in parallel—fewer API calls than testing every possible combination." | Plan ID + Resolution (`Res III/IV/V`) |
| `noise_variance_share_pct` | **Test Signal Quality** (e.g., *"Strong: 86% real signal, 14% random jitter"*) | "Measures how much of the score movement is real vs. random luck from your sample size." | `RMS_obs`, `RMS_noise`, `RMS_signal_corr` |
| `equivalence_margin` (`±0.02`) | **No-Difference Threshold (±2%)** | "Changes smaller than this are treated as practically identical." | TOST Margin (`\|delta\| < margin`) |
| `KEEP` | **Keep — Helps (+2.3%)** | "Removing this rule consistently lowers accuracy on normal inputs." | `KEEP` (`q_BH < α`) |
| `KEEP_TARGETED` | **Keep — Protects Edge Cases** | "Neutral on average, but essential when its trigger condition appears." | `KEEP_TARGETED` (`q_T < α`) |
| `REMOVE_HARMFUL` | **Remove — Hurts Accuracy (-3.5%)** | "This rule is actively confusing the model. Removing it improves results." | `REMOVE_HARMFUL` |
| `SAFE_TO_PRUNE` | **Safe to Delete — No Effect** | "Proven not to change accuracy on normal OR edge-case inputs." | `SAFE_TO_PRUNE` (TOST + NI pass) |
| `UNTESTED` | **Untested — Kept Safe** | "No test cases triggered this rule yet, so we won't let you delete it blindly." | `UNTESTED` (`n_T = 0`) |
| `CONFLICT_REVIEW` | **Tradeoff — Your Call** | "Helps in one area (e.g., edge cases or stability) while hurting normal accuracy." | `CONFLICT_REVIEW` |
| `INCONCLUSIVE_NEED_MORE_ITEMS` | **Needs More Examples — Kept Safe** | "Results are too noisy to be sure whether this helps or does nothing." | `INCONCLUSIVE_NEED_MORE_ITEMS` |
| `STABILIZING` / `FRAGILE` | **Prevents Input Breakage** / **Breaks on Rephrasing** | "How this rule behaves when user inputs have typos, extra spaces, or new phrasing." | `stability_verdict` (`Δ Drop`) |
| `TestSet.freeze()` | **Lock Test Set** 🔒 | "Locks your test cases so every prompt version is graded fairly on the exact same benchmark." | Freeze (`cases_sha256`) |
| `OperatingEnvelopeSpec` | **Pinned Release Settings** | "Records the exact model version, dataset, and settings this safety check applies to." | `OperatingEnvelopeSpec` SHA-256 |
| `U95_sim < epsilon` | **Stability Limit (Worst-case drop < 2.0%)** | "Upper bound on how much accuracy could drop under rephrasing or formatting shifts." | Simultaneous `U95_sim` vs `ε` |

---

## 3. Zero-Friction Onboarding ("Time-to-Aha < 30 Seconds")

When a first-time user runs `prism ui`, **never show a blank canvas or ask for `diag.json` / `factors.yaml`.**

### The Welcome Screen (3 Clear Doors)

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  PromptPrism Studio                              [Guided Mode ▾]  [Lab Mode] │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   Find out which parts of your prompt help, hurt, or are dead weight.        │
│                                                                              │
│   ┌─────────────────────────┐ ┌─────────────────────────┐ ┌────────────────┐ │
│   │ ✦ Audit a New Prompt    │ │ ▶ Try Interactive Demo  │ │ ⌂ Open Folder  │ │
│   │                         │ │   (No API Key Needed)   │ │                │ │
│   │ Paste your prompt and   │ │ Explore a real 1,920-   │ │ Detected:      │ │
│   │ highlight rules to test │ │ call Banking77 audit &  │ │ • 2 audits     │ │
│   │ in 3 guided steps.      │ │ see 3 harmful rules     │ │ • 1 test set   │ │
│   │                         │ │ caught automatically.   │ │                │ │
│   │ [ Paste Prompt → ]      │ │ [ Launch Live Demo → ]  │ │ [ Open → ]     │ │
│   └─────────────────────────┘ └─────────────────────────┘ └────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **Why the Built-In Zero-Key Demo Matters Most for Adoption:** A first-time user can launch the bundled real `banking77` example (from `README.md`) with zero setup, immediately click highlighted harmful clauses (`brief_reasoning`, `grounding_guardrail`, `self_verification`), read concrete before/after examples, see why `few_shot_demos` is protected as *Needs More Examples*, and toggle between **Guided Mode** and **Lab Mode**. Understanding takes 30 seconds instead of reading 10 pages of docs.

---

## 4. End-to-End Ergonomic Journey (4 Human Steps)

The Guided Mode navigation uses 4 plain-language steps—never exposing DoE terminology in the top bar:

```text
  1. Your Prompt   ──▶   2. Test Cases   ──▶   3. Prompt X-Ray   ──▶   4. Ready to Ship?
```

*(Step 2 seamlessly transitions into the transparent batch run progress view before landing on Step 3.)*

---

### Step 1: "Your Prompt" — Paste & Highlight (Zero YAML Required)

Instead of asking a user to write `factors.yaml`, `template.yaml`, or `Factor.binary(...)`:

1. **Direct-Manipulation Prompt Canvas:**
   - User pastes their full prompt (or drops in a `.txt` / `.md` / `.yaml` file).
   - **Two effortless ways to define testable rules:**
     - **Highlight with Mouse:** Select any sentence or paragraph → floating mini-pill **`+ Test this part`** (exact muscle memory of Google Docs comments / Notion highlights).
     - **1-Click "Auto-Detect Rules" (Optional AI Assist):** Uses a cheap LLM pass (or heuristic paragraph/bullet splitter offline!) to propose clean clause boundaries, which the user accepts/merges with single clicks.
   - **Automatic Variable Pill Detection:** Any `{{ query }}` or `<document>...</document>` placeholder turns into a subtle pill so the user visually sees *instructions* separated from *input data*.
2. **Inline Rule Card (Zero Jargon):**
   Clicking a highlighted block shows 3 simple controls:
   - **Short Name** (auto-suggested from first words, editable).
   - **When does this rule apply?**
     - `(•) Every input` *(persona, tone, examples, reasoning)* → writes `clause_role: global_scaffold`
     - `( ) Specific edge cases only` *(e.g. "if no date, return null")* → writes `clause_role: conditional_rule`
   - **Optional "Test Alternative Wording" / "Group Coupled Rules":**
     - If a user tries to highlight two adjacent rules that reference each other (or clicks *"Depends on another rule?"*), PromptPrism suggests **"Compare as Option A vs Option B"** → silently builds a coherent multi-level `Factor(levels=[...])` underneath.
3. **Smart "Speed vs. Thoroughness" Selector (Replaces `list-designs` & `alias`):**
   - Automatically calls `recommend_design(factors)` under the hood and presents 3 human choices:
     - **Quick Scan** — *Fewest API calls; finds large wins & harmful rules* (Res III)
     - **Balanced (Recommended)** — *Cleanly isolates every rule's effect* (Res IV)
     - **Deep Check** — *Also detects when two rules clash with each other* (Res V / Full)
   - Live plain-English preview pill: *"Tests 16 balanced versions of your prompt instead of all 32 combinations (saves 50% API cost)."*
   - Under the hood, every click writes clean, valid `factors.yaml` and `template.yaml` to the workspace so Git and CLI stay 100% synced.

---

### Step 2: "Test Cases" — Upload or Auto-Generate + One-Question Triage

Non-expert users hit two walls with evaluations: *(a) they don't have 100+ labeled cases*, and *(b) reviewing generated edge cases in escaped CSV/JSON is miserable.*

1. **Simple Two-Option Setup:**
   - **"Use my examples (CSV / JSONL)"** — visual drag-and-drop with 3-row preview and auto-detected `Input` / `Expected Answer` dropdowns. Plain-English sample-size bar:
     - `< 50` items: *"Very small set — only huge prompt problems will show up clearly."*
     - `50–99` items: *"Moderate set — good for big fixes; subtle 2% differences may show as 'Needs More Data'."*
     - `100+` items: *"Strong set — reliably separates real gains from random noise."*
   - **"Generate test cases for me"** (`TestSetGenerator`) — shows a live checklist: *"We'll create 100 everyday examples + 35 targeted examples for each of your edge-case rules, plus a separate hidden holdout set to verify your final prompt."*
     - Automatically defaults to using a **different model** (or warns gently if generator == model under test) without requiring the user to remember methodological rules.
2. **One-Question Triage Cards (Replaces `prism tests review export/import`):**
   - Only asks the user to review the **high-signal ambiguous cases** first (`tagger_agrees == False`, matching `sort_cases_for_review()`), displaying progress as e.g. *"Quick Sanity Check: 7 flagged edge cases (~1 min)"*.
   - **Ergonomic Card Layout (Zero Raw JSON):**
     ```text
     ┌─────────────────────────────────────────────────────────────────────────┐
     │  Flagged Edge Case 2 of 7              [A] Keep   [R] Skip   [Space] → │
     ├─────────────────────────────────────────────────────────────────────────┤
     │  Rule being tested:  null_date_rule (Edge-case rule)                    │
     │  "If the input has no date, set date to null."                          │
     │                                                                         │
     │  Sample Input:                                                          │
     │  ┌───────────────────────────────────────────────────────────────────┐  │
     │  │ Document: "Please cancel my gym membership immediately. Thanks!"  │  │
     │  └───────────────────────────────────────────────────────────────────┘  │
     │                                                                         │
     │  How this answer will be graded:                                        │
     │  • Valid JSON matching schema  ·  "date" must equal null                │
     │    ✓ Good answer passes: {"action": "cancel", "date": null}             │
     │    ✕ Bad answer fails:   {"action": "cancel", "date": "2026-11-30"}     │
     │                                                                         │
     │  Why flagged: Our blind checker wasn't sure this triggers null_date_rule│
     │  Question: Does this example fairly test the rule above?                │
     │                                                                         │
     │     [ ✓ Yes, Keep (A) ]      [ ✕ No, Skip (R) ]      [ Skip for now ]   │
     └─────────────────────────────────────────────────────────────────────────┘
     ```
   - **Ergonomic Details:**
     - Instant **Undo (`Z` / toast button)** so reviewers triage fast without fear of mis-clicking.
     - Live left-rail **Coverage Meter per Edge-Case Rule**: e.g., `null_date_rule: 22 / 20 ready ✓` vs `escalation_rule: 14 / 20 (needs 6 more)`.
     - Clicking **"Lock & Start Test →"** calls `ts.freeze()` automatically and protects the confirmation split from ever leaking into discovery.

---

### Step 2.5: Transparent Batch Execution ("Slow AI" Ergonomics)

Running `16 prompt versions × 100 items` takes 30 seconds to several minutes and costs real money. Never use an opaque spinner:

1. **Pre-Flight Cost & Cache Card (Mandatory Before Spend):**
   - Model selector + API key status indicator (checks local `.env` / environment without ever printing raw keys).
   - Clear breakdown:
     - `Total model calls: 1,600` (`720 already cached ✓ → 880 new calls`)
     - `Judge calls: 0 (100% fast deterministic checks)` *(or exact judge count if LLM judge enabled!)*
     - `Estimated cost: ~$0.19 · Estimated time: ~35 sec`
   - Optional **Spend Guardrail** input (*"Pause if estimated spend exceeds `$2.00`"*).
2. **Work-Order Progress & Graceful Cancellation:**
   - Structured progress stepper:
     `1. Lock Test Set ✓` → `2. Run 16 Prompt Versions (11/16 · 1,120/1,600 items · 420 cached)` → `3. Analyze Results`
   - Live rolling ticker of throughput (`34 req/s`), error count (with expandable error toast if rate-limited), and **Tri-State Safe Stop Button**:
     - `Stop Run` → `Stopping after in-flight calls...` → `Stopped — 1,120 responses saved in cache (nothing lost; resume anytime)`.
   - Closing or refreshing the browser tab reconnects cleanly to the running local job via SSE.

---

### Step 3 (Flagship Screen): "Prompt X-Ray" — Inline Verdict Canvas + Sticky Inspector

This is the centerpiece ergonomic upgrade for non-expert users.

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  ✦ Removing 3 harmful rules & 1 unused rule gains ~+5.4% accuracy (-54 tok)  │
│  Test Signal Quality: ████████░░ Strong (86% real signal · 14% random noise) │
│  Filter highlights: [All (6)] [Harmful (3)] [Safe Delete (1)] [Kept (2)]     │
├────────────────────────────────────────┬─────────────────────────────────────┤
│  YOUR PROMPT (Click any highlighted    │  INSPECTOR / CLEANED PROMPT         │
│  section to see real examples)         │                                     │
│                                        │  ── When `brief_reasoning` clicked: │
│  Classify the customer banking query.  │  ┌────────────────────────────────┐ │
│                                        │  │ 🔴 REMOVE — HURTS ACCURACY     │ │
│  [✂ You are an expert banking intent   │  │ -3.5% accuracy (92.7% → 89.2%) │ │
│   classifier.]  (Safe to delete · 8t)  │  │ Saves 12 prompt tokens + cuts  │ │
│                                        │  │ extra output tokens.           │ │
│  [🔴 Explain briefly before answering.]│  └────────────────────────────────┘ │
│      (Hurts accuracy -3.5% · 12t)  ◀───┼──[ Why? (Examples) ] [Chart] [Lab] │
│                                        │                                     │
│  [🟡 Example: 'lost my card' -> ...]   │  Real cases where this rule broke   │
│      (Needs more data · Kept safe)     │  the model (14 of 120 items):       │
│                                        │                                     │
│  [✓ Return only the exact snake_case   │  Case #41: "card got eaten at ATM"  │
│   label.]  (Keep · Helps +2.3%)        │  • WITHOUT rule: card_swallowed ✓   │
│                                        │  • WITH rule: "The user lost..." ✕  │
│  [🔴 Never invent unsupported labels.] │                                     │
│      (Hurts accuracy -2.7% · 19t)      │  Case #88: "why was I charged..."   │
│                                        │  • WITHOUT rule: extra_charge ✓     │
│  Query: {{ query }}                    │  • WITH rule: "Looking at..." ✕     │
│                                        │                                     │
│                                        │  [✓ Include in Cleanup Removal]     │
├────────────────────────────────────────┴─────────────────────────────────────┤
│  When nothing selected in right pane:  [ Before / After Diff ]               │
│  [ Copy Cleaned Prompt ]  [ Export HTML Report ]  [ Verify Before Shipping →]│
└──────────────────────────────────────────────────────────────────────────────┘
```

### Why This Layout Wins on Human-Factors Ergonomics

1. **Zero Saccadic Eye-Hunting & Zero Popover Clutter:**
   - Following Grammarly vs. Hemingway ergonomic research, floating popovers over multi-line text obscure adjacent clauses and cause popover fatigue. A **fixed 60/40 split pane** (Prompt X-Ray on the left, Sticky Context Inspector on the right) keeps the entire prompt readable while displaying rich side-by-side examples on the right.
2. **Fitts's Law (Generous Click Targets):**
   - Entire highlighted clause spans (not tiny icons or underlines) are clickable targets with keyboard stepping (`↑`/`↓` or `[`/`]` to jump to the next actionable rule).
3. **Alert Fatigue Control:**
   - Top filter pills (`All`, `Actionable Only (4)`, `Protected / Needs Info (2)`) dim non-matching highlights so long 15-rule prompts stay calm and scannable.
4. **Evidence Before Math ("Why? Examples" Is Tab 1):**
   - Showing **actual paired examples** where `WITHOUT rule` passed and `WITH rule` failed builds instant intuitive trust for non-statisticians (e.g., immediately seeing that `brief_reasoning` made the model ramble instead of returning a `snake_case` label!).
   - Tab 2 (**Impact Chart**) shows the clean visual effect bar against the shaded *"±2% No-Difference Zone"*.
   - Tab 3 (**Lab Stats**) reveals the full statistical table (`90% TOST CI`, `95% CI`, `p`, `q_BH`, `p_flip`, `TOST p`, `n_T`, `Δ_T`, `NI p`) whenever a data scientist audits the result.
5. **Poka-Yoke Pruned Prompt Builder:**
   - In the **"Your Cleaned Prompt"** card, checkboxes are pre-checked **only** for `REMOVE_HARMFUL` and `SAFE_TO_PRUNE`.
   - `KEEP` and `KEEP_TARGETED` stay checked ON.
   - `UNTESTED`, `INCONCLUSIVE_NEED_MORE_ITEMS`, and `CONFLICT_REVIEW` display a lock icon with a 1-line human explanation (*"Kept on because 0 tests checked this rule — [Generate edge-case tests]"*) and require an intentional confirmation click to override.

---

### Step 4: "Ready to Ship?" — Plain-English Safety & Stability Check

Translates `PromptStabilityCertificate` and `OperatingEnvelopeSpec` into a pre-flight checklist any product engineer can read in 5 seconds:

1. **Plain-Language Perturbation Names & Visual Bar:**
   Instead of `fmt_delimiter`, `word_paraphrase_1`, `repeat_r2`, `temporal_wave_2`:
   - **Formatting changes** *(extra spaces, changed brackets)* — `0.0% drop ✓`
   - **Rephrased user wording** *(synonyms & minor edits)* — `0.4% drop ✓`
   - **Repeated runs** *(model randomness check)* — `0.0% drop ✓`
   - **Newer traffic wave** *(drift over time)* — `0.2% drop ✓`
2. **Actionable Diagnosis on Failure (Never a Cryptic "FAIL"):**
   - **Verified Safe to Ship ✅** (`is_passing_within_envelope == True`): *"Held steady across all 6 stress tests (worst-case bound 1.78%, safely under your 2.0% limit)."*
   - **Need More Examples to Prove Safety ⚠️** (precision-limited `FAIL`, using `recommended_min_n` & `diagnostic_note`): *"Measured drop was tiny (0.4%), but 100 examples isn't enough to rule out a 2% drop with 95% confidence. Add ~140 holdout examples to re-verify."*
   - **Fragile Under Input Changes ❌** (genuine drop `>= epsilon`): *"Accuracy dropped 2.9% when delimiters changed. Tip: Switch to Structured Chat (XML) prompt framing and re-test."*
   - **Config Changed — Re-check Needed 🔒** (`verify-cert` mismatch): Highlights exactly what drifted (*"Model version changed: `gemini-2.5-flash` → `gemini-2.5-flash-002`"*).
3. **1-Click Handoff:**
   - **"Export Shareable HTML Report"** (generates the Tier 1 zero-server standalone HTML report for GitHub PRs / Slack right from Studio!).
   - **"Copy CI/CD Gate Snippet"** (generates a ready-to-paste GitHub Actions step running `prism verify-cert`).

---

## 5. Poka-Yoke (Mistake-Proofing) Ergonomic Matrix

How the UI silently prevents the 8 classic mistakes made by users unfamiliar with PromptPrism's statistics:

| # | Common Non-Expert Mistake | What Goes Wrong Without Guardrails | PromptPrism Studio Poka-Yoke Design |
| :-: | :--- | :--- | :--- |
| 1 | Treating "not significant (`p = 0.13`)" as "safe to delete" | Deletes a genuinely helpful rule (e.g., `few_shot_demos`, `+1.9%`) on a small eval set. | UI never displays raw `p >= 0.05` as "no effect"; labels it **`Needs More Examples — Kept Safe`** and locks its delete checkbox. |
| 2 | Deleting a rare edge-case guardrail because average accuracy didn't move | 18%–95% false-deletion rate on conditional guardrails! | Highlighting an edge-case rule automatically checks coverage (`n_T >= 20`); rules with `0` coverage display **`Untested — Kept Safe`** with a 1-click *"Generate edge-case tests"* button. |
| 3 | Splitting two interdependent instructions into independent toggles | Produces incoherent/broken prompts during screening. | Inline hint + **"Group as Option A vs Option B"** action creates a multi-level `Factor(levels=[...])` automatically. |
| 4 | Chasing a `+1.5%` swing on a noisy 40-item eval set | Ships prompt edits driven purely by random benchmark jitter. | **Test Signal Quality** meter sits at the top of Prompt X-Ray and explicitly advises when item noise dominates (`>50%` variance share). |
| 5 | Testing an "improved" prompt on the same examples used to tune it | Overfitting / inflated confidence. | TestSet creation automatically splits and hides `confirmation` items behind a 🔒 lock; Step 4 runs strictly on held-out confirmation items. |
| 6 | Running an uncached 2,000-call LLM-judge screen by accident | Surprise `$30+` API bill. | **Pre-Flight Cost & Cache Card** always runs `estimate_judge_calls()` + SQLite cache check first, with a required confirmation click and optional spend cap. |
| 7 | Trusting an old "PASS" badge after switching models or parsers | Silent production regression. | Fail-closed badge bound strictly to `can_display_passing_stability_badge`; any config mismatch immediately flips the card to **Re-check Needed**. |
| 8 | Dragging an interactive margin slider until a rule turns green ("p-hacking") | Post-hoc rationalization of dead-weight pruning. | Lab Mode margin slider displays a persistent **`Exploratory — Not Audited`** banner and never overwrites the saved audit verdict without an explicit re-run. |

---

## 6. Interaction, Accessibility & Visual Ergonomics Spec

- **Visual Calmness:** Light-first neutral surface (`#FAF9F7` / `#FFFFFF`) so inline verdict highlights pop clearly without neon eye strain; full dark-mode support (`prefers-color-scheme` + manual toggle).
- **Colorblind-Safe Encoding (WCAG AA+):** Every verdict combines **Okabe-Ito-derived high-contrast color + distinct icon (`✓`, `★`, `✂`, `✕`, `⚠`, `⊘`, `?`) + distinct border style** (solid vs. dashed vs. double-underline) + explicit text tag.
- **Typography:** Clean geometric/humanist sans (`Inter` / system UI) for prose and prompts; `tabular-nums` monospace for every percentage, token count, and p-value.
- **Keyboard Ergonomics:**
  - Global `⌘K` / `Ctrl+K` command palette (*"Switch to Lab Mode"*, *"Jump to Harmful Rules"*, *"Copy Cleaned Prompt"*, *"Export HTML Report"*).
  - Step 2 Triage: `A` (Keep), `R` (Skip), `Space` (Later), `J`/`K` (Next/Prev), `Z` (Undo).
  - Step 3 X-Ray: `[` / `]` jump between highlighted rules, `Esc` returns right pane to **Cleaned Prompt** view.
- **Responsive Graceful Degradation:** Optimized for `1280px+` developer laptops (60/40 split pane); cleanly collapses the Sticky Inspector into a slide-over bottom/right sheet below `1024px`.

---

## 7. Revised Ergonomics-First Delivery Plan (Tier 2 Studio Priority)

Aligning with prioritizing **Tier 2 Local Studio (`prism ui`)** with maximum end-user ergonomics first—while reusing the exact same React components to export Tier 1 standalone HTML reports at zero extra effort:

| Milestone | Focus & Deliverables | Immediate User Value |
| :--- | :--- | :--- |
| **Milestone A: Zero-Key Demo + Prompt X-Ray Studio MVP** | • Phase 0 backend enrichments (`ci90_low/high`, `ni_upper_targeted`, `extract_paired_discordant_items`).<br>• Loopback FastAPI server (`prompt_prism/ui/`) + `prism ui` CLI entrypoint (`[ui]` optional extra).<br>• Welcome Screen + **Bundled Interactive Banking77 Demo** (no API key needed).<br>• **Guided Mode / Lab Mode** toggle.<br>• **Prompt X-Ray** split-pane canvas + Sticky Inspector (`Why? Real Examples` / `Impact Chart` / `Lab Stats`) + Poka-Yoke **Cleaned Prompt Diff & Copy**.<br>• 1-click **Export Standalone HTML Report** (Tier 1 single-file HTML built from the same components!). | Anyone can install `prompt-prism[ui]`, run `prism ui`, experience the full value in 30 seconds, inspect any existing audit CSV/JSON visually, and share offline HTML reports in PRs. |
| **Milestone B: Paste-and-Highlight Authoring + One-Question TestSet Triage** | • **Step 1 "Your Prompt":** Paste raw prompt → mouse-highlight rules (or auto-split) → plain-English role selector (`Every input` vs `Edge cases only`) + coupled-rule grouping → 3-card **Quick / Balanced / Deep** plan picker writing valid `factors.yaml` & `template.yaml`.<br>• **Step 2 "Test Cases":** CSV/JSONL column mapper + `TestSetGenerator` launcher + **One-Question Triage Cards** with rendered inputs, clause context, live `reference_pass`/`reference_fail` check badges, keyboard shortcuts (`A`/`R`/`Z`), live coverage bars, and 1-click **Lock (`freeze()`)**. | Eliminates 100% of manual YAML authoring and escaped-JSON CSV/Markdown test review—a non-expert can go from raw prompt to locked test set in minutes. |
| **Milestone C: Safe Batch Runner + "Ready to Ship?" Stability Gate** | • **Pre-Flight Cost & Cache Card** (`estimate_judge_calls()` + SQLite cache hits + spend cap).<br>• **Work-Order SSE Progress Monitor** with tri-state graceful cancellation & cache checkpointing + reconnect on tab refresh.<br>• **Step 4 "Ready to Ship?":** Plain-English perturbation bars, precision-limited vs. genuine-drop coaching, interactive 8-field envelope diff (`verify-cert`), multi-wave canary timeline, and 1-click CI snippet export. | Complete end-to-end no-code-required local workflow from raw prompt paste → safe pruned prompt → verified CI release gate. |
