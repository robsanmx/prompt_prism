# Paper 3 Statistical Analysis Plan (SAP)

**Title:** Statistical Analysis Plan for *Sleep-Time Consolidation for Agent Context*  
**Lead Author / Statistician:** Roberto Sanchez (`@robsanmx`)  
**Protocol Reference:** [`research/paper3/protocol/preregistration.md`](preregistration.md)  
**Frozen Engine Baseline SHA:** `3815ed1` (`3815ed14ebe11a74bc8a74b1a2c66a1865a1987b`)  
**Date:** 2026-12-25  
**Status:** FROZEN & LOCKED (Pre-Live Data Collection)

---

## 1. Units of Analysis, Native Polarity, and Formal Estimands

### 1.1 Experimental & Clustering Units
Let $s \in \{1, \dots, N\}$ index independent agent sessions (`session_id`), each contributing checkpoints $c \in \mathcal{C}_s$ tagged with execution slices (`slice_id`, e.g., `L1_routing`, `L2_execution`, or graph `node_name`). Independence enforcement (`enforce_session_independence` in `prompt_prism/agent/stats.py`) guarantees at most one checkpoint per `(session_id, slice_id)` pair within any screening or holdout partition; all inference clusters strictly at the `session_id` level so multi-turn or multi-node correlations within a session never artificially inflate sample size.

All primary outcome scores $Y(x, s) \in [0, 1]$ are bounded deterministic composites computed via `ScoringPolicy.aggregate` from `ToolSelectionMatch`, `ToolArgsSchemaValid`, `ForbiddenToolGuard`, `SkillTriggered`, and exact regex/rubric checks, paired with a binary hard safety indicator $S(x, s) \in \{0, 1\}$ (`_safety_ok`).

### 1.2 Unified Native Polarity Across `PRUNE`, `ADD`, and `REPLACE`
Every candidate factor $j \in \{1, \dots, k\}$ uses uniform native contrast polarity $x_j \in \{0, 1\}$ (`0 = absent`, `1 = present`) paired with an operation-specific incumbent level $x_j^{\text{inc}} \in \{0, 1\}$:
- `PRUNE`: $x_j^{\text{inc}} = 1$ (candidate edit transitions $1 \to 0$, removing `verbatim_text`).
- `ADD`: $x_j^{\text{inc}} = 0$ (candidate edit transitions $0 \to 1$, inserting `verbatim_text` adjacent to unique `anchor_text`).
- `REPLACE`: $x_j^{\text{inc}} = 0$ (candidate edit transitions $0 \to 1$, replacing unique `absent_text` with `verbatim_text`).

For any balanced screening design $\mathcal{D}$ (Full Factorial for $k \le 3$; Resolution IV fractional factorial / Plackett–Burman up to $16$ runs for $k \ge 4$), the session-level paired contrast for factor $j$ on active-slice session $s$ is:
$$c_{sj} = \bar{Y}(x_j = 1, s) - \bar{Y}(x_j = 0, s) \in [-1, 1]$$
where $\bar{Y}(x_j = \ell, s)$ averages over all screening arms $a \in \mathcal{D}$ with $x_{aj} = \ell$ evaluated on session $s$. Because polarity is invariant, $\hat{\tau}_j > 0$ universally indicates that the clause `verbatim_text` improves composite quality:
$$\hat{\tau}_j = \frac{1}{N_j} \sum_{s=1}^{N_j} c_{sj}, \qquad \widehat{\text{SE}}_j = \sqrt{\frac{1}{N_j(N_j - 1)} \sum_{s=1}^{N_j} (c_{sj} - \hat{\tau}_j)^2}$$

### 1.3 Signed Consolidation Accounting & Noise-Floor Decomposition
Given selected levels $\hat{x}_j \in \{0, 1\}$ and level transitions $\Delta x_j = \hat{x}_j - x_j^{\text{inc}} \in \{-1, 0, +1\}$:
- **Expected Additive Quality Delta:**
  $$\widehat{\Delta}_{\text{add}} = \sum_{j=1}^k \Delta x_j \cdot \hat{\tau}_j, \qquad \widehat{\text{SE}}_{\text{add}} = \sqrt{\sum_{j: \Delta x_j \neq 0} \widehat{\text{SE}}_j^2}$$
- **Signed Net Token Delta:**
  $$\Delta \text{Tok} = \sum_{j: \Delta x_j \neq 0} \begin{cases} -\text{tok}(\text{verbatim}_j) & \text{if op}_j = \text{PRUNE} \\ +\text{tok}(\text{verbatim}_j) & \text{if op}_j = \text{ADD} \\ \text{tok}(\text{verbatim}_j) - \text{tok}(\text{absent}_j) & \text{if op}_j = \text{REPLACE} \end{cases}$$
- **Item-Sampling Noise Floor RMS Decomposition** (`NoiseFloorSummary`):
  $$\text{RMS}_{\text{obs}} = \sqrt{\frac{1}{k}\sum_{j=1}^k \hat{\tau}_j^2}, \qquad \text{RMS}_{\text{noise}} = \sqrt{\frac{1}{k}\sum_{j=1}^k \widehat{\text{SE}}_j^2}, \qquad \text{RMS}_{\text{sig}} = \sqrt{\max\!\left(0, \text{RMS}_{\text{obs}}^2 - \text{RMS}_{\text{noise}}^2\right)}$$

### 1.4 Continual Learning Estimands (E1 & E2)
Across continual epochs $t \in \{1, \dots, T\}$ ($T = 5$), let $H_t$ denote the strictly unseen fresh holdout of epoch $t$ ($|H_t| = 60$), $P_1$ denote the frozen Epoch-1 retention probe bank, and $\theta_t^{(m)}$ denote the deployed agent surface of arm $m \in \{\text{B0}, \text{B1}, \text{B2}, \text{B3}\}$ after epoch $t$:
- **Epoch-$t$ Holdout Accuracy:** $\bar{Y}_t^{(m)} = \frac{1}{|H_t|} \sum_{s \in H_t} Y(\theta_t^{(m)}, s)$.
- **Backward-Transfer Retention (Catastrophic Forgetting Metric):**
  $$\text{BWT}_t^{(m)} = \frac{1}{|P_1|} \sum_{s \in P_1} \Big( Y(\theta_t^{(m)}, s) - Y(\theta_1^{(m)}, s) \Big)$$
  where $\text{BWT}_t^{(m)} < 0$ quantifies forgetting of Epoch-1 capabilities after integrating epochs $2, \dots, t$.
- **Cumulative Surface Token Burden:** $\text{Tok}_t^{(m)}$ (exact byte-consistent token count of active agent surfaces after epoch $t$).

### 1.5 Generational Persistence Estimands (E4 / H3b)
Let $\mathcal{M}_{\text{prior}} = \{\texttt{gemini/gemini-2.5-flash},\, \texttt{anthropic/claude-haiku-4-5-20251001}\}$ and $\mathcal{M}_{\text{2026}} = \{\texttt{gemini/gemini-3.5-flash-lite},\, \texttt{gemini/gemini-3.8-flash},\, \texttt{gemini/gemini-4-helium},\, \texttt{gemini/gemini-4-neon},\, \texttt{anthropic/claude-haiku-5-5},\, \texttt{anthropic/claude-sonnet-5-6}\}$ denote the prior-generation and late-2026 model cohorts, evaluated across distractor context lengths $L \in \{8\text{K}, 32\text{K}, 64\text{K}\}$ on both L1 conflict/overlap routing ($N = 100$) and L2 execution ($N = 60$).

For each model $m$ and length $L$, define the per-session **conflict/distraction recovery effect**:
$$\Delta_{m, L}(s) = Y_{\text{clean}}(m, L, s) - Y_{\text{stale}}(m, L, s) \in [-1, 1], \qquad \bar{\Delta}_{m, L} = \frac{1}{N} \sum_{s=1}^{N} \Delta_{m, L}(s)$$
where $\bar{\Delta}_{m, L} > 0$ quantifies L1 conflict hijacks or L2 distraction rot cured by removing stale/conflicting instructions.
- **Generational Persistence Test (H3b):** Within each late-2026 model $m \in \mathcal{M}_{\text{2026}}$ and length $L$, test $H_0: \mathbb{E}[\Delta_{m,L}] \le 0$ vs. $H_1: \mathbb{E}[\Delta_{m,L}] > 0$ using session-clustered paired $t$-tests + Rademacher sign-flip (`5,000` live / `2,000` mock) and paired bootstrap $95\%$ CIs.
- **Within-Provider Generational Shift:** Compare matched-provider late-2026 vs. prior-gen degradation ($\bar{\Delta}_{m_{\text{2026}}, L} - \bar{\Delta}_{m_{\text{prior}}, L}$) via paired session-clustered bootstrap $95\%$ CIs to distinguish *attenuation* (smaller but still significant rot) from *elimination* (statistical equivalence to zero rot).
- **Live Stratified Budget Allocation & Cohort Pooling (E4):** While `--mode mock` evaluates the complete corpus ($N = 100$ L1 + $N = 60$ L2 per length), `--mode live` enforces the preregistered stratified cap in `research/paper3/configs/experiments.yaml` (`live_l1_sample_per_model = 12` per model; `live_l2_sample_per_length = 2` for `gemini-2.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-helium`, `claude-haiku-4-5-20251001`, `claude-haiku-5-5` and `1` for flagship `gemini-4-neon`, `claude-sonnet-5-6` per `8K`/`32K`/`64K` length) to keep all 8 models strictly within the `$15.00` uncached global spend cap (`$3.40` pre-flight). Consequently, live E4 L2 confirmatory tests pool paired deltas across lengths and generational cohorts ($\mathcal{M}_{\text{2026}}$ vs. $\mathcal{M}_{\text{prior}}$) for statistical power, while reporting every single model $\times$ length cell transparently as a descriptive diagnostic alongside its exact sample size $N_{m,L}$.
- **Per-Model `decoding_config` Variance Accounting:** Because all 6 late-2026 models (`gemini/gemini-3.5-flash-lite`, `gemini/gemini-3.8-flash`, `gemini/gemini-4-helium`, `gemini/gemini-4-neon`, `anthropic/claude-haiku-5-5`, and `anthropic/claude-sonnet-5-6`) omit `temperature` (`supports_temperature_zero: false`), every cell's exact `decoding_config` is hashed into `decoding_sha256`, and empirical repeatability $\rho_{\text{empirical}}$ (`triage_incumbent_flakiness`) is reported alongside session-clustered standard errors $\widehat{\text{SE}}_{m,L}$ so any non-zero decoding noise is reflected honestly in interval widths rather than filtered out.

---

## 2. Exact Finite-Sample Gaffke Bounded-Mean Non-Inferiority (Holdout Gating)

### 2.1 Holdout Loss Formulation
For holdout confirmation (`evaluate_confirmation` in `prompt_prism/agent/stats.py`), let $d_s = \bar{Y}_{\text{cand}, s} - \bar{Y}_{\text{inc}, s} \in [-1, 1]$ be the paired candidate-minus-incumbent session delta on untouched holdout sessions $s = 1, \dots, N$. Define the **negated paired loss** $C_s = -d_s = \bar{Y}_{\text{inc}, s} - \bar{Y}_{\text{cand}, s}$, which satisfies the deterministic upper support bound $C_s \le b = 1.0$.

The non-inferiority hypothesis at preregistered equivalence margin $m > 0$ (primary $m = 0.05$) is:
$$H_0: \mathbb{E}[d_s] \le -m \iff \mathbb{E}[C_s] \ge m \qquad \text{vs.} \qquad H_1: \mathbb{E}[d_s] > -m \iff \mathbb{E}[C_s] < m$$

### 2.2 Gaffke (2005) / Vlassis–Thomas (2026) Statistic & Gil-Pelaez (1951) Inversion
Implemented in `prompt_prism/analysis/_bounded_bounds.py` (`gaffke_p_upper`, `gaffke_ucb`), define the Dirichlet-weighted upper-bound random variable:
$$M_{\text{upper}} = \sum_{s=1}^{N} W_s C_s + W_{N+1} b, \qquad (W_1, \dots, W_{N+1}) \sim \text{Dirichlet}(1, \dots, 1)$$
The exact finite-sample valid p-value for $H_0: \mathbb{E}[C] \ge m$ is:
$$p_{\text{upper}}(\mathbf{C}; m, b) = \mathbb{P}(M_{\text{upper}} \ge m) = \mathbb{P}\!\left(\sum_{j=1}^{K} d_j^{\ast}\, G_j \ge 0\right)$$
where $\{d_j^{\ast}\}$ are the unique non-zero shifted values of $\{C_1 - m, \dots, C_N - m, b - m\}$ with multiplicities $\{r_j\}$ and independent $G_j \sim \text{Gamma}(r_j, 1)$:
- **Exact $O(1)$ Beta Reduction ($K = 2$):** When at most two unique non-zero shifted values remain ($d_{\text{neg}} < 0 < d_{\text{pos}}$), $p_{\text{upper}} = F_{\text{Beta}(r_{\text{neg}}, r_{\text{pos}})}\!\left(\frac{d_{\text{pos}}}{d_{\text{pos}} - d_{\text{neg}}}\right)$. On binary $\{0, 1\}$ data ($b = 1$), this reduces identically to the exact Clopper–Pearson / Binomial tail.
- **Deterministic 1D Gil-Pelaez (1951) Inversion ($K \ge 3$):** After variance scaling $a_j = d_j^{\ast} / \sqrt{\sum_\ell r_\ell (d_\ell^{\ast})^2}$,
  $$p_{\text{upper}} = \frac{1}{2} + \frac{1}{\pi} \int_0^{\infty} \exp\!\left(-\frac{1}{2}\sum_{j=1}^K r_j \ln(1 + t^2 a_j^2)\right) \frac{\sin\!\left(\sum_{j=1}^K r_j \arctan(t a_j)\right)}{t}\,dt$$
  evaluated via adaptive Gauss–Kronrod quadrature (`scipy.integrate.quad`, `limit=200`, `epsabs=epsrel=1e-11`). If quadrature fails to meet `abserr <= 1e-6`, a deterministic seeded Gamma/Dirichlet Monte Carlo fallback (`n_draws = 200,000`) returns $\min(1, \hat{p} + 3\cdot\widehat{\text{SE}})$ to preserve conservatism.
- **Exact Upper/Lower Confidence Bound (`gaffke_ucb`):** Inverts $p_{\text{upper}}(\mathbf{C}; U, b) = \alpha$ via Brent root-finding, yielding the exact finite-sample $(1-\alpha)$ lower confidence bound on paired quality change: $\text{LCB}_{1-\alpha}(\mathbb{E}[d]) = -\text{gaffke\_ucb}(\mathbf{C}; \alpha, b=1.0)$.
- **Cluster-Weighted Ratio Means:** For unequal cluster sizes $m_g > 0$, `Y_g(m) = S_g - m \cdot m_g \le m_{\max}(b - m)` is evaluated at threshold $0$, emitting a diagnostic `UserWarning` whenever cluster skew $m_{\max} / \bar{m} > 2.0$.

### 2.3 Exact Minimum Sample-Size Floor ($N_{\min}$)
Under zero observed regressions ($C_1 = \dots = C_N = 0$, $b = 1.0$), $K = 2$ with $d_{\text{neg}} = -m$ (multiplicity $N$) and $d_{\text{pos}} = 1 - m$ (multiplicity $1$), giving:
$$p_{\text{upper}}(\mathbf{0}; m, 1.0) = (1 - m)^N < \alpha \iff N \ge N_{\min}(\alpha, m) = \left\lceil \frac{\log(\alpha)}{\log(1 - m)} \right\rceil$$

Implemented as `min_bounded_items_for_margin(alpha, margin)`:

| Significance $\alpha$ | Context / Policy | Margin $m = 0.05$ ($N_{\min}$) | Margin $m = 0.03$ ($N_{\min}$) | Margin $m = 0.01$ ($N_{\min}$) |
|---|---|---:|---:|---:|
| **$0.05$** | **`FRESH_ONLY` (Primary E1 & E3)** | **$59$** *(Study uses $N = 60$)* | $99$ | $299$ |
| $0.025$ | `GEOMETRIC` reuse slot $t = 1$ | $72$ | $122$ | $368$ |
| $0.0125$ | `GEOMETRIC` reuse slot $t = 2$ | $86$ | $144$ | $437$ |
| $0.01$ | `BONFERRONI` ($B = 5$ reuses) | $90$ | $152$ | $459$ |

Because $N_{\min}(0.05, 0.05) = 59$, all Paper 3 holdout partitions (E1 per epoch, E3 per framework, E4 L2) enforce **$N_{\text{holdout}} = 60 \ge 59$** so exact finite-sample Gaffke non-inferiority is strictly feasible at `margin = 0.05` under `FRESH_ONLY`.

---

## 3. Screening Attribution: BH-FDR, Rademacher Sign-Flip, and TOST

For screening attribution (`run_screening_attribution` $\to$ `run_calibrated_attribution_audit`):
1. **Contrast-Specific Session-Clustered $t$-Test:** Two-sided p-value $p_j^{\text{clust}} = 2 \cdot S_{t, N_j - 1}(|\hat{\tau}_j / \widehat{\text{SE}}_j|)$. If $\widehat{\text{SE}}_j \le 10^{-12}$ and $|\hat{\tau}_j| > 10^{-12}$ (unanimous non-zero contrast), the exact Rademacher guard returns $p_j^{\text{clust}} = \min(1, 2^{1 - N_j})$.
2. **Rademacher Sign-Flip Randomization Check** (`rademacher_sign_flip_p` in `prompt_prism/analysis/contrasts.py`): Guards against heavy-tailed or discrete small-$N$ non-normality by drawing $R$ independent Rademacher sign vectors $\boldsymbol{\sigma}_b \in \{-1, +1\}^{N_j}$:
   $$p_j^{\text{flip}} = \frac{1 + \sum_{b=1}^{R} \mathbf{1}\!\left(\left|\frac{1}{N_j}\sum_{s=1}^{N_j} \sigma_{bs} c_{sj}\right| \ge |\hat{\tau}_j| - \epsilon\right)}{R + 1}$$
   - **Live confirmatory runs (`--mode live`):** $R = n_{\text{sign\_flip}} = 5{,}000$ (minimum achievable $p_{\text{flip}} \approx 2 \times 10^{-4}$).
   - **Mock dry-run / unit verification (`--mode mock`):** $R = n_{\text{sign\_flip}} = 2{,}000$ (matching engine default).
3. **Unified Cross-Slice Benjamini–Hochberg (BH) FDR Control:** When factors span disjoint active slices (e.g., `L1_routing` frontmatter vs. `L2_execution` body, or distinct LangGraph `node_name`s), raw p-values across all $k$ factors are pooled for unified BH adjustment (`_benjamini_hochberg`), producing $q_j^{\text{BH}}$ and $q_j^{\text{BH,flip}}$. Whenever $N_j < 100$, a factor is declared statistically significant only if $\max(q_j^{\text{BH}}, q_j^{\text{BH,flip}}) < \alpha$.
4. **Gaffke TOST Practical Equivalence & Targeted Coverage Gate:** For `[0, 1]`-bounded scores, `tost_p_value` is computed via paired bounded Gaffke equivalence testing against $\pm m_{\text{eq}}$, and targeted non-inferiority `p_noninferiority_targeted` is evaluated on tagged/covered sessions (`min_targeted_items`), yielding one of 7 mutually exclusive verdicts: `KEEP`, `KEEP_TARGETED`, `REMOVE_HARMFUL`, `CONFLICT_REVIEW`, `UNTESTED`, `SAFE_TO_PRUNE`, or `INCONCLUSIVE`.

---

## 4. Asymmetric Selection Rule & Synthesized Vertex Gate

### 4.1 Formal Asymmetric Selection Function
Let $v_j$ denote factor $j$'s unified screening verdict, $\bar{S}_{j,0}, \bar{S}_{j,1}$ denote mean `_safety_ok` at levels $0$ and $1$ on factor $j$'s active slice, and $\mathcal{C}_j \in \{0, 1\}$ denote whether coverage/slice gating is satisfied (or `allow_uncovered_pruning=True`). PromptPrism's **Asymmetric Selection Rule** (`run_screening_attribution`) sets $\hat{x}_j \in \{0, 1\}$ as:

- **For `PRUNE` ($x_j^{\text{inc}} = 1$):**
  $$\hat{x}_j^{\text{asym}} = \begin{cases} 1 & \text{if } \bar{S}_{j,0} < \bar{S}_{j,1} - 10^{-12} \quad (\text{hard safety guard} \to \texttt{KEEP}) \\ 0 & \text{if } v_j = \texttt{REMOVE\_HARMFUL} \\ 0 & \text{if } v_j = \texttt{SAFE\_TO\_PRUNE} \text{ and } \mathcal{C}_j = 1 \\ 1 & \text{otherwise } (\texttt{KEEP}, \texttt{KEEP\_TARGETED}, \texttt{UNTESTED}, \texttt{INCONCLUSIVE}, \texttt{CONFLICT\_REVIEW}) \end{cases}$$

- **For `ADD` and `REPLACE` ($x_j^{\text{inc}} = 0$):**
  $$\hat{x}_j^{\text{asym}} = \begin{cases} 0 & \text{if } \bar{S}_{j,1} < \bar{S}_{j,0} - 10^{-12} \quad (\text{hard safety guard} \to \texttt{REMOVE\_HARMFUL}) \\ 1 & \text{if } v_j \in \{\texttt{KEEP}, \texttt{KEEP\_TARGETED}\} \\ 0 & \text{otherwise } (\texttt{SAFE\_TO\_PRUNE}, \texttt{REMOVE\_HARMFUL}, \texttt{UNTESTED}, \texttt{INCONCLUSIVE}, \texttt{CONFLICT\_REVIEW}) \end{cases}$$

### 4.2 Contrast with Symmetric Selection Ablation (E5a)
Under the **Symmetric Selection** ablation baseline, `ADD` rules receiving `SAFE_TO_PRUNE` (statistically equivalent to zero effect) are adopted ($\hat{x}_j^{\text{sym}} = 1$). Let $p_{\text{eq}}$ be the TOST equivalence pass probability for a neutral no-op candidate of average length $\bar{L}$ tokens arriving at rate $\lambda_0$ per epoch. Over $T$ epochs, expected neutral token bloat scales as:
$$\mathbb{E}[\Delta\text{Tok}_{\text{neutral}}^{\text{sym}}(T)] = T \lambda_0 \bar{L} \cdot p_{\text{eq}} = \Theta(T) \qquad \text{vs.} \qquad \mathbb{E}[\Delta\text{Tok}_{\text{neutral}}^{\text{asym}}(T)] \le T \lambda_0 \bar{L} \cdot \alpha_{\text{FDR}} \ll \mathbb{E}[\Delta\text{Tok}_{\text{neutral}}^{\text{sym}}(T)]$$
E5a tests this directly on 20 helpful + 20 neutral no-op + 10 harmful candidate `ADD` rules, comparing: (i) helpful recall, (ii) neutral false-adoption rate, (iii) harmful rejection rate, and (iv) net added token count.

### 4.3 SE-Aware 1-Arm Synthesized Vertex Gate
Before spending any holdout lease, `check_synthesized_vertex` replays the composed candidate vector $\hat{\mathbf{x}}$ against $\mathbf{x}^{\text{inc}}$ on screening sessions, computing paired session delta $\hat{\delta}_{\text{vrt}}$ ($\widehat{\text{SE}}_{\text{vrt}}$) and additive discrepancy $\hat{\delta}_{\text{disc}} = \hat{\delta}_{\text{vrt}} - \widehat{\Delta}_{\text{add}}$ ($\widehat{\text{SE}}_{\text{disc}} = \sqrt{\widehat{\text{SE}}_{\text{vrt}}^2 + \widehat{\text{SE}}_{\text{add}}^2}$). It fails closed prior to holdout confirmation if:
1. Any safety regression occurs (`SAFETY_REGRESSION`), or
2. Absolute collapse: $\hat{\delta}_{\text{vrt}} < -m_{\text{eq}}$ and $p_{\text{abs}} < \alpha_{\text{vertex}}$ (`0.10`), or
3. Interaction collapse: $\hat{\delta}_{\text{vrt}} < 0$, $\hat{\delta}_{\text{disc}} < -m_{\text{eq}}$, and $p_{\text{disc}} < \alpha_{\text{vertex}}$ (`VERTEX_CONFLICT`).

---

## 5. Rolling Demotion & Alpha-Spending FWER Bounds (E2)

### 5.1 Partition Disjointness & Demotion Invariants (`EpochHoldoutManager`)
At epoch $t \ge 1$, given incoming fresh sessions $U_t$ deduplicated against all historical seen sessions $\mathcal{H}_{<t} = \bigcup_{\tau=1}^{t-1} (S_\tau \cup H_\tau)$:
1. Fresh sessions $U_t^{\text{fresh}} = U_t \setminus \mathcal{H}_{<t}$ are partitioned into disjoint $(S_t^{\text{new}}, H_t^{\text{new}})$.
2. Under **Rolling Demotion**, retired prior holdout sessions $H_{t-1}$ (capped newest-first at `max_replay_sessions`) are demoted into epoch $t$'s screening set:
   $$S_t = S_t^{\text{new}} \cup \text{Replay}(H_{t-1}, \text{cap}), \qquad H_t = H_t^{\text{new}}$$
3. Hard invariants enforced fail-closed with `ErrorCode.SPLIT_LEAKAGE`:
   $$S_t \cap H_t = \emptyset, \qquad \text{and when } \texttt{holdout\_reused} = \text{False}: \quad H_t \cap \mathcal{H}_{<t} = \emptyset$$

### 5.2 Family-Wise Error Rate (FWER) Bounds Under Holdout Reuse
When fresh holdout traffic falls below `min_holdout_sessions`, `compute_effective_alpha` governs holdout reuse slot $r \in \{0, 1, \dots, B-1\}$ (where $r = 0$ is the initial use of a holdout partition and $B = \texttt{max\_reuse\_budget}$):

| Policy (`AlphaSpendingPolicy`) | Per-Use $\alpha_r$ | Cumulative Spent $\sum_{r=0}^{B-1} \alpha_r$ | FWER Guarantee (Union Bound) | Exhaustion Behavior |
|---|---|---|---|---|
| **`FRESH_ONLY`** (Default) | $\alpha$ if $r = 0$; forbidden for $r \ge 1$ | $\alpha$ per fresh holdout | Exact per-epoch Type-I error $\le \alpha$ (independent fresh holdouts) | Raises `HOLDOUT_BUDGET_EXHAUSTED` on $r \ge 1$ |
| **`BONFERRONI`** | $\alpha_r = \alpha / B$ | $B \cdot (\alpha / B) = \alpha$ | $\mathbb{P}(\exists r < B: \text{false reject}_r) \le \sum_{r=0}^{B-1} \alpha_r = \alpha$ | Raises `HOLDOUT_BUDGET_EXHAUSTED` on $r \ge B$ |
| **`GEOMETRIC`** | $\alpha_r = \alpha / 2^{r+1}$ | $\alpha(1 - 2^{-B}) < \alpha$ | $\mathbb{P}(\exists r < B: \text{false reject}_r) \le \alpha(1 - 2^{-B}) < \alpha$ | Raises `HOLDOUT_BUDGET_EXHAUSTED` on $r \ge B$ |

### 5.3 E2 10,000-Trial Monte Carlo Calibration Protocol
- **Trials:** $M = 10{,}000$ independent simulated continual trajectories of $B = 5$ sequential epochs at nominal $\alpha = 0.05$, margin $m = 0.05$, evaluated at both $N = 60$ (study holdout floor) and $N = 130$ (power-feasible for `BONFERRONI`/`GEOMETRIC` alpha spending), under a boundary-null data-generating process ($\mathbb{E}[C_s] = m$, where true candidate regression equals the non-inferiority margin).
- **Policies Compared:** (1) `Unbudgeted Reuse` (re-testing 5 adaptive candidates on the same static holdout at unadjusted $\alpha = 0.05$), (2) `FRESH_ONLY` (independent fresh holdout per epoch), (3) `BONFERRONI` ($\alpha_r = 0.01$), and (4) `GEOMETRIC` ($\alpha_r = 0.05 / 2^{r+1}$).
- **Precision & Uncertainty:** With $M = 10{,}000$, Monte Carlo standard error at $p = 0.05$ is $\text{SE}_{\text{MC}} = \sqrt{0.05 \times 0.95 / 10{,}000} \approx 0.00218$. Exact Clopper–Pearson / Wilson 95% confidence intervals are reported for every empirical FWER and per-epoch rejection rate.

---

## 6. Paired Session-Clustered Bootstrap Confidence Intervals

For cross-arm comparisons not governed by a single-arm Gaffke bound—specifically:
- E1 pairwise arm differences (`B3 - B0`, `B3 - B1`, `B3 - B2`) on Epoch-5 holdout accuracy and $\text{BWT}_5$;
- E2 rolling-demotion vs. no-demotion backward-transfer differences;
- E4 clean-vs-stale accuracy contrasts, context-length degradation slopes (`64K - 8K`, `32K - 8K`), and H3b within-provider generational persistence contrasts ($\bar{\Delta}_{m_{\text{2026}}, L} - \bar{\Delta}_{m_{\text{prior}}, L}$);
- E5 asymmetric-vs-symmetric neutral adoption and token-bloat differences;

we compute **paired session-clustered non-parametric bootstrap confidence intervals**:
1. Let $\mathcal{S}$ be the set of $N$ matched independent sessions (or candidate rules in E5a).
2. For each bootstrap replicate $b = 1, \dots, B_{\text{boot}}$ (**$B_{\text{boot}} = 5{,}000$** for live confirmatory reporting; **$B_{\text{boot}} = 2{,}000$** for mock/dry-run diagnostics) using a fixed deterministic RNG seed, resample $N$ session IDs from $\mathcal{S}$ with replacement, keeping all paired arm observations for each sampled session together.
3. Compute the paired difference statistic $\hat{\theta}^{(b)} = \bar{Y}_A^{(b)} - \bar{Y}_B^{(b)}$ and report the $95\%$ percentile CI $[\hat{\theta}_{(0.025)}, \hat{\theta}_{(0.975)}]$ alongside the two-sided bootstrap p-value $p_{\text{boot}} = \frac{1 + \sum_{b=1}^{B_{\text{boot}}} \mathbf{1}(|\hat{\theta}^{(b)} - \hat{\theta}| \ge |\hat{\theta}|)}{B_{\text{boot}} + 1}$ (shifted-null centered test).

---

## 7. Multiplicity, Missing Data, and Confirmatory vs. Exploratory Separation

- **Multiplicity Control:**
  - Within every DoE screening campaign: unified BH-FDR ($q < 0.05$) combined with Rademacher sign-flip checks ($n_{\text{sign\_flip}} = 5{,}000$ live / $2{,}000$ mock).
  - Across continual holdout tests on a reused partition: explicit `FRESH_ONLY` / `BONFERRONI` / `GEOMETRIC` FWER control.
  - Across the 4 frameworks (E3) and $8 \times 3 = 24$ model-by-length cells (E4, spanning 2 prior-gen + 6 late-2026 models across `8K`/`32K`/`64K`): each cell's raw Gaffke/paired p-value and paired bootstrap CI are reported alongside Benjamini–Hochberg adjusted $q$-values across cells within each experiment family so readers can inspect both per-cell and family-adjusted significance.
- **Missing or Errored API Calls:** Never silently dropped. Any transient provider failure is retried with bounded exponential backoff under WAL SQLite caching; any unrecoverable failure or spend-cap halt fails closed, preserves completed WAL cache entries, and is logged in [`protocol/deviations.md`](deviations.md).
- **Confirmatory vs. Exploratory Boundary:**
  - *Confirmatory:* Hypotheses H1–H4 (including H3b generational persistence) evaluated on E1–E5 primary deterministic metrics using the frozen 8-model matrix, per-model `decoding_config`, frozen $N=60/60$ splits, and frozen statistical procedures above.
  - *Exploratory (explicitly labeled as such in the manuscript):* Post-hoc error taxonomy breakdowns by rule subtype, per-tool latency/cost trade-off curves, optional unpreregistered model snapshots, and qualitative case studies of distilled patches.
