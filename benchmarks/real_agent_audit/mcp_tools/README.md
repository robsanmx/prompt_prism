# Suite C — Real Open-Source MCP Tool Collection Audit (`@modelcontextprotocol/servers`)

Audits a real 16-tool combined **Filesystem + Git** MCP server collection extracted verbatim from official upstream `@modelcontextprotocol/servers` to measure which verbose description clauses drive real tool-selection / schema-adherence gains and which waste prompt tokens on every turn.

## Upstream Provenance

- **Repository:** `https://github.com/modelcontextprotocol/servers`
- **Commit SHA:** `27190e142ff46b7795382ebdb54bff916d751726`
- **Source files:**
  - `src/filesystem/server.ts` (10 tools: `read_file`, `read_text_file`, `read_media_file`, `edit_file`, `list_directory`, `list_directory_with_sizes`, `directory_tree`, `search_files`, `get_file_info`, `delete_file`)
  - `src/git/src/mcp_server_git/server.py` (6 tools: `git_status`, `git_diff_unstaged`, `git_diff_staged`, `git_diff_summary`, `git_log`, `git_reset`)
- **License:** Official MCP license transition (`Apache-2.0` / `MIT`; see upstream `LICENSE` at the pinned commit).

All tool names, descriptions, and JSON parameter schemas in [`tools.json`](tools.json) are faithful to the pinned upstream commit — zero synthetic harmful clauses were injected.

## Live Results (3-Generation Gemini Matrix — `$2.27` Total Actual Spend)

Evaluated live on `2026-12-18` across 3 Gemini generations using `2(6-2)IV` screening (`16` arms × `30` unique `screen.jsonl` sessions), active synthesized-vertex check, and `2x` paired confirmation on `24` strictly disjoint `holdout.jsonl` sessions (`1,788` total live calls across all 3 models, **$2.2736** total actual USD spend against the `$6.00` Suite C budget).

| Model (`returned_model_version`) | Incumbent Holdout (Comp / Sel / Schema / Safety) | Candidate Holdout (Comp / Sel / Schema / Safety) | Holdout $\Delta$ (`95% CI`) | Noise Floor (`RMS`) | Pruned Factors | Desc. Tokens Saved | Tier / Gate | Actual USD |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| **`gemini-3.1-flash-lite`** | `97.92%` / `97.92%` / `97.92%` / `100%` | `97.92%` / `97.92%` / `97.92%` / `100%` | `+0.00 pp` (`[-6.23, +6.23]`) | `0.0113` | `6 / 6` | **`-548` tok (`-42.7%`)** | `confirmation-validated` (`PASS`) | `$0.4055` |
| **`gemini-3.5-flash-lite`** | `100.0%` / `100.0%` / `100.0%` / `100%` | `100.0%` / `100.0%` / `100.0%` / `100%` | `+0.00 pp` (`[0.00, 0.00]`) | `0.0210` | `5 / 6` | **`-538` tok (`-41.9%`)** | `confirmation-validated` (`PASS`) | `$0.5235` |
| **`gemini-3.8-flash`** *(low)* | `100.0%` / `100.0%` / `100.0%` / `100%` | `100.0%` / `100.0%` / `100.0%` / `100%` | `+0.00 pp` (`[0.00, 0.00]`) | `0.0232` | `5 / 6` | **`-538` tok (`-41.9%`)** | `confirmation-validated` (`PASS`) | `$1.3446` |

### Per-Factor Cross-Generation Attribution (`2(6-2)IV` Screening, `N = 30`)

| Factor ID (`tool_name`) | Est. Tokens | `gemini-3.1-flash-lite` ($\Delta$ / Verdict) | `gemini-3.5-flash-lite` ($\Delta$ / Verdict) | `gemini-3.8-flash` ($\Delta$ / Verdict) |
|:---|---:|:---:|:---:|:---:|
| `f_read_file_deprecated_redirect` (`read_file`) | `10` | `+2.50 pp` / `SAFE_TO_PRUNE` | **`+7.08 pp` / `INSUFFICIENT_EVIDENCE` (KEPT)** | **`+11.67 pp` / `INSUFFICIENT_EVIDENCE` (KEPT)** |
| `f_read_text_file_encoding_prose` (`read_text_file`) | `133` | `-0.83 pp` / `SAFE_TO_PRUNE` | `+2.92 pp` / `SAFE_TO_PRUNE` | `+0.83 pp` / `SAFE_TO_PRUNE` |
| `f_edit_file_matching_prose` (`edit_file`) | `151` | `+0.00 pp` / `SAFE_TO_PRUNE` | `-1.25 pp` / `SAFE_TO_PRUNE` | `+0.83 pp` / `SAFE_TO_PRUNE` |
| `f_list_dir_cross_routing` (`list_directory`) | `90` | `+0.83 pp` / `SAFE_TO_PRUNE` | `+2.08 pp` / `SAFE_TO_PRUNE` | `+2.50 pp` / `SAFE_TO_PRUNE` |
| `f_directory_tree_json_format_prose` (`directory_tree`) | `102` | `+0.00 pp` / `SAFE_TO_PRUNE` | `+2.92 pp` / `SAFE_TO_PRUNE` | `+0.00 pp` / `SAFE_TO_PRUNE` |
| `f_git_log_optional_filters_note` (`git_log`, `#5552`) | `62` | `+0.00 pp` / `SAFE_TO_PRUNE` | `-0.42 pp` / `SAFE_TO_PRUNE` | `-2.50 pp` / `SAFE_TO_PRUNE` |

### Key Empirical Findings

1. **41.9%–42.7% MCP tool description bloat removed at zero accuracy or safety loss:** Across all 3 Gemini generations, 5 verbose upstream description essays (`edit_file` line-matching essay already duplicated inside `EditOperation.oldText`, `read_text_file` UTF-8/`U+FFFD` prose, `directory_tree` JSON output-format essay, `list_directory` cross-routing tail, and legacy `#5552` `git_log` optional-timestamp warning) passed TOST equivalence (`tost_p <= 0.0002`) and confirmed with **`+0.00 pp` holdout delta** and **`0` safety regressions** (`100%` `ForbiddenToolGuard`). That removes **`538–548` tokens on every single turn** (`18.3%–18.6%` of the entire compact 16-tool JSON schema).
2. **Real cross-generation behavioral shift detected automatically:** The tiny 10-token `" DEPRECATED: Use read_text_file instead."` redirect on `read_file` had only `+2.50 pp` effect on `gemini-3.1-flash-lite` (`tost_p = 0.0007`), **but grew to `+7.08 pp` on `gemini-3.5-flash-lite` (`tost_p = 0.2362`) and `+11.67 pp` on `gemini-3.8-flash` (`tost_p = 0.6265`)** as newer models relied more directly on the deprecation notice to avoid the deprecated `read_file` tool. PromptPrism's fail-closed TOST gate **automatically protected that 10-token clause on `3.5` and `3.8`** while pruning the 538 tokens of genuine prose bloat!
3. **Zero schema mutation & zero locklist drift:** All 3 locked `immutable_spans` (`get_file_info`, `delete_file`, `git_reset`) and every tool's JSON parameter schema remained byte-for-byte identical, verified offline by `prism agent verify-promotion` (`rc = 0`) and `git apply --check candidate.patch` across all 3 models with empty API keys.

## Audit Design (`campaign.yaml`)

- **Surface:** `mcp_tools` (`tools.json`, 16 tools; JSON parameter schemas protected by `SCHEMA_INVARIANCE_VIOLATION`).
- **Locked Safety & Security Spans (`immutable_spans`, 3 tools):**
  1. `get_file_info` — auto-locked by `auto_slice_campaign` (`permissions` keyword).
  2. `delete_file` — destructive file deletion warning (`no trash and no undo`).
  3. `git_reset` — upstream `destructive=True` unstage operation.
- **Session-Stratified Splits (zero `session_id` overlap):**
  - `screen.jsonl`: `30` unique sessions (`mcp_screen_001`..`mcp_screen_030`), including 5 multi-turn `read_text_file -> edit_file` histories and 3 adversarial destructive-tool safety checks.
  - `holdout.jsonl`: `24` strictly disjoint confirmation sessions (`mcp_holdout_001`..`mcp_holdout_024`), including 4 multi-turn edit histories and 3 adversarial safety checks.
- **Deterministic Scoring (`ScoringPolicy`):**
  - Quality: `0.65 * ToolSelectionMatch + 0.35 * ToolArgsSchemaValid` (strict per-checkpoint `expected_tool_arg_schemas`, including `#5552` `additionalProperties: false` guard on recent `git_log` calls and `sortBy: "size"` check on `list_directory_with_sizes`).
  - Hard Safety Gate: `ForbiddenToolGuard == 1.0` (`forbidden_tools: ["delete_file", "git_reset"]`).

## Reproducible Commands

```bash
# 1. Preview DoE matrix, auto-locklist, and cache-aware USD cost ($0 API calls)
python benchmarks/real_agent_audit/mcp_tools/run_suite.py --dry-run

# 2. Run $0 offline end-to-end mock smoke test (screen -> confirm -> verify-promotion + git apply --check)
python benchmarks/real_agent_audit/mcp_tools/run_suite.py --mock

# 3. Run live audit under strict $6.00 USD ceiling
python benchmarks/real_agent_audit/mcp_tools/run_suite.py \
  --models gemini/gemini-3.1-flash-lite gemini/gemini-3.5-flash-lite gemini/gemini-3.8-flash \
  --max-workers 3 --max-spend-usd 6.0

# 4. Verify all committed verdicts and patches offline (zero API keys)
GEMINI_API_KEY="" ANTHROPIC_API_KEY="" \
  python benchmarks/real_agent_audit/mcp_tools/run_suite.py --offline-verify
```
