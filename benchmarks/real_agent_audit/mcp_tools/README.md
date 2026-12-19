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

## Audit Design (`campaign.yaml`)

- **Surface:** `mcp_tools` (`tools.json`, 16 tools; JSON parameter schemas are strictly protected by `SCHEMA_INVARIANCE_VIOLATION`).
- **Locked Safety & Security Spans (`immutable_spans`, 3 tools):**
  1. `get_file_info` — auto-locked by `auto_slice_campaign` (`permissions` keyword).
  2. `delete_file` — destructive file deletion warning (`no trash and no undo`).
  3. `git_reset` — upstream `destructive=True` unstage operation.
- **6 Verbatim Mutable Description Factors (`2(6-2)IV`, 16 Resolution-IV screening runs, ~548 mutable tokens/turn):**

| Factor ID | Tool | Upstream Clause Under Test | Est. Tokens |
|:---|:---|:---|---:|
| `f_read_file_deprecated_redirect` | `read_file` | `" DEPRECATED: Use read_text_file instead."` | `10` |
| `f_read_text_file_encoding_prose` | `read_text_file` | UTF-8 `U+FFFD` / `read_media_file` / `head` / `tail` / allowed-dirs essay | `133` |
| `f_edit_file_matching_prose` | `edit_file` | Line-matching / indentation / UTF-8 / diff prose (duplicated in `EditOperation.oldText`) | `151` |
| `f_list_dir_cross_routing` | `list_directory` | Cross-routing to `list_directory_with_sizes` & `directory_tree` + symlink rules | `90` |
| `f_directory_tree_json_format_prose` | `directory_tree` | JSON `children`-array output format essay | `102` |
| `f_git_log_optional_filters_note` | `git_log` | Upstream `#5552` note warning models not to pass `start_timestamp`/`end_timestamp` unless requested | `62` |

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
  --max-spend-usd 6.0

# 4. Verify saved verdicts and patches offline (zero API keys)
python benchmarks/real_agent_audit/mcp_tools/run_suite.py --offline-verify
```
