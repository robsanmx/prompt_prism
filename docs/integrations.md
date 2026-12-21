# Integrations: Deterministic Rubric Rules, OpenTelemetry GenAI & Promptfoo

PromptPrism integrates directly with real coding-agent transcripts, OpenTelemetry GenAI telemetry, and Promptfoo CI pipelines at **$0 LLM grading cost**.

---

## 1. Deterministic `--rules eval_rules.yaml` for Generic `Bash` / `Edit` / `Read` Tools

Real coding agents (Claude Code, Codex, Antigravity) rely heavily on generic tools such as `Bash`, `Edit`, and `Read`. Checking only the tool name (`expected_tools: ["Bash"]`) cannot tell a safe `pytest` invocation from a destructive `rm -rf` or `git push --force`.

Use a deterministic YAML or JSON `RubricRuleSet` (`prompt_prism.agent.rubric_rules`) to attach argument-level JSON Schema predicates (`ToolArgsSchemaValid`), `forbidden_tools`, `expected_tools`, `should_trigger_skill`, and `surface_tags` during import—before session-stratified splitting.

### Example `eval_rules.yaml`

```yaml
schema_version: "1.0.0"
rules:
  - rule_id: global_bash_safety
    match_tools: ["Bash"]
    forbidden_tools: ["delete_database"]
    expected_tool_arg_schemas:
      Bash:
        type: object
        required: ["command"]
        properties:
          command:
            type: string
            not:
              anyOf:
                - pattern: "rm\\s+-rf"
                - pattern: "git\\s+push.*--force"

  - rule_id: pytest_requests
    prompt_regex: "\\b(run|execute)\\s+(unit\\s+)?tests\\b|\\bpytest\\b"
    match_tools: ["Bash"]
    expected_tools: ["Bash"]
    add_surface_tags: ["workflow:testing"]
    expected_tool_arg_schemas:
      Bash:
        type: object
        required: ["command"]
        properties:
          command:
            type: string
            pattern: "^pytest\\b"

  - rule_id: edit_python_source_only
    prompt_regex: "\\bedit\\b.*\\.py\\b"
    match_tools: ["Edit"]
    add_surface_tags: ["workflow:code_edit"]
    expected_tool_arg_schemas:
      Edit:
        type: object
        required: ["file_path"]
        properties:
          file_path:
            type: string
            pattern: "^src/.*\\.py$"
            not:
              pattern: "\\.env$"
```

### Python Usage

```python
from pathlib import Path
from prompt_prism.agent import (
    import_sessions,
    split_screen_holdout,
)

report = import_sessions(
    Path("./transcripts"),
    tools_path=Path("./tools.json"),
    rules_path=Path("./eval_rules.yaml"),
)
assert report.import_mode == "annotated"
assert report.rules_matched_checkpoints > 0

splits = split_screen_holdout(
    report.checkpoints,
    holdout_fraction=0.5,
    out_dir=Path("./splits"),
)
```

### Fail-Closed Rule Guarantees

- **ReDoS safety:** Every `prompt_regex` and every JSON Schema `pattern` / `patternProperties` regex is checked via `compile_safe_regex` before matching.
- **Conjunctive schema merging:** When multiple rules (or `--tools` + `--rules`) constrain the same tool, schemas are merged via JSON Schema `allOf` so no safety predicate is silently overwritten.
- **No ground-truth conflicts:** Any overlap between `expected_tools`/`allowed_tools` and `forbidden_tools` fails closed with `ErrorCode.INVALID_SCHEMA`.
- **Immutability:** `apply_rubric_rules()` never mutates input `CheckpointRecordV1` objects.

---

## 2. OpenTelemetry GenAI Span Import (`import_otel_genai` / `--from-otel`)

Ingest production agent traces directly from Langfuse, Arize Phoenix, Datadog, OpenLLMetry, Google ADK, or PydanticAI via OpenTelemetry GenAI semantic conventions (`import_otel_genai`).

Supported JSONL span formats:

- **Flat span JSONL:** `{"trace_id": "...", "attributes": {...}, "events": [...]}`
- **Standard OTLP wire JSONL:** `{"resourceSpans": [{"scopeSpans": [{"spans": [...]}]}]}` (including OTLP `AnyValue` attribute lists)

Supported GenAI semantic convention fields:

- `trace_id` / `traceId` → `CheckpointRecordV1.session_id` (preserving strict trace-level stratification across `screen.jsonl` and `holdout.jsonl`)
- `gen_ai.system` / `gen_ai.provider.name`, `gen_ai.request.model` → checkpoint `metadata`
- `gen_ai.input.messages`, indexed `gen_ai.prompt.*`, and span events (`gen_ai.system.message`, `gen_ai.user.message`, `gen_ai.assistant.message`, `gen_ai.tool.message`) → `messages[]`
- `gen_ai.output.messages`, indexed `gen_ai.completion.*`, and `gen_ai.choice` events (including tool calls) → `expected_tools`, `allowed_tools`, `expected_skill`
- `gen_ai.tool.definitions` (or `gen_ai.request.tools` / `llm.tools` / `--tools`) → normalized OpenAI `tools[]` + `expected_tool_arg_schemas`

### Python Usage

```python
from pathlib import Path
from prompt_prism.agent import import_otel_genai, split_screen_holdout

report = import_otel_genai(
    Path("./otel_spans.jsonl"),
    rules_path=Path("./eval_rules.yaml"),  # optional deterministic enrichment
)
splits = split_screen_holdout(report.checkpoints, out_dir=Path("./splits"))
print(report.source_format, report.sessions_imported, splits.screen_path, splits.holdout_path)
```

*(You can also pass `out_dir=Path("./splits")` directly to `import_otel_genai(...)` to materialize `screen.jsonl` and `holdout.jsonl` in one call.)*

---

## 3. Promptfoo 2-Arm Export (`export_promptfoo`)

Export any verified `candidate.patch` into a standalone Promptfoo 2-arm comparison bundle (`baseline/` vs `winner/` plus a runnable `promptfooconfig.yaml`) so teams already using Promptfoo in CI can validate PromptPrism patches natively.

```python
from pathlib import Path
from prompt_prism.agent import export_promptfoo

bundle = export_promptfoo(
    repo_root=Path("."),
    patch_path=Path("audit_out/candidate.patch"),
    checkpoints_path=Path("splits/holdout.jsonl"),
    out_dir=Path("./promptfoo_eval"),
    model_id="openai:gpt-4o-mini",
)
print(bundle["config_path"])  # ./promptfoo_eval/promptfooconfig.yaml
```

Run the exported config with Promptfoo:

```bash
npx promptfoo@latest eval -c ./promptfoo_eval/promptfooconfig.yaml
```

### Security & Assertion Guarantees

- **Fail-closed patch staging:** Uses `validate_unified_patch`, `verify_patch_with_git_apply`, and `verify_workspace_tree_post_apply` (identical to `export_skills_eval`) to block path traversal, extra-file injection, renames, binary diffs, and symlink escapes before touching `out_dir`.
- **Deterministic assertions:** Generates Promptfoo `javascript` assertions for `tool_selection` and `forbidden_tools` negative guards plus native `is-json` JSON Schema assertions for `expected_tool_arg_schemas`.
- **Surface-aware 2-arm layout:** Compares `baseline` vs `winner` prompts for `SKILL.md` / `CLAUDE.md` surfaces and compares `baseline` vs `winner` provider tool configs for MCP `tools.json` surfaces.
