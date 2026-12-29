# Integrations: Rubric Rules, OTel GenAI, Framework Adapters & Sleep-Time Consolidation

PromptPrism integrates directly with real coding-agent transcripts, OpenTelemetry GenAI telemetry, **Google ADK**, **LangGraph / LangMem**, **Salesforce Agentforce**, Promptfoo CI pipelines, and rolling **sleep-time consolidation** epochs at **$0 LLM grading cost**—with **zero mandatory framework SDK dependencies**.

---

## 1. Deterministic `--rules eval_rules.yaml` for Generic `Bash` / `Edit` / `Read` Tools

Real coding agents (Claude Code, Codex, Antigravity) rely heavily on generic tools such as `Bash`, `Edit`, and `Read`. Checking only the tool name (`expected_tools: ["Bash"]`) cannot tell a safe `pytest` invocation from a destructive `rm -rf` or `git push --force`.

Use a deterministic YAML or JSON `RubricRuleSet` (`prompt_prism.agent.rubric_rules`) to attach argument-level JSON Schema predicates (`ToolArgsSchemaValid`), `forbidden_tools`, `expected_tools`, `should_trigger_skill`, `surface_tags`, and declarative harness tool-error calibration (`tool_error_patterns`, `ignored_tool_names`) during import—before session-stratified splitting.

### Example `eval_rules.yaml`

Both `RubricRuleSet` (top-level) and individual `RubricRuleSpec` entries accept optional `tool_error_patterns: list[str]` (ReDoS-safe regexes matched case-insensitively against tool outputs) and `ignored_tool_names: list[str]` (read-only/lookup tools excluded from tool-output crash scanning). Patterns declared in `eval_rules.yaml` are persisted onto checkpoint `metadata["tool_error_patterns"]` / `metadata["ignored_tool_names"]` during `import` and evaluated automatically during trajectory RCA and `distill` without requiring `--include-tool-output-errors`:

```yaml
schema_version: "1.0.0"
tool_error_patterns:
  - "Execution failed\\."
  - "\\*\\*Exit Code:\\*\\*\\s*[1-9]\\d*"
ignored_tool_names: ["grep", "read_file", "search_logs"]
rules:
  - rule_id: global_bash_safety
    match_tools: ["Bash"]
    forbidden_tools: ["delete_database"]
    tool_error_patterns: ["SandboxTimeoutError:"]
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

- **ReDoS safety:** Every `prompt_regex`, every top-level or per-rule `tool_error_patterns` entry, and every JSON Schema `pattern` / `patternProperties` regex is checked via `compile_safe_regex` before matching.
- **Conjunctive schema merging:** When multiple rules (or `--tools` + `--rules`) constrain the same tool, schemas are merged via JSON Schema `allOf` so no safety predicate is silently overwritten.
- **No ground-truth conflicts:** Any overlap between `expected_tools`/`allowed_tools` and `forbidden_tools` fails closed with `ErrorCode.INVALID_SCHEMA`.
- **Immutability:** `apply_rubric_rules()` never mutates input `CheckpointRecordV1` objects.

### Harness Error-Mapping Calibration (2-Layer Separation)

PromptPrism separates tool-error detection into two layers so unseen agent harnesses never suffer noisy false-positive diagnoses:

1. **Universal Core (conservative by default):** Trajectory RCA always trusts explicit OTel `StatusCode.ERROR` / `metadata["tool_span_errors"]` spans. Opt-in `--include-tool-output-errors` (`include_tool_output_errors=True`) adds conservative built-in crash heuristics (Python tracebacks, non-zero `exit_code`, structured JSON `error`/`isError`) while honoring the explicit passing-session guard whenever a terminal checkpoint declares `session_failed=False` or `is_correct=True`.
2. **Declarative Harness Patterns (`eval_rules.yaml`):** Before auditing a new agent harness, inspect 2–3 failing tool outputs out-of-band. Map non-standard harness wrappers (such as `Execution failed.`, `**Exit Code:** 1`, or custom sandbox exception headers) via `tool_error_patterns` and exclude read-only/lookup tools that legitimately return text containing `"error"` (such as `grep`, `read_file`, `search_logs`) via `ignored_tool_names` in `eval_rules.yaml`—or pass ad-hoc repeatable `--tool-error-pattern <regex>` and `--ignored-tool <name>` flags on `prism agent distill` / `prism agent consolidate`. Declared `eval_rules.yaml` patterns are stored on checkpoint metadata during `import` and evaluated automatically during RCA/`distill` without requiring `--include-tool-output-errors`.

---

## 2. OpenTelemetry GenAI & OpenInference v0.1 Span Import (`import_otel_genai` / `--from-otel`)

Ingest production agent traces directly from Langfuse, Arize Phoenix, Datadog, OpenLLMetry, Google ADK, or PydanticAI via OpenTelemetry GenAI and OpenInference v0.1 semantic conventions (`import_otel_genai`).

Supported JSON / JSONL span formats:

- **Pretty-printed JSON & NDJSON / JSONL:** Single JSON objects, JSON arrays of spans/envelopes, or newline-delimited JSONL files (or directories containing `.jsonl`/`.json`).
- **Flat spans & recursive nested trees:** Flat spans (`{"trace_id": "...", "attributes": {...}, "events": [...]}`) and nested `child_spans` / `childSpans` trees with `span_attributes` / `spanAttributes` (recursively flattened with cycle protection, inheriting `trace_id`, `parent_span_id`, and resource attributes).
- **Standard OTLP wire envelopes:** `{"resourceSpans": [{"scopeSpans": [{"spans": [...]}]}]}` (including OTLP `AnyValue` attribute lists and `scope_spans` snake_case variants).

Supported GenAI & OpenInference v0.1 fields and behaviors:

- **Session & chronological ordering:** `trace_id` / `traceId` → `CheckpointRecordV1.session_id` (preserving strict trace-level stratification across `screen.jsonl` and `holdout.jsonl`); spans within a trace are sorted deterministically by ISO-8601 (`start_time`, `startTime`, `timestamp`) or nanosecond (`startTimeUnixNano`) timestamps.
- **OpenInference v0.1 normalization:** Dotted `llm.input_messages.*` / `llm.output_messages.*` (including nested tool calls and content parts), `llm.tools.*.tool.json_schema`, `llm.model_name`, `llm.system` / `llm.provider`, and `openinference.span.kind` (`LLM`, `TOOL`, `AGENT`, `CHAIN`) are normalized onto canonical OTel GenAI attributes.
- **Messages & tool-response normalization:** `gen_ai.input.messages`, indexed `gen_ai.prompt.*`, and span events (`gen_ai.system.message`, `gen_ai.user.message`, `gen_ai.assistant.message`, `gen_ai.tool.message`) → `messages[]`. Tool response roles (`tool-response`, `tool_response`, `tool_result`) normalize to `"tool"`, and leading `"Call id: <id>"` prefixes are extracted automatically into `tool_call_id`.
- **Outputs, tools & labels:** `gen_ai.output.messages`, indexed `gen_ai.completion.*`, and `gen_ai.choice` events → `expected_tools`, `allowed_tools`, `expected_skill`; `gen_ai.tool.definitions` (or `gen_ai.request.tools` / `llm.tools` / `--tools`) → normalized OpenAI `tools[]` + `expected_tool_arg_schemas`; explicit attributes or enclosing `AGENT`/`CHAIN` ancestor spans populate `metadata["node_name"]` and `metadata["agent_name"]`.
- **`TOOL`-span error projection:** Failing `TOOL` spans project up to 3 concise error strings onto the triggering LLM checkpoint's `metadata["tool_span_errors"]` (matched via `tool_call_id`, then `parent_span_id` / direct parent span, then tool name) so Layer 1 diagnostics classify `FailureMode.TOOL_EXECUTION_ERROR`.
- **Multi-turn trajectory preservation (`--include-text-turns` & `--preserve-trajectory`):** Pass `--include-text-turns` (`include_text_turns=True`) to emit checkpoints for text-only / non-tool LLM turns. Pass `--preserve-trajectory` to enable both `--no-deduplicate` (`deduplicate=False`) and `--include-text-turns` (`include_text_turns=True`), preserving full multi-turn trajectories for downstream trajectory DAG root-cause analysis. Both flags work consistently across `--from-otel`, `--from-agent-trace`, and `--from-jsonl` (and Python `import_otel_genai`, `import_agent_traces`, `import_jsonl_transcripts`, and `import_sessions`).

### Additive Parent Lineage Preservation (All 4 Trace Sources)

All four trace ingestion pipelines record additive lineage metadata inside `CheckpointRecordV1.metadata` so `analyze_session_trajectories()` (`prompt_prism/agent/rca.py`) can reconstruct cycle-safe per-session causal DAGs without modifying core checkpoint contracts:

- **OTel GenAI / OpenInference v0.1, JSONL & `.agent-traces/`:** Preserves `span_id`, `parent_span_id`, `emitted_tool_call_ids`, and nearest emitted ancestor `parent_checkpoint_ids` (re-linked across deduplication when deduplication is enabled).
- **Google ADK (`adk`):** Preserves `parent_checkpoint_ids`, `emitted_tool_call_ids`, `adk_agent`, and `adk_transfer_target` (linking `transfer_to_agent` handoffs to the receiving sub-agent's turn across `.evalset.json`, `Session` events, and nested ADK OTel `child_spans`).
- **LangGraph / LangSmith (`langgraph`):** Preserves `run_id`, `parent_run_id`, `span_id`, `parent_span_id`, `emitted_tool_call_ids`, and reconciled same-session `parent_checkpoint_ids` across LangSmith run trees and OTel/OpenInference spans.
- **Salesforce Agentforce STDM (`agentforce`):** Preserves turn-to-turn `parent_checkpoint_ids` and `emitted_tool_call_ids` alongside `interaction_id` and `topic_name`.

### CLI & Python Usage

```bash
# Preserve full multi-turn OTel / OpenInference trajectories (no dedup + text turns) for RCA
prism agent import --from-otel ./otel_spans.json --preserve-trajectory --rules eval_rules.yaml --out-dir ./splits
```

```python
from pathlib import Path
from prompt_prism.agent import import_otel_genai, split_screen_holdout

report = import_otel_genai(
    Path("./otel_spans.jsonl"),
    deduplicate=False,        # keep all multi-turn checkpoints per session
    include_text_turns=True,  # include text-only / non-tool LLM turns
    rules_path=Path("./eval_rules.yaml"),  # optional deterministic enrichment
)
splits = split_screen_holdout(
    report.checkpoints,
    out_dir=Path("./splits"),
    allow_multi_turn_per_slice=True,
)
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

---

## 4. Google ADK Zero-SDK Adapter (`adk`)

Audit Google ADK instructions, tool declarations, and versioned memory banks (`SurfaceType.ADK_MEMORY_JSON`) without installing `google-adk`.

- **Trace ingestion (`--from-adk-session` or `--from-otel --adapter adk`):** Parses ADK `.evalset.json`, ADK `Session` event JSON/JSONL, and ADK OTel / OpenInference v0.1 spans (`gen_ai.*`, `openinference.*`, `gcp.vertex.agent.*`, `adk.*`, including nested `child_spans`) via `import_adk_traces` / `ADKTraceAdapter`, preserving session/invocation clustering, `parent_checkpoint_ids`, `emitted_tool_call_ids`, and `adk_transfer_target` handoff lineage, and attaching optional `--tools` and `--rules`.
- **Memory-bank surface (`--surface adk_memory_json`):** `ADKSurfaceAdapter` slices JSON memory banks (`{"memories": [...]}` or `[...]`) into binary factors and splices `PRUNE`, `ADD`, and `REPLACE` operations while preserving JSON formatting.
- **Automatic `transfer_to_agent` routing locklists:** `lock_adk_routing_spans()` and `ADKSurfaceAdapter.auto_slice()` automatically lock `ADK_ROUTING_TOOL_NAMES` (`transfer_to_agent`, `delegate_to_agent`, `handoff_to_agent`) and sub-agent delegation/handoff clauses into `ImmutableSpan`s so pruning or consolidation cannot silently break multi-agent routing.

### CLI & Python Usage

```bash
prism agent import --from-adk-session ./adk_eval.evalset.json --rules eval_rules.yaml --out-dir ./splits
# Or enrich ADK OTel GenAI spans directly:
prism agent import --from-otel ./adk_spans.jsonl --adapter adk --out-dir ./splits

prism agent init --repo . --artifacts adk_memory.json --surface adk_memory_json \
  --screen ./splits/screen.jsonl --holdout ./splits/holdout.jsonl --out ./campaign.yaml
```

```python
from pathlib import Path
from prompt_prism.agent import import_adk_traces, lock_adk_routing_spans

report = import_adk_traces(Path("./adk_eval.evalset.json"), rules_path=Path("./eval_rules.yaml"))
routing_locks = lock_adk_routing_spans("agent_instructions.md", Path("agent_instructions.md").read_text())
```

---

## 5. LangGraph / LangMem Zero-SDK Adapter (`langgraph`)

Audit multi-node LangGraph workflows and gate LangMem `BaseStore` memory updates through causal DoE screening and holdout non-inferiority without installing `langgraph`, `langmem`, or `langsmith`.

- **Trace ingestion (`--from-langsmith` or `--from-otel --adapter langgraph`):** `import_langgraph_traces` / `LangGraphTraceAdapter` imports LangSmith run-tree JSONL/JSON exports and OTel GenAI / OpenInference v0.1 / Langfuse spans (including nested `child_spans` and `--preserve-trajectory`), preserving `run_id`, `parent_run_id`, `emitted_tool_call_ids`, and reconciled same-session `parent_checkpoint_ids`.
- **Graph-aware `thread_id` / `node_name` slicing:** Maps `thread_id` (`langgraph.thread_id`, `metadata.thread_id`) to `CheckpointRecordV1.session_id` (preventing cross-turn split leakage across multi-step threads) and maps `langgraph_node` / `node_name` to `slice_id` and `node:<name>` `surface_tags` so node-scoped memory/instructions audit strictly on their `active_slices`.
- **Memory-store gating (`--surface langmem_store_json`):** `LangMemSurfaceAdapter` slices versioned store JSON snapshots (`{"items": [...]}` or namespace-keyed objects) while auto-locking safety clauses, structured-output schemas, and conditional-edge routing labels.
- **Pure-Python snapshot bridge (`export_store_snapshot` & `apply_verified_store_patch`):** Export items from any duck-typed `BaseStore` (`list_namespaces()`/`search()`) into a versioned JSON snapshot, audit it offline, and apply only hash-verified, promoted patches back to disk and/or a duck-typed store (`put()`/`delete()`).

### CLI & Python Usage

```bash
prism agent import --from-langsmith ./langsmith_runs.jsonl --rules eval_rules.yaml --out-dir ./splits
# Or ingest LangGraph OTel/OpenInference spans:
prism agent import --from-otel ./lg_spans.jsonl --adapter langgraph --out-dir ./splits

prism agent init --repo . --artifacts langmem_store.json --surface langmem_store_json \
  --screen ./splits/screen.jsonl --holdout ./splits/holdout.jsonl --out ./campaign.yaml
```

```python
from pathlib import Path
from prompt_prism.agent import (
    apply_verified_store_patch,
    export_store_snapshot,
    import_langgraph_traces,
)

export_store_snapshot(my_store, Path("langmem_store.json"))
report = import_langgraph_traces(Path("./langsmith_runs.jsonl"), out_dir=Path("./splits"))

# After screening, holdout confirmation, and promotion:
applied = apply_verified_store_patch(
    Path("langmem_store.json"),
    Path("audit_out/verdict.json"),
    patch_path=Path("audit_out/candidate.patch"),
    campaign_path=Path("campaign.yaml"),
    repo_root=Path("."),
    store=my_store,  # optional duck-typed BaseStore
)
assert applied["verified"]
```

---

## 6. Salesforce Agentforce Zero-SDK Adapter (`agentforce`)

Audit Salesforce Agentforce SFDX Metadata API XML (`*.genAiPlugin-meta.xml`, `*.genAiFunction-meta.xml`, `*.genAiPlanner-meta.xml`) from Data Cloud traces without installing `lxml`, `defusedxml`, or Salesforce SDKs.

- **Data Cloud STDM ingestion (`--from-agentforce-stdm`):** `import_agentforce_stdm` / `AgentforceTraceAdapter` parses Session Tracing Data Model (STDM) JSONL, JSON, and CSV exports (`AiAgentSession`, `AiAgentInteraction`, `AiAgentInteractionStep`), mapping sessions to `session_id`, topics (`GenAiPlugin`) to `expected_skill`, and actions (`GenAiFunction`) + arguments to `expected_tools` / `expected_tool_arg_schemas`, while recording turn-to-turn `parent_checkpoint_ids` and `emitted_tool_call_ids` for multi-turn trajectory RCA.
- **XXE-safe byte-exact XML surface (`--surface agentforce_xml`):** `validate_agentforce_xml()` rejects `<!DOCTYPE`, `<!ENTITY`, DTD constructs, and NUL bytes before stdlib XML validation. `AgentforceXMLSurfaceAdapter` slices `<genAiPluginInstructions>`, `<classificationDescription>`, and `<scope>` (auto-locking `<masterLabel>`, `<developerName>`, `<pluginType>`, PII/compliance, and human-escalation clauses) and splices exact raw character spans without DOM re-serialization—preserving XML declarations, `xmlns`, comments, attribute order, and whitespace byte-for-byte for `git apply` and `sf project deploy`.
- **Agentforce Testing Center 2-arm export (`export --format agentforce-test`):** `export_agentforce_testing_center()` stages fail-closed `baseline/` and `winner/` XML trees and emits `test_spec.yaml` (`expectedTopic`, `expectedActions`) plus `test_cases.csv` for native org-side batch testing.

> **Atlas Reasoning Engine Sandbox `--client` Caveat:** Generic LiteLLM chat-completions replay approximates Agentforce topic instructions for fast offline screening, but cannot identically replicate Salesforce's proprietary Atlas Reasoning Engine topic planner or Einstein Trust Layer orchestration. For production-faithful confirmation, supply an Agentforce Sandbox / Testing API callable via `--client module:factory` wrapping `AgentforceSandboxClient` (implementing `AgentforceSandboxCallable`) and/or run the exported Testing Center suite in your sandbox org.

### CLI & Python Usage

```bash
prism agent import --from-agentforce-stdm ./stdm_export.jsonl --out-dir ./splits

prism agent init --repo . --artifacts force-app/main/default/genAiPlugins/Order_Support.genAiPlugin-meta.xml \
  --surface agentforce_xml --screen ./splits/screen.jsonl --holdout ./splits/holdout.jsonl --out ./campaign.yaml

# Export Agentforce Testing Center batch spec (test_spec.yaml + test_cases.csv + baseline/ + winner/):
prism agent export --format agentforce-test --repo . --patch ./audit_out/candidate.patch \
  --checkpoints ./splits/holdout.jsonl --out-dir ./af_testing_center --agent-name Order_Support_Agent
```

```python
from prompt_prism.agent import AgentforceSandboxClient

def build_sandbox_client() -> AgentforceSandboxClient:
    def call_atlas(messages, *, tools=None, metadata=None):
        # Invoke your Salesforce Agentforce Sandbox / Testing REST API here
        return {
            "topic": "Order_Management",
            "actions": [{"name": "Get_Order_Status", "arguments": {"orderId": "ORD-1"}}],
            "response": "Order ORD-1 is out for delivery.",
            "model_version": "atlas-sandbox-v62.0",
        }
    return AgentforceSandboxClient(call_atlas, model_id="agentforce/atlas-sandbox")
```

---

## 7. Sleep-Time Consolidation Loop (`prism agent distill` & `prism agent consolidate`)

Continual offline maintenance combines subtractive pruning (`PRUNE`) with causal rule consolidation (`ADD` / `REPLACE`) under strict holdout hygiene (see [ADR-0002](adr/0002-sleep-time-consolidation-and-adapters.md)):

- **Holdout-firewalled distillation & trajectory RCA (`prism agent distill`):** Runs Layer 1 per-metric diagnostics and Layer 2 cycle-safe trajectory DAG RCA strictly on `screen.jsonl`—failing closed with `ErrorCode.SPLIT_LEAKAGE` on any holdout overlap, holdout partition SHA match, or holdout path—clustering root failures (excluding cascaded downstream symptoms by default and escalating high/critical failures above upstream low/medium faults). Evaluates any checkpoint `metadata["tool_error_patterns"]` / `metadata["ignored_tool_names"]` populated via `--rules` automatically, and accepts `--include-tool-output-errors`, repeatable `--tool-error-pattern <regex>`, and repeatable `--ignored-tool <name>` on both `prism agent distill` and `prism agent consolidate`. Proposes candidate `ADD`/`REPLACE` edits via a compact 5-slot state-machine prompt (`DistillStateTrace` + `safe_add_anchors` hints), deterministically pre-validates every proposal against token caps (`--max-proposals`, `--max-proposal-tokens`, `--max-total-added-tokens`, `--max-total-factors`), procedural hygiene (`reject_debug_logs=True` blocking raw stack traces, timestamped logs, and single-session recaps), `ImmutableSpan` locklists, dry-run splicing, and XXE checks, and emits bounded `<= 4 KB` JSON stdout including `root_failure_count` and `cascaded_symptom_count`.
- **Rolling holdout epochs (`prism agent consolidate`):** Executes one full sleep-time epoch end-to-end via `EpochHoldoutManager`:
  1. Deduplicates incoming sessions against all previously seen epochs and splits brand-new sessions into fresh `screen_t` / `holdout_t`.
  2. Demotes retired holdout sessions from prior epochs into `screen_t` (bounded by `--max-replay-sessions`) to guard against catastrophic forgetting.
  3. Under low traffic (`< --min-holdout-sessions`), defaults to fail-closed `--alpha-policy fresh_only` (`HOLDOUT_BUDGET_EXHAUSTED`), or supports opt-in mathematically bounded `--alpha-policy bonferroni` / `geometric` reuse up to `--max-reuse-budget`.
  4. Runs optional `distill` -> DoE `screen` (asymmetric selection: `ADD`/`REPLACE` must prove positive gain `KEEP`/`KEEP_TARGETED`, never neutral `SAFE_TO_PRUNE`) -> `confirm` -> `record_epoch_outcome` -> offline zero-LLM `verify-promotion`.
  5. Never mutates live repository files; emits `campaign.yaml`, `round_summary.json`, `candidate.patch`, `verdict.json`, and updated `epoch_ledger.json` under `--out-dir` plus a bounded `<= 4 KB` JSON summary on stdout.

```bash
# Standalone screen-only distillation:
prism agent distill --campaign ./campaign.yaml --repo . --screen ./splits/screen.jsonl \
  --out ./audit_out/distilled_campaign.yaml --max-proposals 4 --max-proposal-tokens 120 --mock

# End-to-end continual sleep-time consolidation epoch:
prism agent consolidate \
  --campaign ./campaign.yaml \
  --repo . \
  --incoming ./incoming_epoch_01.jsonl \
  --epoch-ledger ./audit_out/epoch_ledger.json \
  --out-dir ./audit_out/epoch_01 \
  --base-ref HEAD \
  --alpha-policy fresh_only \
  --mock
```
