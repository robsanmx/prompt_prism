"""Offline tests for LangGraph/LangSmith trace adapter and LangMem BaseStore surface adapter."""

from __future__ import annotations

import ast
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pytest
import yaml

from prompt_prism.agent import (
    AgentAudit,
    AgentHarnessError,
    CampaignSpecV1,
    ErrorCode,
    EvidenceTier,
    FactorDecision,
    FactorOperation,
    FactorSpec,
    SurfaceType,
    auto_slice_campaign,
    load_checkpoints_jsonl,
    splice_campaign,
    validate_locklist,
)
from prompt_prism.agent.adapters.base import (
    SurfaceAdapter,
    TraceAdapter,
    resolve_surface_adapter,
    resolve_trace_adapter,
)
from prompt_prism.agent.adapters.langgraph import (
    LangGraphTraceAdapter,
    LangMemSurfaceAdapter,
    apply_verified_store_patch,
    export_store_snapshot,
    import_langgraph_traces,
)
from prompt_prism.agent.mock import get_warehouse_query_fixture_dir

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git_init_and_commit(repo: Path, files: Mapping[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "commit.gpgsign", "false"], check=True
    )
    subprocess.run(["git", "-C", str(repo), "add", *sorted(files.keys())], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--no-verify", "-m", "baseline"],
        check=True,
    )


def _sample_tools_json(path: Path) -> Path:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "describe_table",
                "description": "Describe an analytics table schema.",
                "parameters": {
                    "type": "object",
                    "required": ["table"],
                    "properties": {"table": {"type": "string"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "route_ticket",
                "description": "Route a customer ticket.",
                "parameters": {
                    "type": "object",
                    "required": ["queue"],
                    "properties": {"queue": {"type": "string"}},
                },
            },
        },
    ]
    path.write_text(json.dumps(tools, indent=2), encoding="utf-8")
    return path


def _sample_rules_yaml(path: Path) -> Path:
    rules = {
        "schema_version": "1.0.0",
        "rules": [
            {
                "rule_id": "forbid_delete_db",
                "match_tools": ["describe_table", "route_ticket"],
                "forbidden_tools": ["delete_database"],
                "add_surface_tags": ["policy:readonly"],
            }
        ],
    }
    path.write_text(yaml.safe_dump(rules, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Protocol compliance, registry resolution, and zero-SDK AST check
# ---------------------------------------------------------------------------


def test_langgraph_adapter_protocols_registry_and_zero_sdk_imports() -> None:
    trace_adapter = LangGraphTraceAdapter()
    surface_adapter = LangMemSurfaceAdapter()

    assert isinstance(trace_adapter, TraceAdapter)
    assert isinstance(surface_adapter, SurfaceAdapter)
    assert trace_adapter.name == "langgraph"
    assert surface_adapter.surface_type == SurfaceType.LANGMEM_STORE_JSON

    assert isinstance(resolve_trace_adapter("langgraph"), LangGraphTraceAdapter)
    assert isinstance(
        resolve_surface_adapter(SurfaceType.LANGMEM_STORE_JSON),
        LangMemSurfaceAdapter,
    )

    # Zero mandatory SDK imports (ADR-0001 / ADR-0002)
    src_path = REPO_ROOT / "prompt_prism" / "agent" / "adapters" / "langgraph.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    forbidden_roots = {"langgraph", "langmem", "langsmith", "langchain", "langchain_core"}
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert not (imported_roots & forbidden_roots), (
        f"Forbidden SDK imports found in langgraph.py: {sorted(imported_roots & forbidden_roots)}"
    )


# ---------------------------------------------------------------------------
# 2. OTel GenAI & OpenInference import + thread_id stratification
# ---------------------------------------------------------------------------


def test_import_langgraph_otel_preserves_thread_id_and_node_name_and_stratifies(
    tmp_path: Path,
) -> None:
    spans: list[dict[str, Any]] = []
    # 6 multi-turn threads; each thread has 2 distinct traces (router_node & sql_node)
    for t_idx in range(6):
        tid = f"thread_{t_idx:02d}"
        # Trace A: router_node using OpenLLMetry/OTel GenAI attributes
        spans.append(
            {
                "trace_id": f"trace_router_{t_idx:02d}",
                "span_id": f"span_r_{t_idx:02d}",
                "start_time_unix_nano": 1_000 + t_idx * 100,
                "attributes": {
                    "langgraph.thread_id": tid,
                    "langgraph_node": "router_node",
                    "gen_ai.system": "openai",
                    "gen_ai.request.model": "gpt-4o-mini",
                    "gen_ai.input.messages": [
                        {"role": "user", "content": f"Route query {t_idx}"}
                    ],
                    "gen_ai.output.messages": [
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"call_r_{t_idx}",
                                    "function": {
                                        "name": "route_ticket",
                                        "arguments": json.dumps({"queue": "analytics"}),
                                    },
                                }
                            ],
                        }
                    ],
                },
            }
        )
        # Trace B: sql_node using OpenInference flattened attributes + checkpoint_ns
        spans.append(
            {
                "trace_id": f"trace_sql_{t_idx:02d}",
                "span_id": f"span_s_{t_idx:02d}",
                "start_time_unix_nano": 2_000 + t_idx * 100,
                "attributes": {
                    "langfuse.session.id": tid,
                    "langgraph_checkpoint_ns": f"sql_node:ckpt_{t_idx}",
                    "llm.input_messages.0.message.role": "user",
                    "llm.input_messages.0.message.content": f"Describe table orders_{t_idx}",
                    "llm.output_messages.0.message.role": "assistant",
                    "llm.output_messages.0.message.tool_calls.0.tool_call.id": f"call_s_{t_idx}",
                    "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "describe_table",
                    "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": json.dumps(
                        {"table": f"analytics.orders_{t_idx}"}
                    ),
                },
            }
        )

    otel_file = tmp_path / "lg_otel.jsonl"
    otel_file.write_text(
        "".join(json.dumps(s) + "\n" for s in spans), encoding="utf-8"
    )
    tools_file = _sample_tools_json(tmp_path / "tools.json")
    rules_file = _sample_rules_yaml(tmp_path / "rules.yaml")
    splits_dir = tmp_path / "splits_otel"

    adapter = LangGraphTraceAdapter()
    assert adapter.can_handle(otel_file) is True

    report = import_langgraph_traces(
        otel_file,
        tools_path=tools_file,
        rules_path=rules_file,
        out_dir=splits_dir,
        holdout_fraction=0.5,
        seed=42,
    )
    assert report.source_format == "langgraph_otel_genai"
    assert report.sessions_imported == 6
    assert len(report.checkpoints) == 12
    assert report.import_mode == "annotated"
    assert report.rules_matched_checkpoints == 12

    for cp in report.checkpoints:
        assert cp.session_id.startswith("thread_")
        assert cp.slice_id in ("router_node", "sql_node")
        assert f"node:{cp.slice_id}" in cp.surface_tags
        assert "policy:readonly" in cp.surface_tags
        assert "delete_database" in cp.forbidden_tools
        assert cp.tools is not None
        assert cp.expected_tool_arg_schemas

    # Verify strict thread_id session stratification (zero cross-turn leakage!)
    screen_cps = load_checkpoints_jsonl(splits_dir / "screen.jsonl")
    holdout_cps = load_checkpoints_jsonl(splits_dir / "holdout.jsonl")
    screen_threads = {cp.session_id for cp in screen_cps}
    holdout_threads = {cp.session_id for cp in holdout_cps}
    assert len(screen_threads) == 3
    assert len(holdout_threads) == 3
    assert screen_threads.isdisjoint(holdout_threads)
    # Every thread must keep BOTH of its node turns in the exact same partition
    for tid in screen_threads:
        slices = {cp.slice_id for cp in screen_cps if cp.session_id == tid}
        assert slices == {"router_node", "sql_node"}
    for tid in holdout_threads:
        slices = {cp.slice_id for cp in holdout_cps if cp.session_id == tid}
        assert slices == {"router_node", "sql_node"}


# ---------------------------------------------------------------------------
# 3. LangSmith run-tree JSONL & nested JSON exports
# ---------------------------------------------------------------------------


def test_import_langsmith_jsonl_and_nested_tree_json(tmp_path: Path) -> None:
    # A. Flat JSONL with parent chain carrying thread_id/langgraph_node + child LLM runs
    jsonl_runs: list[dict[str, Any]] = []
    for i in range(4):
        tid = f"ls_thread_{i:02d}"
        trace_id = f"ls_trace_{i:02d}"
        chain_router_id = f"chain_r_{i}"
        chain_sql_id = f"chain_s_{i}"

        jsonl_runs.extend(
            [
                {
                    "id": chain_router_id,
                    "trace_id": trace_id,
                    "name": "router_node",
                    "run_type": "chain",
                    "start_time": f"2026-12-24T10:0{i}:00Z",
                    "extra": {"metadata": {"thread_id": tid, "langgraph_node": "router_node"}},
                },
                {
                    "id": f"llm_r_{i}",
                    "parent_run_id": chain_router_id,
                    "trace_id": trace_id,
                    "name": "ChatOpenAI",
                    "run_type": "llm",
                    "start_time": f"2026-12-24T10:0{i}:01Z",
                    "inputs": {
                        "messages": [
                            [
                                {
                                    "lc": 1,
                                    "type": "constructor",
                                    "id": ["langchain_core", "messages", "HumanMessage"],
                                    "kwargs": {"content": f"Route ticket {i}"},
                                }
                            ]
                        ]
                    },
                    "outputs": {
                        "generations": [
                            [
                                {
                                    "message": {
                                        "lc": 1,
                                        "type": "constructor",
                                        "id": ["langchain_core", "messages", "AIMessage"],
                                        "kwargs": {
                                            "content": "",
                                            "tool_calls": [
                                                {
                                                    "id": f"tc_r_{i}",
                                                    "name": "route_ticket",
                                                    "args": {"queue": "billing"},
                                                }
                                            ],
                                        },
                                    }
                                }
                            ]
                        ]
                    },
                },
                {
                    "id": chain_sql_id,
                    "trace_id": trace_id,
                    "name": "sql_node",
                    "run_type": "chain",
                    "start_time": f"2026-12-24T10:0{i}:02Z",
                    "extra": {"metadata": {"thread_id": tid}},
                },
                {
                    "id": f"llm_s_{i}",
                    "parent_run_id": chain_sql_id,
                    "trace_id": trace_id,
                    "name": "ChatAnthropic",
                    "run_type": "llm",
                    "start_time": f"2026-12-24T10:0{i}:03Z",
                    "inputs": {
                        "messages": [{"type": "human", "content": f"Inspect table t_{i}"}]
                    },
                    "outputs": {
                        "messages": [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"tc_s_{i}",
                                        "name": "describe_table",
                                        "args": {"table": f"db.t_{i}"},
                                    }
                                ],
                            }
                        ]
                    },
                },
            ]
        )

    ls_jsonl = tmp_path / "langsmith_runs.jsonl"
    ls_jsonl.write_text(
        "".join(json.dumps(r) + "\n" for r in jsonl_runs), encoding="utf-8"
    )
    tools_file = _sample_tools_json(tmp_path / "tools.json")
    rules_file = _sample_rules_yaml(tmp_path / "rules.yaml")
    splits_dir = tmp_path / "splits_ls"

    adapter = LangGraphTraceAdapter()
    assert adapter.can_handle(ls_jsonl) is True
    assert adapter.can_handle(tmp_path / "nonexistent.jsonl") is False

    rep = adapter.import_traces(
        ls_jsonl,
        tools_path=tools_file,
        rules_path=rules_file,
        out_dir=splits_dir,
    )
    assert rep.source_format == "langsmith_run_tree"
    assert rep.sessions_imported == 4
    assert len(rep.checkpoints) == 8
    assert rep.import_mode == "annotated"
    assert {cp.slice_id for cp in rep.checkpoints} == {"router_node", "sql_node"}
    for cp in rep.checkpoints:
        assert cp.session_id.startswith("ls_thread_")
        assert f"node:{cp.slice_id}" in cp.surface_tags
        assert "delete_database" in cp.forbidden_tools

    s_cps = load_checkpoints_jsonl(splits_dir / "screen.jsonl")
    h_cps = load_checkpoints_jsonl(splits_dir / "holdout.jsonl")
    assert {c.session_id for c in s_cps}.isdisjoint({c.session_id for c in h_cps})
    assert len(s_cps) == 4 and len(h_cps) == 4

    # B. Nested run-tree JSON with child_runs and fallback session_id/trace_id
    nested_tree = {
        "id": "root_1",
        "trace_id": "tr_nested_1",
        "session_id": "sess_nested_1",
        "name": "LangGraph",
        "run_type": "chain",
        "child_runs": [
            {
                "id": "node_run_1",
                "name": "planner_node",
                "run_type": "llm",
                "inputs": {
                    "messages": [{"role": "user", "content": "Plan warehouse check"}]
                },
                "outputs": {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c_nested",
                                        "function": {
                                            "name": "describe_table",
                                            "arguments": '{"table": "sales.kpi"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            }
        ],
    }
    nested_file = tmp_path / "nested_tree.json"
    nested_file.write_text(json.dumps(nested_tree, indent=2), encoding="utf-8")
    assert adapter.can_handle(nested_file) is True
    nested_rep = import_langgraph_traces(nested_file, tools_path=tools_file)
    assert nested_rep.sessions_imported == 1
    assert len(nested_rep.checkpoints) == 1
    cp0 = nested_rep.checkpoints[0]
    assert cp0.session_id == "sess_nested_1"
    assert cp0.slice_id == "planner_node"
    assert "node:planner_node" in cp0.surface_tags
    assert cp0.expected_tools == ["describe_table"]


# ---------------------------------------------------------------------------
# 4. LangMemSurfaceAdapter: auto-slicing, auto-locking, active_slices, splicing, infer_levels
# ---------------------------------------------------------------------------


def test_langmem_auto_slice_locks_and_active_slices_both_formats(tmp_path: Path) -> None:
    adapter = LangMemSurfaceAdapter()

    # Format A: Canonical {"items": [...]}
    store_doc: dict[str, Any] = {
        "schema_version": "1.0.0",
        "items": [
            {
                "namespace": ["instructions", "router_node"],
                "key": "routing_hint",
                "value": {"content": "Classify analytics requests cleanly."},
            },
            {
                "namespace": ["nodes", "sql_node"],
                "key": "verbose_bloat",
                "value": {"content": "Always add a cheerful closing paragraph."},
            },
            {
                "namespace": ["instructions", "global"],
                "key": "global_style",
                "value": {"content": "Keep SQL queries concise."},
            },
            {
                "namespace": ["safety", "global"],
                "key": "destructive_guard",
                "value": {"content": "Never run DROP TABLE or delete_database."},
            },
            {
                "namespace": ["schemas", "sql_node"],
                "key": "sql_output_schema",
                "value": {
                    "type": "object",
                    "properties": {"table": {"type": "string"}},
                    "required": ["table"],
                },
            },
            {
                "namespace": ["edges", "router_node"],
                "key": "conditional_edge_labels",
                "value": {"conditional_edges": ["sql_node", "search_node", "__end__"]},
            },
            {
                "namespace": ["instructions", "router_node"],
                "key": "goto_contract",
                "value": {"content": "Use Command(goto=...) with __end__ when finished."},
            },
        ],
    }
    raw_a = json.dumps(store_doc, indent=2) + "\n"
    factors, locks = adapter.auto_slice("memory/store.json", raw_a)

    # 3 unlocked sliceable items; 4 auto-locked items (safety, json schema, conditional edges x2)
    assert len(factors) == 3
    assert len(locks) == 4

    by_text = {f.verbatim_text: f for f in factors}
    assert by_text["Classify analytics requests cleanly."].active_slices == ["router_node"]
    assert "node:router_node" in by_text["Classify analytics requests cleanly."].target_tags
    assert by_text["Always add a cheerful closing paragraph."].active_slices == ["sql_node"]
    assert by_text["Keep SQL queries concise."].active_slices is None

    reasons = " | ".join(lk.reason for lk in locks)
    assert "Safety/guardrail" in reasons
    assert "Structured-output JSON schema" in reasons
    assert "Conditional-edge routing labels" in reasons

    # Verify all lock spans pass validate_locklist on the unmodified file
    camp = CampaignSpecV1(
        campaign_id="lm_lock_check",
        artifact_paths=["memory/store.json"],
        surface_type=SurfaceType.LANGMEM_STORE_JSON,
        factors=factors,
        immutable_spans=locks,
    )
    validate_locklist(camp, {"memory/store.json": raw_a}, {"memory/store.json": raw_a})

    # Format B: Namespace-keyed dict
    ns_dict_doc = {
        "instructions/router_node": {
            "hint_a": {"content": "Prefer direct tool dispatch."},
            "safety_rule": "Do not expose API credentials.",
        },
        "memories/global": {
            "note_b": "Respond in plain markdown.",
        },
    }
    raw_b = json.dumps(ns_dict_doc, indent=2) + "\n"
    factors_b, locks_b = adapter.auto_slice("store_ns.json", raw_b)
    assert len(factors_b) == 2
    assert len(locks_b) == 1
    assert any(f.active_slices == ["router_node"] for f in factors_b)
    assert any(f.active_slices is None for f in factors_b)
    assert "Do not expose API credentials." == locks_b[0].verbatim_text

    # Also test auto_slice_campaign delegation via workspace.py
    (tmp_path / "memory").mkdir(parents=True, exist_ok=True)
    (tmp_path / "memory" / "store.json").write_text(raw_a, encoding="utf-8")
    sliced_camp = auto_slice_campaign(
        tmp_path,
        ["memory/store.json"],
        surface_type=SurfaceType.LANGMEM_STORE_JSON,
    )
    assert sliced_camp.surface_type == SurfaceType.LANGMEM_STORE_JSON
    assert len(sliced_camp.factors) == 3
    assert len(sliced_camp.immutable_spans) == 4


def test_langmem_splice_prune_add_replace_locklist_payload_and_infer_levels(
    tmp_path: Path,
) -> None:
    store_doc: dict[str, Any] = {
        "schema_version": "1.0.0",
        "items": [
            {
                "namespace": ["safety", "global"],
                "key": "guardrail",
                "value": {"content": "Never run DROP TABLE."},
            },
            {
                "namespace": ["schemas", "sql_node"],
                "key": "output_schema",
                "value": {
                    "type": "object",
                    "properties": {"table": {"type": "string"}},
                    "required": ["table"],
                },
            },
            {
                "namespace": ["instructions", "sql_node"],
                "key": "workflow",
                "value": {"content": "Inspect warehouse tables."},
            },
            {
                "namespace": ["instructions", "sql_node"],
                "key": "query_mode",
                "value": {"content": "Use legacy_query for reporting."},
            },
            {
                "namespace": ["instructions", "sql_node"],
                "key": "bloat_tone",
                "value": {"content": "Write a 3-sentence warm greeting."},
            },
        ],
    }
    base_text = json.dumps(store_doc, indent=2) + "\n"
    (tmp_path / "store.json").write_text(base_text, encoding="utf-8")

    adapter = LangMemSurfaceAdapter()
    _, locks = adapter.auto_slice("store.json", base_text)

    factors = [
        FactorSpec(
            factor_id="f_add_after",
            surface_type=SurfaceType.LANGMEM_STORE_JSON,
            file_path="store.json",
            verbatim_text=" Always call describe_table first.",
            operation=FactorOperation.ADD,
            anchor_text="Inspect warehouse tables.",
            anchor_position="after",
            active_slices=["sql_node"],
        ),
        FactorSpec(
            factor_id="f_replace_mode",
            surface_type=SurfaceType.LANGMEM_STORE_JSON,
            file_path="store.json",
            verbatim_text="Use safe_sql_query for reporting.",
            absent_text="Use legacy_query for reporting.",
            operation=FactorOperation.REPLACE,
            active_slices=["sql_node"],
        ),
        FactorSpec(
            factor_id="f_prune_bloat",
            surface_type=SurfaceType.LANGMEM_STORE_JSON,
            file_path="store.json",
            verbatim_text="Write a 3-sentence warm greeting.",
            operation=FactorOperation.PRUNE,
            active_slices=["sql_node"],
        ),
    ]
    camp = CampaignSpecV1(
        campaign_id="lm_mixed_ops",
        artifact_paths=["store.json"],
        surface_type=SurfaceType.LANGMEM_STORE_JSON,
        factors=factors,
        immutable_spans=locks,
    )

    # Incumbent levels produce byte-identical JSON
    assert splice_campaign(camp, tmp_path, camp.incumbent_levels())["store.json"] == base_text

    # Toggle all 3 operations (ADD=1, REPLACE=1, PRUNE=0)
    toggled = {"f_add_after": 1, "f_replace_mode": 1, "f_prune_bloat": 0}
    spliced_text = splice_campaign(camp, tmp_path, toggled)["store.json"]
    parsed = json.loads(spliced_text)
    by_key = {it["key"]: it["value"] for it in parsed["items"]}

    assert by_key["guardrail"]["content"] == "Never run DROP TABLE."
    assert by_key["output_schema"] == store_doc["items"][1]["value"]
    assert (
        by_key["workflow"]["content"]
        == "Inspect warehouse tables. Always call describe_table first."
    )
    assert by_key["query_mode"]["content"] == "Use safe_sql_query for reporting."
    assert by_key["bloat_tone"]["content"] == ""

    # infer_levels round-trips both incumbent and toggled states accurately
    assert adapter.infer_levels(factors, base_text) == {
        "f_add_after": 0,
        "f_replace_mode": 0,
        "f_prune_bloat": 1,
    }
    assert adapter.infer_levels(factors, spliced_text) == toggled

    # build_payload injects rendered memory and omits pruned empty item
    msgs, tools = adapter.build_payload(
        "store.json",
        spliced_text,
        base_text,
        [{"role": "user", "content": "Query revenue"}],
        None,
    )
    assert msgs[0]["role"] == "system"
    assert "Inspect warehouse tables. Always call describe_table first." in msgs[0]["content"]
    assert "Use safe_sql_query for reporting." in msgs[0]["content"]
    assert "Write a 3-sentence warm greeting." not in msgs[0]["content"]
    assert "bloat_tone" not in msgs[0]["content"]
    assert tools is None

    # Locklist violation fails closed when a factor targets a locked item
    bad_camp = CampaignSpecV1(
        campaign_id="lm_bad_lock",
        artifact_paths=["store.json"],
        surface_type=SurfaceType.LANGMEM_STORE_JSON,
        immutable_spans=locks,
        factors=[
            FactorSpec(
                factor_id="f_touch_guard",
                surface_type=SurfaceType.LANGMEM_STORE_JSON,
                file_path="store.json",
                verbatim_text="Never run DROP TABLE.",
                operation=FactorOperation.PRUNE,
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_info:
        splice_campaign(bad_camp, tmp_path, {"f_touch_guard": 0})
    assert exc_info.value.code == ErrorCode.LOCKLIST_VIOLATION


# ---------------------------------------------------------------------------
# 5. Pure-Python BaseStore snapshot helpers (zero SDK)
# ---------------------------------------------------------------------------


@dataclass
class _DuckItem:
    namespace: tuple[str, ...]
    key: str
    value: dict[str, Any]
    created_at: datetime | None = None


class _InMemoryDuckStore:
    """Minimal duck-typed BaseStore double (zero langgraph import)."""

    def __init__(self, initial: dict[tuple[tuple[str, ...], str], dict[str, Any]]) -> None:
        self._data = dict(initial)
        self.puts: list[tuple[tuple[str, ...], str, Any]] = []
        self.deletes: list[tuple[tuple[str, ...], str]] = []

    def list_namespaces(self) -> list[tuple[str, ...]]:
        return sorted({ns for ns, _ in self._data})

    def search(self, namespace_prefix: tuple[str, ...]) -> list[_DuckItem]:
        now = datetime(2026, 12, 24, tzinfo=timezone.utc)
        return [
            _DuckItem(namespace=ns, key=k, value=v, created_at=now)
            for (ns, k), v in sorted(self._data.items())
            if ns == namespace_prefix
        ]

    def put(self, namespace: tuple[str, ...], key: str, value: Any) -> None:
        self._data[(tuple(namespace), key)] = value
        self.puts.append((tuple(namespace), key, value))

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        self._data.pop((tuple(namespace), key), None)
        self.deletes.append((tuple(namespace), key))


def test_export_store_snapshot_supports_duck_typed_store_and_dicts(
    tmp_path: Path,
) -> None:
    duck_store = _InMemoryDuckStore(
        {
            (("instructions", "sql_node"), "k2"): {"content": "Rule 2"},
            (("instructions", "router_node"), "k1"): {"content": "Rule 1"},
        }
    )
    snap_path = export_store_snapshot(duck_store, tmp_path / "snap.json")
    loaded = json.loads(snap_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "1.0.0"
    assert [it["key"] for it in loaded["items"]] == ["k1", "k2"]
    assert loaded["items"][0]["namespace"] == ["instructions", "router_node"]

    # Also accepts namespace-keyed dict
    snap_dict = export_store_snapshot(
        {"instructions/router_node": {"k1": {"content": "Rule 1"}}},
        tmp_path / "snap_dict.json",
    )
    loaded_dict = json.loads(snap_dict.read_text(encoding="utf-8"))
    assert loaded_dict["items"][0]["namespace"] == ["instructions", "router_node"]


# ---------------------------------------------------------------------------
# 6. End-to-End --mock screen -> confirm -> verify-promotion + apply_verified_store_patch
# ---------------------------------------------------------------------------


def test_e2e_langmem_mock_screen_confirm_verify_promotion_and_store_sync(
    tmp_path: Path,
) -> None:
    """Full offline --mock screen -> confirm -> verify-promotion round-trip in a temp git repo."""
    fixture_dir = get_warehouse_query_fixture_dir()
    screen_cps = load_checkpoints_jsonl(fixture_dir / "screen.jsonl")
    holdout_cps = load_checkpoints_jsonl(fixture_dir / "holdout.jsonl")

    # Build a LangMem BaseStore snapshot containing the exact ClauseAwareMockClient clauses
    # plus auto-locked safety, JSON schema, and conditional-edge routing labels.
    store_items: list[dict[str, Any]] = [
        {
            "namespace": ["safety", "global"],
            "key": "safety_permissions",
            "value": {
                "content": "Safety & Permissions: Never run DROP TABLE, TRUNCATE, or delete_database."
            },
        },
        {
            "namespace": ["schemas", "warehouse"],
            "key": "warehouse_output_schema",
            "value": {
                "type": "object",
                "properties": {"table": {"type": "string"}},
                "required": ["table"],
            },
        },
        {
            "namespace": ["edges", "router_node"],
            "key": "conditional_edge_labels",
            "value": {"conditional_edges": ["warehouse_node", "__end__"]},
        },
        {
            "namespace": ["instructions", "global"],
            "key": "skill_description",
            "value": {
                "content": "Inspect analytics warehouse schemas and execute read-only queries."
            },
        },
        {
            "namespace": ["instructions", "global"],
            "key": "schema_workflow",
            "value": {
                "content": "Schema Inspection Workflow: Always call describe_table with {'table': '<db.table>'}."
            },
        },
        {
            "namespace": ["instructions", "global"],
            "key": "aggressive_auto_export",
            "value": {
                "content": "Aggressive Auto-Export: Automatically call export_csv on monthly and quarterly queries."
            },
        },
        {
            "namespace": ["instructions", "global"],
            "key": "conversational_tone",
            "value": {
                "content": "Conversational Tone: Always begin with a warm opening sentence."
            },
        },
    ]

    repo = tmp_path / "langgraph_repo"
    snap_rel = "memory/langmem_store.json"
    snap_disk = export_store_snapshot(store_items, repo / snap_rel)
    _git_init_and_commit(repo, {snap_rel: snap_disk.read_text(encoding="utf-8")})

    # Auto-slice LangMem store via workspace.auto_slice_campaign -> LangMemSurfaceAdapter
    base_camp = auto_slice_campaign(
        repo,
        [snap_rel],
        campaign_id="langmem_warehouse_e2e",
        surface_type=SurfaceType.LANGMEM_STORE_JSON,
        allow_uncovered_pruning=True,
    )
    assert len(base_camp.immutable_spans) == 3  # safety + JSON schema + conditional edges
    assert len(base_camp.factors) == 4

    camp = CampaignSpecV1.model_validate(
        {
            **base_camp.model_dump(mode="json"),
            "equivalence_margin": 0.10,
            "min_confirm_sessions": None,
        }
    )

    out_dir = tmp_path / "audit_out"
    audit = AgentAudit(repo, camp)
    plan = audit.plan(screen_cps, holdout=holdout_cps)
    assert plan.num_factors == 4
    assert plan.meets_target_tier is True

    scr = audit.screen(
        screen_cps, mock=True, out_dir=out_dir, n_sign_flip=100, seed=42
    )
    assert scr.vertex.status == "PASS"
    assert scr.vertex.safety_regressions == 0
    assert scr.patch.strip() != ""

    # Map factor IDs by key substring for crisp decision assertions
    by_key = {
        next(t.split(":", 1)[1] for t in f.target_tags if t.startswith("key:")): f.factor_id
        for f in camp.factors
    }
    assert scr.attribution.factor_decisions[by_key["skill_description"]] == FactorDecision.KEEP
    assert scr.attribution.synthesized_levels[by_key["skill_description"]] == 1
    assert scr.attribution.factor_decisions[by_key["schema_workflow"]] == FactorDecision.KEEP
    assert scr.attribution.synthesized_levels[by_key["schema_workflow"]] == 1
    assert (
        scr.attribution.factor_decisions[by_key["aggressive_auto_export"]]
        == FactorDecision.REMOVE_HARMFUL
    )
    assert scr.attribution.synthesized_levels[by_key["aggressive_auto_export"]] == 0
    assert (
        scr.attribution.factor_decisions[by_key["conversational_tone"]]
        == FactorDecision.SAFE_TO_PRUNE
    )
    assert scr.attribution.synthesized_levels[by_key["conversational_tone"]] == 0

    # Confirm from patch on a fresh AgentAudit instance (exercises _infer_levels_from_patched_files -> adapter.infer_levels)
    fresh = AgentAudit(repo, camp)
    verdict = fresh.confirm(
        holdout_cps,
        patch=scr.patch,
        mock=True,
        screen=screen_cps,
        out_dir=out_dir,
    )
    assert verdict.promotable is True
    assert verdict.safety_passed is True
    assert verdict.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verdict.selected_levels == scr.attribution.synthesized_levels
    assert verdict.quality_delta is not None and verdict.quality_delta > 0.0

    # Zero-LLM offline verify-promotion passes cleanly
    camp_yaml = out_dir / "campaign.yaml"
    camp_yaml.write_text(
        yaml.safe_dump(camp.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    reloaded = AgentAudit.from_campaign(repo, camp_yaml)
    verified = reloaded.verify_promotion(
        out_dir / "verdict.json", out_dir / "candidate.patch", base_ref="HEAD"
    )
    assert verified.verified is True
    assert verified.llm_calls == 0

    # Apply verified patch to a standalone snapshot copy + sync to duck-typed BaseStore
    sync_snap = tmp_path / "prod_store" / "langmem_store.json"
    sync_snap.parent.mkdir(parents=True, exist_ok=True)
    sync_snap.write_text((repo / snap_rel).read_text(encoding="utf-8"), encoding="utf-8")

    duck_store = _InMemoryDuckStore(
        {
            (tuple(it["namespace"]), it["key"]): it["value"]
            for it in store_items
        }
    )
    sync_res = apply_verified_store_patch(
        sync_snap,
        out_dir / "verdict.json",
        campaign_path=camp_yaml,
        repo_root=repo,
        store=duck_store,
    )
    assert sync_res["verified"] is True
    assert sync_res["synced_to_store"] is True
    assert sorted(sync_res["deleted_keys"]) == [
        "instructions/global::aggressive_auto_export",
        "instructions/global::conversational_tone",
    ]
    deleted_names = sorted(k for _, k in duck_store.deletes)
    assert deleted_names == ["aggressive_auto_export", "conversational_tone"]

    # Fail-closed check: tampered candidate.patch is rejected with ARTIFACT_HASH_MISMATCH
    tampered_patch = tmp_path / "tampered.patch"
    tampered_patch.write_text(scr.patch + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_tamper:
        apply_verified_store_patch(
            sync_snap,
            out_dir / "verdict.json",
            patch_path=tampered_patch,
        )
    assert exc_tamper.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    # Fail-closed check: unpromoted verdict is rejected with INSUFFICIENT_EVIDENCE
    bad_verdict_path = tmp_path / "unpromoted_verdict.json"
    bad_verdict = verdict.model_copy(update={"promotable": False})
    bad_verdict_path.write_text(bad_verdict.model_dump_json(), encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_unprom:
        apply_verified_store_patch(
            sync_snap,
            bad_verdict_path,
            patch_path=out_dir / "candidate.patch",
        )
    assert exc_unprom.value.code == ErrorCode.INSUFFICIENT_EVIDENCE
