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
    assert sync_res["items_total"] == 5
    assert sorted(sync_res["deleted_keys"]) == [
        "instructions/global::aggressive_auto_export",
        "instructions/global::conversational_tone",
    ]
    deleted_names = sorted(k for _, k in duck_store.deletes)
    assert deleted_names == ["aggressive_auto_export", "conversational_tone"]
    # Persisted snapshot JSON has zero empty-string husks and matches store 1:1
    synced_doc = json.loads(sync_snap.read_text(encoding="utf-8"))
    synced_keys = {it["key"] for it in synced_doc["items"]}
    assert "aggressive_auto_export" not in synced_keys
    assert "conversational_tone" not in synced_keys
    assert len(synced_doc["items"]) == 5

    # Fail-closed check: omitting campaign_path/repo_root is rejected by default
    with pytest.raises(AgentHarnessError) as exc_no_camp:
        apply_verified_store_patch(
            sync_snap,
            out_dir / "verdict.json",
            patch_path=out_dir / "candidate.patch",
        )
    assert exc_no_camp.value.code == ErrorCode.INVALID_SCHEMA

    # Explicit allow_unverified_bundle=True opt-out succeeds on fresh standalone copy
    optout_snap = tmp_path / "prod_store_optout" / "langmem_store.json"
    optout_snap.parent.mkdir(parents=True, exist_ok=True)
    optout_snap.write_text((repo / snap_rel).read_text(encoding="utf-8"), encoding="utf-8")
    optout_res = apply_verified_store_patch(
        optout_snap,
        out_dir / "verdict.json",
        patch_path=out_dir / "candidate.patch",
        allow_unverified_bundle=True,
    )
    assert optout_res["verified"] is True
    assert optout_res["items_total"] == 5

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


def test_apply_verified_store_patch_rollback_and_multifile_exact_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify transactional store rollback on mid-sync or disk error, plus multi-file exact path matching."""
    from prompt_prism.agent import (
        HoldoutLease,
        VerdictV1,
        canonical_bundle_sha256,
        emit_unified_diff,
    )
    import hashlib

    store_a = {
        "schema_version": "1.0.0",
        "items": [
            {"namespace": ["ns"], "key": "keep_me", "value": {"content": "Keep this."}},
            {"namespace": ["ns"], "key": "drop_1", "value": {"content": "Bloat one."}},
            {"namespace": ["ns"], "key": "drop_2", "value": {"content": "Bloat two."}},
        ],
    }
    store_b = {
        "schema_version": "1.0.0",
        "items": [
            {"namespace": ["ns"], "key": "other", "value": {"content": "Other store."}},
            {"namespace": ["ns"], "key": "drop_b", "value": {"content": "Other bloat."}},
        ],
    }
    base_a = json.dumps(store_a, indent=2) + "\n"
    base_b = json.dumps(store_b, indent=2) + "\n"
    base_md = "# Notes\n\nOld note.\n"

    repo = tmp_path / "multi_repo"
    _git_init_and_commit(
        repo,
        {
            "dir_a/store.json": base_a,
            "dir_b/store.json": base_b,
            "INSTRUCTIONS.md": base_md,
        },
    )
    base_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    camp = CampaignSpecV1(
        campaign_id="multi_store_sync",
        artifact_paths=["dir_a/store.json", "dir_b/store.json", "INSTRUCTIONS.md"],
        surface_type=SurfaceType.LANGMEM_STORE_JSON,
        equivalence_margin=0.10,
        factors=[
            FactorSpec(
                factor_id="f_drop_1",
                surface_type=SurfaceType.LANGMEM_STORE_JSON,
                file_path="dir_a/store.json",
                verbatim_text="Bloat one.",
                operation=FactorOperation.PRUNE,
            ),
            FactorSpec(
                factor_id="f_drop_2",
                surface_type=SurfaceType.LANGMEM_STORE_JSON,
                file_path="dir_a/store.json",
                verbatim_text="Bloat two.",
                operation=FactorOperation.PRUNE,
            ),
            FactorSpec(
                factor_id="f_drop_b",
                surface_type=SurfaceType.LANGMEM_STORE_JSON,
                file_path="dir_b/store.json",
                verbatim_text="Other bloat.",
                operation=FactorOperation.PRUNE,
            ),
            FactorSpec(
                factor_id="f_md",
                surface_type=SurfaceType.INSTRUCTIONS_MD,
                file_path="INSTRUCTIONS.md",
                verbatim_text="Old note.\n",
                operation=FactorOperation.PRUNE,
            ),
        ],
    )
    mod_files = splice_campaign(
        camp, repo, {"f_drop_1": 0, "f_drop_2": 0, "f_drop_b": 0, "f_md": 0}
    )
    patch_text = emit_unified_diff(repo, mod_files)
    out_dir = tmp_path / "artifacts"
    out_dir.mkdir()
    camp_yaml = out_dir / "campaign.yaml"
    camp_yaml.write_text(
        yaml.safe_dump(camp.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    patch_path = out_dir / "candidate.patch"
    patch_path.write_text(patch_text, encoding="utf-8")
    cand_sha = canonical_bundle_sha256(mod_files)
    verdict = VerdictV1(
        campaign_id=camp.campaign_id,
        spec_sha256=camp.spec_sha256(),
        base_commit_sha=base_sha,
        base_bundle_sha256=canonical_bundle_sha256(
            {
                "dir_a/store.json": base_a,
                "dir_b/store.json": base_b,
                "INSTRUCTIONS.md": base_md,
            }
        ),
        candidate_bundle_sha256=cand_sha,
        candidate_patch_sha256=hashlib.sha256(patch_path.read_bytes()).hexdigest(),
        model_id=camp.model_id,
        returned_model_version="mock-v1",
        decoding_sha256=camp.decoding_sha256(),
        parser_hash=camp.scoring.policy_sha256(),
        evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        safety_passed=True,
        safety_regressions=0,
        promotable=True,
        failure_codes=[],
        holdout_lease=HoldoutLease(
            lease_id="lease_multi_01",
            holdout_partition_sha256="h" * 64,
            candidate_sha256=cand_sha,
            model_id=camp.model_id,
            decoding_sha256=camp.decoding_sha256(),
            slot_index=1,
            max_slots=1,
        ),
        selected_levels={"f_drop_1": 0, "f_drop_2": 0, "f_drop_b": 0, "f_md": 0},
        quality_delta=0.1,
        quality_ci95=(0.02, 0.18),
        noninferiority_p_value=0.001,
        noninferiority_lower_bound=0.01,
        noninferiority_passed=True,
        n_confirm_sessions=30,
        slices_evaluated=["default"],
        metadata={"artifact_paths": list(camp.artifact_paths)},
    )
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(verdict.model_dump_json(indent=2), encoding="utf-8")

    # 1. Ambiguous standalone basename across dir_a/store.json & dir_b/store.json -> SPAN_AMBIGUOUS
    ambig_snap = tmp_path / "external" / "store.json"
    ambig_snap.parent.mkdir(parents=True, exist_ok=True)
    ambig_snap.write_text(base_a, encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_amb:
        apply_verified_store_patch(
            ambig_snap,
            verdict_path,
            patch_path=patch_path,
            campaign_path=camp_yaml,
            repo_root=repo,
        )
    assert exc_amb.value.code == ErrorCode.SPAN_AMBIGUOUS

    # 2. Mid-sync store failure rolls back 1st delete AND preserves snapshot on disk
    class _FailingSecondDeleteStore(_InMemoryDuckStore):
        def __init__(self, initial: dict[tuple[tuple[str, ...], str], dict[str, Any]]) -> None:
            super().__init__(initial)
            self._del_calls = 0

        def delete(self, namespace: tuple[str, ...], key: str) -> None:
            self._del_calls += 1
            if self._del_calls == 2:
                raise RuntimeError("Simulated store outage on second delete")
            super().delete(namespace, key)

    initial_data = {
        (("ns",), "keep_me"): {"content": "Keep this."},
        (("ns",), "drop_1"): {"content": "Bloat one."},
        (("ns",), "drop_2"): {"content": "Bloat two."},
    }
    failing_store = _FailingSecondDeleteStore(initial_data)
    target_out = tmp_path / "synced_a.json"
    with pytest.raises(RuntimeError, match="Simulated store outage"):
        apply_verified_store_patch(
            repo / "dir_a/store.json",
            verdict_path,
            patch_path=patch_path,
            campaign_path=camp_yaml,
            repo_root=repo,
            store=failing_store,
            out_path=target_out,
        )
    # Rolled back: drop_1 restored in store, and target_out was never written
    assert failing_store._data == initial_data
    assert not target_out.exists()

    # 3. Exact repo-relative match on multi-file patch succeeds cleanly
    good_store = _InMemoryDuckStore(initial_data)
    res_ok = apply_verified_store_patch(
        repo / "dir_a/store.json",
        verdict_path,
        patch_path=patch_path,
        campaign_path=camp_yaml,
        repo_root=repo,
        store=good_store,
        out_path=target_out,
    )
    assert res_ok["items_total"] == 1
    assert sorted(res_ok["deleted_keys"]) == ["ns::drop_1", "ns::drop_2"]
    assert list(good_store._data.keys()) == [(("ns",), "keep_me")]
    assert [it["key"] for it in json.loads(target_out.read_text(encoding="utf-8"))["items"]] == [
        "keep_me"
    ]

    # 4. Disk write failure after store sync rolls back store
    import prompt_prism.agent.adapters.langgraph as lg_mod

    disk_fail_store = _InMemoryDuckStore(initial_data)
    monkeypatch.setattr(
        lg_mod,
        "atomic_write_text",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("Simulated disk full")),
    )
    with pytest.raises(OSError, match="Simulated disk full"):
        apply_verified_store_patch(
            repo / "dir_a/store.json",
            verdict_path,
            patch_path=patch_path,
            campaign_path=camp_yaml,
            repo_root=repo,
            store=disk_fail_store,
            out_path=tmp_path / "never_written.json",
        )
    assert disk_fail_store._data == initial_data


def test_langmem_build_payload_rejects_drifted_stale_store_header_and_no_mutation() -> None:
    base_text = json.dumps(
        {
            "items": [
                {"namespace": ["ns"], "key": "k1", "value": {"content": "Current rule."}}
            ]
        },
        indent=2,
    )
    mod_text = json.dumps(
        {
            "items": [
                {"namespace": ["ns"], "key": "k1", "value": {"content": "Updated rule."}}
            ]
        },
        indent=2,
    )
    adapter = LangMemSurfaceAdapter()
    orig_msgs = [
        {
            "role": "system",
            "content": "# LangMem Store (memory/store.json)\n[ns :: k1] DRIFTED OLD RULE.",
        },
        {"role": "user", "content": "Hello"},
    ]
    orig_copy = json.dumps(orig_msgs)
    with pytest.raises(AgentHarnessError) as exc_stale:
        adapter.build_payload("memory/store.json", mod_text, base_text, orig_msgs, None)
    assert exc_stale.value.code == ErrorCode.SPAN_NOT_FOUND
    assert json.dumps(orig_msgs) == orig_copy


def test_langgraph_langsmith_and_otel_preserve_parent_lineage_and_wrapper_compression(
    tmp_path: Path,
) -> None:
    # A. LangSmith run-tree: LLM -> tool wrapper -> chain wrapper -> child LLM,
    # plus sibling chain LLM without an ancestor LLM run.
    ls_runs = [
        {
            "id": "root_graph",
            "trace_id": "tr_ls_lin",
            "name": "LangGraph",
            "run_type": "chain",
            "start_time": "2026-12-28T10:00:00Z",
            "extra": {"metadata": {"thread_id": "th_ls_lin"}},
        },
        {
            "id": "run_llm_router",
            "parent_run_id": "root_graph",
            "trace_id": "tr_ls_lin",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T10:00:01Z",
            "extra": {"metadata": {"langgraph_node": "router_node"}},
            "inputs": {"messages": [{"role": "user", "content": "Inspect orders"}]},
            "outputs": {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_route_1",
                                "name": "route_ticket",
                                "args": {"queue": "analytics"},
                            }
                        ],
                    }
                ]
            },
        },
        {
            "id": "run_tool_wrap",
            "parent_run_id": "run_llm_router",
            "trace_id": "tr_ls_lin",
            "name": "route_ticket",
            "run_type": "tool",
            "start_time": "2026-12-28T10:00:02Z",
        },
        {
            "id": "run_chain_wrap",
            "parent_run_id": "run_tool_wrap",
            "trace_id": "tr_ls_lin",
            "name": "sql_node",
            "run_type": "chain",
            "start_time": "2026-12-28T10:00:03Z",
            "extra": {"metadata": {"langgraph_node": "sql_node"}},
        },
        {
            "id": "run_llm_sql",
            "parent_run_id": "run_chain_wrap",
            "trace_id": "tr_ls_lin",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T10:00:04Z",
            "inputs": {
                "messages": [
                    {"role": "user", "content": "Inspect orders"},
                    {
                        "role": "tool",
                        "tool_call_id": "tc_route_1",
                        "content": "routed",
                    },
                ]
            },
            "outputs": {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_sql_1",
                                "name": "describe_table",
                                "args": {"table": "analytics.orders"},
                            }
                        ],
                    }
                ]
            },
        },
        {
            "id": "run_chain_review",
            "parent_run_id": "root_graph",
            "trace_id": "tr_ls_lin",
            "name": "review_node",
            "run_type": "chain",
            "start_time": "2026-12-28T10:00:05Z",
            "extra": {"metadata": {"langgraph_node": "review_node"}},
        },
        {
            "id": "run_llm_review",
            "parent_run_id": "run_chain_review",
            "trace_id": "tr_ls_lin",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T10:00:06Z",
            "inputs": {"messages": [{"role": "user", "content": "Summarize result"}]},
            "outputs": {
                "messages": [{"role": "assistant", "content": "All checks passed."}]
            },
        },
    ]
    ls_path = tmp_path / "ls_lineage.jsonl"
    ls_path.write_text(
        "".join(json.dumps(r) + "\n" for r in ls_runs), encoding="utf-8"
    )

    ls_rep = import_langgraph_traces(ls_path, deduplicate=False)
    by_slice = {cp.slice_id: cp for cp in ls_rep.checkpoints}
    cp_router = by_slice["router_node"]
    cp_sql = by_slice["sql_node"]
    cp_review = by_slice["review_node"]

    assert cp_router.metadata["run_id"] == "run_llm_router"
    assert cp_router.metadata["parent_run_id"] == "root_graph"
    assert "parent_checkpoint_ids" not in cp_router.metadata
    assert cp_router.metadata["emitted_tool_call_ids"] == ["tc_route_1"]

    assert cp_sql.metadata["run_id"] == "run_llm_sql"
    assert cp_sql.metadata["parent_run_id"] == "run_chain_wrap"
    assert cp_sql.metadata["parent_checkpoint_ids"] == [cp_router.checkpoint_id]
    assert cp_sql.metadata["emitted_tool_call_ids"] == ["tc_sql_1"]

    assert cp_review.metadata["run_id"] == "run_llm_review"
    assert cp_review.metadata["parent_run_id"] == "run_chain_review"
    assert "parent_checkpoint_ids" not in cp_review.metadata
    assert "emitted_tool_call_ids" not in cp_review.metadata

    # B. LangGraph OTel (OpenInference + non-LLM wrapper span) preserves parent_span_id,
    # compressed parent_checkpoint_ids, and emitted_tool_call_ids.
    otel_spans = [
        {
            "trace_id": "tr_lg_otel_lin",
            "span_id": "sp_oi_router",
            "start_time_unix_nano": 1000,
            "attributes": {
                "langgraph.thread_id": "th_otel_lin",
                "langgraph_node": "router_node",
                "llm.input_messages.0.message.role": "user",
                "llm.input_messages.0.message.content": "Route analytics query",
                "llm.output_messages.0.message.role": "assistant",
                "llm.output_messages.0.message.tool_calls.0.tool_call.id": "oi_tc_1",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "route_ticket",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"queue": "analytics"}',
            },
        },
        {
            "trace_id": "tr_lg_otel_lin",
            "span_id": "sp_oi_wrap",
            "parent_span_id": "sp_oi_router",
            "start_time_unix_nano": 1500,
            "attributes": {"langgraph.thread_id": "th_otel_lin"},
        },
        {
            "trace_id": "tr_lg_otel_lin",
            "span_id": "sp_oi_sql",
            "parent_span_id": "sp_oi_wrap",
            "start_time_unix_nano": 2000,
            "attributes": {
                "langgraph.thread_id": "th_otel_lin",
                "langgraph_node": "sql_node",
                "llm.input_messages.0.message.role": "user",
                "llm.input_messages.0.message.content": "Describe orders table",
                "llm.output_messages.0.message.role": "assistant",
                "llm.output_messages.0.message.tool_calls.0.tool_call.id": "oi_tc_2",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "describe_table",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"table": "analytics.orders"}',
            },
        },
    ]
    otel_path = tmp_path / "lg_otel_lineage.jsonl"
    otel_path.write_text(
        "".join(json.dumps(s) + "\n" for s in otel_spans), encoding="utf-8"
    )

    otel_rep = import_langgraph_traces(otel_path, deduplicate=False)
    otel_by_slice = {cp.slice_id: cp for cp in otel_rep.checkpoints}
    otel_router = otel_by_slice["router_node"]
    otel_sql = otel_by_slice["sql_node"]

    assert otel_router.session_id == "th_otel_lin"
    assert "parent_span_id" not in otel_router.metadata
    assert "parent_checkpoint_ids" not in otel_router.metadata
    assert otel_router.metadata["emitted_tool_call_ids"] == ["oi_tc_1"]

    assert otel_sql.session_id == "th_otel_lin"
    assert otel_sql.metadata["parent_span_id"] == "sp_oi_wrap"
    assert otel_sql.metadata["parent_checkpoint_ids"] == [otel_router.checkpoint_id]
    assert otel_sql.metadata["emitted_tool_call_ids"] == ["oi_tc_2"]


def test_import_langgraph_otel_pretty_json_child_spans_span_attributes_and_text_turns(
    tmp_path: Path,
) -> None:
    """LangGraph OTel adapter reuses shared pretty-JSON, child_spans, span_attributes, and OpenInference helpers."""
    trace_dir = tmp_path / "lg_nested"
    trace_dir.mkdir()
    for idx in range(2):
        doc = {
            "trace_id": f"tr_lg_nested_{idx}",
            "spans": [
                {
                    "span_id": f"sp_graph_{idx}",
                    "span_name": "graph_root",
                    "timestamp": f"2025-03-19T20:0{idx}:00Z",
                    "span_attributes": {
                        "openinference.span.kind": "CHAIN",
                        "langgraph.thread_id": f"thread_nested_{idx}",
                    },
                    "child_spans": [
                        {
                            "span_id": f"sp_plan_node_{idx}",
                            "span_name": "planner_node",
                            "timestamp": f"2025-03-19T20:0{idx}:01Z",
                            "span_attributes": {
                                "openinference.span.kind": "CHAIN",
                                "langgraph_node": "planner_node",
                            },
                            "child_spans": [
                                {
                                    "span_id": f"sp_llm_plan_{idx}",
                                    "span_name": "LiteLLMModel.__call__",
                                    "timestamp": f"2025-03-19T20:0{idx}:02Z",
                                    "span_attributes": {
                                        "openinference.span.kind": "LLM",
                                        "llm.model_name": "gpt-4o-mini",
                                        "llm.input_messages.0.message.role": "user",
                                        "llm.input_messages.0.message.content": f"Plan query {idx}",
                                        "llm.output_messages.0.message.role": "assistant",
                                        "llm.output_messages.0.message.content": f"Draft plan {idx}",
                                    },
                                }
                            ],
                        },
                        {
                            "span_id": f"sp_sql_node_{idx}",
                            "span_name": "sql_node",
                            "timestamp": f"2025-03-19T20:0{idx}:03Z",
                            "span_attributes": {
                                "openinference.span.kind": "CHAIN",
                                "langgraph_node": "sql_node",
                            },
                            "child_spans": [
                                {
                                    "span_id": f"sp_llm_sql_{idx}",
                                    "span_name": "LiteLLMModel.__call__",
                                    "timestamp": f"2025-03-19T20:0{idx}:04Z",
                                    "span_attributes": {
                                        "openinference.span.kind": "LLM",
                                        "llm.input_messages.0.message.role": "user",
                                        "llm.input_messages.0.message.content": f"Inspect table t_{idx}",
                                        "llm.output_messages.0.message.role": "assistant",
                                        "llm.output_messages.0.message.tool_calls.0.tool_call.id": f"tc_lg_{idx}",
                                        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "describe_table",
                                        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"table": "orders"}',
                                    },
                                },
                                {
                                    "span_id": f"sp_tool_err_{idx}",
                                    "span_name": "DescribeTableTool",
                                    "timestamp": f"2025-03-19T20:0{idx}:05Z",
                                    "status_code": "Error",
                                    "status_message": "TableNotFoundError: orders",
                                    "span_attributes": {
                                        "openinference.span.kind": "TOOL",
                                        "tool.name": "describe_table",
                                        "tool.call.id": f"tc_lg_{idx}",
                                    },
                                },
                            ],
                        },
                    ],
                }
            ],
        }
        (trace_dir / f"trace_{idx}.json").write_text(
            json.dumps(doc, indent=2), encoding="utf-8"
        )

    adapter = LangGraphTraceAdapter()
    assert adapter.can_handle(trace_dir) is True

    splits_dir = tmp_path / "lg_splits"
    rep = adapter.import_traces(
        trace_dir,
        deduplicate=False,
        include_text_turns=True,
        out_dir=splits_dir,
    )
    assert rep.source_format == "langgraph_otel_genai"
    assert rep.sessions_imported == 2
    assert len(rep.checkpoints) == 4
    by_key = {(c.session_id, c.slice_id): c for c in rep.checkpoints}
    assert ("thread_nested_0", "planner_node") in by_key
    assert ("thread_nested_0", "sql_node") in by_key
    sql_cp = by_key[("thread_nested_0", "sql_node")]
    assert sql_cp.metadata["tool_span_errors"] == [
        "describe_table: TableNotFoundError: orders"
    ]
    assert sql_cp.metadata["node_name"] == "sql_node"
    assert sql_cp.metadata["langgraph_node"] == "sql_node"

    screen_cps = load_checkpoints_jsonl(splits_dir / "screen.jsonl")
    holdout_cps = load_checkpoints_jsonl(splits_dir / "holdout.jsonl")
    assert {c.session_id for c in screen_cps}.isdisjoint(
        {c.session_id for c in holdout_cps}
    )
    assert len(screen_cps) + len(holdout_cps) == 4
