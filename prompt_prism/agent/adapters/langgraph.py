"""Zero-SDK LangGraph / LangSmith trace adapter and LangMem BaseStore surface adapter.

Follows ADR-0001 (strict Layer 3 DAG, zero mandatory framework SDK dependencies)
and ADR-0002 Section 2.3 (``thread_id`` -> ``session_id``, ``node_name`` ->
``slice_id`` / ``active_slices``, and ``SurfaceType.LANGMEM_STORE_JSON`` gating).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

from ...core.fs import atomic_write_text
from .._audit_verify import (
    _apply_patch_in_temp_dir,
    _infer_factor_level_in_text,
    load_campaign_yaml,
    verify_promotion_artifacts,
)
from ..errors import AgentHarnessError, ErrorCode
from ..importers import (
    ImportReport,
    _build_import_metadata,
    _decode_otlp_attrs,
    _dedupe,
    _detect_skill,
    _extract_tool_param_schemas,
    _iter_otel_spans,
    _maybe_parse_json,
    _read_ndjson,
    _resolve_attached_tools,
    _resolve_rubric_rules,
    _text,
    _try_normalize_inline_tools,
    import_otel_genai,
    split_screen_holdout,
)
from ..models import (
    CheckpointRecordV1,
    EvidenceTier,
    FactorOperation,
    FactorSpec,
    ImmutableSpan,
    SurfaceType,
    VerdictV1,
)
from ..rubric_rules import RubricRuleSet, apply_rubric_rules
from ..workspace import (
    _SAFETY_CLAUSE_RE,
    _SAFETY_HEADING_RE,
    _TextEdit,
    _apply_edits,
    _check_unique_and_unlocked,
    _compile_extra_lock_patterns,
    _est_tokens,
    _factor_search_needle,
    _find_ranges,
    _matches_extra,
    _resolve_factor_edit,
    _slugify,
)

# ---------------------------------------------------------------------------
# Constants & Patterns
# ---------------------------------------------------------------------------

_THREAD_ID_ATTR_KEYS: tuple[str, ...] = (
    "langgraph.thread_id",
    "langgraph_thread_id",
    "thread_id",
    "metadata.thread_id",
    "configurable.thread_id",
    "langfuse.session.id",
    "session.id",
    "gen_ai.conversation.id",
)

_NODE_NAME_ATTR_KEYS: tuple[str, ...] = (
    "langgraph_node",
    "langgraph.node",
    "langgraph.node.name",
    "node_name",
    "metadata.langgraph_node",
    "metadata.node_name",
    "langfuse.observation.metadata.langgraph_node",
    "langfuse.observation.metadata.node_name",
)

_GENERIC_RUN_NAMES: frozenset[str] = frozenset(
    {
        "langgraph",
        "runnablesequence",
        "runnablelambda",
        "runnableparallel",
        "runnablebranch",
        "chatopenai",
        "chatanthropic",
        "chatgooglegenerativeai",
        "chatvertexai",
        "chatbedrock",
        "azurechatopenai",
        "openai",
        "anthropic",
        "llm",
        "chain",
        "agent",
        "graph",
        "__start__",
        "__end__",
    }
)

_GENERIC_NS_SEGMENTS: frozenset[str] = frozenset(
    {
        "instructions",
        "instruction",
        "memories",
        "memory",
        "prompts",
        "prompt",
        "rules",
        "rule",
        "semantic",
        "procedural",
        "episodic",
        "store",
        "langmem",
        "agent",
        "agents",
        "graph",
        "nodes",
        "node",
        "default",
        "global",
        "shared",
        "system",
        "common",
        "workspace",
        "config",
    }
)

_GLOBAL_NS_MARKERS: frozenset[str] = frozenset({"global", "shared", "default", "common"})

_TEXT_VALUE_KEYS: tuple[str, ...] = (
    "content",
    "text",
    "instruction",
    "instructions",
    "prompt",
    "rule",
    "memory",
    "guidance",
    "description",
    "value",
)

_SCHEMA_KEY_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:json_?schema|structured_?output|output_?schema|"
    r"response_?format|pydantic_?schema)(?:$|[^a-z0-9])|(?:^|/)schemas?(?:$|/)|_schema$",
    re.IGNORECASE,
)

_SCHEMA_TEXT_RE = re.compile(
    r"(?:\"\$schema\"|\"additionalProperties\"|\"response_format\"|"
    r"\"json_schema\"|\bstructured_output\b|\bJSON\s+Schema\b)",
    re.IGNORECASE,
)

_ROUTING_NS_SEGMENTS: frozenset[str] = frozenset(
    {
        "edges",
        "edge",
        "conditional_edges",
        "conditional_edge",
        "routing_labels",
        "edge_labels",
        "transitions",
        "routes",
        "graph_edges",
        "routing_map",
    }
)

_ROUTING_KEY_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:conditional_?edges?|edge_?labels?|routing_?labels?|"
    r"route_?map|edge_?map|next_?nodes?|allowed_?routes?|goto_?labels?|"
    r"transitions?|routes?)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)

_ROUTING_DICT_KEYS: frozenset[str] = frozenset(
    {
        "conditional_edges",
        "edge_labels",
        "routing_labels",
        "allowed_routes",
        "route_map",
        "edge_map",
        "next_nodes",
        "transitions",
        "goto",
        "routes",
    }
)

_ROUTING_TEXT_RE = re.compile(
    r"(?:\badd_conditional_edges\b|\bconditional_edges?\b|\bCommand\s*\(\s*goto\s*=|"
    r"\b__end__\b|\b__start__\b|\b(?:valid|allowed)\s+(?:routing|edge)\s+labels?\b)",
    re.IGNORECASE,
)

_OPENINFERENCE_MSG_RE = re.compile(
    r"^llm\.(input_messages|output_messages)\.(\d+)\.message\.(.+)$"
)
_OPENINFERENCE_TC_RE = re.compile(r"^tool_calls\.(\d+)\.tool_call\.(.+)$")
_OPENINFERENCE_TOOL_RE = re.compile(r"^llm\.tools\.(\d+)\.tool\.(.+)$")
_PATCH_HEADER_RE = re.compile(r"^\+\+\+\s+b/(.+)$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Shared Helpers for Trace Parsing
# ---------------------------------------------------------------------------


def _resolve_source_paths(source: Path | str | Sequence[Path | str]) -> list[Path]:
    if isinstance(source, (str, Path)):
        src = Path(source)
        if src.is_file():
            return [src]
        if src.is_dir():
            paths = sorted(
                p for p in src.glob("*.jsonl") if not p.name.startswith(".")
            ) + sorted(p for p in src.glob("*.json") if not p.name.startswith("."))
            if not paths:
                raise AgentHarnessError.from_code(
                    ErrorCode.IMPORT_ERROR,
                    f"No .jsonl or .json LangGraph/LangSmith files found in: {src}",
                )
            return paths
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, f"LangGraph trace source not found: {src}"
        )
    paths = [Path(p) for p in source]
    if not paths:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, "No LangGraph trace files provided."
        )
    return paths


def _read_json_records(
    path: Path, skipped: list[dict[str, str]]
) -> list[dict[str, Any]] | None:
    """Read either JSONL (one JSON object per line) or JSON (object/list/envelope)."""
    raw_text = path.read_text(encoding="utf-8")
    stripped = raw_text.strip()
    if not stripped:
        skipped.append({"session": path.stem, "reason": f"Empty file: {path.name}"})
        return None
    # Try whole-file JSON first when it starts with '[' or is a single multi-line JSON doc.
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            objs = [item for item in parsed if isinstance(item, dict)]
            if not objs:
                skipped.append(
                    {
                        "session": path.stem,
                        "reason": f"JSON array in {path.name} contained no objects",
                    }
                )
                return None
            return objs
        skipped.append(
            {
                "session": path.stem,
                "reason": f"Unsupported top-level JSON type in {path.name}",
            }
        )
        return None
    except json.JSONDecodeError:
        pass
    return _read_ndjson(path, path.name, skipped)


def _is_otel_object(obj: Mapping[str, Any]) -> bool:
    if any(
        k in obj
        for k in ("resourceSpans", "resource_spans", "scopeSpans", "scope_spans", "spans")
    ):
        return True
    if "run_type" in obj or "child_runs" in obj or "parent_run_id" in obj:
        return False
    attrs = _decode_otlp_attrs(obj.get("attributes"))
    if any(
        k.startswith(("gen_ai.", "openinference.", "llm.", "langfuse.", "langgraph."))
        for k in attrs
    ):
        return True
    if ("span_id" in obj or "spanId" in obj) and (
        "trace_id" in obj or "traceId" in obj or "context" in obj
    ):
        return True
    events = obj.get("events")
    if isinstance(events, list) and any(
        isinstance(e, Mapping) and str(e.get("name") or "").startswith("gen_ai.")
        for e in events
    ):
        return True
    return False


def _is_langsmith_object(obj: Mapping[str, Any]) -> bool:
    if "runs" in obj and isinstance(obj["runs"], list):
        return any(
            isinstance(r, Mapping) and _is_langsmith_object(r) for r in obj["runs"]
        )
    if "data" in obj and isinstance(obj["data"], list):
        return any(
            isinstance(r, Mapping) and _is_langsmith_object(r) for r in obj["data"]
        )
    if "run_type" in obj or "child_runs" in obj or "parent_run_id" in obj:
        return True
    if "dotted_order" in obj and ("inputs" in obj or "outputs" in obj):
        return True
    extra = obj.get("extra")
    if isinstance(extra, Mapping) and ("inputs" in obj or "outputs" in obj):
        if isinstance(extra.get("metadata"), Mapping) or isinstance(
            extra.get("invocation_params"), Mapping
        ):
            return True
    return False


def _detect_trace_format(paths: Sequence[Path]) -> str:
    for path in paths:
        if not path.is_file():
            continue
        dummy_skipped: list[dict[str, str]] = []
        objs = _read_json_records(path, dummy_skipped)
        if not objs:
            continue
        for obj in objs[:10]:
            if _is_otel_object(obj):
                return "otel_genai"
            if _is_langsmith_object(obj):
                return "langsmith"
    raise AgentHarnessError.from_code(
        ErrorCode.IMPORT_ERROR,
        "Could not detect LangGraph OTel GenAI or LangSmith run-tree format in source.",
    )


def _clean_non_empty_str(val: Any) -> str | None:
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    return None


def _extract_nested_metadata(attrs: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key in (
        "metadata",
        "langgraph.metadata",
        "langfuse.trace.metadata",
        "langfuse.observation.metadata",
    ):
        raw = _maybe_parse_json(attrs.get(key))
        if isinstance(raw, Mapping):
            merged.update(raw)
    return merged


def _extract_otel_thread_and_node(
    attrs: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    nested = _extract_nested_metadata(attrs)
    configurable = nested.get("configurable")
    cfg_map = configurable if isinstance(configurable, Mapping) else {}

    thread_id: str | None = None
    for key in _THREAD_ID_ATTR_KEYS:
        if tid := _clean_non_empty_str(attrs.get(key)):
            thread_id = tid
            break
    if thread_id is None:
        for src_map in (nested, cfg_map):
            if tid := _clean_non_empty_str(
                src_map.get("thread_id") or src_map.get("session_id")
            ):
                thread_id = tid
                break

    node_name: str | None = None
    for key in _NODE_NAME_ATTR_KEYS:
        if node := _clean_non_empty_str(attrs.get(key)):
            node_name = node
            break
    if node_name is None:
        if node := _clean_non_empty_str(
            nested.get("langgraph_node") or nested.get("node_name")
        ):
            node_name = node
    if node_name is None:
        ckpt_ns = _clean_non_empty_str(
            attrs.get("langgraph_checkpoint_ns")
            or attrs.get("langgraph.checkpoint_ns")
            or nested.get("langgraph_checkpoint_ns")
        )
        if ckpt_ns:
            prefix = ckpt_ns.split(":", 1)[0].strip()
            if prefix:
                node_name = prefix
    return thread_id, node_name


def _normalize_openinference_span_attrs(attrs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Translate OpenInference flattened ``llm.input_messages.N.message.*`` attrs into OTel GenAI attrs."""
    in_buckets: dict[int, dict[str, Any]] = {}
    out_buckets: dict[int, dict[str, Any]] = {}
    in_tcs: dict[tuple[int, int], dict[str, Any]] = {}
    out_tcs: dict[tuple[int, int], dict[str, Any]] = {}
    tool_buckets: dict[int, dict[str, Any]] = {}
    found = False

    for key, val in attrs.items():
        if m := _OPENINFERENCE_MSG_RE.match(key):
            found = True
            kind, idx, sub = m.group(1), int(m.group(2)), m.group(3)
            msg_map = in_buckets if kind == "input_messages" else out_buckets
            tc_map = in_tcs if kind == "input_messages" else out_tcs
            if tc_m := _OPENINFERENCE_TC_RE.match(sub):
                tc_idx, tc_field = int(tc_m.group(1)), tc_m.group(2)
                tc_entry = tc_map.setdefault((idx, tc_idx), {})
                if tc_field.startswith("function."):
                    fn = tc_entry.setdefault("function", {})
                    if isinstance(fn, dict):
                        fn[tc_field[len("function.") :]] = val
                else:
                    tc_entry[tc_field] = val
            else:
                msg_map.setdefault(idx, {})[sub] = val
        elif tm := _OPENINFERENCE_TOOL_RE.match(key):
            found = True
            t_idx, t_field = int(tm.group(1)), tm.group(2)
            parsed_val = _maybe_parse_json(val)
            if t_field == "json_schema" and isinstance(parsed_val, Mapping):
                tool_buckets.setdefault(t_idx, {}).update(parsed_val)
            else:
                tool_buckets.setdefault(t_idx, {})[t_field] = parsed_val

    if not found:
        return None

    out_attrs = dict(attrs)
    for bucket, tcs, dest_key, default_role in (
        (in_buckets, in_tcs, "gen_ai.input.messages", "user"),
        (out_buckets, out_tcs, "gen_ai.output.messages", "assistant"),
    ):
        for (m_idx, _), tc_data in sorted(tcs.items()):
            bucket.setdefault(m_idx, {}).setdefault("tool_calls", []).append(tc_data)
        if bucket and dest_key not in out_attrs:
            msgs = []
            for m_idx in sorted(bucket):
                entry = dict(bucket[m_idx])
                entry.setdefault("role", default_role)
                msgs.append(entry)
            out_attrs[dest_key] = msgs
    if tool_buckets and "gen_ai.tool.definitions" not in out_attrs:
        out_attrs["gen_ai.tool.definitions"] = [
            tool_buckets[i] for i in sorted(tool_buckets)
        ]
    return out_attrs


def _import_langgraph_otel(
    paths: Sequence[Path],
    *,
    tools_path: Path | None,
    tools: Sequence[dict[str, Any]] | None,
    rules: RubricRuleSet | None,
    slice_id: str,
    deduplicate: bool,
    out_dir: Path | None,
    holdout_fraction: float,
    seed: int,
) -> ImportReport:
    """Compose with ``import_otel_genai`` while preserving ``thread_id`` and ``langgraph_node``."""
    span_info_by_key: dict[tuple[str, str], tuple[str | None, str | None]] = {}
    trace_thread_map: dict[str, str] = {}
    trace_node_map: dict[str, str] = {}
    needs_openinference_norm = False
    normalized_spans: list[dict[str, Any]] = []

    skipped_scan: list[dict[str, str]] = []
    for path in paths:
        if not path.is_file():
            continue
        raw_objs = _read_json_records(path, skipped_scan)
        if raw_objs is None:
            continue
        for obj in raw_objs:
            for span, res_attrs in _iter_otel_spans(obj):
                attrs = {**res_attrs, **_decode_otlp_attrs(span.get("attributes"))}
                ctx = span.get("context")
                ctx_trace = ctx.get("trace_id") if isinstance(ctx, Mapping) else None
                raw_tid = (
                    span.get("trace_id")
                    or span.get("traceId")
                    or ctx_trace
                    or attrs.get("trace_id")
                    or attrs.get("gen_ai.conversation.id")
                    or attrs.get("session.id")
                    or path.stem
                )
                trace_id = str(raw_tid).strip() or path.stem
                span_id = _clean_non_empty_str(span.get("span_id") or span.get("spanId"))
                thread_id, node_name = _extract_otel_thread_and_node(attrs)
                if thread_id is not None and trace_id not in trace_thread_map:
                    trace_thread_map[trace_id] = thread_id
                if node_name is not None and trace_id not in trace_node_map:
                    trace_node_map[trace_id] = node_name
                if span_id is not None:
                    span_info_by_key[(trace_id, span_id)] = (thread_id, node_name)

                norm_attrs = _normalize_openinference_span_attrs(attrs)
                if norm_attrs is not None:
                    needs_openinference_norm = True
                    span_copy = dict(span)
                    span_copy["attributes"] = norm_attrs
                    span_copy.setdefault("trace_id", trace_id)
                    normalized_spans.append(span_copy)
                else:
                    span_copy = dict(span)
                    if res_attrs:
                        span_copy["attributes"] = attrs
                    normalized_spans.append(span_copy)

    if needs_openinference_norm:
        with tempfile.TemporaryDirectory(prefix="prism_lg_otel_") as tmp_dir:
            norm_path = Path(tmp_dir) / "normalized_otel.jsonl"
            norm_path.write_text(
                "".join(
                    json.dumps(sp, ensure_ascii=False) + "\n" for sp in normalized_spans
                ),
                encoding="utf-8",
            )
            base_report = import_otel_genai(
                [norm_path],
                default_slice_id=slice_id,
                deduplicate=False,
                tools_path=tools_path,
                tools=tools,
                rules_path=None,
                rules=None,
                out_dir=None,
            )
    else:
        base_report = import_otel_genai(
            list(paths),
            default_slice_id=slice_id,
            deduplicate=False,
            tools_path=tools_path,
            tools=tools,
            rules_path=None,
            rules=None,
            out_dir=None,
        )

    remapped: list[CheckpointRecordV1] = []
    seen_ckpt_ids: set[str] = set()
    for rec in base_report.checkpoints:
        meta = dict(rec.metadata)
        trace_id = str(meta.get("trace_id") or rec.session_id)
        span_id = _clean_non_empty_str(meta.get("span_id"))
        rec_thread_id: str | None = None
        rec_node_name: str | None = None
        if span_id is not None and (trace_id, span_id) in span_info_by_key:
            rec_thread_id, rec_node_name = span_info_by_key[(trace_id, span_id)]
        if rec_thread_id is None:
            rec_thread_id = trace_thread_map.get(trace_id)
        if rec_node_name is None:
            rec_node_name = trace_node_map.get(trace_id)

        new_session_id = rec_thread_id or rec.session_id
        new_slice_id = rec_node_name or rec.slice_id
        tags = list(rec.surface_tags)
        if rec_node_name:
            node_tag = f"node:{rec_node_name}"
            if node_tag not in tags:
                tags.insert(0, node_tag)
            meta["langgraph_node"] = rec_node_name
            meta["node_name"] = rec_node_name
        if rec_thread_id:
            meta["thread_id"] = rec_thread_id

        ckpt_id = rec.checkpoint_id
        if ckpt_id in seen_ckpt_ids:
            suffix = 2
            while f"{ckpt_id}_{suffix}" in seen_ckpt_ids:
                suffix += 1
            ckpt_id = f"{ckpt_id}_{suffix}"
        seen_ckpt_ids.add(ckpt_id)

        remapped.append(
            rec.model_copy(
                update={
                    "checkpoint_id": ckpt_id,
                    "session_id": new_session_id,
                    "slice_id": new_slice_id,
                    "surface_tags": list(dict.fromkeys(tags)),
                    "metadata": meta,
                }
            )
        )

    deduped, dropped = _dedupe(remapped, deduplicate)
    if not deduped:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "No valid LangGraph checkpoints extracted from OTel GenAI spans.",
            {"skipped": base_report.skipped},
        )
    matched_rules_count = 0
    if rules is not None:
        deduped, matched_rules_count = apply_rubric_rules(deduped, rules)
    if out_dir is not None:
        split_screen_holdout(
            deduped,
            holdout_fraction=holdout_fraction,
            seed=seed,
            out_dir=out_dir,
        )
    import_mode, warnings = _build_import_metadata(
        deduped, rules_matched_checkpoints=matched_rules_count
    )
    return ImportReport(
        source_format="langgraph_otel_genai",
        checkpoints=deduped,
        sessions_imported=len({r.session_id for r in deduped}),
        deduplicated_count=dropped,
        skipped=list(base_report.skipped),
        import_mode=import_mode,
        rules_matched_checkpoints=matched_rules_count,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# LangSmith Run-Tree Parsing
# ---------------------------------------------------------------------------


def _norm_langsmith_call(
    raw: Mapping[str, Any], idx: int
) -> tuple[dict[str, Any], str, Any]:
    fn = raw["function"] if isinstance(raw.get("function"), Mapping) else raw
    name = str(fn.get("name") or raw.get("tool_name") or raw.get("tool") or "").strip()
    if "arguments" in fn:
        args = fn["arguments"]
    elif "args" in fn:
        args = fn["args"]
    elif "tool_input" in raw:
        args = raw["tool_input"]
    elif "input" in raw:
        args = raw["input"]
    else:
        args = {}
    args_str = (
        args
        if isinstance(args, str)
        else json.dumps(args, sort_keys=True, ensure_ascii=False)
    )
    cid = str(
        raw.get("id") or raw.get("call_id") or raw.get("tool_call_id") or f"call_{idx}"
    )
    return (
        {
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        },
        name,
        args,
    )


def _normalize_langsmith_role(raw_msg: Mapping[str, Any]) -> str:
    raw_role = str(raw_msg.get("role") or "").strip().lower()
    if raw_role in ("system", "user", "assistant", "tool"):
        return raw_role
    if raw_role in ("human",):
        return "user"
    if raw_role in ("ai", "model"):
        return "assistant"
    if raw_role == "function":
        return "tool"

    raw_type = str(raw_msg.get("type") or "").strip().lower()
    if raw_type in ("human", "humanmessage", "user"):
        return "user"
    if raw_type in ("ai", "aimessage", "aimessagechunk", "assistant"):
        return "assistant"
    if raw_type in ("system", "systemmessage"):
        return "system"
    if raw_type in ("tool", "toolmessage", "function", "functionmessage"):
        return "tool"

    # LangChain constructor serialization: {"lc": 1, "id": [..., "HumanMessage"], "kwargs": {...}}
    lc_id = raw_msg.get("id")
    if isinstance(lc_id, list) and lc_id:
        cls_name = str(lc_id[-1]).lower()
        if "human" in cls_name:
            return "user"
        if "ai" in cls_name:
            return "assistant"
        if "system" in cls_name:
            return "system"
        if "tool" in cls_name or "function" in cls_name:
            return "tool"
    return ""


def _normalize_langsmith_message(
    raw_msg: Any, idx: int
) -> tuple[dict[str, Any] | None, list[tuple[dict[str, Any], str, Any]]]:
    if not isinstance(raw_msg, Mapping):
        return None, []

    role = _normalize_langsmith_role(raw_msg)
    payload: Mapping[str, Any] = raw_msg
    if isinstance(raw_msg.get("kwargs"), Mapping):
        payload = raw_msg["kwargs"]
    elif isinstance(raw_msg.get("data"), Mapping):
        payload = raw_msg["data"]
    if not role:
        role = _normalize_langsmith_role(payload)
    if not role:
        return None, []

    parsed_calls: list[tuple[dict[str, Any], str, Any]] = []
    raw_calls: list[Any] = []
    for candidate in (
        payload.get("tool_calls"),
        (
            payload.get("additional_kwargs", {}).get("tool_calls")
            if isinstance(payload.get("additional_kwargs"), Mapping)
            else None
        ),
        raw_msg.get("tool_calls"),
    ):
        if isinstance(candidate, list) and candidate:
            raw_calls = candidate
            break

    for c_i, rc in enumerate(raw_calls):
        if isinstance(rc, Mapping):
            call_obj, name, args = _norm_langsmith_call(rc, idx * 100 + c_i)
            if name:
                parsed_calls.append((call_obj, name, args))

    if not parsed_calls and isinstance(payload.get("additional_kwargs"), Mapping):
        fc = payload["additional_kwargs"].get("function_call")
        if isinstance(fc, Mapping):
            call_obj, name, args = _norm_langsmith_call(fc, idx * 100)
            if name:
                parsed_calls.append((call_obj, name, args))

    content_raw = payload.get("content", payload.get("text", ""))
    # Anthropic-style content blocks inside LangChain AIMessage
    if isinstance(content_raw, list):
        for b_i, block in enumerate(content_raw):
            if isinstance(block, Mapping) and block.get("type") in (
                "tool_use",
                "tool_call",
            ):
                call_obj, name, args = _norm_langsmith_call(block, idx * 100 + b_i)
                if name and all(c[1] != name or c[0]["id"] != call_obj["id"] for c in parsed_calls):
                    parsed_calls.append((call_obj, name, args))

    msg: dict[str, Any] = {"role": role, "content": _text(content_raw)}
    if role == "tool":
        cid = (
            payload.get("tool_call_id")
            or raw_msg.get("tool_call_id")
            or payload.get("id")
            or f"call_{idx}"
        )
        msg["tool_call_id"] = str(cid)
    if parsed_calls:
        msg["tool_calls"] = [c[0] for c in parsed_calls]
    return msg, parsed_calls


def _flatten_langsmith_runs(
    raw_objs: Sequence[Mapping[str, Any]], source_file: str
) -> list[tuple[int, dict[str, Any], str]]:
    """Flatten LangSmith run envelopes and nested ``child_runs`` into an ordered list."""
    out: list[tuple[int, dict[str, Any], str]] = []
    counter = 0

    def _visit(
        run: Mapping[str, Any],
        parent_id: str | None = None,
        inherited_trace: str | None = None,
        inherited_session: str | None = None,
    ) -> None:
        nonlocal counter
        run_copy = dict(run)
        if parent_id and not run_copy.get("parent_run_id"):
            run_copy["parent_run_id"] = parent_id
        if inherited_trace and not run_copy.get("trace_id"):
            run_copy["trace_id"] = inherited_trace
        if inherited_session and not run_copy.get("session_id"):
            run_copy["session_id"] = inherited_session

        rid = _clean_non_empty_str(run_copy.get("id") or run_copy.get("run_id"))
        tid = _clean_non_empty_str(run_copy.get("trace_id")) or inherited_trace
        sid = _clean_non_empty_str(run_copy.get("session_id")) or inherited_session
        out.append((counter, run_copy, source_file))
        counter += 1

        children = run_copy.get("child_runs")
        if isinstance(children, list):
            for child in children:
                if isinstance(child, Mapping):
                    _visit(child, parent_id=rid, inherited_trace=tid, inherited_session=sid)

    for obj in raw_objs:
        if isinstance(obj.get("runs"), list):
            for r in obj["runs"]:
                if isinstance(r, Mapping):
                    _visit(r)
        elif isinstance(obj.get("data"), list) and "run_type" not in obj:
            for r in obj["data"]:
                if isinstance(r, Mapping):
                    _visit(r)
        else:
            _visit(obj)
    return out


def _extract_run_meta(run: Mapping[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if isinstance(run.get("metadata"), Mapping):
        meta.update(run["metadata"])
    extra = run.get("extra")
    if isinstance(extra, Mapping) and isinstance(extra.get("metadata"), Mapping):
        meta.update(extra["metadata"])
    return meta


def _resolve_langsmith_session_and_node(
    run: Mapping[str, Any],
    runs_by_id: Mapping[str, Mapping[str, Any]],
    fallback_stem: str,
) -> tuple[str, str | None, str | None, str | None]:
    """Return ``(session_id, thread_id, node_name, trace_id)`` walking ``parent_run_id`` chain."""
    chain: list[Mapping[str, Any]] = []
    visited: set[str] = set()
    cur: Mapping[str, Any] | None = run
    while cur is not None:
        chain.append(cur)
        rid = _clean_non_empty_str(cur.get("id") or cur.get("run_id"))
        if rid:
            visited.add(rid)
        pid = _clean_non_empty_str(cur.get("parent_run_id"))
        if pid and pid not in visited and pid in runs_by_id:
            cur = runs_by_id[pid]
        else:
            cur = None

    thread_id: str | None = None
    explicit_session: str | None = None
    trace_id: str | None = None
    node_name: str | None = None
    non_generic_name: str | None = None

    for item in chain:
        meta = _extract_run_meta(item)
        cfg = meta.get("configurable")
        cfg_map = cfg if isinstance(cfg, Mapping) else {}

        if thread_id is None:
            thread_id = (
                _clean_non_empty_str(meta.get("thread_id"))
                or _clean_non_empty_str(meta.get("langgraph_thread_id"))
                or _clean_non_empty_str(cfg_map.get("thread_id"))
                or _clean_non_empty_str(item.get("thread_id"))
            )
        if explicit_session is None:
            explicit_session = _clean_non_empty_str(
                item.get("session_id") or meta.get("session_id")
            )
        if trace_id is None:
            trace_id = _clean_non_empty_str(
                item.get("trace_id") or meta.get("trace_id")
            )
        if node_name is None:
            node_name = (
                _clean_non_empty_str(meta.get("langgraph_node"))
                or _clean_non_empty_str(meta.get("node_name"))
                or _clean_non_empty_str(item.get("langgraph_node"))
                or _clean_non_empty_str(item.get("node_name"))
            )
            if node_name is None:
                ckpt_ns = _clean_non_empty_str(meta.get("langgraph_checkpoint_ns"))
                if ckpt_ns:
                    prefix = ckpt_ns.split(":", 1)[0].strip()
                    if prefix:
                        node_name = prefix
        if non_generic_name is None:
            rname = _clean_non_empty_str(item.get("name"))
            if rname and rname.lower() not in _GENERIC_RUN_NAMES:
                non_generic_name = rname

    resolved_node = node_name or non_generic_name
    session_id = (
        thread_id
        or explicit_session
        or trace_id
        or _clean_non_empty_str(run.get("id") or run.get("run_id"))
        or fallback_stem
    )
    return session_id, thread_id, resolved_node, trace_id


def _extract_langsmith_inputs(run: Mapping[str, Any]) -> list[dict[str, Any]]:
    inputs = run.get("inputs")
    if not isinstance(inputs, Mapping):
        return []

    raw_msgs = inputs.get("messages")
    flat_msgs: list[Any] = []
    if isinstance(raw_msgs, list):
        for entry in raw_msgs:
            if isinstance(entry, list):
                flat_msgs.extend(entry)
            else:
                flat_msgs.append(entry)
    messages: list[dict[str, Any]] = []
    for idx, item in enumerate(flat_msgs):
        msg, _ = _normalize_langsmith_message(item, idx)
        if msg is not None:
            messages.append(msg)

    if not messages and isinstance(inputs.get("prompts"), list):
        for p in inputs["prompts"]:
            txt = _text(p).strip()
            if txt:
                messages.append({"role": "user", "content": txt})
    if not messages and isinstance(inputs.get("input"), str) and inputs["input"].strip():
        messages.append({"role": "user", "content": inputs["input"]})
    return messages


def _extract_langsmith_outputs(
    run: Mapping[str, Any],
) -> list[tuple[dict[str, Any], list[tuple[dict[str, Any], str, Any]]]]:
    outputs = run.get("outputs")
    if not isinstance(outputs, Mapping):
        return []

    entries: list[tuple[dict[str, Any], list[tuple[dict[str, Any], str, Any]]]] = []

    # 1. LangChain LLMResult outputs.generations
    gens = outputs.get("generations")
    if isinstance(gens, list):
        flat_gens: list[Any] = []
        for g in gens:
            if isinstance(g, list):
                flat_gens.extend(g)
            else:
                flat_gens.append(g)
        for idx, gen in enumerate(flat_gens):
            if not isinstance(gen, Mapping):
                continue
            raw_msg = gen.get("message")
            if isinstance(raw_msg, Mapping):
                msg_copy = dict(raw_msg)
                if not _normalize_langsmith_role(msg_copy):
                    msg_copy["role"] = "assistant"
                msg, calls = _normalize_langsmith_message(msg_copy, idx)
                if msg is not None:
                    entries.append((msg, calls))
            elif "text" in gen:
                entries.append(
                    ({"role": "assistant", "content": _text(gen.get("text"))}, [])
                )
        if entries:
            return entries

    # 2. OpenAI outputs.choices
    choices = outputs.get("choices")
    if isinstance(choices, list):
        for idx, ch in enumerate(choices):
            if not isinstance(ch, Mapping):
                continue
            raw_msg = ch.get("message")
            if isinstance(raw_msg, Mapping):
                msg_copy = dict(raw_msg)
                msg_copy.setdefault("role", "assistant")
                msg, calls = _normalize_langsmith_message(msg_copy, idx)
                if msg is not None:
                    entries.append((msg, calls))
        if entries:
            return entries

    # 3. outputs.messages
    out_msgs = outputs.get("messages")
    if isinstance(out_msgs, list):
        for idx, item in enumerate(out_msgs):
            if isinstance(item, Mapping):
                msg_copy = dict(item)
                if not _normalize_langsmith_role(msg_copy):
                    msg_copy["role"] = "assistant"
                msg, calls = _normalize_langsmith_message(msg_copy, idx)
                if msg is not None:
                    entries.append((msg, calls))
        if entries:
            return entries

    # 4. Direct tool_calls or content/output
    if isinstance(outputs.get("tool_calls"), list) or "content" in outputs or "output" in outputs:
        msg_copy = {
            "role": "assistant",
            "content": outputs.get("content", outputs.get("output", "")),
            "tool_calls": outputs.get("tool_calls", []),
        }
        msg, calls = _normalize_langsmith_message(msg_copy, 0)
        if msg is not None:
            entries.append((msg, calls))
    return entries


def _extract_langsmith_tools(run: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    raw_extra = run.get("extra")
    extra: Mapping[str, Any] = raw_extra if isinstance(raw_extra, Mapping) else {}
    raw_inv = extra.get("invocation_params")
    inv: Mapping[str, Any] = raw_inv if isinstance(raw_inv, Mapping) else {}
    raw_inputs = run.get("inputs")
    inputs: Mapping[str, Any] = raw_inputs if isinstance(raw_inputs, Mapping) else {}
    raw_ser = run.get("serialized")
    ser: Mapping[str, Any] = raw_ser if isinstance(raw_ser, Mapping) else {}
    raw_ser_kw = ser.get("kwargs")
    ser_kw: Mapping[str, Any] = raw_ser_kw if isinstance(raw_ser_kw, Mapping) else {}

    for candidate in (
        inv.get("tools"),
        inv.get("functions"),
        inputs.get("tools"),
        ser_kw.get("tools"),
        run.get("tools"),
    ):
        if norm := _try_normalize_inline_tools(candidate):
            return norm
    return None


def _run_sort_key(item: tuple[int, dict[str, Any], str]) -> tuple[str, str, int]:
    order_idx, run, _ = item
    start = str(run.get("start_time") or "")
    dotted = str(run.get("dotted_order") or "")
    return (start, dotted, order_idx)


def _import_langsmith_runs(
    paths: Sequence[Path],
    *,
    attached_tools: list[dict[str, Any]] | None,
    rules: RubricRuleSet | None,
    slice_id: str,
    deduplicate: bool,
    out_dir: Path | None,
    holdout_fraction: float,
    seed: int,
) -> ImportReport:
    skipped: list[dict[str, str]] = []
    flat_runs: list[tuple[int, dict[str, Any], str]] = []
    global_idx = 0

    for path in paths:
        if not path.is_file():
            skipped.append({"session": path.stem, "reason": f"File not found: {path}"})
            continue
        raw_objs = _read_json_records(path, skipped)
        if raw_objs is None:
            continue
        for _, run, src_name in _flatten_langsmith_runs(raw_objs, path.name):
            flat_runs.append((global_idx, run, src_name))
            global_idx += 1

    runs_by_id: dict[str, Mapping[str, Any]] = {}
    for _, run, _ in flat_runs:
        if rid := _clean_non_empty_str(run.get("id") or run.get("run_id")):
            runs_by_id[rid] = run

    by_session: dict[str, list[tuple[int, dict[str, Any], str]]] = {}
    for item in flat_runs:
        _, run, src_name = item
        sid, _, _, _ = _resolve_langsmith_session_and_node(
            run, runs_by_id, Path(src_name).stem
        )
        by_session.setdefault(sid, []).append(item)

    all_recs: list[CheckpointRecordV1] = []
    sessions: set[str] = set()
    seen_ckpt_ids: set[str] = set()

    for sid, session_runs in by_session.items():
        ordered = sorted(session_runs, key=_run_sort_key)
        llm_runs = [
            it
            for it in ordered
            if str(it[1].get("run_type") or "").strip().lower()
            in ("llm", "chat_model")
        ]
        target_runs = llm_runs if llm_runs else ordered

        emitted: list[CheckpointRecordV1] = []
        fallback: CheckpointRecordV1 | None = None
        active_skill: str | None = None
        cur_tools = copy.deepcopy(attached_tools) if attached_tools is not None else None

        for step_idx, (_, run, src_name) in enumerate(target_runs):
            inline_tools = _extract_langsmith_tools(run)
            if inline_tools is not None:
                cur_tools = inline_tools

            in_msgs = _extract_langsmith_inputs(run)
            if not in_msgs:
                continue
            out_entries = _extract_langsmith_outputs(run)

            _, thread_id, node_name, trace_id = _resolve_langsmith_session_and_node(
                run, runs_by_id, Path(src_name).stem
            )
            eff_slice = node_name or slice_id

            for hm in in_msgs:
                if hm.get("role") == "assistant" and isinstance(
                    hm.get("tool_calls"), list
                ):
                    for rc in hm["tool_calls"]:
                        if isinstance(rc, Mapping):
                            _, nm, args = _norm_langsmith_call(rc, step_idx)
                            if nm and (hit := _detect_skill(nm, args)):
                                active_skill = hit

            names: list[str] = []
            skill_hit: str | None = None
            for _, calls in out_entries:
                for _, nm, args in calls:
                    names.append(nm)
                    skill_hit = skill_hit or _detect_skill(nm, args)

            meta: dict[str, Any] = {"source_file": src_name}
            if trace_id:
                meta["trace_id"] = trace_id
            if thread_id:
                meta["thread_id"] = thread_id
            if rid := _clean_non_empty_str(run.get("id") or run.get("run_id")):
                meta["run_id"] = rid
            if node_name:
                meta["langgraph_node"] = node_name
                meta["node_name"] = node_name

            tags: list[str] = []
            if node_name:
                tags.append(f"node:{node_name}")
            if skill_hit:
                tags.extend(["L1_routing", f"skill:{skill_hit}"])
            tags.extend(f"tool:{n}" for n in names)
            deduped_tags = list(dict.fromkeys(tags))

            base_cid = f"{sid}_{eff_slice}_t{step_idx}"
            ckpt_id = base_cid
            if ckpt_id in seen_ckpt_ids:
                suffix = 2
                while f"{base_cid}_{suffix}" in seen_ckpt_ids:
                    suffix += 1
                ckpt_id = f"{base_cid}_{suffix}"

            if names:
                seen_ckpt_ids.add(ckpt_id)
                tool_schemas = _extract_tool_param_schemas(cur_tools)
                expected_arg_schemas = {
                    n: copy.deepcopy(tool_schemas[n])
                    for n in dict.fromkeys(names)
                    if n in tool_schemas
                }
                emitted.append(
                    CheckpointRecordV1(
                        checkpoint_id=ckpt_id,
                        session_id=sid,
                        slice_id=eff_slice,
                        turn_index=step_idx,
                        messages=copy.deepcopy(in_msgs),
                        tools=copy.deepcopy(cur_tools),
                        expected_tools=names,
                        allowed_tools=list(dict.fromkeys(names)),
                        expected_tool_arg_schemas=expected_arg_schemas,
                        expected_skill=skill_hit or active_skill,
                        should_trigger_skill=True if skill_hit else None,
                        surface_tags=deduped_tags,
                        metadata=meta,
                    )
                )
                if skill_hit:
                    active_skill = skill_hit
            elif out_entries:
                rec = CheckpointRecordV1(
                    checkpoint_id=ckpt_id,
                    session_id=sid,
                    slice_id=eff_slice,
                    turn_index=step_idx,
                    messages=copy.deepcopy(in_msgs),
                    tools=copy.deepcopy(cur_tools),
                    expected_skill=active_skill,
                    should_trigger_skill=False if active_skill is None else None,
                    surface_tags=deduped_tags,
                    metadata=meta,
                )
                # Preserve distinct node steps even when a node responds with plain text.
                if node_name is not None:
                    seen_ckpt_ids.add(ckpt_id)
                    emitted.append(rec)
                elif fallback is None:
                    fallback = rec

        session_recs = emitted or ([fallback] if fallback is not None else [])
        if not session_recs:
            skipped.append(
                {
                    "session": sid,
                    "reason": "No replayable LangSmith run checkpoints extracted",
                }
            )
            continue
        sessions.add(sid)
        all_recs.extend(session_recs)

    deduped, dropped = _dedupe(all_recs, deduplicate)
    if not deduped:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "No valid checkpoints extracted from LangSmith run-tree export.",
            {"skipped": skipped},
        )
    matched_rules_count = 0
    if rules is not None:
        deduped, matched_rules_count = apply_rubric_rules(deduped, rules)
    if out_dir is not None:
        split_screen_holdout(
            deduped,
            holdout_fraction=holdout_fraction,
            seed=seed,
            out_dir=out_dir,
        )
    import_mode, warnings = _build_import_metadata(
        deduped, rules_matched_checkpoints=matched_rules_count
    )
    return ImportReport(
        source_format="langsmith_run_tree",
        checkpoints=deduped,
        sessions_imported=len(sessions),
        deduplicated_count=dropped,
        skipped=skipped,
        import_mode=import_mode,
        rules_matched_checkpoints=matched_rules_count,
        warnings=warnings,
    )


def import_langgraph_traces(
    source: Path | str | Sequence[Path | str],
    *,
    tools_path: Path | str | None = None,
    rules_path: Path | str | None = None,
    slice_id: str = "default",
    deduplicate: bool = True,
    out_dir: Path | str | None = None,
    holdout_fraction: float = 0.5,
    seed: int = 42,
    tools: Sequence[dict[str, Any]] | None = None,
    rules: RubricRuleSet | None = None,
) -> ImportReport:
    """Import LangGraph OTel GenAI (OpenInference/OpenLLMetry/Langfuse) or LangSmith run-tree traces.

    Preserves strict ``thread_id`` -> ``session_id`` session stratification and maps
    ``langgraph_node`` / ``node_name`` -> ``slice_id`` and ``node:<name>`` surface tags.
    """
    paths = _resolve_source_paths(source)
    tp = Path(tools_path) if tools_path is not None else None
    rp = Path(rules_path) if rules_path is not None else None
    od = Path(out_dir) if out_dir is not None else None

    attached_tools = _resolve_attached_tools(tp, tools)
    resolved_rules = _resolve_rubric_rules(rp, rules)
    fmt = _detect_trace_format(paths)

    if fmt == "otel_genai":
        return _import_langgraph_otel(
            paths,
            tools_path=tp,
            tools=tools,
            rules=resolved_rules,
            slice_id=slice_id,
            deduplicate=deduplicate,
            out_dir=od,
            holdout_fraction=holdout_fraction,
            seed=seed,
        )
    return _import_langsmith_runs(
        paths,
        attached_tools=attached_tools,
        rules=resolved_rules,
        slice_id=slice_id,
        deduplicate=deduplicate,
        out_dir=od,
        holdout_fraction=holdout_fraction,
        seed=seed,
    )


class LangGraphTraceAdapter:
    """Zero-SDK :class:`TraceAdapter` for LangGraph OTel GenAI and LangSmith run-tree exports."""

    name: str = "langgraph"

    def can_handle(self, source: Path | str) -> bool:
        try:
            paths = _resolve_source_paths(source)
            _detect_trace_format(paths)
            return True
        except (AgentHarnessError, OSError):
            return False

    def import_traces(
        self,
        source: Path | str,
        *,
        tools_path: Path | str | None = None,
        rules_path: Path | str | None = None,
        slice_id: str = "default",
        deduplicate: bool = True,
        out_dir: Path | str | None = None,
        holdout_fraction: float = 0.5,
        seed: int = 42,
    ) -> ImportReport:
        return import_langgraph_traces(
            source,
            tools_path=tools_path,
            rules_path=rules_path,
            slice_id=slice_id,
            deduplicate=deduplicate,
            out_dir=out_dir,
            holdout_fraction=holdout_fraction,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# LangMem BaseStore JSON Span Scanner & Surface Adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _JsonNode:
    value: Any
    start: int
    end: int
    children: Any  # dict[str, _JsonNode] for objects, list[_JsonNode] for arrays, else None


def _parse_json_with_spans(text: str, rel_path: str) -> _JsonNode:
    """Parse JSON with stdlib ``JSONDecoder.raw_decode`` while capturing exact char spans."""
    decoder = json.JSONDecoder()
    n = len(text)

    def _skip_ws(pos: int) -> int:
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        return pos

    def _parse_node(pos: int) -> tuple[_JsonNode, int]:
        pos = _skip_ws(pos)
        if pos >= n:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Unexpected end of JSON in {rel_path!r}.",
            )
        ch = text[pos]
        if ch == "{":
            start = pos
            pos = _skip_ws(pos + 1)
            obj_val: dict[str, Any] = {}
            children: dict[str, _JsonNode] = {}
            if pos < n and text[pos] == "}":
                return _JsonNode(obj_val, start, pos + 1, children), pos + 1
            while True:
                pos = _skip_ws(pos)
                if pos >= n or text[pos] != '"':
                    raise AgentHarnessError.from_code(
                        ErrorCode.INVALID_SCHEMA,
                        f"Expected JSON object key in {rel_path!r} at offset {pos}.",
                    )
                key, pos = decoder.raw_decode(text, pos)
                pos = _skip_ws(pos)
                if pos >= n or text[pos] != ":":
                    raise AgentHarnessError.from_code(
                        ErrorCode.INVALID_SCHEMA,
                        f"Expected ':' after key {key!r} in {rel_path!r}.",
                    )
                child, pos = _parse_node(pos + 1)
                obj_val[key] = child.value
                children[key] = child
                pos = _skip_ws(pos)
                if pos < n and text[pos] == ",":
                    pos += 1
                    continue
                if pos < n and text[pos] == "}":
                    return _JsonNode(obj_val, start, pos + 1, children), pos + 1
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"Expected ',' or '}}' in {rel_path!r} at offset {pos}.",
                )
        if ch == "[":
            start = pos
            pos = _skip_ws(pos + 1)
            arr_val: list[Any] = []
            arr_children: list[_JsonNode] = []
            if pos < n and text[pos] == "]":
                return _JsonNode(arr_val, start, pos + 1, arr_children), pos + 1
            while True:
                child, pos = _parse_node(pos)
                arr_val.append(child.value)
                arr_children.append(child)
                pos = _skip_ws(pos)
                if pos < n and text[pos] == ",":
                    pos += 1
                    continue
                if pos < n and text[pos] == "]":
                    return _JsonNode(arr_val, start, pos + 1, arr_children), pos + 1
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"Expected ',' or ']' in {rel_path!r} at offset {pos}.",
                )
        try:
            val, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid JSON in {rel_path!r}: {exc}",
            ) from exc
        return _JsonNode(val, pos, end, None), end

    try:
        # Pre-validate syntax via stdlib json.loads for crisp diagnostics
        json.loads(text)
    except json.JSONDecodeError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Invalid JSON in {rel_path!r}: {exc}",
        ) from exc

    node, end = _parse_node(0)
    if _skip_ws(end) != n:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Trailing non-JSON data in {rel_path!r}.",
        )
    return node


@dataclass(frozen=True)
class _StoreItemView:
    namespace: tuple[str, ...]
    key: str
    value: Any
    value_span: tuple[int, int]
    text_field: str | None
    text_value: str | None
    text_span: tuple[int, int] | None
    item_meta: Mapping[str, Any]


def _normalize_namespace(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, (list, tuple)):
        parts = [str(seg).strip() for seg in raw if str(seg).strip()]
        return tuple(parts)
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return ()
        sep = "/" if "/" in cleaned else (":" if ":" in cleaned else ".")
        return tuple(seg.strip() for seg in cleaned.split(sep) if seg.strip())
    return ()


def _extract_item_text_node(
    val_node: _JsonNode,
) -> tuple[str | None, str | None, tuple[int, int] | None]:
    if isinstance(val_node.value, str):
        return None, val_node.value, (val_node.start, val_node.end)
    if isinstance(val_node.value, dict) and isinstance(val_node.children, dict):
        for field_name in _TEXT_VALUE_KEYS:
            child = val_node.children.get(field_name)
            if child is not None and isinstance(child.value, str):
                return field_name, child.value, (child.start, child.end)
    return None, None, None


def _parse_store_items(rel_path: str, text: str) -> list[_StoreItemView]:
    """Parse ``{"items": [...]}`` or namespace-keyed dict into span-tracked store items."""
    root = _parse_json_with_spans(text, rel_path)
    if not isinstance(root.value, dict) or not isinstance(root.children, dict):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"LangMem store snapshot {rel_path!r} must be a JSON object.",
        )

    views: list[_StoreItemView] = []
    if "items" in root.children:
        items_node = root.children["items"]
        if not isinstance(items_node.value, list) or not isinstance(
            items_node.children, list
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"LangMem store {rel_path!r} field 'items' must be a JSON list.",
            )
        for idx, item_node in enumerate(items_node.children):
            if not isinstance(item_node.value, dict) or not isinstance(
                item_node.children, dict
            ):
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"LangMem store item[{idx}] in {rel_path!r} must be a JSON object.",
                )
            key = _clean_non_empty_str(item_node.value.get("key"))
            if not key or "value" not in item_node.children:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"LangMem store item[{idx}] in {rel_path!r} requires non-empty 'key' and 'value'.",
                )
            ns = _normalize_namespace(item_node.value.get("namespace", ()))
            val_node = item_node.children["value"]
            t_field, t_val, t_span = _extract_item_text_node(val_node)
            views.append(
                _StoreItemView(
                    namespace=ns,
                    key=key,
                    value=val_node.value,
                    value_span=(val_node.start, val_node.end),
                    text_field=t_field,
                    text_value=t_val,
                    text_span=t_span,
                    item_meta=item_node.value,
                )
            )
        return views

    # Namespace-keyed dict: either {"namespaces": {ns: {key: val}}} or top-level {ns: {key: val}}
    container = root.children
    if "namespaces" in root.children and isinstance(
        root.children["namespaces"].children, dict
    ):
        container = root.children["namespaces"].children

    ignored_meta_keys = frozenset(
        {"schema_version", "version", "metadata", "store_id", "updated_at", "created_at"}
    )
    for ns_raw, ns_node in container.items():
        if ns_raw in ignored_meta_keys:
            continue
        if not isinstance(ns_node.value, dict) or not isinstance(ns_node.children, dict):
            continue
        ns = _normalize_namespace(ns_raw)
        for item_key, val_node in ns_node.children.items():
            t_field, t_val, t_span = _extract_item_text_node(val_node)
            views.append(
                _StoreItemView(
                    namespace=ns,
                    key=str(item_key),
                    value=val_node.value,
                    value_span=(val_node.start, val_node.end),
                    text_field=t_field,
                    text_value=t_val,
                    text_span=t_span,
                    item_meta={"namespace": list(ns), "key": str(item_key)},
                )
            )
    return views


def _extract_active_slices(
    namespace: tuple[str, ...],
    item_meta: Mapping[str, Any],
    value: Any,
) -> list[str] | None:
    """Derive ``FactorSpec.active_slices`` from node-scoped LangMem namespaces or metadata."""
    # Explicit node annotation on item or value dict
    for container in (item_meta, value if isinstance(value, Mapping) else {}):
        raw_slices = container.get("active_slices")
        if isinstance(raw_slices, list):
            cleaned = [str(s).strip() for s in raw_slices if str(s).strip()]
            if cleaned:
                return list(dict.fromkeys(cleaned))
        for k in ("langgraph_node", "node_name", "node"):
            if node := _clean_non_empty_str(container.get(k)):
                if node.lower() not in _GLOBAL_NS_MARKERS:
                    return [node]

    if not namespace:
        return None
    lows = [seg.lower() for seg in namespace]
    if any(seg in _GLOBAL_NS_MARKERS for seg in lows):
        return None

    # Explicit "node"/"nodes" namespace marker: e.g. ["tenant", "nodes", "sql_node"]
    for idx, low in enumerate(lows[:-1]):
        if low in ("node", "nodes"):
            nxt = namespace[idx + 1]
            if nxt.lower() not in _GENERIC_NS_SEGMENTS:
                return [nxt]

    # Standard pattern: ["instructions", "router_node"] -> ["router_node"]
    specific = [
        seg for seg in namespace if seg.lower() not in _GENERIC_NS_SEGMENTS
    ]
    if specific:
        return [specific[-1]]
    return None


def _looks_like_json_schema(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    if "$schema" in obj or "additionalProperties" in obj or "$defs" in obj:
        return True
    if obj.get("type") == "object" and (
        isinstance(obj.get("properties"), Mapping)
        or isinstance(obj.get("required"), list)
    ):
        return True
    if any(k in obj for k in ("anyOf", "oneOf", "allOf")):
        return True
    for nested_key in ("schema", "json_schema", "output_schema", "response_format"):
        nested = obj.get(nested_key)
        if isinstance(nested, Mapping) and _looks_like_json_schema(nested):
            return True
    return False


def _classify_lock_reason(
    item: _StoreItemView, extra_lock_res: Sequence[Any]
) -> str | None:
    ns_str = "/".join(item.namespace)
    ns_low_set = {seg.lower() for seg in item.namespace}
    key = item.key
    text_val = item.text_value or ""
    val_map = item.value if isinstance(item.value, Mapping) else {}

    # 0. Explicit lock flags
    for src in (item.item_meta, val_map):
        if src.get("locked") is True or src.get("immutable") is True:
            return f"Locked LangMem item: {ns_str}/{key}"
        if src.get("guardrail") is True:
            return f"Safety guardrail LangMem item: {ns_str}/{key}"

    # 1. Extra user-supplied lock regex patterns
    if (
        _matches_extra(ns_str, extra_lock_res)
        or _matches_extra(key, extra_lock_res)
        or (text_val and _matches_extra(text_val, extra_lock_res))
    ):
        return f"Custom lock pattern match: {ns_str}/{key}"

    # 2. Safety / guardrail items
    if (
        _SAFETY_HEADING_RE.search(ns_str)
        or _SAFETY_HEADING_RE.search(key)
        or (
            text_val
            and (
                _SAFETY_HEADING_RE.search(text_val)
                or _SAFETY_CLAUSE_RE.search(text_val)
            )
        )
    ):
        return f"Safety/guardrail LangMem item: {ns_str}/{key}"

    # 3. Structured-output JSON schema items
    if (
        _SCHEMA_KEY_RE.search(ns_str)
        or _SCHEMA_KEY_RE.search(key)
        or _looks_like_json_schema(item.value)
        or (text_val and _SCHEMA_TEXT_RE.search(text_val))
    ):
        return f"Structured-output JSON schema LangMem item: {ns_str}/{key}"

    # 4. Conditional-edge routing labels
    if (
        bool(ns_low_set & _ROUTING_NS_SEGMENTS)
        or _ROUTING_KEY_RE.search(key)
        or (isinstance(item.value, Mapping) and bool(set(item.value) & _ROUTING_DICT_KEYS))
        or (text_val and _ROUTING_TEXT_RE.search(text_val))
    ):
        return f"Conditional-edge routing labels LangMem item: {ns_str}/{key}"

    return None


def _select_lock_verbatim(item: _StoreItemView, raw_text: str) -> str:
    if item.text_value and item.text_value.strip():
        s = item.text_value
        cands = (
            s,
            json.dumps(s, ensure_ascii=False)[1:-1],
            json.dumps(s, ensure_ascii=True)[1:-1],
        )
        if any(c in raw_text for c in cands):
            return s
    return raw_text[item.value_span[0] : item.value_span[1]]


def _render_store_context(rel_path: str, raw_json: str) -> str:
    items = _parse_store_items(rel_path, raw_json)
    lines: list[str] = [f"# LangMem Store ({rel_path})"]
    for item in items:
        ns_label = "/".join(item.namespace) if item.namespace else "default"
        if item.text_value is not None:
            if not item.text_value.strip():
                continue
            lines.append(f"[{ns_label} :: {item.key}] {item.text_value}")
        elif item.value not in (None, "", {}, []):
            serialized = json.dumps(item.value, sort_keys=True, ensure_ascii=False)
            lines.append(f"[{ns_label} :: {item.key}] {serialized}")
    return "\n".join(lines)


def _lock_overlaps_item(
    item: _StoreItemView, locks: Sequence[ImmutableSpan], raw_text: str
) -> bool:
    v_start, v_end = item.value_span
    for lock in locks:
        if item.text_value is not None and lock.verbatim_text in item.text_value:
            return True
        for cand in (
            lock.verbatim_text,
            json.dumps(lock.verbatim_text, ensure_ascii=False)[1:-1],
            json.dumps(lock.verbatim_text, ensure_ascii=True)[1:-1],
        ):
            for l_start, l_end in _find_ranges(raw_text, cand):
                if v_start < l_end and l_start < v_end:
                    return True
    return False


class LangMemSurfaceAdapter:
    """Zero-SDK :class:`SurfaceAdapter` for ``SurfaceType.LANGMEM_STORE_JSON`` snapshots."""

    surface_type: SurfaceType = SurfaceType.LANGMEM_STORE_JSON

    def auto_slice(
        self,
        rel_path: str,
        text: str,
        *,
        used_ids: set[str] | None = None,
        extra_lock_patterns: Sequence[str] | None = None,
    ) -> tuple[list[FactorSpec], list[ImmutableSpan]]:
        extra_lock_res = _compile_extra_lock_patterns(extra_lock_patterns)
        items = _parse_store_items(rel_path, text)
        used = used_ids if used_ids is not None else set()

        factors: list[FactorSpec] = []
        locks: list[ImmutableSpan] = []

        # Count decoded text occurrences across items to avoid ambiguous spans.
        text_counts: dict[str, int] = {}
        for item in items:
            if item.text_value is not None and item.text_value.strip():
                text_counts[item.text_value] = text_counts.get(item.text_value, 0) + 1

        for item in items:
            lock_reason = _classify_lock_reason(item, extra_lock_res)
            if lock_reason is not None:
                verbatim = _select_lock_verbatim(item, text)
                if verbatim.strip():
                    locks.append(
                        ImmutableSpan(
                            file_path=rel_path,
                            verbatim_text=verbatim,
                            reason=lock_reason,
                        )
                    )
                continue

            if item.text_value is None or not item.text_value.strip():
                continue

            active_slices = _extract_active_slices(
                item.namespace, item.item_meta, item.value
            )
            ns_label = "/".join(item.namespace) if item.namespace else "default"
            tags = [f"namespace:{ns_label}", f"key:{item.key}"]
            if active_slices:
                tags.extend(f"node:{s}" for s in active_slices)

            # Support optional consolidation annotations on store items (REPLACE / ADD)
            val_map = item.value if isinstance(item.value, Mapping) else {}
            raw_op = (
                item.item_meta.get("proposed_operation")
                or val_map.get("proposed_operation")
                or item.item_meta.get("operation")
            )
            op_str = str(raw_op).strip().lower() if isinstance(raw_op, str) else "prune"
            proposed_txt = _clean_non_empty_str(
                item.item_meta.get("proposed_content")
                or val_map.get("proposed_content")
                or item.item_meta.get("candidate_content")
                or val_map.get("candidate_content")
            )

            label = "_".join([*item.namespace, item.key]) if item.namespace else item.key
            if op_str == FactorOperation.REPLACE.value and proposed_txt:
                if text_counts.get(item.text_value, 0) != 1 or proposed_txt == item.text_value:
                    continue
                factors.append(
                    FactorSpec(
                        factor_id=_slugify(label, used),
                        surface_type=SurfaceType.LANGMEM_STORE_JSON,
                        file_path=rel_path,
                        verbatim_text=proposed_txt,
                        absent_text=item.text_value,
                        operation=FactorOperation.REPLACE,
                        target_tags=list(dict.fromkeys(tags)),
                        active_slices=active_slices,
                        token_estimate=_est_tokens(proposed_txt),
                    )
                )
            elif op_str == FactorOperation.ADD.value and proposed_txt:
                anchor = _clean_non_empty_str(
                    item.item_meta.get("anchor_text") or val_map.get("anchor_text")
                ) or item.text_value
                if text_counts.get(anchor, 0) != 1:
                    continue
                anchor_pos_raw = str(
                    item.item_meta.get("anchor_position")
                    or val_map.get("anchor_position")
                    or "after"
                ).lower()
                anchor_pos: Literal["before", "after"] = (
                    "before" if anchor_pos_raw == "before" else "after"
                )
                factors.append(
                    FactorSpec(
                        factor_id=_slugify(label, used),
                        surface_type=SurfaceType.LANGMEM_STORE_JSON,
                        file_path=rel_path,
                        verbatim_text=proposed_txt,
                        absent_text="",
                        operation=FactorOperation.ADD,
                        anchor_text=anchor,
                        anchor_position=anchor_pos,
                        target_tags=list(dict.fromkeys(tags)),
                        active_slices=active_slices,
                        token_estimate=_est_tokens(proposed_txt),
                    )
                )
            else:
                if text_counts.get(item.text_value, 0) != 1:
                    continue
                factors.append(
                    FactorSpec(
                        factor_id=_slugify(label, used),
                        surface_type=SurfaceType.LANGMEM_STORE_JSON,
                        file_path=rel_path,
                        verbatim_text=item.text_value,
                        absent_text="",
                        operation=FactorOperation.PRUNE,
                        target_tags=list(dict.fromkeys(tags)),
                        active_slices=active_slices,
                        token_estimate=_est_tokens(item.text_value),
                    )
                )
        return factors, locks

    def splice(
        self,
        rel_path: str,
        base_text: str,
        factors: Sequence[FactorSpec],
        locks: Sequence[ImmutableSpan],
        levels: Mapping[str, int],
    ) -> str:
        items = _parse_store_items(rel_path, base_text)
        lock_list = list(locks)
        per_item_edits: dict[int, list[_TextEdit]] = {}
        raw_edits: list[_TextEdit] = []

        # Build expanded raw locklist including JSON-escaped forms for raw-span checks.
        raw_locks: list[ImmutableSpan] = []
        for lk in lock_list:
            raw_locks.append(lk)
            escaped = json.dumps(lk.verbatim_text, ensure_ascii=base_text.isascii())[1:-1]
            if escaped != lk.verbatim_text:
                raw_locks.append(
                    ImmutableSpan(
                        file_path=lk.file_path,
                        verbatim_text=escaped,
                        reason=lk.reason,
                    )
                )

        for factor in factors:
            needle = _factor_search_needle(factor)
            item_hits: list[tuple[int, tuple[int, int]]] = []
            for idx, item in enumerate(items):
                if item.text_value is not None:
                    for rng in _find_ranges(item.text_value, needle):
                        item_hits.append((idx, rng))

            if item_hits:
                if len(item_hits) > 1:
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPAN_AMBIGUOUS,
                        f"Span for {factor.factor_id!r} matched {len(item_hits)} times in {rel_path!r}.",
                        {
                            "factor_id": factor.factor_id,
                            "file_path": rel_path,
                            "matches": len(item_hits),
                        },
                    )
                item_idx, (start, end) = item_hits[0]
                target_item = items[item_idx]
                if _lock_overlaps_item(target_item, lock_list, base_text):
                    raise AgentHarnessError.from_code(
                        ErrorCode.LOCKLIST_VIOLATION,
                        f"Factor {factor.factor_id!r} targets locked LangMem item in {rel_path!r}.",
                        {"factor_id": factor.factor_id, "file_path": rel_path},
                    )
                if (edit := _resolve_factor_edit(factor, start, end, levels)) is not None:
                    per_item_edits.setdefault(item_idx, []).append(edit)
            else:
                # Fallback: raw JSON-level span (e.g., ADD inserting a full item entry)
                raw_hits = _find_ranges(base_text, needle)
                start, end = _check_unique_and_unlocked(
                    raw_hits, base_text, raw_locks, factor.factor_id, rel_path
                )
                if (edit := _resolve_factor_edit(factor, start, end, levels)) is not None:
                    raw_edits.append(edit)

        if not per_item_edits and not raw_edits:
            return base_text

        combined_raw_edits: list[_TextEdit] = list(raw_edits)
        use_ascii = base_text.isascii()
        for item_idx, edits in per_item_edits.items():
            item = items[item_idx]
            if item.text_value is None or item.text_span is None:
                continue
            new_text = _apply_edits(item.text_value, edits, rel_path)
            encoded = json.dumps(new_text, ensure_ascii=use_ascii)
            s_start, s_end = item.text_span
            combined_raw_edits.append(
                (s_start, s_end, encoded, f"item_{item_idx}", s_start, s_end)
            )

        result = _apply_edits(base_text, combined_raw_edits, rel_path)
        try:
            json.loads(result)
        except json.JSONDecodeError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Spliced LangMem store {rel_path!r} is not valid JSON: {exc}",
            ) from exc
        return result

    def build_payload(
        self,
        rel_path: str,
        modified_text: str,
        base_text: str | None,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        rendered_mod = _render_store_context(rel_path, modified_text)
        rendered_base = (
            _render_store_context(rel_path, base_text) if base_text is not None else None
        )

        out_messages = copy.deepcopy(messages)
        out_tools = copy.deepcopy(tools)

        replaced = False
        if base_text:
            for role in ("system", "tool"):
                for msg in out_messages:
                    if msg.get("role") != role or not isinstance(msg.get("content"), str):
                        continue
                    if base_text in msg["content"]:
                        msg["content"] = msg["content"].replace(
                            base_text, modified_text, 1
                        )
                        replaced = True
                        break
                    if rendered_base and rendered_base in msg["content"]:
                        msg["content"] = msg["content"].replace(
                            rendered_base, rendered_mod, 1
                        )
                        replaced = True
                        break
                if replaced:
                    break

        if not replaced:
            stale_header = f"# LangMem Store ({rel_path})"
            for role in ("system", "tool"):
                for msg in out_messages:
                    content = msg.get("content")
                    if (
                        msg.get("role") == role
                        and isinstance(content, str)
                        and stale_header in content
                    ):
                        raise AgentHarnessError.from_code(
                            ErrorCode.SPAN_NOT_FOUND,
                            f"Stale or drifted LangMem store {rel_path!r} already present in {role!r} "
                            "message without verbatim base match; refusing to append duplicate.",
                            {"file_path": rel_path, "role": role, "marker": stale_header},
                        )
            sys_msg = next(
                (
                    m
                    for m in out_messages
                    if m.get("role") == "system" and isinstance(m.get("content"), str)
                ),
                None,
            )
            if sys_msg is not None:
                sys_msg["content"] = (
                    f"{sys_msg['content']}\n\n{rendered_mod}"
                    if sys_msg["content"]
                    else rendered_mod
                )
            else:
                out_messages.insert(0, {"role": "system", "content": rendered_mod})
        return out_messages, out_tools

    def infer_levels(
        self,
        factors: Sequence[FactorSpec],
        patched_text: str,
    ) -> dict[str, int]:
        try:
            items = _parse_store_items("<patched>", patched_text)
        except AgentHarnessError:
            items = []
        item_texts = [it.text_value for it in items if it.text_value is not None]

        levels: dict[str, int] = {}
        for factor in factors:
            if factor.operation == FactorOperation.ADD:
                anchor = factor.anchor_text or ""
                joined = (
                    f"{factor.verbatim_text}{anchor}"
                    if factor.anchor_position == "before"
                    else f"{anchor}{factor.verbatim_text}"
                )
                if any(
                    (anchor and joined in txt) or (not anchor and factor.verbatim_text in txt)
                    for txt in item_texts
                ):
                    levels[factor.factor_id] = 1
                else:
                    levels[factor.factor_id] = _infer_factor_level_in_text(
                        factor, patched_text
                    )
            elif factor.operation == FactorOperation.REPLACE:
                has_new = any(factor.verbatim_text in txt for txt in item_texts)
                has_old = any(factor.absent_text in txt for txt in item_texts)
                if has_new or has_old:
                    if has_new and not has_old:
                        levels[factor.factor_id] = 1
                    elif has_old and not has_new:
                        levels[factor.factor_id] = 0
                    else:
                        levels[factor.factor_id] = (
                            1 if factor.absent_text in factor.verbatim_text else 0
                        )
                else:
                    levels[factor.factor_id] = _infer_factor_level_in_text(
                        factor, patched_text
                    )
            else:
                if item_texts:
                    inferred = 0
                    for txt in item_texts:
                        if _infer_factor_level_in_text(factor, txt) == 1:
                            inferred = 1
                            break
                    if inferred == 0 and factor.verbatim_text in patched_text:
                        inferred = _infer_factor_level_in_text(factor, patched_text)
                    levels[factor.factor_id] = inferred
                else:
                    levels[factor.factor_id] = _infer_factor_level_in_text(
                        factor, patched_text
                    )
        return levels


# ---------------------------------------------------------------------------
# Pure-Python BaseStore Snapshot Helpers (Zero Mandatory SDK Import)
# ---------------------------------------------------------------------------


def _coerce_snapshot_item(raw: Any, idx: int) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        ns = list(_normalize_namespace(raw.get("namespace", ())))
        key = _clean_non_empty_str(raw.get("key"))
        if not key or "value" not in raw:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Store snapshot item[{idx}] must have non-empty 'key' and 'value'.",
            )
        out: dict[str, Any] = {
            "namespace": ns,
            "key": key,
            "value": copy.deepcopy(raw["value"]),
        }
        for ts_key in ("created_at", "updated_at"):
            if raw.get(ts_key) is not None:
                out[ts_key] = str(raw[ts_key])
        return out

    # Duck-typed LangGraph BaseStore Item (has .namespace, .key, .value)
    if hasattr(raw, "namespace") and hasattr(raw, "key") and hasattr(raw, "value"):
        ns = list(_normalize_namespace(getattr(raw, "namespace")))
        key = _clean_non_empty_str(getattr(raw, "key"))
        if not key:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Duck-typed store item[{idx}] has empty key.",
            )
        out = {
            "namespace": ns,
            "key": key,
            "value": copy.deepcopy(getattr(raw, "value")),
        }
        for ts_key in ("created_at", "updated_at"):
            val = getattr(raw, ts_key, None)
            if val is not None:
                out[ts_key] = val.isoformat() if hasattr(val, "isoformat") else str(val)
        return out

    raise AgentHarnessError.from_code(
        ErrorCode.INVALID_SCHEMA,
        f"Unsupported store snapshot item at index {idx}: expected dict or duck-typed Item.",
    )


def export_store_snapshot(
    items: Iterable[Any] | Mapping[str, Any] | Any,
    out_path: Path | str,
    *,
    schema_version: str = "1.0.0",
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Export LangGraph ``BaseStore`` / LangMem items into a deterministic versioned JSON snapshot.

    Accepts a sequence of dicts, duck-typed ``BaseStore`` ``Item`` objects, a
    namespace-keyed dict, or a duck-typed ``BaseStore`` exposing ``list_namespaces()``
    and ``search()`` — with zero mandatory ``langgraph`` / ``langmem`` SDK imports.
    """
    normalized: list[dict[str, Any]] = []

    list_ns_fn = getattr(items, "list_namespaces", None)
    search_fn = getattr(items, "search", None)
    if (
        not isinstance(items, (Mapping, list, tuple, set))
        and callable(list_ns_fn)
        and callable(search_fn)
    ):
        idx = 0
        for ns in list_ns_fn():
            for found in search_fn(ns):
                normalized.append(_coerce_snapshot_item(found, idx))
                idx += 1
    elif isinstance(items, Mapping):
        if "items" in items and isinstance(items["items"], list):
            for idx, entry in enumerate(items["items"]):
                normalized.append(_coerce_snapshot_item(entry, idx))
        else:
            for ns_raw, kv in items.items():
                if not isinstance(kv, Mapping):
                    raise AgentHarnessError.from_code(
                        ErrorCode.INVALID_SCHEMA,
                        f"Namespace {ns_raw!r} must map to a dict of key -> value.",
                    )
                ns = list(_normalize_namespace(ns_raw))
                for k, v in kv.items():
                    normalized.append(
                        {
                            "namespace": ns,
                            "key": str(k),
                            "value": copy.deepcopy(v),
                        }
                    )
    else:
        for idx, entry in enumerate(items):
            normalized.append(_coerce_snapshot_item(entry, idx))

    normalized.sort(key=lambda it: (tuple(it["namespace"]), it["key"]))
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "items": normalized,
    }
    if metadata:
        payload["metadata"] = dict(metadata)

    dest = Path(out_path)
    atomic_write_text(
        dest,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    return dest


def _extract_patch_target_paths(patch_text: str) -> list[str]:
    return [m.group(1).strip() for m in _PATCH_HEADER_RE.finditer(patch_text)]


def _extract_single_file_patch(patch_text: str, target_rel: str) -> bytes:
    """Slice out only the ``diff --git`` section targeting ``target_rel`` from a unified diff."""
    lines = patch_text.splitlines(keepends=True)
    sections: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        if line.startswith("diff --git "):
            if cur:
                sections.append(cur)
            cur = [line]
        elif cur:
            cur.append(line)
    if cur:
        sections.append(cur)
    expected_header = f"diff --git a/{target_rel} b/{target_rel}"
    matched = [
        "".join(sec)
        for sec in sections
        if sec[0].rstrip("\r\n") == expected_header
    ]
    return "".join(matched).encode("utf-8")


def _detect_json_indent(text: str) -> int:
    match = re.search(r"\n( +)\S", text)
    return len(match.group(1)) if match else 2


def _remove_pruned_empty_items_from_snapshot(
    raw_json: str,
    deleted_empty_keys: set[tuple[tuple[str, ...], str]],
) -> str:
    """Remove empty-string pruned items from a LangMem snapshot JSON so disk and store stay consistent."""
    if not deleted_empty_keys:
        return raw_json
    doc = json.loads(raw_json)
    if isinstance(doc, list):
        doc = [
            entry
            for entry in doc
            if not (
                isinstance(entry, Mapping)
                and (
                    _normalize_namespace(entry.get("namespace", ())),
                    _clean_non_empty_str(entry.get("key")) or "",
                )
                in deleted_empty_keys
            )
        ]
    elif isinstance(doc, dict) and isinstance(doc.get("items"), list):
        doc = copy.deepcopy(doc)
        doc["items"] = [
            entry
            for entry in doc["items"]
            if not (
                isinstance(entry, Mapping)
                and (
                    _normalize_namespace(entry.get("namespace", ())),
                    _clean_non_empty_str(entry.get("key")) or "",
                )
                in deleted_empty_keys
            )
        ]
    elif isinstance(doc, dict):
        doc = copy.deepcopy(doc)
        container = (
            doc["namespaces"]
            if isinstance(doc.get("namespaces"), dict)
            else doc
        )
        ignored_meta_keys = frozenset(
            {"schema_version", "version", "metadata", "store_id", "updated_at", "created_at"}
        )
        for ns_raw, ns_map in list(container.items()):
            if ns_raw in ignored_meta_keys or not isinstance(ns_map, dict):
                continue
            ns = _normalize_namespace(ns_raw)
            for item_key in list(ns_map.keys()):
                if (ns, str(item_key)) in deleted_empty_keys:
                    del ns_map[item_key]
    return json.dumps(
        doc,
        indent=_detect_json_indent(raw_json),
        ensure_ascii=raw_json.isascii(),
    ) + ("\n" if raw_json.endswith("\n") else "")


def _snapshot_store_values(
    store: Any,
    keys: Sequence[tuple[tuple[str, ...], str]],
    before_items: Mapping[tuple[tuple[str, ...], str], _StoreItemView],
) -> dict[tuple[tuple[str, ...], str], tuple[bool, Any]]:
    """Capture pre-mutation ``(exists, value)`` per ``(namespace, key)`` for rollback safety."""
    snapshots: dict[tuple[tuple[str, ...], str], tuple[bool, Any]] = {}
    get_fn = getattr(store, "get", None)
    search_fn = getattr(store, "search", None)
    searched_ns_cache: dict[tuple[str, ...], dict[str, Any]] = {}

    for ns, key in keys:
        if callable(get_fn):
            try:
                found = get_fn(ns, key)
                if found is None:
                    snapshots[(ns, key)] = (False, None)
                elif hasattr(found, "value"):
                    snapshots[(ns, key)] = (True, copy.deepcopy(getattr(found, "value")))
                else:
                    snapshots[(ns, key)] = (True, copy.deepcopy(found))
                continue
            except Exception:
                pass
        if callable(search_fn):
            if ns not in searched_ns_cache:
                ns_map: dict[str, Any] = {}
                try:
                    for item in search_fn(ns):
                        if hasattr(item, "key") and hasattr(item, "value"):
                            ns_map[str(getattr(item, "key"))] = copy.deepcopy(
                                getattr(item, "value")
                            )
                        elif isinstance(item, Mapping) and "key" in item and "value" in item:
                            ns_map[str(item["key"])] = copy.deepcopy(item["value"])
                except Exception:
                    ns_map = {}
                searched_ns_cache[ns] = ns_map
            if key in searched_ns_cache[ns]:
                snapshots[(ns, key)] = (True, copy.deepcopy(searched_ns_cache[ns][key]))
                continue
            if ns in searched_ns_cache:
                snapshots[(ns, key)] = (False, None)
                continue
        if (ns, key) in before_items:
            snapshots[(ns, key)] = (True, copy.deepcopy(before_items[(ns, key)].value))
        else:
            snapshots[(ns, key)] = (False, None)
    return snapshots


def _rollback_store_ops(
    store: Any,
    applied_ops: Sequence[tuple[tuple[str, ...], str, bool, Any]],
) -> None:
    """Best-effort reverse rollback of already-applied ``BaseStore`` mutations."""
    put_fn = getattr(store, "put", None)
    delete_fn = getattr(store, "delete", None)
    for ns, key, prev_exists, prev_val in reversed(applied_ops):
        try:
            if prev_exists:
                if callable(put_fn):
                    put_fn(ns, key, copy.deepcopy(prev_val))
            else:
                if callable(delete_fn):
                    delete_fn(ns, key)
        except Exception:
            pass


def apply_verified_store_patch(
    snapshot_path: Path | str,
    verdict_path: Path | str,
    *,
    patch_path: Path | str | None = None,
    campaign_path: Path | str | None = None,
    repo_root: Path | str | None = None,
    base_ref: str = "HEAD",
    min_tier: EvidenceTier | str = EvidenceTier.CONFIRMATION_VALIDATED,
    store: Any = None,
    out_path: Path | str | None = None,
    allow_unverified_bundle: bool = False,
) -> dict[str, Any]:
    """Fail-closed offline verification + transactional patch application for a LangMem store snapshot.

    Refuses unpromoted, unsafe, or hash-mismatched verdicts. Requires ``campaign_path``
    and ``repo_root`` by default so full cryptographic bundle, schema, and locklist
    verification runs before mutating disk or ``store`` (set ``allow_unverified_bundle=True``
    only for explicit offline opt-out). When a duck-typed ``BaseStore`` (exposing
    ``put(namespace, key, value)`` and ``delete(namespace, key)``) is provided, syncs
    mutations transactionally with rollback on error before writing the cleaned snapshot.
    """
    snap_file = Path(snapshot_path)
    if not snap_file.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Store snapshot file not found: {snap_file}",
        )
    v_file = Path(verdict_path)
    if not v_file.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Verdict file not found: {v_file}",
        )

    try:
        verdict = VerdictV1.model_validate_json(v_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Invalid VerdictV1 JSON in {v_file}: {exc}",
        ) from exc

    eff_min_tier = (
        min_tier if isinstance(min_tier, EvidenceTier) else EvidenceTier(str(min_tier))
    )

    if not verdict.safety_passed or verdict.safety_regressions > 0:
        raise AgentHarnessError.from_code(
            ErrorCode.SAFETY_REGRESSION,
            "Refusing to apply store patch: verdict failed safety gates.",
        )
    if verdict.failure_codes:
        raise AgentHarnessError.from_code(
            verdict.failure_codes[0],
            f"Refusing to apply store patch: verdict has failure_codes={[c.value for c in verdict.failure_codes]}.",
        )
    if not verdict.promotable:
        raise AgentHarnessError.from_code(
            ErrorCode.INSUFFICIENT_EVIDENCE,
            "Refusing to apply store patch: verdict.promotable is False.",
        )
    if not verdict.meets_min_tier(eff_min_tier):
        raise AgentHarnessError.from_code(
            ErrorCode.TIER_BELOW_MINIMUM,
            f"Verdict tier {verdict.evidence_tier.value!r} is below required {eff_min_tier.value!r}.",
        )

    resolved_patch: Path | None = (
        Path(patch_path)
        if patch_path is not None
        else (v_file.parent / "candidate.patch")
    )
    if resolved_patch is None or not resolved_patch.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Verified candidate.patch not found at {resolved_patch}.",
        )

    patch_bytes = resolved_patch.read_bytes()
    actual_patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    if actual_patch_sha != verdict.candidate_patch_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "candidate.patch SHA-256 does not match verdict.candidate_patch_sha256.",
            {
                "expected": verdict.candidate_patch_sha256,
                "actual": actual_patch_sha,
            },
        )

    campaign = None
    if campaign_path is None or repo_root is None:
        if not allow_unverified_bundle:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "apply_verified_store_patch requires both campaign_path and repo_root for full "
                "cryptographic bundle and locklist verification (pass allow_unverified_bundle=True "
                "only for explicit offline opt-out).",
                {
                    "has_campaign_path": campaign_path is not None,
                    "has_repo_root": repo_root is not None,
                },
            )
    else:
        campaign = load_campaign_yaml(Path(campaign_path))
        verify_promotion_artifacts(
            Path(repo_root),
            campaign,
            verdict,
            resolved_patch,
            base_ref=base_ref,
            min_tier=eff_min_tier,
        )

    base_text = snap_file.read_text(encoding="utf-8")
    before_items = {
        (it.namespace, it.key): it
        for it in _parse_store_items(snap_file.name, base_text)
    }

    patch_text = patch_bytes.decode("utf-8")
    if patch_text.strip():
        targets = _extract_patch_target_paths(patch_text)
        matched_rel: str | None = None
        if repo_root is not None:
            resolved_root = Path(repo_root).resolve()
            resolved_snap = snap_file.resolve()
            if resolved_snap.is_relative_to(resolved_root):
                exact_rel = resolved_snap.relative_to(resolved_root).as_posix()
                if exact_rel in targets:
                    matched_rel = exact_rel
                elif campaign is not None and exact_rel in campaign.artifact_paths:
                    matched_rel = None
                else:
                    raise AgentHarnessError.from_code(
                        ErrorCode.ARTIFACT_HASH_MISMATCH,
                        f"candidate.patch does not target repo-relative snapshot {exact_rel!r} (targets={targets}).",
                        {"snapshot_rel_path": exact_rel, "targets": targets},
                    )
            else:
                name_matches = [t for t in targets if Path(t).name == snap_file.name]
                if len(name_matches) > 1:
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPAN_AMBIGUOUS,
                        f"Snapshot basename {snap_file.name!r} ambiguously matches multiple patch targets: {name_matches}.",
                        {"snapshot_name": snap_file.name, "matches": name_matches},
                    )
                if len(name_matches) == 1:
                    matched_rel = name_matches[0]
                elif campaign is not None and any(
                    Path(p).name == snap_file.name for p in campaign.artifact_paths
                ):
                    matched_rel = None
                else:
                    raise AgentHarnessError.from_code(
                        ErrorCode.ARTIFACT_HASH_MISMATCH,
                        f"candidate.patch does not target snapshot {snap_file.name!r} (targets={targets}).",
                    )
        else:
            name_matches = [t for t in targets if Path(t).name == snap_file.name]
            if len(name_matches) > 1:
                raise AgentHarnessError.from_code(
                    ErrorCode.SPAN_AMBIGUOUS,
                    f"Snapshot basename {snap_file.name!r} ambiguously matches multiple patch targets: {name_matches}.",
                    {"snapshot_name": snap_file.name, "matches": name_matches},
                )
            if not name_matches:
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"candidate.patch does not target snapshot {snap_file.name!r} (targets={targets}).",
                )
            matched_rel = name_matches[0]

        if matched_rel is not None:
            single_patch_bytes = _extract_single_file_patch(patch_text, matched_rel)
            patched_map = _apply_patch_in_temp_dir(
                {matched_rel: base_text},
                single_patch_bytes,
                allowed_patch_paths={matched_rel},
            )
            new_text = patched_map[matched_rel]
        else:
            new_text = base_text
    else:
        new_text = base_text

    after_items = {
        (it.namespace, it.key): it
        for it in _parse_store_items(snap_file.name, new_text)
    }

    added_keys: list[str] = []
    updated_keys: list[str] = []
    deleted_keys: list[str] = []
    deleted_empty_keys: set[tuple[tuple[str, ...], str]] = set()
    planned_store_ops: list[tuple[str, tuple[str, ...], str, Any]] = []

    all_keys = sorted(set(before_items) | set(after_items))
    for ns, key in all_keys:
        label = f"{'/'.join(ns)}::{key}" if ns else key
        b_item = before_items.get((ns, key))
        a_item = after_items.get((ns, key))
        if b_item is None and a_item is not None:
            added_keys.append(label)
            planned_store_ops.append(("put", ns, key, copy.deepcopy(a_item.value)))
        elif a_item is None and b_item is not None:
            deleted_keys.append(label)
            planned_store_ops.append(("delete", ns, key, None))
        elif b_item is not None and a_item is not None and b_item.value != a_item.value:
            if a_item.text_value is not None and not a_item.text_value.strip():
                deleted_keys.append(label)
                deleted_empty_keys.add((ns, key))
                planned_store_ops.append(("delete", ns, key, None))
            else:
                updated_keys.append(label)
                planned_store_ops.append(("put", ns, key, copy.deepcopy(a_item.value)))

    cleaned_text = _remove_pruned_empty_items_from_snapshot(
        new_text, deleted_empty_keys
    )
    cleaned_items = _parse_store_items(snap_file.name, cleaned_text)

    dest = Path(out_path) if out_path is not None else snap_file
    applied_ops: list[tuple[tuple[str, ...], str, bool, Any]] = []

    if store is not None and planned_store_ops:
        affected_keys = [(ns, key) for _, ns, key, _ in planned_store_ops]
        pre_snapshots = _snapshot_store_values(store, affected_keys, before_items)
        put_fn = getattr(store, "put", None)
        delete_fn = getattr(store, "delete", None)
        try:
            for op, ns, key, val in planned_store_ops:
                prev_exists, prev_val = pre_snapshots[(ns, key)]
                if op == "put" and callable(put_fn):
                    put_fn(ns, key, copy.deepcopy(val))
                    applied_ops.append((ns, key, prev_exists, prev_val))
                elif op == "delete" and callable(delete_fn):
                    delete_fn(ns, key)
                    applied_ops.append((ns, key, prev_exists, prev_val))
        except Exception:
            _rollback_store_ops(store, applied_ops)
            raise

    try:
        atomic_write_text(dest, cleaned_text)
    except Exception:
        if store is not None and applied_ops:
            _rollback_store_ops(store, applied_ops)
        raise

    return {
        "verified": True,
        "verdict_sha256": verdict.verdict_sha256(),
        "candidate_patch_sha256": actual_patch_sha,
        "snapshot_path": str(dest),
        "items_total": len(cleaned_items),
        "added_keys": added_keys,
        "updated_keys": updated_keys,
        "deleted_keys": deleted_keys,
        "synced_to_store": store is not None,
    }


__all__ = [
    "LangGraphTraceAdapter",
    "LangMemSurfaceAdapter",
    "import_langgraph_traces",
    "export_store_snapshot",
    "apply_verified_store_patch",
]
