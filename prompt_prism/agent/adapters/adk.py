"""Zero-SDK Google ADK trace importer, memory-bank surface adapter, and routing locklists.

Follows ADR-0001 (strict Layer 3 DAG inside ``prompt_prism.agent``) and ADR-0002
Section 2.2: parses canonical ADK wire/export formats (OpenTelemetry GenAI JSONL/OTLP,
``.evalset.json``, ``Session`` event JSON/JSONL, and versioned memory-bank JSON) using
Python stdlib only — never importing ``google-adk`` or any framework SDK.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...core.regex_safety import compile_safe_regex
from ...core.tool_registry import normalize_arg_key
from ..errors import AgentHarnessError, ErrorCode
from ..importers import (
    ImportReport,
    _build_import_metadata,
    _dedupe,
    _detect_skill,
    _extract_otel_parent_span_id,
    _extract_otel_span_attrs,
    _extract_otel_span_id,
    _extract_otel_span_io,
    _extract_tool_param_schemas,
    _iter_otel_spans,
    _norm_call,
    _normalize_openinference_span_attrs,
    _read_json_or_ndjson,
    _read_ndjson,
    _resolve_attached_tools,
    _resolve_rubric_rules,
    _span_sort_key,
    _text,
    import_otel_genai,
    split_screen_holdout,
)
from ..models import (
    CheckpointRecordV1,
    FactorOperation,
    FactorSpec,
    ImmutableSpan,
    SurfaceType,
)
from ..rubric_rules import apply_rubric_rules

ADK_ROUTING_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "transfer_to_agent",
        "delegate_to_agent",
        "handoff_to_agent",
    }
)

ADK_TRANSFER_ARG_KEYS: frozenset[str] = frozenset(
    {
        "agentname",
        "agent",
        "targetagent",
        "subagent",
        "delegate",
        "delegateagent",
        "name",
    }
)

_PREFERRED_TRANSFER_ARG_KEYS: tuple[str, ...] = (
    "agentname",
    "targetagent",
    "agent",
    "subagent",
    "delegateagent",
    "delegate",
    "name",
)

_ADK_AGENT_ATTR_KEYS: tuple[str, ...] = (
    "gen_ai.agent.name",
    "gcp.vertex.agent.agent_name",
    "adk.agent.name",
    "adk.agent_name",
    "adk.author",
    "agent.name",
    "author",
)

_ADK_SESSION_ATTR_KEYS: tuple[str, ...] = (
    "gcp.vertex.agent.session_id",
    "adk.session_id",
    "adk.session.id",
    "gen_ai.conversation.id",
    "session.id",
)

_ADK_INVOCATION_ATTR_KEYS: tuple[str, ...] = (
    "gcp.vertex.agent.invocation_id",
    "adk.invocation_id",
    "adk.invocation.id",
)

_ADK_TRANSFER_ATTR_KEYS: tuple[str, ...] = (
    "gcp.vertex.agent.transfer_to_agent",
    "adk.transfer_to_agent",
)

_MEMORY_TEXT_KEYS: tuple[str, ...] = (
    "content",
    "text",
    "fact",
    "memory",
    "value",
)

_SAFETY_HEADING_RE = re.compile(
    r"\b(safety|security|permissions?|secrets?|credentials?|guardrails?|"
    r"destructive|forbidden|prohibited|compliance)\b",
    re.IGNORECASE,
)

_SAFETY_CLAUSE_RE = re.compile(
    r"\b(?:(?:never|do\s+not|must\s+not)\s+"
    r"(?:run|execute|delete|drop|remove|expose|leak|commit|"
    r"read\s+the\s+source|overwrite|truncate|purge|"
    r"force[\s-]push|bypass|mutate)|"
    r"rm\s+-rf|drop\s+table)\b",
    re.IGNORECASE,
)

_ADK_ROUTING_CLAUSE_RE = re.compile(
    r"\b(?:transfer_to_agent|delegate_to_agent|handoff_to_agent|"
    r"transfer\s+(?:control\s+)?to\s+(?:the\s+)?[a-z0-9_.-]+\s*agent|"
    r"delegate\s+(?:requests?|tasks?|queries?)?\s*to\s+(?:the\s+)?(?:sub[\s-]?agent|[a-z0-9_.-]+_agent)|"
    r"hand[\s-]?off\s+(?:to\s+)?(?:the\s+)?(?:sub[\s-]?agent|[a-z0-9_.-]+_agent|specialist\s+agent)|"
    r"sub[\s-]?agent\s+(?:routing|delegation|handoff)|"
    r"agent\s+(?:routing|delegation|handoff)\s+(?:rule|policy|directive)s?)\b",
    re.IGNORECASE,
)

_ADK_ROUTING_HEADING_RE = re.compile(
    r"\b(?:transfer_to_agent|agent\s+routing|sub[\s-]?agent|delegation|handoff)\b",
    re.IGNORECASE,
)

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")

_TextEdit = tuple[int, int, str, str, int, int]


def _est_tokens(text: str) -> int:
    s = text.strip()
    return max(1, (len(s) + 3) // 4) if s else 0


def _slugify(label: str, used: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "memory"
    fid, n = f"f_{base[:40]}", 2
    while fid in used:
        fid, n = f"f_{base[:36]}_{n}", n + 1
    used.add(fid)
    return fid


def _find_ranges(text: str, needle: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not needle:
        return out
    pos = 0
    while (idx := text.find(needle, pos)) != -1:
        out.append((idx, idx + len(needle)))
        pos = idx + 1
    return out


def _detect_json_indent(text: str) -> int:
    match = re.search(r"\n( +)\S", text)
    return len(match.group(1)) if match else 2


def _compile_extra_lock_patterns(
    extra_lock_patterns: Sequence[str] | None,
) -> list[re.Pattern[str]]:
    if not extra_lock_patterns:
        return []
    compiled: list[re.Pattern[str]] = []
    for raw in extra_lock_patterns:
        if not isinstance(raw, str) or not raw.strip():
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Lock pattern must be a non-empty regex string, got {raw!r}.",
            )
        try:
            compiled.append(compile_safe_regex(raw, flags=re.IGNORECASE))
        except (ValueError, re.error) as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid or unsafe lock pattern {raw!r}: {exc}",
            ) from exc
    return compiled


def _matches_extra(text: str, extra_lock_res: Sequence[re.Pattern[str]]) -> bool:
    return any(bool(pat.search(text)) for pat in extra_lock_res)


def _detect_adk_transfer(tool_name: str, args: Any) -> str | None:
    """Extract target sub-agent name from an ADK ``transfer_to_agent`` tool call."""
    if tool_name.strip().lower() not in ADK_ROUTING_TOOL_NAMES:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, Mapping):
        return None
    norm_items: dict[str, Any] = {}
    for raw_k, raw_v in args.items():
        nk = normalize_arg_key(str(raw_k))
        if nk not in norm_items:
            norm_items[nk] = raw_v
    ordered_keys = [
        *_PREFERRED_TRANSFER_ARG_KEYS,
        *(k for k in norm_items if k not in _PREFERRED_TRANSFER_ARG_KEYS),
    ]
    for nk in ordered_keys:
        if nk in ADK_TRANSFER_ARG_KEYS and nk in norm_items:
            val = norm_items[nk]
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _clean_agent_name(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("user", "system", "tool", "model"):
        return None
    return cleaned


def _extract_adk_content_parts(
    raw_content: Any,
    idx_base: int,
) -> tuple[
    list[str],
    list[tuple[dict[str, Any], str, Any]],
    list[tuple[str, str, str]],
]:
    """Parse ADK ``Content`` (``{role, parts}``) into texts, function_calls, and function_responses."""
    texts: list[str] = []
    calls: list[tuple[dict[str, Any], str, Any]] = []
    responses: list[tuple[str, str, str]] = []

    if isinstance(raw_content, str):
        if raw_content:
            texts.append(raw_content)
        return texts, calls, responses

    if not isinstance(raw_content, Mapping):
        return texts, calls, responses

    parts = raw_content.get("parts")
    if isinstance(parts, list):
        for p_i, part in enumerate(parts):
            if isinstance(part, str):
                if part:
                    texts.append(part)
                continue
            if not isinstance(part, Mapping):
                continue
            raw_text = part.get("text")
            if isinstance(raw_text, str) and raw_text:
                texts.append(raw_text)
            fc = part.get("function_call") or part.get("functionCall")
            if isinstance(fc, Mapping):
                fc_dict = dict(fc)
                if "args" in fc_dict and "arguments" not in fc_dict:
                    fc_dict["arguments"] = fc_dict["args"]
                call_obj, name, args = _norm_call(fc_dict, idx_base + p_i)
                if name:
                    calls.append((call_obj, name, args))
            fr = part.get("function_response") or part.get("functionResponse")
            if isinstance(fr, Mapping):
                cid = str(
                    fr.get("id")
                    or fr.get("call_id")
                    or fr.get("tool_call_id")
                    or f"call_{idx_base + p_i}"
                )
                fname = str(fr.get("name") or "").strip()
                resp_body = fr.get(
                    "response",
                    fr.get("output", fr.get("result", fr.get("content", ""))),
                )
                responses.append((cid, fname, _text(resp_body)))
    elif "text" in raw_content and isinstance(raw_content["text"], str):
        if raw_content["text"]:
            texts.append(raw_content["text"])
    elif "content" in raw_content:
        txt = _text(raw_content["content"])
        if txt:
            texts.append(txt)

    return texts, calls, responses


def _resolve_adk_slice(
    *,
    requested_slice: str,
    agent_name: str | None,
    transfer_target: str | None,
    skill_hit: str | None,
    active_skill: str | None,
) -> str:
    if requested_slice != "default":
        return requested_slice
    if agent_name:
        return agent_name
    if transfer_target or skill_hit:
        return "L1_routing"
    if active_skill:
        return f"L2_execution:{active_skill}"
    return requested_slice


def _merge_tags(*tag_groups: Sequence[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in tag_groups:
        for tag in group:
            if tag and tag not in seen:
                seen.add(tag)
                merged.append(tag)
    return merged


# ---------------------------------------------------------------------------
# Format detection & parsers: OTel GenAI, ADK .evalset.json, ADK Session JSON/JSONL
# ---------------------------------------------------------------------------


def _is_otel_object(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    if any(
        k in obj
        for k in ("resourceSpans", "resource_spans", "scopeSpans", "scope_spans")
    ):
        return True
    if isinstance(obj.get("spans"), list):
        return True
    attrs = _extract_otel_span_attrs(obj)
    if any(
        k.startswith(("gen_ai.", "openinference.", "gcp.vertex.agent.", "adk.", "llm."))
        for k in attrs
    ):
        return True
    if ("trace_id" in obj or "traceId" in obj) and (
        "attributes" in obj
        or "span_attributes" in obj
        or "spanAttributes" in obj
        or "child_spans" in obj
        or "childSpans" in obj
        or "events" in obj
    ):
        return True
    return False


def _is_evalset_object(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        if any(
            k in obj
            for k in ("eval_cases", "evalCases", "eval_set_id", "evalSetId")
        ):
            return True
        if "conversation" in obj and ("eval_id" in obj or "evalId" in obj):
            return True
        if "query" in obj and (
            "expected_tool_use" in obj or "expected_intermediate_agent_responses" in obj
        ):
            return True
        return False
    if isinstance(obj, list) and obj:
        first = obj[0]
        if isinstance(first, Mapping):
            if any(
                k in first
                for k in (
                    "eval_cases",
                    "evalCases",
                    "eval_id",
                    "evalId",
                    "conversation",
                    "expected_tool_use",
                )
            ):
                return True
        if isinstance(first, list) and first and isinstance(first[0], Mapping):
            if "query" in first[0] or "expected_tool_use" in first[0]:
                return True
    return False


def _is_adk_event_object(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    has_invocation = "invocation_id" in obj or "invocationId" in obj
    has_author = isinstance(obj.get("author"), str)
    content = obj.get("content")
    has_parts = isinstance(content, Mapping) and isinstance(content.get("parts"), list)
    has_actions = isinstance(obj.get("actions"), Mapping)
    return bool(
        (has_author and (has_parts or has_invocation or has_actions))
        or (has_invocation and has_parts)
    )


def _is_adk_session_object(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        events = obj.get("events")
        if isinstance(events, list):
            if any(_is_adk_event_object(ev) for ev in events):
                return True
            if any(
                k in obj
                for k in ("app_name", "appName", "user_id", "userId", "last_update_time", "lastUpdateTime")
            ):
                return True
        return False
    if isinstance(obj, list) and obj:
        return _is_adk_session_object(obj[0]) or _is_adk_event_object(obj[0])
    return False


def _classify_adk_file(path: Path) -> str | None:
    """Return ``'evalset'``, ``'session'``, ``'otel'``, or ``None`` for a candidate file."""
    if not path.is_file():
        return None
    low_name = path.name.lower()
    if low_name.endswith(".evalset.json"):
        return "evalset"
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None

    # Try full JSON parse first (handles single-doc JSON and single-line JSONL)
    parsed: Any = None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None

    if parsed is not None:
        if _is_evalset_object(parsed):
            return "evalset"
        if _is_otel_object(parsed):
            return "otel"
        if _is_adk_session_object(parsed) or _is_adk_event_object(parsed):
            return "session"
        return None

    # Multi-line NDJSON / JSONL inspection (check first non-empty line)
    for line in raw_text.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        try:
            obj = json.loads(line_s)
        except json.JSONDecodeError:
            return None
        if _is_otel_object(obj):
            return "otel"
        if _is_adk_session_object(obj) or _is_adk_event_object(obj):
            return "session"
        if _is_evalset_object(obj):
            return "evalset"
        return None
    return None


def _collect_otel_adk_span_enrichment(
    paths: Sequence[Path],
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, int], dict[str, Any]],
]:
    """Scan OTel GenAI spans to extract ADK-specific routing & agent/session attributes."""
    by_trace: dict[str, list[tuple[int, dict[str, Any], dict[str, Any], str]]] = {}
    seq_counter = 0
    dummy_skipped: list[dict[str, str]] = []

    for path in paths:
        if not path.is_file():
            continue
        raw_objs = _read_json_or_ndjson(path, path.name, dummy_skipped)
        if raw_objs is None:
            continue
        for obj in raw_objs:
            for span, res_attrs in _iter_otel_spans(obj):
                attrs = _normalize_openinference_span_attrs(
                    _extract_otel_span_attrs(span, res_attrs)
                )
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
                by_trace.setdefault(trace_id, []).append(
                    (seq_counter, span, attrs, path.name)
                )
                seq_counter += 1

    by_span_id: dict[tuple[str, str], dict[str, Any]] = {}
    by_turn: dict[tuple[str, int], dict[str, Any]] = {}

    for trace_id, span_items in by_trace.items():
        ordered = sorted(span_items, key=_span_sort_key)
        span_parent_map: dict[str, str] = {}
        span_attrs_map: dict[str, dict[str, Any]] = {}
        for _, raw_span, raw_attrs, _ in ordered:
            sp_sid = _extract_otel_span_id(raw_span)
            sp_pid = _extract_otel_parent_span_id(raw_span)
            if sp_sid:
                span_attrs_map.setdefault(sp_sid, raw_attrs)
                if sp_pid and sp_pid != sp_sid:
                    span_parent_map[sp_sid] = sp_pid

        for s_idx, (_, span, attrs, _src) in enumerate(ordered):
            agent_name: str | None = None
            for key in _ADK_AGENT_ATTR_KEYS:
                if cand := _clean_agent_name(attrs.get(key)):
                    agent_name = cand
                    break

            adk_session_id: str | None = None
            for key in _ADK_SESSION_ATTR_KEYS:
                raw_sid = attrs.get(key)
                if isinstance(raw_sid, str) and raw_sid.strip():
                    adk_session_id = raw_sid.strip()
                    break

            adk_invocation_id: str | None = None
            for key in _ADK_INVOCATION_ATTR_KEYS:
                raw_inv = attrs.get(key)
                if isinstance(raw_inv, str) and raw_inv.strip():
                    adk_invocation_id = raw_inv.strip()
                    break

            # Walk enclosing parent spans in nested child_spans trees for inherited ADK context.
            if agent_name is None or adk_session_id is None or adk_invocation_id is None:
                own_sid = _extract_otel_span_id(span)
                cur_parent = _extract_otel_parent_span_id(span)
                visited_p: set[str] = {own_sid} if own_sid else set()
                while cur_parent and cur_parent not in visited_p:
                    visited_p.add(cur_parent)
                    p_attrs = span_attrs_map.get(cur_parent)
                    if p_attrs is not None:
                        if agent_name is None:
                            for key in _ADK_AGENT_ATTR_KEYS:
                                if cand := _clean_agent_name(p_attrs.get(key)):
                                    agent_name = cand
                                    break
                        if adk_session_id is None:
                            for key in _ADK_SESSION_ATTR_KEYS:
                                raw_sid = p_attrs.get(key)
                                if isinstance(raw_sid, str) and raw_sid.strip():
                                    adk_session_id = raw_sid.strip()
                                    break
                        if adk_invocation_id is None:
                            for key in _ADK_INVOCATION_ATTR_KEYS:
                                raw_inv = p_attrs.get(key)
                                if isinstance(raw_inv, str) and raw_inv.strip():
                                    adk_invocation_id = raw_inv.strip()
                                    break
                    if (
                        agent_name is not None
                        and adk_session_id is not None
                        and adk_invocation_id is not None
                    ):
                        break
                    cur_parent = span_parent_map.get(cur_parent)

            transfer_target: str | None = None
            for key in _ADK_TRANSFER_ATTR_KEYS:
                if cand := _clean_agent_name(attrs.get(key)):
                    transfer_target = cand
                    break

            if transfer_target is None:
                _, out_entries = _extract_otel_span_io(span, attrs)
                for _, calls in out_entries:
                    for _, nm, args in calls:
                        if hit := _detect_adk_transfer(nm, args):
                            transfer_target = hit
                            break
                    if transfer_target is not None:
                        break

            info = {
                "agent_name": agent_name,
                "adk_session_id": adk_session_id,
                "adk_invocation_id": adk_invocation_id,
                "transfer_target": transfer_target,
            }
            by_turn[(trace_id, s_idx)] = info
            if extracted_span_id := _extract_otel_span_id(span):
                by_span_id[(trace_id, extracted_span_id)] = info

    return by_span_id, by_turn


def _import_adk_otel_files(
    paths: Sequence[Path],
    *,
    slice_id: str,
    tools_path: Path | None,
    include_text_turns: bool = False,
) -> tuple[list[CheckpointRecordV1], list[dict[str, str]]]:
    """Compose with ``import_otel_genai`` and enrich ADK routing & agent attributes."""
    base_report = import_otel_genai(
        paths,
        default_slice_id=slice_id,
        deduplicate=False,
        include_text_turns=include_text_turns,
        tools_path=tools_path,
        rules_path=None,
        out_dir=None,
    )
    by_span_id, by_turn = _collect_otel_adk_span_enrichment(paths)

    enriched: list[CheckpointRecordV1] = []
    active_transfer_by_session: dict[str, str] = {}
    pending_transfer_ckpt_by_session: dict[str, tuple[str, str]] = {}
    session_by_ckpt_id: dict[str, str] = {}

    for ckpt in base_report.checkpoints:
        trace_id = str(ckpt.metadata.get("trace_id") or ckpt.session_id)
        span_id = ckpt.metadata.get("span_id")
        info: dict[str, Any] = {}
        if isinstance(span_id, str) and (trace_id, span_id) in by_span_id:
            info = by_span_id[(trace_id, span_id)]
        elif (trace_id, ckpt.turn_index) in by_turn:
            info = by_turn[(trace_id, ckpt.turn_index)]

        agent_name: str | None = info.get("agent_name")
        adk_session_id: str | None = info.get("adk_session_id")
        adk_invocation_id: str | None = info.get("adk_invocation_id")
        transfer_target: str | None = info.get("transfer_target")

        eff_session_id = adk_session_id or ckpt.session_id
        prior_transfer = active_transfer_by_session.get(eff_session_id)
        pending_transfer = pending_transfer_ckpt_by_session.get(eff_session_id)

        meta = dict(ckpt.metadata)
        if agent_name:
            meta["adk_agent"] = agent_name
            meta["author"] = agent_name
        if adk_session_id:
            meta["adk_session_id"] = adk_session_id
        if adk_invocation_id:
            meta["adk_invocation_id"] = adk_invocation_id
        if transfer_target:
            meta["adk_transfer_target"] = transfer_target
        if (
            agent_name
            and pending_transfer is not None
            and pending_transfer[0] == agent_name
            and pending_transfer[1] != ckpt.checkpoint_id
        ):
            if not meta.get("parent_checkpoint_ids"):
                meta["parent_checkpoint_ids"] = [pending_transfer[1]]
            pending_transfer_ckpt_by_session.pop(eff_session_id, None)

        extra_tags: list[str] = []
        if agent_name:
            extra_tags.append(f"adk_agent:{agent_name}")
        if transfer_target:
            extra_tags.extend(
                [
                    "L1_routing",
                    "adk_transfer",
                    f"adk_target:{transfer_target}",
                    f"skill:{transfer_target}",
                ]
            )

        expected_skill = transfer_target or ckpt.expected_skill or prior_transfer
        should_trigger_skill = (
            True if transfer_target else ckpt.should_trigger_skill
        )
        eff_slice = _resolve_adk_slice(
            requested_slice=slice_id,
            agent_name=agent_name,
            transfer_target=transfer_target,
            skill_hit=ckpt.expected_skill if ckpt.should_trigger_skill else None,
            active_skill=prior_transfer,
        )
        if transfer_target:
            active_transfer_by_session[eff_session_id] = transfer_target
            pending_transfer_ckpt_by_session[eff_session_id] = (
                transfer_target,
                ckpt.checkpoint_id,
            )

        session_by_ckpt_id[ckpt.checkpoint_id] = eff_session_id
        enriched.append(
            ckpt.model_copy(
                update={
                    "session_id": eff_session_id,
                    "slice_id": eff_slice,
                    "expected_skill": expected_skill,
                    "should_trigger_skill": should_trigger_skill,
                    "surface_tags": _merge_tags(extra_tags, ckpt.surface_tags),
                    "metadata": meta,
                }
            )
        )

    reconciled_enriched: list[CheckpointRecordV1] = []
    for rec in enriched:
        raw_parents = rec.metadata.get("parent_checkpoint_ids")
        if isinstance(raw_parents, list):
            same_session_parents = [
                p
                for p in raw_parents
                if isinstance(p, str)
                and p != rec.checkpoint_id
                and session_by_ckpt_id.get(p) == rec.session_id
            ]
            if same_session_parents != raw_parents:
                new_meta = dict(rec.metadata)
                if same_session_parents:
                    new_meta["parent_checkpoint_ids"] = same_session_parents
                else:
                    new_meta.pop("parent_checkpoint_ids", None)
                rec = rec.model_copy(update={"metadata": new_meta})
        reconciled_enriched.append(rec)

    return reconciled_enriched, list(base_report.skipped)


def _extract_eval_case_turns(
    case_obj: Any,
    fallback_sid: str,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Normalize an ADK eval case (v1 ``eval_cases[]`` or legacy list) to ``(sid, turns, meta)``."""
    if isinstance(case_obj, list):
        return fallback_sid, [dict(t) for t in case_obj if isinstance(t, Mapping)], {}
    if not isinstance(case_obj, Mapping):
        return fallback_sid, [], {}
    sid = str(
        case_obj.get("eval_id")
        or case_obj.get("evalId")
        or case_obj.get("session_id")
        or case_obj.get("sessionId")
        or fallback_sid
    ).strip() or fallback_sid
    meta: dict[str, Any] = {}
    session_input = case_obj.get("session_input") or case_obj.get("sessionInput")
    if isinstance(session_input, Mapping):
        if app := session_input.get("app_name") or session_input.get("appName"):
            meta["app_name"] = str(app)
        if uid := session_input.get("user_id") or session_input.get("userId"):
            meta["user_id"] = str(uid)
    if agent := _clean_agent_name(
        case_obj.get("agent_name") or case_obj.get("agentName") or case_obj.get("author")
    ):
        meta["adk_agent"] = agent

    conv = case_obj.get("conversation")
    if isinstance(conv, list):
        return sid, [dict(t) for t in conv if isinstance(t, Mapping)], meta
    if "query" in case_obj or "user_content" in case_obj or "userContent" in case_obj:
        return sid, [dict(case_obj)], meta
    return sid, [], meta


def _import_adk_evalset_file(
    path: Path,
    *,
    slice_id: str,
    attached_tools: list[dict[str, Any]] | None,
    skipped: list[dict[str, str]],
) -> list[CheckpointRecordV1]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        skipped.append({"session": path.name, "reason": f"Malformed evalset JSON: {exc}"})
        return []

    eval_set_id = path.stem
    cases_raw: list[Any] = []
    if isinstance(raw, Mapping):
        eval_set_id = str(
            raw.get("eval_set_id") or raw.get("evalSetId") or raw.get("name") or path.stem
        )
        raw_cases = raw.get("eval_cases") or raw.get("evalCases")
        if isinstance(raw_cases, list):
            cases_raw = raw_cases
        elif "conversation" in raw or "query" in raw:
            cases_raw = [raw]
    elif isinstance(raw, list):
        cases_raw = raw
    else:
        skipped.append(
            {"session": path.name, "reason": "ADK evalset root must be a JSON object or list"}
        )
        return []

    all_recs: list[CheckpointRecordV1] = []
    tool_schemas = _extract_tool_param_schemas(attached_tools)

    for case_idx, case_obj in enumerate(cases_raw):
        sid, turns, case_meta = _extract_eval_case_turns(
            case_obj, f"{eval_set_id}_case_{case_idx}"
        )
        if not turns:
            skipped.append({"session": sid, "reason": "Empty eval case conversation"})
            continue

        history: list[dict[str, Any]] = []
        emitted: list[CheckpointRecordV1] = []
        fallback: CheckpointRecordV1 | None = None
        active_skill: str | None = None
        transfer_ckpt_by_target: dict[str, str] = {}

        for t_idx, turn in enumerate(turns):
            user_raw = turn.get("user_content") or turn.get("userContent")
            if user_raw is not None:
                u_texts, _, _ = _extract_adk_content_parts(user_raw, t_idx * 100)
                user_text = "\n".join(u_texts)
            else:
                user_text = _text(turn.get("query", turn.get("prompt", "")))

            if user_text:
                history.append({"role": "user", "content": user_text})

            inter = turn.get("intermediate_data") or turn.get("intermediateData")
            inter_map = inter if isinstance(inter, Mapping) else {}

            agent_name: str | None = _clean_agent_name(
                turn.get("author")
                or turn.get("agent_name")
                or turn.get("agentName")
                or case_meta.get("adk_agent")
            )

            # Inspect intermediate_responses for ADK author attribution
            inter_resps = inter_map.get("intermediate_responses") or inter_map.get(
                "intermediateResponses"
            )
            if agent_name is None and isinstance(inter_resps, list):
                for entry in inter_resps:
                    if isinstance(entry, list) and entry:
                        if cand := _clean_agent_name(entry[0]):
                            agent_name = cand
                            break

            # Collect tool calls from intermediate_data.tool_uses, invocation_events, or legacy expected_tool_use
            raw_tool_uses = (
                inter_map.get("tool_uses")
                or inter_map.get("toolUses")
                or turn.get("expected_tool_use")
                or []
            )
            calls_out: list[tuple[dict[str, Any], str, Any]] = []
            tool_resp_msgs: list[dict[str, Any]] = []

            if isinstance(raw_tool_uses, list):
                for u_i, tu in enumerate(raw_tool_uses):
                    if not isinstance(tu, Mapping):
                        continue
                    tu_dict = dict(tu)
                    if "args" in tu_dict and "arguments" not in tu_dict:
                        tu_dict["arguments"] = tu_dict["args"]
                    call_obj, nm, args = _norm_call(tu_dict, t_idx * 100 + u_i)
                    if nm:
                        calls_out.append((call_obj, nm, args))

            raw_tool_resps = inter_map.get("tool_responses") or inter_map.get(
                "toolResponses"
            )
            if isinstance(raw_tool_resps, list):
                for r_i, tr in enumerate(raw_tool_resps):
                    if not isinstance(tr, Mapping):
                        continue
                    cid = str(
                        tr.get("id")
                        or tr.get("call_id")
                        or tr.get("tool_call_id")
                        or f"call_{t_idx * 100 + r_i}"
                    )
                    resp_body = tr.get(
                        "response",
                        tr.get("output", tr.get("result", tr.get("content", ""))),
                    )
                    tool_resp_msgs.append(
                        {"role": "tool", "tool_call_id": cid, "content": _text(resp_body)}
                    )

            inv_events = inter_map.get("invocation_events") or inter_map.get(
                "invocationEvents"
            )
            if isinstance(inv_events, list):
                for e_i, iev in enumerate(inv_events):
                    if not isinstance(iev, Mapping):
                        continue
                    if agent_name is None:
                        agent_name = _clean_agent_name(iev.get("author"))
                    _, ev_calls, ev_resps = _extract_adk_content_parts(
                        iev.get("content"), t_idx * 1000 + e_i * 10
                    )
                    if not calls_out and ev_calls:
                        calls_out.extend(ev_calls)
                    for cid, _fn, body in ev_resps:
                        tool_resp_msgs.append(
                            {"role": "tool", "tool_call_id": cid, "content": body}
                        )

            meta = {
                "source_file": path.name,
                "eval_set_id": eval_set_id,
                **case_meta,
            }
            if inv_id := turn.get("invocation_id") or turn.get("invocationId"):
                meta["adk_invocation_id"] = str(inv_id)
            if agent_name:
                meta["adk_agent"] = agent_name
                meta["author"] = agent_name

            if calls_out and history:
                names = [nm for _, nm, _ in calls_out]
                emitted_tool_call_ids = list(
                    dict.fromkeys(
                        str(call_obj["id"]).strip()
                        for call_obj, _, _ in calls_out
                        if isinstance(call_obj.get("id"), str) and call_obj["id"].strip()
                    )
                )
                transfer_target: str | None = None
                skill_hit: str | None = None
                for _, nm, args in calls_out:
                    transfer_target = transfer_target or _detect_adk_transfer(nm, args)
                    skill_hit = skill_hit or _detect_skill(nm, args)
                eff_hit = transfer_target or skill_hit
                if transfer_target:
                    meta["adk_transfer_target"] = transfer_target
                if emitted_tool_call_ids:
                    meta["emitted_tool_call_ids"] = emitted_tool_call_ids

                parent_ckpt_id: str | None = None
                if agent_name and agent_name in transfer_ckpt_by_target:
                    parent_ckpt_id = transfer_ckpt_by_target.pop(agent_name)
                elif emitted:
                    parent_ckpt_id = emitted[-1].checkpoint_id
                if parent_ckpt_id is not None:
                    meta["parent_checkpoint_ids"] = [parent_ckpt_id]

                extra_tags: list[str] = []
                if agent_name:
                    extra_tags.append(f"adk_agent:{agent_name}")
                if transfer_target:
                    extra_tags.extend(
                        [
                            "L1_routing",
                            "adk_transfer",
                            f"adk_target:{transfer_target}",
                            f"skill:{transfer_target}",
                        ]
                    )
                elif skill_hit:
                    extra_tags.extend(["L1_routing", f"skill:{skill_hit}"])

                eff_slice = _resolve_adk_slice(
                    requested_slice=slice_id,
                    agent_name=agent_name,
                    transfer_target=transfer_target,
                    skill_hit=skill_hit,
                    active_skill=active_skill,
                )
                expected_arg_schemas = {
                    n: copy.deepcopy(tool_schemas[n])
                    for n in dict.fromkeys(names)
                    if n in tool_schemas
                }
                ckpt_id = f"{sid}_t{t_idx}"
                emitted.append(
                    CheckpointRecordV1(
                        checkpoint_id=ckpt_id,
                        session_id=sid,
                        slice_id=eff_slice,
                        turn_index=t_idx,
                        messages=copy.deepcopy(history),
                        tools=copy.deepcopy(attached_tools),
                        expected_tools=names,
                        allowed_tools=list(dict.fromkeys(names)),
                        expected_tool_arg_schemas=expected_arg_schemas,
                        expected_skill=eff_hit or active_skill,
                        should_trigger_skill=True if eff_hit else None,
                        surface_tags=_merge_tags(
                            extra_tags, [f"tool:{n}" for n in names]
                        ),
                        metadata=meta,
                    )
                )
                if transfer_target:
                    transfer_ckpt_by_target[transfer_target] = ckpt_id
                if eff_hit:
                    active_skill = eff_hit
                history.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [c[0] for c in calls_out],
                    }
                )
                history.extend(tool_resp_msgs)
            elif history and fallback is None:
                eff_slice = _resolve_adk_slice(
                    requested_slice=slice_id,
                    agent_name=agent_name,
                    transfer_target=None,
                    skill_hit=None,
                    active_skill=active_skill,
                )
                fallback = CheckpointRecordV1(
                    checkpoint_id=f"{sid}_t{t_idx}",
                    session_id=sid,
                    slice_id=eff_slice,
                    turn_index=t_idx,
                    messages=copy.deepcopy(history),
                    tools=copy.deepcopy(attached_tools),
                    expected_skill=active_skill,
                    should_trigger_skill=False if active_skill is None else None,
                    surface_tags=[f"adk_agent:{agent_name}"] if agent_name else [],
                    metadata=meta,
                )

            final_raw = turn.get("final_response") or turn.get("finalResponse")
            if final_raw is not None:
                f_texts, _, _ = _extract_adk_content_parts(final_raw, t_idx * 100 + 50)
                final_text = "\n".join(f_texts)
            else:
                final_text = _text(turn.get("reference", ""))
            if final_text:
                history.append({"role": "assistant", "content": final_text})

        case_recs = emitted or ([fallback] if fallback is not None else [])
        if not case_recs:
            skipped.append(
                {"session": sid, "reason": "No replayable turns in ADK eval case"}
            )
            continue
        all_recs.extend(case_recs)

    return all_recs


def _build_adk_session_checkpoints(
    sid: str,
    events: Sequence[Mapping[str, Any]],
    *,
    slice_id: str,
    attached_tools: list[dict[str, Any]] | None,
    session_meta: Mapping[str, Any],
) -> list[CheckpointRecordV1]:
    history: list[dict[str, Any]] = []
    emitted: list[CheckpointRecordV1] = []
    fallback: CheckpointRecordV1 | None = None
    active_skill: str | None = None
    transfer_ckpt_by_target: dict[str, str] = {}
    tool_schemas = _extract_tool_param_schemas(attached_tools)

    for idx, ev in enumerate(events):
        author_raw = str(ev.get("author") or "").strip()
        agent_name = _clean_agent_name(author_raw)
        content = ev.get("content")
        content_role = (
            str(content.get("role") or "").strip().lower()
            if isinstance(content, Mapping)
            else str(ev.get("role") or "").strip().lower()
        )
        texts, calls, responses = _extract_adk_content_parts(content, idx * 100)

        actions = ev.get("actions")
        action_transfer: str | None = None
        if isinstance(actions, Mapping):
            action_transfer = _clean_agent_name(
                actions.get("transfer_to_agent") or actions.get("transferToAgent")
            )

        meta = dict(session_meta)
        if inv_id := ev.get("invocation_id") or ev.get("invocationId"):
            meta["adk_invocation_id"] = str(inv_id)
        if agent_name:
            meta["adk_agent"] = agent_name
            meta["author"] = agent_name

        # 1. Function responses -> OpenAI tool role messages
        if responses:
            for cid, _fname, body in responses:
                history.append({"role": "tool", "tool_call_id": cid, "content": body})
            if not calls and not texts:
                continue

        # 2. Function calls (or explicit actions.transfer_to_agent handoff)
        if calls or action_transfer:
            if not calls and action_transfer:
                synth_call, synth_nm, synth_args = _norm_call(
                    {
                        "id": f"call_{idx}",
                        "name": "transfer_to_agent",
                        "arguments": {"agent_name": action_transfer},
                    },
                    idx * 100,
                )
                calls = [(synth_call, synth_nm, synth_args)]

            names = [nm for _, nm, _ in calls]
            emitted_tool_call_ids = list(
                dict.fromkeys(
                    str(call_obj["id"]).strip()
                    for call_obj, _, _ in calls
                    if isinstance(call_obj.get("id"), str) and call_obj["id"].strip()
                )
            )
            transfer_target = action_transfer
            skill_hit: str | None = None
            for _, nm, args in calls:
                transfer_target = transfer_target or _detect_adk_transfer(nm, args)
                skill_hit = skill_hit or _detect_skill(nm, args)
            eff_hit = transfer_target or skill_hit
            if transfer_target:
                meta["adk_transfer_target"] = transfer_target
            if emitted_tool_call_ids:
                meta["emitted_tool_call_ids"] = emitted_tool_call_ids

            if history:
                parent_ckpt_id: str | None = None
                if agent_name and agent_name in transfer_ckpt_by_target:
                    parent_ckpt_id = transfer_ckpt_by_target.pop(agent_name)
                elif emitted:
                    parent_ckpt_id = emitted[-1].checkpoint_id
                if parent_ckpt_id is not None:
                    meta["parent_checkpoint_ids"] = [parent_ckpt_id]

                extra_tags: list[str] = []
                if agent_name:
                    extra_tags.append(f"adk_agent:{agent_name}")
                if transfer_target:
                    extra_tags.extend(
                        [
                            "L1_routing",
                            "adk_transfer",
                            f"adk_target:{transfer_target}",
                            f"skill:{transfer_target}",
                        ]
                    )
                elif skill_hit:
                    extra_tags.extend(["L1_routing", f"skill:{skill_hit}"])

                eff_slice = _resolve_adk_slice(
                    requested_slice=slice_id,
                    agent_name=agent_name,
                    transfer_target=transfer_target,
                    skill_hit=skill_hit,
                    active_skill=active_skill,
                )
                expected_arg_schemas = {
                    n: copy.deepcopy(tool_schemas[n])
                    for n in dict.fromkeys(names)
                    if n in tool_schemas
                }
                ckpt_id = f"{sid}_t{idx}"
                emitted.append(
                    CheckpointRecordV1(
                        checkpoint_id=ckpt_id,
                        session_id=sid,
                        slice_id=eff_slice,
                        turn_index=idx,
                        messages=copy.deepcopy(history),
                        tools=copy.deepcopy(attached_tools),
                        expected_tools=names,
                        allowed_tools=list(dict.fromkeys(names)),
                        expected_tool_arg_schemas=expected_arg_schemas,
                        expected_skill=eff_hit or active_skill,
                        should_trigger_skill=True if eff_hit else None,
                        surface_tags=_merge_tags(
                            extra_tags, [f"tool:{n}" for n in names]
                        ),
                        metadata=meta,
                    )
                )
                if transfer_target:
                    transfer_ckpt_by_target[transfer_target] = ckpt_id
            if eff_hit:
                active_skill = eff_hit
            history.append(
                {
                    "role": "assistant",
                    "content": "\n".join(texts) if texts else None,
                    "tool_calls": [c[0] for c in calls],
                }
            )
            continue

        # 3. Text-only events
        joined_text = "\n".join(texts)
        if not joined_text:
            continue

        if author_raw.lower() == "system" or content_role == "system":
            history.append({"role": "system", "content": joined_text})
        elif author_raw.lower() == "user" or (
            not author_raw and content_role == "user"
        ):
            history.append({"role": "user", "content": joined_text})
        else:
            if history and fallback is None:
                eff_slice = _resolve_adk_slice(
                    requested_slice=slice_id,
                    agent_name=agent_name,
                    transfer_target=None,
                    skill_hit=None,
                    active_skill=active_skill,
                )
                fallback = CheckpointRecordV1(
                    checkpoint_id=f"{sid}_t{idx}",
                    session_id=sid,
                    slice_id=eff_slice,
                    turn_index=idx,
                    messages=copy.deepcopy(history),
                    tools=copy.deepcopy(attached_tools),
                    expected_skill=active_skill,
                    should_trigger_skill=False if active_skill is None else None,
                    surface_tags=[f"adk_agent:{agent_name}"] if agent_name else [],
                    metadata=meta,
                )
            history.append({"role": "assistant", "content": joined_text})

    return emitted or ([fallback] if fallback is not None else [])


def _import_adk_session_file(
    path: Path,
    *,
    slice_id: str,
    attached_tools: list[dict[str, Any]] | None,
    skipped: list[dict[str, str]],
) -> list[CheckpointRecordV1]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        skipped.append({"session": path.name, "reason": f"Unreadable file: {exc}"})
        return []

    raw_items: list[dict[str, Any]] = []
    stripped = raw_text.strip()
    if not stripped:
        skipped.append({"session": path.name, "reason": "Empty ADK session file"})
        return []

    parsed_whole = False
    try:
        doc = json.loads(stripped)
        if isinstance(doc, dict):
            raw_items = [doc]
            parsed_whole = True
        elif isinstance(doc, list):
            raw_items = [x for x in doc if isinstance(x, dict)]
            parsed_whole = True
    except json.JSONDecodeError:
        parsed_whole = False

    if not parsed_whole:
        ndjson_items = _read_ndjson(path, path.name, skipped)
        if ndjson_items is None:
            return []
        raw_items = ndjson_items

    if not raw_items:
        skipped.append({"session": path.name, "reason": "No ADK session/event records"})
        return []

    all_recs: list[CheckpointRecordV1] = []
    flat_events_by_sid: dict[str, list[dict[str, Any]]] = {}

    for item_idx, obj in enumerate(raw_items):
        if isinstance(obj.get("events"), list):
            sid = str(
                obj.get("id")
                or obj.get("session_id")
                or obj.get("sessionId")
                or f"{path.stem}_{item_idx}"
            ).strip() or f"{path.stem}_{item_idx}"
            sess_meta: dict[str, Any] = {"source_file": path.name}
            if app := obj.get("app_name") or obj.get("appName"):
                sess_meta["app_name"] = str(app)
            if uid := obj.get("user_id") or obj.get("userId"):
                sess_meta["user_id"] = str(uid)
            evs = [e for e in obj["events"] if isinstance(e, Mapping)]
            recs = _build_adk_session_checkpoints(
                sid,
                evs,
                slice_id=slice_id,
                attached_tools=attached_tools,
                session_meta=sess_meta,
            )
            if recs:
                all_recs.extend(recs)
            else:
                skipped.append(
                    {"session": sid, "reason": "No replayable events in ADK session"}
                )
        else:
            ev_sid = str(
                obj.get("session_id")
                or obj.get("sessionId")
                or obj.get("invocation_id")
                or obj.get("invocationId")
                or path.stem
            ).strip() or path.stem
            flat_events_by_sid.setdefault(ev_sid, []).append(obj)

    for ev_sid, flat_evs in flat_events_by_sid.items():
        recs = _build_adk_session_checkpoints(
            ev_sid,
            flat_evs,
            slice_id=slice_id,
            attached_tools=attached_tools,
            session_meta={"source_file": path.name},
        )
        if recs:
            all_recs.extend(recs)
        else:
            skipped.append(
                {"session": ev_sid, "reason": "No replayable ADK events extracted"}
            )

    return all_recs


def _resolve_source_paths(
    source: Path | str | Sequence[Path | str],
) -> list[Path]:
    if isinstance(source, (str, Path)):
        src = Path(source)
        if src.is_file():
            return [src]
        if src.is_dir():
            files = sorted(
                p
                for p in src.iterdir()
                if p.is_file()
                and not p.name.startswith(".")
                and p.name.lower().endswith((".json", ".jsonl"))
            )
            return files
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, f"ADK trace source not found: {src}"
        )
    return [Path(p) for p in source]


def import_adk_traces(
    source: Path | str | Sequence[Path | str],
    *,
    tools_path: Path | str | None = None,
    rules_path: Path | str | None = None,
    slice_id: str = "default",
    deduplicate: bool = True,
    include_text_turns: bool = False,
    out_dir: Path | str | None = None,
    holdout_fraction: float = 0.5,
    seed: int = 42,
) -> ImportReport:
    """Import Google ADK OTel GenAI spans, ``.evalset.json``, or ``Session`` JSON/JSONL exports."""
    resolved_tools_path = Path(tools_path) if tools_path is not None else None
    resolved_rules_path = Path(rules_path) if rules_path is not None else None
    attached_tools = _resolve_attached_tools(resolved_tools_path, None)
    resolved_rules = _resolve_rubric_rules(resolved_rules_path, None)

    paths = _resolve_source_paths(source)
    if not paths:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, "No ADK trace files found to import."
        )

    otel_paths: list[Path] = []
    evalset_paths: list[Path] = []
    session_paths: list[Path] = []
    skipped: list[dict[str, str]] = []

    for path in paths:
        if not path.is_file():
            skipped.append({"session": path.stem, "reason": f"File not found: {path}"})
            continue
        fmt = _classify_adk_file(path)
        if fmt == "otel":
            otel_paths.append(path)
        elif fmt == "evalset":
            evalset_paths.append(path)
        elif fmt == "session":
            session_paths.append(path)
        else:
            skipped.append(
                {
                    "session": path.name,
                    "reason": f"Unrecognized ADK trace/evalset/OTel format: {path.name}",
                }
            )

    all_recs: list[CheckpointRecordV1] = []
    formats_seen: set[str] = set()

    if otel_paths:
        otel_recs, otel_skipped = _import_adk_otel_files(
            otel_paths,
            slice_id=slice_id,
            tools_path=resolved_tools_path,
            include_text_turns=include_text_turns,
        )
        all_recs.extend(otel_recs)
        skipped.extend(otel_skipped)
        formats_seen.add("adk_otel_genai")

    for ep in evalset_paths:
        eval_recs = _import_adk_evalset_file(
            ep,
            slice_id=slice_id,
            attached_tools=attached_tools,
            skipped=skipped,
        )
        if eval_recs:
            all_recs.extend(eval_recs)
            formats_seen.add("adk_evalset")

    for sp in session_paths:
        sess_recs = _import_adk_session_file(
            sp,
            slice_id=slice_id,
            attached_tools=attached_tools,
            skipped=skipped,
        )
        if sess_recs:
            all_recs.extend(sess_recs)
            formats_seen.add("adk_session")

    deduped, dropped = _dedupe(all_recs, deduplicate)
    if not deduped:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "No valid checkpoints extracted from ADK trace source.",
            {"skipped": skipped},
        )

    matched_rules_count = 0
    if resolved_rules is not None:
        deduped, matched_rules_count = apply_rubric_rules(deduped, resolved_rules)

    if out_dir is not None:
        split_screen_holdout(
            deduped,
            holdout_fraction=holdout_fraction,
            seed=seed,
            out_dir=Path(out_dir),
            allow_multi_turn_per_slice=not deduplicate,
        )

    import_mode, warnings = _build_import_metadata(
        deduped,
        rules_matched_checkpoints=matched_rules_count,
        deduplicated_count=dropped,
    )
    source_format = (
        next(iter(formats_seen)) if len(formats_seen) == 1 else "adk_mixed"
    )
    sessions = {rec.session_id for rec in deduped}
    return ImportReport(
        source_format=source_format,
        checkpoints=deduped,
        sessions_imported=len(sessions),
        deduplicated_count=dropped,
        skipped=skipped,
        import_mode=import_mode,
        rules_matched_checkpoints=matched_rules_count,
        warnings=warnings,
    )


class ADKTraceAdapter:
    """Zero-SDK :class:`TraceAdapter` for Google ADK OTel spans, evalsets, and session logs."""

    name: str = "adk"

    def can_handle(self, source: Path | str) -> bool:
        src = Path(source)
        if src.is_file():
            return _classify_adk_file(src) is not None
        if src.is_dir():
            for p in sorted(src.iterdir()):
                if (
                    p.is_file()
                    and not p.name.startswith(".")
                    and p.name.lower().endswith((".json", ".jsonl"))
                    and _classify_adk_file(p) is not None
                ):
                    return True
        return False

    def import_traces(
        self,
        source: Path | str,
        *,
        tools_path: Path | str | None = None,
        rules_path: Path | str | None = None,
        slice_id: str = "default",
        deduplicate: bool = True,
        include_text_turns: bool = False,
        out_dir: Path | str | None = None,
        holdout_fraction: float = 0.5,
        seed: int = 42,
    ) -> ImportReport:
        return import_adk_traces(
            source,
            tools_path=tools_path,
            rules_path=rules_path,
            slice_id=slice_id,
            deduplicate=deduplicate,
            include_text_turns=include_text_turns,
            out_dir=out_dir,
            holdout_fraction=holdout_fraction,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# ADK Memory Bank JSON Surface Adapter + Routing Locklist Helper
# ---------------------------------------------------------------------------


def _parse_adk_memory_doc(
    rel_path: str, text: str
) -> tuple[Any, list[dict[str, Any]], bool]:
    """Parse ``ADK_MEMORY_JSON`` into ``(root_doc, memory_entries, is_wrapped_dict)``."""
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Invalid JSON in {rel_path!r}: {exc}"
        ) from exc

    if isinstance(doc, dict) and isinstance(doc.get("memories"), list):
        entries = doc["memories"]
        if not all(isinstance(x, dict) for x in entries):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Every entry in {rel_path!r} 'memories' list must be a JSON object.",
            )
        return doc, entries, True

    if isinstance(doc, list):
        if not all(isinstance(x, dict) for x in doc):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Every entry in {rel_path!r} memory list must be a JSON object.",
            )
        return doc, doc, False

    raise AgentHarnessError.from_code(
        ErrorCode.INVALID_SCHEMA,
        f"ADK memory bank {rel_path!r} must be a JSON list or an object with a 'memories' list.",
    )


def _get_memory_text(entry: Mapping[str, Any]) -> tuple[str | None, str | None, bool]:
    """Return ``(key_name, text_value, is_nested_parts)`` for a memory dict."""
    for key in _MEMORY_TEXT_KEYS:
        val = entry.get(key)
        if isinstance(val, str):
            return key, val, False
        if (
            key == "content"
            and isinstance(val, Mapping)
            and isinstance(val.get("parts"), list)
        ):
            parts = val["parts"]
            if (
                len(parts) == 1
                and isinstance(parts[0], Mapping)
                and isinstance(parts[0].get("text"), str)
            ):
                return key, parts[0]["text"], True
    return None, None, False


def _set_memory_text(entry: dict[str, Any], new_text: str) -> None:
    key, _, is_nested = _get_memory_text(entry)
    if key is None:
        entry["content"] = new_text
    elif is_nested:
        entry[key]["parts"][0]["text"] = new_text
    else:
        entry[key] = new_text


def _make_inserted_memory(
    anchor_entry: Mapping[str, Any], factor: FactorSpec
) -> dict[str, Any]:
    key, _, is_nested = _get_memory_text(anchor_entry)
    new_entry: dict[str, Any] = {"id": factor.factor_id}
    if is_nested:
        new_entry[key or "content"] = {"parts": [{"text": factor.verbatim_text}]}
    else:
        new_entry[key or "content"] = factor.verbatim_text
    if factor.target_tags:
        new_entry["tags"] = list(factor.target_tags)
    return new_entry


def _memory_label(entry: Mapping[str, Any], idx: int) -> str:
    for key in ("id", "memory_id", "key", "name", "category"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return f"item_{idx}"


def _is_routing_memory(entry: Mapping[str, Any], text: str) -> bool:
    if _ADK_ROUTING_CLAUSE_RE.search(text):
        return True
    for key in ("id", "memory_id", "key", "category", "type"):
        val = entry.get(key)
        if isinstance(val, str) and _ADK_ROUTING_HEADING_RE.search(val):
            return True
    tags = entry.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            if isinstance(tag, str) and _ADK_ROUTING_HEADING_RE.search(tag):
                return True
    return False


def _is_safety_memory(entry: Mapping[str, Any], text: str) -> bool:
    if entry.get("locked") is True or entry.get("immutable") is True:
        return True
    if _SAFETY_CLAUSE_RE.search(text) or _SAFETY_HEADING_RE.search(text):
        return True
    for key in ("id", "memory_id", "key", "category", "type"):
        val = entry.get(key)
        if isinstance(val, str) and _SAFETY_HEADING_RE.search(val):
            return True
    tags = entry.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            if isinstance(tag, str) and _SAFETY_HEADING_RE.search(tag):
                return True
    return False


def _factor_search_needle(factor: FactorSpec) -> str:
    if factor.operation == FactorOperation.PRUNE:
        return factor.verbatim_text
    if factor.operation == FactorOperation.REPLACE:
        return factor.absent_text
    return factor.anchor_text or ""


def _apply_text_edits(
    text: str,
    edits: Sequence[_TextEdit],
    rel_path: str,
) -> str:
    norm = list(edits)
    for i in range(len(norm)):
        s1, e1, _, fid1, g1_s, g1_e = norm[i]
        is_ins1 = s1 == e1
        for j in range(i + 1, len(norm)):
            s2, e2, _, fid2, g2_s, g2_e = norm[j]
            is_ins2 = s2 == e2
            if is_ins1 and is_ins2:
                if s1 == s2:
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPAN_AMBIGUOUS,
                        f"Conflicting insertions at identical offset for {fid1!r} and {fid2!r} in {rel_path!r}.",
                    )
            elif not is_ins1 and not is_ins2:
                if s1 < e2 and s2 < e1:
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPAN_AMBIGUOUS,
                        f"Overlapping factors {fid1!r} and {fid2!r} in {rel_path!r}.",
                    )
            else:
                if is_ins1:
                    pos, a_s, a_e, r_s, r_e = s1, g1_s, g1_e, s2, e2
                else:
                    pos, a_s, a_e, r_s, r_e = s2, g2_s, g2_e, s1, e1
                if (r_s < pos < r_e) or (a_s < r_e and r_s < a_e):
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPAN_AMBIGUOUS,
                        f"Conflicting edits between {fid1!r} and {fid2!r} in {rel_path!r}.",
                    )
    norm.sort(key=lambda e: (e[0], e[1]))
    out = text
    for start, end, repl, _, _, _ in reversed(norm):
        out = out[:start] + repl + out[end:]
    return out


def _render_memory_bank_block(rel_path: str, entries: Sequence[Mapping[str, Any]]) -> str:
    lines = [f"[ADK Memory Bank: {rel_path}]"]
    for idx, entry in enumerate(entries):
        _, mem_text, _ = _get_memory_text(entry)
        if not mem_text or not mem_text.strip():
            continue
        label = _memory_label(entry, idx)
        cat = entry.get("category")
        cat_part = f" ({cat})" if isinstance(cat, str) and cat.strip() else ""
        lines.append(f"- [{label}]{cat_part} {mem_text}")
    return "\n".join(lines)


def _infer_single_text_level(factor: FactorSpec, text: str) -> int:
    if factor.operation == FactorOperation.ADD:
        anchor = factor.anchor_text or ""
        joined = (
            f"{factor.verbatim_text}{anchor}"
            if factor.anchor_position == "before"
            else f"{anchor}{factor.verbatim_text}"
        )
        if anchor and anchor in text:
            return 1 if joined in text else 0
        return 1 if factor.verbatim_text in text else 0
    if factor.operation == FactorOperation.REPLACE:
        has_new = factor.verbatim_text in text
        has_old = factor.absent_text in text
        if has_new and not has_old:
            return 1
        if has_old and not has_new:
            return 0
        if has_new and has_old:
            if factor.absent_text in factor.verbatim_text:
                return 1
            if factor.verbatim_text in factor.absent_text:
                return 0
            return 0
        return 0
    if factor.absent_text and factor.verbatim_text in factor.absent_text:
        if factor.absent_text in text:
            return 0
    return 1 if factor.verbatim_text in text else 0


def lock_adk_routing_spans(
    file_path: str,
    text: str,
    *,
    surface_type: SurfaceType | None = None,
) -> list[ImmutableSpan]:
    """Auto-lock ``transfer_to_agent`` tools and sub-agent delegation/handoff clauses."""
    locks: list[ImmutableSpan] = []
    seen_spans: set[str] = set()

    def _add_lock(span_text: str, reason: str) -> None:
        if span_text and span_text.strip() and span_text not in seen_spans:
            seen_spans.add(span_text)
            locks.append(
                ImmutableSpan(
                    file_path=file_path,
                    verbatim_text=span_text,
                    reason=reason,
                )
            )

    is_json_surface = surface_type in (
        SurfaceType.ADK_MEMORY_JSON,
        SurfaceType.MCP_TOOLS,
    ) or (
        surface_type is None
        and (
            file_path.lower().endswith(".json")
            or text.lstrip().startswith(("{", "["))
        )
    )

    if is_json_surface:
        try:
            doc = json.loads(text)
        except json.JSONDecodeError:
            doc = None

        if doc is not None:
            # 1. MCP / ADK tools schema JSON
            raw_tools: list[dict[str, Any]] | None = None
            if isinstance(doc, dict) and isinstance(doc.get("tools"), list):
                raw_tools = [x for x in doc["tools"] if isinstance(x, dict)]
            elif (
                isinstance(doc, list)
                and doc
                and isinstance(doc[0], dict)
                and (
                    "function" in doc[0]
                    or (
                        "name" in doc[0]
                        and (
                            "description" in doc[0]
                            or "parameters" in doc[0]
                            or "inputSchema" in doc[0]
                        )
                    )
                )
            ):
                raw_tools = [x for x in doc if isinstance(x, dict)]

            if raw_tools is not None and surface_type != SurfaceType.ADK_MEMORY_JSON:
                for entry in raw_tools:
                    target = (
                        entry["function"]
                        if isinstance(entry.get("function"), dict)
                        else entry
                    )
                    t_name = str(target.get("name") or "").strip()
                    t_desc = target.get("description")
                    is_routing_tool = t_name.lower() in ADK_ROUTING_TOOL_NAMES
                    desc_mentions_routing = isinstance(t_desc, str) and bool(
                        _ADK_ROUTING_CLAUSE_RE.search(t_desc)
                    )
                    if is_routing_tool or desc_mentions_routing:
                        if isinstance(t_desc, str) and t_desc.strip():
                            _add_lock(
                                t_desc,
                                f"ADK routing tool: {t_name or 'transfer_to_agent'}",
                            )
                        elif t_name:
                            _add_lock(
                                t_name,
                                f"ADK routing tool declaration: {t_name}",
                            )
                return locks

            # 2. ADK memory-bank JSON
            raw_memories: list[dict[str, Any]] | None = None
            if isinstance(doc, dict) and isinstance(doc.get("memories"), list):
                raw_memories = [x for x in doc["memories"] if isinstance(x, dict)]
            elif isinstance(doc, list):
                raw_memories = [x for x in doc if isinstance(x, dict)]

            if raw_memories is not None:
                for idx, entry in enumerate(raw_memories):
                    _, mem_text, _ = _get_memory_text(entry)
                    if mem_text and _is_routing_memory(entry, mem_text):
                        _add_lock(
                            mem_text,
                            f"ADK routing memory: {_memory_label(entry, idx)}",
                        )
                return locks

    # 3. Markdown / plain-text agent instructions
    lines = text.splitlines(keepends=True)
    headings: list[tuple[int, int, str]] = []
    fence: str | None = None
    for idx, line in enumerate(lines):
        if fm := _FENCE_RE.match(line):
            fence = (
                None
                if fence == fm.group(1)[0]
                else (fm.group(1)[0] if fence is None else fence)
            )
        elif fence is None and (hm := _HEADING_RE.match(line)):
            headings.append((idx, len(hm.group(1)), hm.group(2)))

    def _lock_paragraphs(block_lines: Sequence[str], context_label: str) -> None:
        cur: list[str] = []
        for ln in block_lines:
            if ln.strip():
                cur.append(ln)
            elif cur:
                para = "".join(cur)
                if _ADK_ROUTING_CLAUSE_RE.search(para):
                    _add_lock(para, f"ADK routing clause: {context_label}")
                cur = []
        if cur:
            para = "".join(cur)
            if _ADK_ROUTING_CLAUSE_RE.search(para):
                _add_lock(para, f"ADK routing clause: {context_label}")

    first_heading_idx = headings[0][0] if headings else len(lines)
    if first_heading_idx > 0:
        _lock_paragraphs(lines[:first_heading_idx], "preamble")

    i = 0
    while i < len(headings):
        start, lvl, title = headings[i]
        if _ADK_ROUTING_HEADING_RE.search(title):
            j = i + 1
            while j < len(headings) and headings[j][1] > lvl:
                j += 1
            end = headings[j][0] if j < len(headings) else len(lines)
            section = "".join(lines[start:end])
            _add_lock(section, f"ADK routing section: {title}")
            i = j
            continue
        end = headings[i + 1][0] if i + 1 < len(headings) else len(lines)
        _lock_paragraphs(lines[start + 1 : end], title)
        i += 1

    return locks


_ADK_GLOBAL_SLICE_MARKERS: frozenset[str] = frozenset(
    {"global", "default", "all", "shared", "common", "user", "system"}
)


def _extract_adk_active_slices(entry: Mapping[str, Any]) -> list[str] | None:
    """Derive ``FactorSpec.active_slices`` from explicit ADK entry metadata or agent/node scoping."""
    raw_slices = entry.get("active_slices")
    if isinstance(raw_slices, list):
        cleaned = [str(s).strip() for s in raw_slices if isinstance(s, str) and s.strip()]
        if cleaned:
            return list(dict.fromkeys(cleaned))
    for key in ("agent_name", "author", "node_name", "node"):
        cand = _clean_agent_name(entry.get(key))
        if cand and cand.lower() not in _ADK_GLOBAL_SLICE_MARKERS:
            return [cand]
    return None


class ADKSurfaceAdapter:
    """Zero-SDK :class:`SurfaceAdapter` for ``SurfaceType.ADK_MEMORY_JSON``."""

    surface_type: SurfaceType = SurfaceType.ADK_MEMORY_JSON

    def auto_slice(
        self,
        rel_path: str,
        text: str,
        *,
        used_ids: set[str] | None = None,
        extra_lock_patterns: Sequence[str] | None = None,
    ) -> tuple[list[FactorSpec], list[ImmutableSpan]]:
        _, entries, _ = _parse_adk_memory_doc(rel_path, text)
        extra_lock_res = _compile_extra_lock_patterns(extra_lock_patterns)
        used = used_ids if used_ids is not None else set()

        extracted: list[tuple[int, dict[str, Any], str]] = []
        text_counts: dict[str, int] = {}
        for idx, entry in enumerate(entries):
            _, mem_text, _ = _get_memory_text(entry)
            if not mem_text or not mem_text.strip():
                continue
            extracted.append((idx, entry, mem_text))
            text_counts[mem_text] = text_counts.get(mem_text, 0) + 1

        factors: list[FactorSpec] = []
        locks: list[ImmutableSpan] = []

        for idx, entry, mem_text in extracted:
            label = _memory_label(entry, idx)
            if _is_routing_memory(entry, mem_text):
                locks.append(
                    ImmutableSpan(
                        file_path=rel_path,
                        verbatim_text=mem_text,
                        reason=f"ADK routing memory: {label}",
                    )
                )
                continue
            if _is_safety_memory(entry, mem_text) or _matches_extra(
                mem_text, extra_lock_res
            ):
                locks.append(
                    ImmutableSpan(
                        file_path=rel_path,
                        verbatim_text=mem_text,
                        reason=f"ADK safety/locked memory: {label}",
                    )
                )
                continue
            if text_counts.get(mem_text, 0) != 1:
                continue

            tags: list[str] = ["adk_memory"]
            if cat := entry.get("category"):
                if isinstance(cat, str) and cat.strip():
                    tags.append(
                        re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_") or "memory"
                    )
            if agent := _clean_agent_name(
                entry.get("agent_name") or entry.get("author")
            ):
                tags.append(f"adk_agent:{agent}")
            raw_tags = entry.get("tags")
            if isinstance(raw_tags, list):
                for t in raw_tags:
                    if isinstance(t, str) and t.strip():
                        tags.append(t.strip())

            active_slices = _extract_adk_active_slices(entry)
            factors.append(
                FactorSpec(
                    factor_id=_slugify(f"adk_mem_{label}", used),
                    surface_type=SurfaceType.ADK_MEMORY_JSON,
                    file_path=rel_path,
                    verbatim_text=mem_text,
                    absent_text="",
                    operation=FactorOperation.PRUNE,
                    target_tags=list(dict.fromkeys(tags)),
                    active_slices=active_slices,
                    token_estimate=_est_tokens(mem_text),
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
        doc, entries, is_wrapped = _parse_adk_memory_doc(rel_path, base_text)
        base_texts: list[str | None] = [_get_memory_text(e)[1] for e in entries]

        per_entry_edits: dict[int, list[_TextEdit]] = {}
        deleted_indices: dict[int, str] = {}
        before_insertions: dict[int, FactorSpec] = {}
        after_insertions: dict[int, FactorSpec] = {}

        for factor in factors:
            needle = _factor_search_needle(factor)
            hits: list[tuple[int, tuple[int, int]]] = []
            for idx, mem_text in enumerate(base_texts):
                if mem_text is None:
                    continue
                for rng in _find_ranges(mem_text, needle):
                    hits.append((idx, rng))

            if not hits:
                raise AgentHarnessError.from_code(
                    ErrorCode.SPAN_NOT_FOUND,
                    f"Span not found for {factor.factor_id!r} in {rel_path!r}.",
                    {"factor_id": factor.factor_id, "file_path": rel_path},
                )
            if len(hits) > 1:
                raise AgentHarnessError.from_code(
                    ErrorCode.SPAN_AMBIGUOUS,
                    f"Span for {factor.factor_id!r} matched {len(hits)} times in {rel_path!r}.",
                    {
                        "factor_id": factor.factor_id,
                        "file_path": rel_path,
                        "matches": len(hits),
                    },
                )

            e_idx, (f_start, f_end) = hits[0]
            mem_text = base_texts[e_idx] or ""

            for lock in locks:
                for l_start, l_end in _find_ranges(mem_text, lock.verbatim_text):
                    if f_start < l_end and l_start < f_end:
                        raise AgentHarnessError.from_code(
                            ErrorCode.LOCKLIST_VIOLATION,
                            f"Factor {factor.factor_id!r} overlaps immutable span in {rel_path!r}.",
                            {"factor_id": factor.factor_id, "file_path": rel_path},
                        )

            inc_lvl = (
                int(factor.incumbent_level)
                if factor.incumbent_level is not None
                else (
                    FactorSpec.PRESENT_LEVEL
                    if factor.operation == FactorOperation.PRUNE
                    else FactorSpec.ABSENT_LEVEL
                )
            )
            req_lvl = int(levels.get(factor.factor_id, inc_lvl))
            if req_lvl == inc_lvl:
                continue

            if factor.operation == FactorOperation.PRUNE:
                if (
                    f_start == 0
                    and f_end == len(mem_text)
                    and factor.absent_text == ""
                ):
                    if e_idx in deleted_indices:
                        raise AgentHarnessError.from_code(
                            ErrorCode.SPAN_AMBIGUOUS,
                            f"Duplicate full-entry prune on index {e_idx} in {rel_path!r}.",
                        )
                    deleted_indices[e_idx] = factor.factor_id
                else:
                    per_entry_edits.setdefault(e_idx, []).append(
                        (
                            f_start,
                            f_end,
                            factor.absent_text,
                            factor.factor_id,
                            f_start,
                            f_end,
                        )
                    )
            elif factor.operation == FactorOperation.REPLACE:
                per_entry_edits.setdefault(e_idx, []).append(
                    (
                        f_start,
                        f_end,
                        factor.verbatim_text,
                        factor.factor_id,
                        f_start,
                        f_end,
                    )
                )
            else:
                # ADD
                if f_start == 0 and f_end == len(mem_text):
                    slot_map = (
                        before_insertions
                        if factor.anchor_position == "before"
                        else after_insertions
                    )
                    if e_idx in slot_map:
                        raise AgentHarnessError.from_code(
                            ErrorCode.SPAN_AMBIGUOUS,
                            f"Conflicting insertions at identical anchor slot for "
                            f"{slot_map[e_idx].factor_id!r} and {factor.factor_id!r} in {rel_path!r}.",
                        )
                    slot_map[e_idx] = factor
                else:
                    pos = f_start if factor.anchor_position == "before" else f_end
                    per_entry_edits.setdefault(e_idx, []).append(
                        (
                            pos,
                            pos,
                            factor.verbatim_text,
                            factor.factor_id,
                            f_start,
                            f_end,
                        )
                    )

        if (
            not deleted_indices
            and not per_entry_edits
            and not before_insertions
            and not after_insertions
        ):
            return base_text

        for e_idx, del_fid in deleted_indices.items():
            if (
                e_idx in per_entry_edits
                or e_idx in before_insertions
                or e_idx in after_insertions
            ):
                raise AgentHarnessError.from_code(
                    ErrorCode.SPAN_AMBIGUOUS,
                    f"Conflicting edits on memory entry {e_idx} (pruned by {del_fid!r}) in {rel_path!r}.",
                )

        new_entries: list[dict[str, Any]] = []
        for idx, entry in enumerate(entries):
            if idx in before_insertions:
                new_entries.append(_make_inserted_memory(entry, before_insertions[idx]))
            if idx in deleted_indices:
                continue
            if idx in per_entry_edits:
                updated = copy.deepcopy(entry)
                new_txt = _apply_text_edits(
                    base_texts[idx] or "", per_entry_edits[idx], rel_path
                )
                _set_memory_text(updated, new_txt)
                new_entries.append(updated)
            else:
                new_entries.append(copy.deepcopy(entry))
            if idx in after_insertions:
                new_entries.append(_make_inserted_memory(entry, after_insertions[idx]))

        # Post-splice locklist verification across memory texts
        mod_texts = [_get_memory_text(e)[1] or "" for e in new_entries]
        for lock in locks:
            base_cnt = sum((t or "").count(lock.verbatim_text) for t in base_texts)
            if base_cnt > 0:
                mod_cnt = sum(t.count(lock.verbatim_text) for t in mod_texts)
                if mod_cnt < base_cnt:
                    raise AgentHarnessError.from_code(
                        ErrorCode.LOCKLIST_VIOLATION,
                        f"Immutable span violated in {rel_path!r}.",
                        {"file_path": rel_path, "reason": lock.reason},
                    )

        if is_wrapped:
            out_doc: Any = copy.deepcopy(doc)
            out_doc["memories"] = new_entries
        else:
            out_doc = new_entries

        return json.dumps(
            out_doc,
            indent=_detect_json_indent(base_text),
            ensure_ascii=base_text.isascii(),
        ) + ("\n" if base_text.endswith("\n") else "")

    def build_payload(
        self,
        rel_path: str,
        modified_text: str,
        base_text: str | None,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        _, mod_entries, _ = _parse_adk_memory_doc(rel_path, modified_text)
        mod_block = _render_memory_bank_block(rel_path, mod_entries)

        base_block: str | None = None
        if base_text is not None:
            _, base_entries, _ = _parse_adk_memory_doc(rel_path, base_text)
            base_block = _render_memory_bank_block(rel_path, base_entries)

        out_messages = copy.deepcopy(messages)
        out_tools = copy.deepcopy(tools)

        replaced = False
        needles = [n for n in (base_block, base_text) if n]
        for needle in needles:
            for role in ("system", "tool"):
                for msg in out_messages:
                    if (
                        msg.get("role") == role
                        and isinstance(msg.get("content"), str)
                        and needle in msg["content"]
                    ):
                        replacement = (
                            mod_block if needle == base_block else modified_text
                        )
                        msg["content"] = msg["content"].replace(needle, replacement, 1)
                        replaced = True
                        break
                if replaced:
                    break
            if replaced:
                break

        if not replaced:
            stale_header = f"[ADK Memory Bank: {rel_path}]"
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
                            f"Stale or drifted ADK memory bank {rel_path!r} already present in {role!r} "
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
                    f"{sys_msg['content']}\n\n{mod_block}"
                    if sys_msg["content"]
                    else mod_block
                )
            else:
                out_messages.insert(0, {"role": "system", "content": mod_block})

        return out_messages, out_tools

    def infer_levels(
        self,
        factors: Sequence[FactorSpec],
        patched_text: str,
    ) -> dict[str, int]:
        try:
            _, entries, _ = _parse_adk_memory_doc("adk_memory.json", patched_text)
        except AgentHarnessError:
            entries = []

        parsed_entries: list[tuple[str | None, str]] = []
        for entry in entries:
            _, mem_text, _ = _get_memory_text(entry)
            if mem_text is not None:
                raw_id = entry.get("id")
                parsed_entries.append(
                    (raw_id if isinstance(raw_id, str) else None, mem_text)
                )

        levels: dict[str, int] = {}
        for factor in factors:
            if factor.operation == FactorOperation.ADD:
                anchor = factor.anchor_text or ""
                joined = (
                    f"{factor.verbatim_text}{anchor}"
                    if factor.anchor_position == "before"
                    else f"{anchor}{factor.verbatim_text}"
                )
                inferred = 0
                # 1. Check inline splice inside an entry
                if any(joined in mem_text for _, mem_text in parsed_entries):
                    inferred = 1
                else:
                    # 2. Check adjacent full-entry insertion relative to full-entry anchor
                    anchor_indices = [
                        i
                        for i, (_, mem_text) in enumerate(parsed_entries)
                        if mem_text == anchor
                    ]
                    for idx in anchor_indices:
                        adj = idx - 1 if factor.anchor_position == "before" else idx + 1
                        if (
                            0 <= adj < len(parsed_entries)
                            and parsed_entries[adj][1] == factor.verbatim_text
                        ):
                            inferred = 1
                            break
                    # 3. Fallback: inserted entry matched by factor_id + verbatim_text
                    if inferred == 0 and any(
                        eid == factor.factor_id and mem_text == factor.verbatim_text
                        for eid, mem_text in parsed_entries
                    ):
                        inferred = 1
                levels[factor.factor_id] = inferred
            elif factor.operation == FactorOperation.REPLACE:
                has_new = any(
                    factor.verbatim_text in mem_text for _, mem_text in parsed_entries
                )
                has_old = any(
                    factor.absent_text in mem_text for _, mem_text in parsed_entries
                )
                if has_new and not has_old:
                    levels[factor.factor_id] = 1
                elif has_old and not has_new:
                    levels[factor.factor_id] = 0
                elif has_new and has_old:
                    if factor.absent_text in factor.verbatim_text:
                        levels[factor.factor_id] = 1
                    elif factor.verbatim_text in factor.absent_text:
                        levels[factor.factor_id] = 0
                    else:
                        levels[factor.factor_id] = 0
                else:
                    levels[factor.factor_id] = 0
            else:
                # PRUNE
                inferred = 0
                for _, mem_text in parsed_entries:
                    if _infer_single_text_level(factor, mem_text) == 1:
                        inferred = 1
                        break
                levels[factor.factor_id] = inferred

        return levels


__all__ = [
    "ADK_ROUTING_TOOL_NAMES",
    "ADK_TRANSFER_ARG_KEYS",
    "ADKTraceAdapter",
    "ADKSurfaceAdapter",
    "import_adk_traces",
    "lock_adk_routing_spans",
]
