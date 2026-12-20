"""Stdlib-only ``agent-trace`` v1 & JSONL transcript importer and 2-arm ``skills eval`` exporter."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .errors import AgentHarnessError, ErrorCode
from .models import CheckpointRecordV1, canonical_partition_sha256
from .patch_utils import (
    run_git,
    validate_unified_patch,
    verify_patch_with_git_apply,
    verify_workspace_tree_post_apply,
)

_SKILL_TOOLS = frozenset(
    {"skill", "activate_skill", "use_skill", "load_skill", "read_skill"}
)
_READ_TOOLS = frozenset({"read", "read_file", "view_file", "cat", "open_file"})
_SKIP_COPY_DIRS = frozenset(
    {".git", "__pycache__", ".venv", ".pytest_cache", ".mypy_cache"}
)


class ImportReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_format: str
    checkpoints: list[CheckpointRecordV1] = Field(default_factory=list)
    sessions_imported: int = 0
    deduplicated_count: int = 0
    skipped: list[dict[str, str]] = Field(default_factory=list)
    import_mode: Literal["incumbent_imitation", "annotated"] = "incumbent_imitation"
    warnings: list[str] = Field(default_factory=list)


def _normalize_tools_schema(raw: Any) -> list[dict[str, Any]]:
    """Normalize OpenAI, MCP, or Anthropic tool definitions into OpenAI ``tools[]`` format."""
    if isinstance(raw, Mapping):
        items = raw.get("tools")
        if not isinstance(items, list):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "Tools schema object must contain a 'tools' list.",
            )
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        items = list(raw)
    else:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "Tools schema must be a JSON list or an object containing a 'tools' list.",
        )

    normalized: list[dict[str, Any]] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, Mapping):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Tool schema entry at index {idx} must be a JSON object.",
            )
        fn = entry.get("function")
        if isinstance(fn, Mapping):
            name = fn.get("name")
            desc = fn.get("description", entry.get("description", ""))
            raw_params = (
                fn.get("parameters")
                if "parameters" in fn
                else fn.get("inputSchema", fn.get("input_schema"))
            )
        else:
            name = entry.get("name")
            desc = entry.get("description", "")
            raw_params = (
                entry.get("parameters")
                if "parameters" in entry
                else entry.get("inputSchema", entry.get("input_schema"))
            )
        if not isinstance(name, str) or not name.strip():
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Tool schema entry at index {idx} is missing a non-empty string 'name'.",
            )
        if raw_params is None:
            params: dict[str, Any] = {"type": "object", "properties": {}}
        elif isinstance(raw_params, Mapping):
            params = copy.deepcopy(dict(raw_params))
        else:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Tool {name!r} parameters/inputSchema must be a JSON object.",
            )
        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "description": desc if isinstance(desc, str) else str(desc or ""),
                    "parameters": params,
                },
            }
        )

    if not normalized:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "Tools schema must contain at least one tool definition.",
        )
    return normalized


def _resolve_attached_tools(
    tools_path: Path | None,
    tools: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if tools_path is not None and tools is not None:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "Specify either tools_path or tools, not both.",
        )
    if tools_path is not None:
        tp = Path(tools_path)
        if not tp.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.IMPORT_ERROR, f"Tools schema file not found: {tp}"
            )
        try:
            raw = json.loads(tp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid JSON in tools schema file {tp}: {exc}",
            ) from exc
        return _normalize_tools_schema(raw)
    if tools is not None:
        return _normalize_tools_schema(tools)
    return None


def _try_normalize_inline_tools(raw: Any) -> list[dict[str, Any]] | None:
    if not raw:
        return None
    try:
        return _normalize_tools_schema(raw)
    except AgentHarnessError:
        return None


def _extract_tool_param_schemas(
    tools: Sequence[Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    if not tools:
        return schemas
    for entry in tools:
        if not isinstance(entry, Mapping):
            continue
        fn = entry.get("function")
        target = fn if isinstance(fn, Mapping) else entry
        name = target.get("name")
        params = (
            target.get("parameters")
            if "parameters" in target
            else target.get("inputSchema", target.get("input_schema"))
        )
        if isinstance(name, str) and name.strip() and isinstance(params, Mapping):
            schemas[name.strip()] = copy.deepcopy(dict(params))
    return schemas


def _build_import_metadata(
    checkpoints: Sequence[CheckpointRecordV1],
) -> tuple[Literal["incumbent_imitation", "annotated"], list[str]]:
    warnings: list[str] = []
    missing_tools = sum(1 for c in checkpoints if c.tools is None)
    if missing_tools > 0:
        warnings.append(
            f"{missing_tools}/{len(checkpoints)} imported checkpoint(s) have tools=None; "
            "pass --tools <tools.json> for Markdown artifact (SKILL.md / CLAUDE.md) replay "
            "and ToolArgsSchemaValid argument grading."
        )
    has_forbidden = any(bool(c.forbidden_tools) for c in checkpoints)
    import_mode: Literal["incumbent_imitation", "annotated"] = (
        "annotated" if has_forbidden else "incumbent_imitation"
    )
    if not has_forbidden:
        warnings.append(
            "No checkpoints define forbidden_tools (import_mode='incumbent_imitation'): "
            "output is scoped to incumbent-fidelity bloat pruning only and cannot detect "
            "harmful incumbent routing or ForbiddenToolGuard violations without ground-truth annotation."
        )
    return import_mode, warnings


class SplitResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    screen: list[CheckpointRecordV1]
    holdout: list[CheckpointRecordV1]
    screen_sessions: list[str]
    holdout_sessions: list[str]
    screen_partition_sha256: str
    holdout_partition_sha256: str
    screen_path: str | None = None
    holdout_path: str | None = None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict)
            and b.get("type") in (None, "text", "input_text", "output_text")
            and b.get("text")
        )
    return "" if content is None else json.dumps(content, ensure_ascii=False)


def _detect_skill(tool_name: str, args: Any) -> str | None:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    low = tool_name.lower()
    if low in _SKILL_TOOLS:
        for k in ("skill", "skill_name", "name"):
            if isinstance(args.get(k), str) and args[k].strip():
                return args[k].strip()
    if low in _READ_TOOLS:
        for k in ("path", "file_path", "target_file", "filename"):
            val = args.get(k)
            if isinstance(val, str) and val.lower().endswith("skill.md"):
                return PurePosixPath(val.replace("\\", "/")).parent.name or "skill"
    return None


def _norm_call(raw: dict[str, Any], idx: int) -> tuple[dict[str, Any], str, Any]:
    fn = raw["function"] if isinstance(raw.get("function"), dict) else raw
    name = str(fn.get("name") or raw.get("tool_name") or raw.get("tool") or "").strip()
    args = fn.get("arguments", raw.get("tool_input", raw.get("input", {})))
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


def _read_ndjson(
    path: Path, label: str, skipped: list[dict[str, str]]
) -> list[dict[str, Any]] | None:
    items: list[dict[str, Any]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError("line must be a JSON object")
            items.append(obj)
        except (json.JSONDecodeError, ValueError) as exc:
            skipped.append(
                {
                    "session": label,
                    "reason": f"Malformed {path.name} line {lineno}: {exc}",
                }
            )
            return None
    return items


def _dedupe(
    records: list[CheckpointRecordV1], enabled: bool
) -> tuple[list[CheckpointRecordV1], int]:
    if not enabled:
        return records, 0
    kept, seen, dropped = [], set(), 0
    for rec in records:
        key = (rec.session_id, rec.slice_id)
        if key in seen:
            dropped += 1
        else:
            seen.add(key)
            kept.append(rec)
    return kept, dropped


def _build_session_checkpoints(
    sid: str,
    events: list[dict[str, Any]],
    *,
    default_slice_id: str,
    tools: list[dict[str, Any]] | None,
    meta: dict[str, Any],
) -> list[CheckpointRecordV1]:
    history: list[dict[str, Any]] = []
    emitted: list[CheckpointRecordV1] = []
    fallback: CheckpointRecordV1 | None = None
    active_skill: str | None = (
        meta.get("skill_name") if isinstance(meta.get("skill_name"), str) else None
    )
    cur_tools = copy.deepcopy(tools) if isinstance(tools, list) else None

    def _emit(
        idx: int,
        names: list[str],
        skill_hit: str | None,
        extra_tags: list[str] | None = None,
    ) -> None:
        nonlocal active_skill
        if history:
            slc = str(
                meta.get("slice_id")
                or (
                    "L1_routing"
                    if skill_hit
                    else (
                        f"L2_execution:{active_skill}"
                        if active_skill
                        else default_slice_id
                    )
                )
            )
            tool_schemas = _extract_tool_param_schemas(cur_tools)
            expected_arg_schemas = {
                n: copy.deepcopy(tool_schemas[n])
                for n in dict.fromkeys(names)
                if n in tool_schemas
            }
            emitted.append(
                CheckpointRecordV1(
                    checkpoint_id=f"{sid}_t{idx}",
                    session_id=sid,
                    slice_id=slc,
                    turn_index=idx,
                    messages=copy.deepcopy(history),
                    tools=copy.deepcopy(cur_tools),
                    expected_tools=names,
                    allowed_tools=list(dict.fromkeys(names)),
                    expected_tool_arg_schemas=expected_arg_schemas,
                    expected_skill=skill_hit or active_skill,
                    should_trigger_skill=True if skill_hit else None,
                    surface_tags=(extra_tags or []) + [f"tool:{n}" for n in names],
                    metadata=dict(meta),
                )
            )
        if skill_hit:
            active_skill = skill_hit

    for idx, ev in enumerate(events):
        kind = str(ev.get("type") or ev.get("event") or ev.get("kind") or "").lower()
        data = ev["data"] if isinstance(ev.get("data"), dict) else ev
        raw_ev_tools = data.get("tools")
        if raw_ev_tools is None and "tools" in ev:
            raw_ev_tools = ev.get("tools")
        if raw_ev_tools is not None:
            if norm_ev_tools := _try_normalize_inline_tools(raw_ev_tools):
                cur_tools = norm_ev_tools
        if kind == "tools":
            continue
        role = str(data.get("role") or ev.get("role") or "").lower()

        if kind in ("system", "system_prompt") or (
            kind in ("", "message") and role == "system"
        ):
            history.append(
                {
                    "role": "system",
                    "content": _text(data.get("content", data.get("text", ""))),
                }
            )
        elif kind in ("user", "user_message", "user_prompt", "prompt", "input") or (
            kind in ("", "message") and role == "user"
        ):
            if txt := _text(
                data.get("content", data.get("prompt", data.get("text", "")))
            ):
                history.append({"role": "user", "content": txt})
        elif kind in ("skill", "skill_trigger", "skill_loaded", "skill_activated"):
            if sname := str(
                data.get("skill_name") or data.get("skill") or data.get("name") or ""
            ).strip():
                _emit(idx, [], sname, ["L1_routing", f"skill:{sname}"])
        elif kind in ("tool_call", "tool_use", "pre_tool_use", "assistant_tool_call"):
            call_obj, name, args = _norm_call(data, idx)
            if not name:
                continue
            _emit(idx, [name], _detect_skill(name, args))
            history.append(
                {"role": "assistant", "content": None, "tool_calls": [call_obj]}
            )
            if "tool_output" in data or "result" in data:
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_obj["id"],
                        "content": _text(data.get("tool_output", data.get("result"))),
                    }
                )
        elif kind in ("tool_result", "post_tool_use", "tool_output") or (
            kind in ("", "message") and role == "tool"
        ):
            cid = str(
                data.get("tool_call_id")
                or data.get("call_id")
                or data.get("id")
                or f"call_{idx}"
            )
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": _text(
                        data.get(
                            "tool_output",
                            data.get(
                                "output", data.get("content", data.get("result", ""))
                            ),
                        )
                    ),
                }
            )
        elif kind in ("assistant", "assistant_message", "llm_response") or (
            kind in ("", "message") and role == "assistant"
        ):
            calls, names, skill_hit = [], [], None
            for c_i, rc in enumerate(data.get("tool_calls") or []):
                if isinstance(rc, dict):
                    obj, nm, args = _norm_call(rc, idx * 100 + c_i)
                    if nm:
                        calls.append(obj)
                        names.append(nm)
                        skill_hit = skill_hit or _detect_skill(nm, args)
            if names:
                _emit(idx, names, skill_hit)
            elif history and fallback is None:
                fallback = CheckpointRecordV1(
                    checkpoint_id=f"{sid}_t{idx}",
                    session_id=sid,
                    slice_id=str(meta.get("slice_id") or default_slice_id),
                    turn_index=idx,
                    messages=copy.deepcopy(history),
                    tools=copy.deepcopy(cur_tools),
                    expected_skill=active_skill,
                    should_trigger_skill=False if active_skill is None else None,
                    metadata=dict(meta),
                )
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": _text(data.get("content")),
            }
            if calls:
                msg["tool_calls"] = calls
            history.append(msg)

    return emitted or ([fallback] if fallback is not None else [])


def import_agent_traces(
    trace_dir: Path,
    *,
    default_slice_id: str = "default",
    deduplicate: bool = True,
    tools_path: Path | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
) -> ImportReport:
    """Import ``Siddhant-K-code/agent-trace`` v1 session dirs (``meta.json`` + ``events.ndjson``)."""
    attached_tools = _resolve_attached_tools(tools_path, tools)
    root = Path(trace_dir)
    if not root.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, f"Trace directory not found: {root}"
        )
    is_single = (root / "events.ndjson").is_file() or (root / "meta.json").is_file()
    dirs = (
        [root]
        if is_single
        else [
            d
            for d in sorted(root.iterdir())
            if d.is_dir() and not d.name.startswith(".")
        ]
    )

    all_recs, skipped, sessions = [], [], set()
    for sdir in dirs:
        meta: dict[str, Any] = {}
        if (mp := sdir / "meta.json").is_file():
            try:
                loaded = json.loads(mp.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("meta.json root must be an object")
                meta = loaded
            except (json.JSONDecodeError, ValueError) as exc:
                skipped.append(
                    {"session": sdir.name, "reason": f"Malformed meta.json: {exc}"}
                )
                continue
        if not (ep := sdir / "events.ndjson").is_file():
            skipped.append({"session": sdir.name, "reason": "Missing events.ndjson"})
            continue
        events = _read_ndjson(ep, sdir.name, skipped)
        if events is None:
            continue
        if not events:
            skipped.append({"session": sdir.name, "reason": "Empty events.ndjson"})
            continue
        sid = str(meta.get("session_id") or meta.get("id") or sdir.name)
        meta_tools = _try_normalize_inline_tools(meta.get("tools"))
        session_tools = meta_tools if meta_tools is not None else attached_tools
        recs = _build_session_checkpoints(
            sid,
            events,
            default_slice_id=default_slice_id,
            tools=session_tools,
            meta={k: v for k, v in meta.items() if k != "tools"},
        )
        if not recs:
            skipped.append(
                {"session": sid, "reason": "No replayable turn checkpoints extracted"}
            )
            continue
        sessions.add(sid)
        all_recs.extend(recs)

    deduped, dropped = _dedupe(all_recs, deduplicate)
    if not deduped:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "No valid checkpoints extracted from agent-trace directory.",
            {"skipped": skipped},
        )
    import_mode, warnings = _build_import_metadata(deduped)
    return ImportReport(
        source_format="agent_trace_v1",
        checkpoints=deduped,
        sessions_imported=len(sessions),
        deduplicated_count=dropped,
        skipped=skipped,
        import_mode=import_mode,
        warnings=warnings,
    )


def _extract_inline_tools(obj: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    candidates: list[Any] = [obj.get("tools")]
    if isinstance(obj.get("payload"), Mapping):
        candidates.append(obj["payload"].get("tools"))
    if isinstance(obj.get("message"), Mapping):
        candidates.append(obj["message"].get("tools"))
    if isinstance(obj.get("data"), Mapping):
        candidates.append(obj["data"].get("tools"))
    for cand in candidates:
        if norm := _try_normalize_inline_tools(cand):
            return norm
    return None


def _normalize_transcript_line(obj: dict[str, Any]) -> list[dict[str, Any]]:
    inline_tools = _extract_inline_tools(obj)

    def _attach(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if inline_tools is not None:
            if events:
                first = dict(events[0])
                first["tools"] = inline_tools
                return [first, *events[1:]]
            return [{"type": "tools", "tools": inline_tools}]
        return events

    if isinstance(obj.get("message"), dict):
        msg = obj["message"]
        role, content = str(msg.get("role") or obj.get("type") or "").lower(), msg.get(
            "content"
        )
        if role == "assistant" and isinstance(content, list):
            texts = [
                str(b.get("text", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            calls = [
                {
                    "id": b.get("id"),
                    "name": b.get("name"),
                    "arguments": b.get("input", {}),
                }
                for b in content
                if isinstance(b, dict) and b.get("type") == "tool_use"
            ]
            return _attach(
                [
                    {
                        "type": "assistant",
                        "content": "\n".join(texts),
                        "tool_calls": calls,
                    }
                ]
            )
        if role == "user" and isinstance(content, list):
            return _attach(
                [
                    (
                        {
                            "type": "tool_result",
                            "tool_call_id": b.get("tool_use_id"),
                            "content": b.get("content", ""),
                        }
                        if b.get("type") == "tool_result"
                        else {"type": "user", "content": b.get("text", "")}
                    )
                    for b in content
                    if isinstance(b, dict) and b.get("type") in ("tool_result", "text")
                ]
            )
        return _attach(
            [
                {
                    "type": role,
                    "content": content,
                    "tool_calls": msg.get("tool_calls", []),
                }
            ]
            if role in ("user", "assistant", "system", "tool")
            else []
        )
    if obj.get("type") == "response_item" and isinstance(obj.get("payload"), dict):
        p = obj["payload"]
        pt = str(p.get("type") or "").lower()
        if pt == "function_call":
            return _attach(
                [
                    {
                        "type": "tool_call",
                        "id": p.get("call_id"),
                        "name": p.get("name"),
                        "arguments": p.get("arguments", "{}"),
                    }
                ]
            )
        if pt == "function_call_output":
            return _attach(
                [
                    {
                        "type": "tool_result",
                        "tool_call_id": p.get("call_id"),
                        "content": p.get("output", ""),
                    }
                ]
            )
        return _attach(
            [{"type": str(p["role"]).lower(), "content": p.get("content", "")}]
            if pt == "message" and p.get("role")
            else []
        )
    return _attach(
        [obj]
        if (
            obj.get("role")
            or obj.get("type")
            in ("user", "assistant", "system", "tool_call", "tool_result", "skill")
        )
        else []
    )


def import_jsonl_transcripts(
    paths: Sequence[Path],
    *,
    default_slice_id: str = "default",
    deduplicate: bool = True,
    tools_path: Path | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
) -> ImportReport:
    """Import Claude Code, Codex, or OpenAI-style JSONL session transcripts."""
    attached_tools = _resolve_attached_tools(tools_path, tools)
    all_recs, skipped, sessions = [], [], set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            skipped.append({"session": path.stem, "reason": f"File not found: {path}"})
            continue
        raw_objs = _read_ndjson(path, path.name, skipped)
        if raw_objs is None:
            continue
        sid, events = path.stem, []
        for obj in raw_objs:
            if (
                obj.get("type") == "session_meta"
                and isinstance(obj.get("payload"), dict)
                and obj["payload"].get("id")
            ):
                sid = str(obj["payload"]["id"])
                if meta_tools := _extract_inline_tools(obj):
                    events.append({"type": "tools", "tools": meta_tools})
            else:
                if obj.get("sessionId") or obj.get("session_id"):
                    sid = str(obj.get("sessionId") or obj.get("session_id"))
                events.extend(_normalize_transcript_line(obj))
        recs = _build_session_checkpoints(
            sid,
            events,
            default_slice_id=default_slice_id,
            tools=attached_tools,
            meta={"source_file": path.name},
        )
        if not recs:
            skipped.append(
                {"session": sid, "reason": "No replayable turn checkpoints extracted"}
            )
            continue
        sessions.add(sid)
        all_recs.extend(recs)

    deduped, dropped = _dedupe(all_recs, deduplicate)
    if not deduped:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "No valid checkpoints extracted from JSONL transcripts.",
            {"skipped": skipped},
        )
    import_mode, warnings = _build_import_metadata(deduped)
    return ImportReport(
        source_format="jsonl_transcript",
        checkpoints=deduped,
        sessions_imported=len(sessions),
        deduplicated_count=dropped,
        skipped=skipped,
        import_mode=import_mode,
        warnings=warnings,
    )


def import_sessions(
    source_path: Path,
    *,
    default_slice_id: str = "default",
    deduplicate: bool = True,
    tools_path: Path | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
) -> ImportReport:
    """Auto-detect and import either an ``.agent-traces/`` v1 dir or JSONL transcript file(s)."""
    src = Path(source_path)
    if src.is_file():
        return import_jsonl_transcripts(
            [src],
            default_slice_id=default_slice_id,
            deduplicate=deduplicate,
            tools_path=tools_path,
            tools=tools,
        )
    if src.is_dir():
        has_traces = (
            (src / "events.ndjson").is_file()
            or (src / "meta.json").is_file()
            or any(
                (d / "events.ndjson").is_file() or (d / "meta.json").is_file()
                for d in src.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            )
        )
        if has_traces:
            return import_agent_traces(
                src,
                default_slice_id=default_slice_id,
                deduplicate=deduplicate,
                tools_path=tools_path,
                tools=tools,
            )
        if jsonls := sorted(src.glob("*.jsonl")):
            return import_jsonl_transcripts(
                jsonls,
                default_slice_id=default_slice_id,
                deduplicate=deduplicate,
                tools_path=tools_path,
                tools=tools,
            )
    raise AgentHarnessError.from_code(
        ErrorCode.IMPORT_ERROR, f"Unsupported or empty trace source: {src}"
    )


def write_checkpoints_jsonl(
    path: Path, checkpoints: Sequence[CheckpointRecordV1]
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(rec.model_dump_json() + "\n" for rec in checkpoints), encoding="utf-8"
    )
    return out


def load_checkpoints_jsonl(path: Path) -> list[CheckpointRecordV1]:
    src = Path(path)
    if not src.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, f"Checkpoint file not found: {src}"
        )
    records: list[CheckpointRecordV1] = []
    for lineno, line in enumerate(src.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                records.append(CheckpointRecordV1.model_validate_json(line))
            except Exception as exc:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"Invalid checkpoint at {src}:{lineno}: {exc}",
                ) from exc
    return records


def split_screen_holdout(
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    holdout_fraction: float = 0.5,
    seed: int = 42,
    out_dir: Path | None = None,
) -> SplitResult:
    """Deterministically stratify checkpoints by ``session_id`` with zero cross-split overlap."""
    if not (0.0 < holdout_fraction < 1.0):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"holdout_fraction must be in (0, 1), got {holdout_fraction!r}.",
        )
    if not checkpoints:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, "Cannot split an empty checkpoint sequence."
        )
    seen_pairs: set[tuple[str, str]] = set()
    by_session: dict[str, list[CheckpointRecordV1]] = {}
    for rec in checkpoints:
        if (pair := (rec.session_id, rec.slice_id)) in seen_pairs:
            raise AgentHarnessError.from_code(
                ErrorCode.SPLIT_LEAKAGE,
                f"Duplicate checkpoint for (session_id, slice_id)={pair!r}.",
            )
        seen_pairs.add(pair)
        by_session.setdefault(rec.session_id, []).append(rec)
    if len(by_session) < 2:
        raise AgentHarnessError.from_code(
            ErrorCode.SPLIT_LEAKAGE,
            "Need at least 2 distinct sessions for screen/holdout split.",
        )

    ordered = sorted(
        by_session,
        key=lambda sid: hashlib.sha256(f"{seed}:{sid}".encode("utf-8")).hexdigest(),
    )
    n_holdout = max(1, min(len(ordered) - 1, round(len(ordered) * holdout_fraction)))
    holdout = [rec for sid in ordered[:n_holdout] for rec in by_session[sid]]
    screen = [rec for sid in ordered[n_holdout:] for rec in by_session[sid]]
    s_path = h_path = None
    if out_dir is not None:
        base = Path(out_dir)
        s_path = str(write_checkpoints_jsonl(base / "screen.jsonl", screen))
        h_path = str(write_checkpoints_jsonl(base / "holdout.jsonl", holdout))
    return SplitResult(
        screen=screen,
        holdout=holdout,
        screen_sessions=sorted({r.session_id for r in screen}),
        holdout_sessions=sorted({r.session_id for r in holdout}),
        screen_partition_sha256=canonical_partition_sha256(screen),
        holdout_partition_sha256=canonical_partition_sha256(holdout),
        screen_path=s_path,
        holdout_path=h_path,
    )


def _collect_export_repo_files(
    src_root: Path,
    *,
    dest: Path,
    skip_root: Path,
) -> set[str]:
    """Walk ``src_root`` rejecting symlinks (especially external escapes) and collecting relative paths."""
    rel_files: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur = Path(dirpath).resolve()
        kept_dirs: list[str] = []
        for dname in list(dirnames):
            dpath = cur / dname
            if dname in _SKIP_COPY_DIRS:
                continue
            if dpath.is_symlink():
                rel = dpath.relative_to(src_root).as_posix()
                resolved = dpath.resolve()
                kind = (
                    "external symlink directory"
                    if not resolved.is_relative_to(src_root)
                    else "symlink directory"
                )
                raise AgentHarnessError.from_code(
                    ErrorCode.IMPORT_ERROR,
                    f"Source repo contains forbidden {kind}: {rel!r}.",
                    {"path": rel},
                )
            if dpath.resolve() in (dest, skip_root):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fpath = cur / fname
            rel = fpath.relative_to(src_root).as_posix()
            if fpath.is_symlink():
                resolved = fpath.resolve()
                kind = (
                    "external symlink file"
                    if not resolved.is_relative_to(src_root)
                    else "symlink file"
                )
                raise AgentHarnessError.from_code(
                    ErrorCode.IMPORT_ERROR,
                    f"Source repo contains forbidden {kind}: {rel!r}.",
                    {"path": rel},
                )
            if fpath.is_file():
                rel_files.add(rel)
    return rel_files


def _wrap_patch_validation_error(exc: AgentHarnessError) -> AgentHarnessError:
    if exc.code == ErrorCode.ARTIFACT_HASH_MISMATCH:
        return AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            f"Unsafe or invalid candidate.patch: {exc.message}",
            exc.details,
        )
    return exc


def export_skills_eval(
    repo_root: Path,
    candidate_patch: str | Path,
    checkpoints: Sequence[CheckpointRecordV1],
    out_dir: Path,
    *,
    skill_name: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export 2-arm ``baseline/`` vs ``winner/`` fixtures + ``cases.json`` for ``agent-strace skills eval``."""
    src_root = Path(repo_root).resolve()
    if not src_root.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, f"repo_root not found: {src_root}"
        )
    if not checkpoints:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "checkpoints must be non-empty for skills eval export.",
        )
    if isinstance(candidate_patch, Path):
        if not candidate_patch.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.IMPORT_ERROR, f"Patch file not found: {candidate_patch}"
            )
        patch_bytes = candidate_patch.read_bytes()
    else:
        patch_bytes = candidate_patch.encode("utf-8")

    dest = Path(out_dir).resolve()
    skip_root = dest
    if dest.is_relative_to(src_root) and dest != src_root:
        probe = dest
        while probe.parent != src_root and not probe.parent.exists():
            probe = probe.parent
        skip_root = probe

    expected_files = _collect_export_repo_files(
        src_root, dest=dest, skip_root=skip_root
    )
    try:
        validate_unified_patch(patch_bytes, allowed_paths=expected_files)
    except AgentHarnessError as exc:
        raise _wrap_patch_validation_error(exc) from exc

    def _ignore(cur_dir: str, names: list[str]) -> list[str]:
        cur = Path(cur_dir).resolve()
        return [
            n
            for n in names
            if n in _SKIP_COPY_DIRS or (cur / n).resolve() in (dest, skip_root)
        ]

    baseline_dir, winner_dir = dest / "baseline", dest / "winner"

    if patch_bytes.strip():
        with tempfile.TemporaryDirectory(prefix="prism_export_") as tmp_dir:
            tmp_path = Path(tmp_dir).resolve()
            patch_file = tmp_path / "candidate.patch"
            patch_file.write_bytes(patch_bytes)
            stage_dir = tmp_path / "winner_stage"
            shutil.copytree(src_root, stage_dir, ignore=_ignore, symlinks=True)

            init_proc = run_git(stage_dir, ["init", "-q"], timeout=30.0)
            if init_proc.returncode != 0:
                err_msg = init_proc.stderr.decode("utf-8", errors="replace").strip()
                raise AgentHarnessError.from_code(
                    ErrorCode.IMPORT_ERROR,
                    f"Failed to initialize isolated export workspace: {err_msg}",
                )

            try:
                verify_patch_with_git_apply(stage_dir, patch_file, expected_files)
            except AgentHarnessError as exc:
                raise _wrap_patch_validation_error(exc) from exc

            for git_args in (
                ["apply", "--check", "--", str(patch_file)],
                ["apply", "--", str(patch_file)],
            ):
                proc = run_git(stage_dir, git_args, timeout=30.0)
                if proc.returncode != 0:
                    err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
                    raise AgentHarnessError.from_code(
                        ErrorCode.IMPORT_ERROR,
                        f"candidate.patch failed git {' '.join(git_args[:2])}: {err_msg}",
                    )

            try:
                verify_workspace_tree_post_apply(stage_dir, expected_files)
            except AgentHarnessError as exc:
                raise _wrap_patch_validation_error(exc) from exc

            shutil.rmtree(stage_dir / ".git")

            dest.mkdir(parents=True, exist_ok=True)
            for target in (baseline_dir, winner_dir):
                if target.exists():
                    shutil.rmtree(target)
            shutil.copytree(src_root, baseline_dir, ignore=_ignore, symlinks=True)
            shutil.copytree(stage_dir, winner_dir, symlinks=True)
    else:
        dest.mkdir(parents=True, exist_ok=True)
        for target in (baseline_dir, winner_dir):
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(src_root, target, ignore=_ignore, symlinks=True)
        try:
            verify_workspace_tree_post_apply(winner_dir, expected_files)
        except AgentHarnessError as exc:
            raise _wrap_patch_validation_error(exc) from exc

    cases = []
    for ckpt in checkpoints:
        user_msgs = [
            _text(m.get("content")) for m in ckpt.messages if m.get("role") == "user"
        ]
        exp_skill = ckpt.expected_skill or skill_name
        cases.append(
            {
                "eval_id": ckpt.checkpoint_id,
                "session_id": ckpt.session_id,
                "slice_id": ckpt.slice_id,
                "prompt": (
                    user_msgs[-1]
                    if user_msgs
                    else _text(ckpt.messages[-1].get("content"))
                ),
                "should_trigger": (
                    ckpt.should_trigger_skill
                    if ckpt.should_trigger_skill is not None
                    else bool(exp_skill)
                ),
                "expected": {
                    "skill_name": exp_skill,
                    "expected_tools": list(ckpt.expected_tools),
                    "allowed_tools": list(ckpt.allowed_tools),
                    "forbidden_tools": list(ckpt.forbidden_tools),
                },
            }
        )

    patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "skill_name": skill_name,
        "arms": {
            "baseline": {"fixture_dir": "baseline"},
            "winner": {"fixture_dir": "winner"},
        },
        "candidate_patch_sha256": patch_sha,
        "cases": cases,
        "metadata": dict(metadata) if metadata else {},
    }
    cases_path = dest / "cases.json"
    cases_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "cases_path": str(cases_path),
        "baseline_dir": str(baseline_dir),
        "winner_dir": str(winner_dir),
        "case_count": len(cases),
        "candidate_patch_sha256": patch_sha,
    }


__all__ = [
    "ImportReport",
    "SplitResult",
    "import_agent_traces",
    "import_jsonl_transcripts",
    "import_sessions",
    "write_checkpoints_jsonl",
    "load_checkpoints_jsonl",
    "split_screen_holdout",
    "export_skills_eval",
]
