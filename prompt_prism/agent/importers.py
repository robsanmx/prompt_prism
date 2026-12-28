"""Stdlib-only ``agent-trace`` v1, JSONL & OTel GenAI transcript importers and 2-arm exporters."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Mapping, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..core.tool_registry import (
    DEFAULT_READ_TOOL_NAMES,
    DEFAULT_SKILL_TOOL_NAMES,
    READ_PATH_ARG_KEYS,
    SKILL_NAME_ARG_KEYS,
    normalize_arg_key,
)
from .errors import AgentHarnessError, ErrorCode
from .models import CheckpointRecordV1, SurfaceType, canonical_partition_sha256
from .patch_utils import (
    run_git,
    validate_unified_patch,
    verify_patch_with_git_apply,
    verify_workspace_tree_post_apply,
)
from .rubric_rules import RubricRuleSet, apply_rubric_rules, load_rubric_rules

_PREFERRED_SKILL_ARG_KEYS: tuple[str, ...] = (
    "skill",
    "skillname",
    "name",
    "skillid",
    "id",
    "command",
    "path",
)
_PREFERRED_READ_ARG_KEYS: tuple[str, ...] = (
    "path",
    "filepath",
    "file",
    "targetfile",
    "absolutepath",
    "filename",
    "uri",
)
_OTEL_PROMPT_KEY_RE = re.compile(r"^gen_ai\.prompt\.(\d+)\.(.+)$")
_OTEL_COMPLETION_KEY_RE = re.compile(r"^gen_ai\.completion\.(\d+)\.(.+)$")
_OTEL_TOOL_CALL_KEY_RE = re.compile(r"^tool_calls\.(\d+)\.(.+)$")
_OTEL_FUNC_DEF_KEY_RE = re.compile(r"^llm\.request\.functions\.(\d+)\.(.+)$")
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
    rules_matched_checkpoints: int = Field(default=0, ge=0)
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


def _resolve_rubric_rules(
    rules_path: Path | None,
    rules: RubricRuleSet | None,
) -> RubricRuleSet | None:
    if rules_path is not None and rules is not None:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "Specify either rules_path or rules, not both.",
        )
    if rules_path is not None:
        return load_rubric_rules(rules_path)
    return rules


def _build_import_metadata(
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    rules_matched_checkpoints: int = 0,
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
        "annotated"
        if (has_forbidden or rules_matched_checkpoints > 0)
        else "incumbent_imitation"
    )
    if import_mode == "incumbent_imitation":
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
    norm_items: dict[str, Any] = {}
    for raw_k, raw_v in args.items():
        nk = normalize_arg_key(str(raw_k))
        if nk not in norm_items:
            norm_items[nk] = raw_v
    if low in DEFAULT_SKILL_TOOL_NAMES:
        ordered_keys = [
            *_PREFERRED_SKILL_ARG_KEYS,
            *(k for k in norm_items if k not in _PREFERRED_SKILL_ARG_KEYS),
        ]
        for nk in ordered_keys:
            if nk in SKILL_NAME_ARG_KEYS and nk in norm_items:
                val = norm_items[nk]
                if isinstance(val, str) and val.strip():
                    cleaned = val.strip()
                    if cleaned.lower().endswith("skill.md"):
                        return (
                            PurePosixPath(cleaned.replace("\\", "/")).parent.name
                            or "skill"
                        )
                    return cleaned
    if low in DEFAULT_READ_TOOL_NAMES:
        ordered_read_keys = [
            *_PREFERRED_READ_ARG_KEYS,
            *(k for k in norm_items if k not in _PREFERRED_READ_ARG_KEYS),
        ]
        for nk in ordered_read_keys:
            if nk in READ_PATH_ARG_KEYS and nk in norm_items:
                val = norm_items[nk]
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
    kept: list[CheckpointRecordV1] = []
    seen: set[tuple[str, str]] = set()
    dropped = 0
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
            calls: list[dict[str, Any]] = []
            names: list[str] = []
            skill_hit: str | None = None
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
    rules_path: Path | None = None,
    rules: RubricRuleSet | None = None,
) -> ImportReport:
    """Import ``Siddhant-K-code/agent-trace`` v1 session dirs (``meta.json`` + ``events.ndjson``)."""
    attached_tools = _resolve_attached_tools(tools_path, tools)
    resolved_rules = _resolve_rubric_rules(rules_path, rules)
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

    all_recs: list[CheckpointRecordV1] = []
    skipped: list[dict[str, str]] = []
    sessions: set[str] = set()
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
    matched_rules_count = 0
    if resolved_rules is not None:
        deduped, matched_rules_count = apply_rubric_rules(deduped, resolved_rules)
    import_mode, warnings = _build_import_metadata(
        deduped, rules_matched_checkpoints=matched_rules_count
    )
    return ImportReport(
        source_format="agent_trace_v1",
        checkpoints=deduped,
        sessions_imported=len(sessions),
        deduplicated_count=dropped,
        skipped=skipped,
        import_mode=import_mode,
        rules_matched_checkpoints=matched_rules_count,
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
    rules_path: Path | None = None,
    rules: RubricRuleSet | None = None,
) -> ImportReport:
    """Import Claude Code, Codex, or OpenAI-style JSONL session transcripts."""
    attached_tools = _resolve_attached_tools(tools_path, tools)
    resolved_rules = _resolve_rubric_rules(rules_path, rules)
    all_recs: list[CheckpointRecordV1] = []
    skipped: list[dict[str, str]] = []
    sessions: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            skipped.append({"session": path.stem, "reason": f"File not found: {path}"})
            continue
        raw_objs = _read_ndjson(path, path.name, skipped)
        if raw_objs is None:
            continue
        sid = path.stem
        events: list[dict[str, Any]] = []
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
    matched_rules_count = 0
    if resolved_rules is not None:
        deduped, matched_rules_count = apply_rubric_rules(deduped, resolved_rules)
    import_mode, warnings = _build_import_metadata(
        deduped, rules_matched_checkpoints=matched_rules_count
    )
    return ImportReport(
        source_format="jsonl_transcript",
        checkpoints=deduped,
        sessions_imported=len(sessions),
        deduplicated_count=dropped,
        skipped=skipped,
        import_mode=import_mode,
        rules_matched_checkpoints=matched_rules_count,
        warnings=warnings,
    )


def import_sessions(
    source_path: Path,
    *,
    default_slice_id: str = "default",
    deduplicate: bool = True,
    tools_path: Path | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    rules_path: Path | None = None,
    rules: RubricRuleSet | None = None,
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
            rules_path=rules_path,
            rules=rules,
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
                rules_path=rules_path,
                rules=rules,
            )
        if jsonls := sorted(src.glob("*.jsonl")):
            return import_jsonl_transcripts(
                jsonls,
                default_slice_id=default_slice_id,
                deduplicate=deduplicate,
                tools_path=tools_path,
                tools=tools,
                rules_path=rules_path,
                rules=rules,
            )
    raise AgentHarnessError.from_code(
        ErrorCode.IMPORT_ERROR, f"Unsupported or empty trace source: {src}"
    )


def _decode_otlp_value(raw: Any) -> Any:
    """Decode OTLP ``AnyValue`` wire JSON objects into native Python values."""
    if isinstance(raw, Mapping) and len(raw) == 1:
        if "stringValue" in raw:
            return str(raw["stringValue"])
        if "intValue" in raw:
            try:
                return int(raw["intValue"])
            except (TypeError, ValueError):
                return raw["intValue"]
        if "doubleValue" in raw:
            try:
                return float(raw["doubleValue"])
            except (TypeError, ValueError):
                return raw["doubleValue"]
        if "boolValue" in raw:
            return bool(raw["boolValue"])
        if "bytesValue" in raw:
            return str(raw["bytesValue"])
        if "arrayValue" in raw and isinstance(raw["arrayValue"], Mapping):
            vals = raw["arrayValue"].get("values")
            if isinstance(vals, list):
                return [_decode_otlp_value(v) for v in vals]
        if "kvlistValue" in raw and isinstance(raw["kvlistValue"], Mapping):
            vals = raw["kvlistValue"].get("values")
            if isinstance(vals, list):
                out: dict[str, Any] = {}
                for kv in vals:
                    if isinstance(kv, Mapping) and isinstance(kv.get("key"), str):
                        out[kv["key"]] = _decode_otlp_value(kv.get("value"))
                return out
    return raw


def _decode_otlp_attrs(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {str(k): _decode_otlp_value(v) for k, v in raw.items()}
    if isinstance(raw, list):
        out: dict[str, Any] = {}
        for item in raw:
            if isinstance(item, Mapping) and isinstance(item.get("key"), str):
                out[item["key"]] = _decode_otlp_value(item.get("value"))
        return out
    return {}


def _maybe_parse_json(val: Any) -> Any:
    if isinstance(val, str):
        stripped = val.strip()
        if stripped and stripped[0] in ("{", "["):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return val
    return val


def _iter_otel_spans(
    obj: Mapping[str, Any],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Expand flat spans or OTLP ``resourceSpans`` / ``scopeSpans`` / ``spans`` envelopes."""
    spans_out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    res_spans = obj.get("resourceSpans") or obj.get("resource_spans")
    if isinstance(res_spans, list):
        for rs in res_spans:
            if not isinstance(rs, Mapping):
                continue
            res_obj = rs.get("resource")
            res_attrs = (
                _decode_otlp_attrs(res_obj.get("attributes"))
                if isinstance(res_obj, Mapping)
                else {}
            )
            scope_spans = rs.get("scopeSpans") or rs.get("scope_spans") or []
            if isinstance(scope_spans, list):
                for ss in scope_spans:
                    if not isinstance(ss, Mapping):
                        continue
                    for sp in ss.get("spans") or []:
                        if isinstance(sp, Mapping):
                            spans_out.append((dict(sp), res_attrs))
        return spans_out

    scope_spans = obj.get("scopeSpans") or obj.get("scope_spans")
    if isinstance(scope_spans, list):
        for ss in scope_spans:
            if isinstance(ss, Mapping):
                for sp in ss.get("spans") or []:
                    if isinstance(sp, Mapping):
                        spans_out.append((dict(sp), {}))
        return spans_out

    if isinstance(obj.get("spans"), list):
        for sp in obj["spans"]:
            if isinstance(sp, Mapping):
                spans_out.append((dict(sp), {}))
        return spans_out

    spans_out.append((dict(obj), {}))
    return spans_out


def _normalize_otel_message(
    raw_msg: Mapping[str, Any], idx: int
) -> tuple[dict[str, Any] | None, list[tuple[dict[str, Any], str, Any]]]:
    """Normalize an OTel GenAI message (parts-based or OpenAI-style) to chat message + tool calls."""
    role = str(raw_msg.get("role") or "").strip().lower()
    if not role:
        return None, []
    parsed_calls: list[tuple[dict[str, Any], str, Any]] = []
    text_parts: list[str] = []
    tool_call_id = raw_msg.get("tool_call_id") or raw_msg.get("id")

    parts = raw_msg.get("parts")
    if isinstance(parts, list):
        for p_i, part in enumerate(parts):
            if not isinstance(part, Mapping):
                continue
            p_type = str(part.get("type") or "").lower()
            if p_type in ("text", "input_text", "output_text", ""):
                txt = part.get("content", part.get("text", ""))
                if isinstance(txt, str) and txt:
                    text_parts.append(txt)
            elif p_type in ("tool_call", "tool_use", "function_call"):
                call_obj, name, args = _norm_call(dict(part), idx * 100 + p_i)
                if name:
                    parsed_calls.append((call_obj, name, args))
            elif p_type in ("tool_call_response", "tool_result"):
                tool_call_id = (
                    part.get("id")
                    or part.get("call_id")
                    or part.get("tool_call_id")
                    or tool_call_id
                )
                resp_val = part.get("response", part.get("content", part.get("result")))
                if resp_val is not None:
                    text_parts.append(_text(resp_val))

    raw_tcs = _maybe_parse_json(raw_msg.get("tool_calls"))
    if isinstance(raw_tcs, list):
        for c_i, rc in enumerate(raw_tcs):
            if isinstance(rc, Mapping):
                call_obj, name, args = _norm_call(dict(rc), idx * 100 + c_i)
                if name:
                    parsed_calls.append((call_obj, name, args))

    if isinstance(raw_msg.get("function_call"), Mapping):
        call_obj, name, args = _norm_call(dict(raw_msg["function_call"]), idx * 100)
        if name:
            parsed_calls.append((call_obj, name, args))

    content_val = (
        "\n".join(text_parts)
        if text_parts
        else _text(raw_msg.get("content", raw_msg.get("text")))
    )
    msg: dict[str, Any] = {"role": role, "content": content_val}
    if role == "tool":
        msg["tool_call_id"] = str(tool_call_id or f"call_{idx}")
    if parsed_calls:
        msg["tool_calls"] = [c[0] for c in parsed_calls]
    return msg, parsed_calls


def _extract_indexed_otel_messages(
    attrs: Mapping[str, Any],
    pattern: re.Pattern[str],
    *,
    default_role: str,
) -> list[tuple[dict[str, Any], list[tuple[dict[str, Any], str, Any]]]]:
    buckets: dict[int, dict[str, Any]] = {}
    tc_buckets: dict[tuple[int, int], dict[str, Any]] = {}
    for key, val in attrs.items():
        m = pattern.match(key)
        if not m:
            continue
        msg_idx = int(m.group(1))
        sub = m.group(2)
        if tc_m := _OTEL_TOOL_CALL_KEY_RE.match(sub):
            tc_idx = int(tc_m.group(1))
            tc_field = tc_m.group(2)
            tc_buckets.setdefault((msg_idx, tc_idx), {})[tc_field] = val
        elif sub.startswith("function_call."):
            fc_field = sub[len("function_call.") :]
            fc_dict = buckets.setdefault(msg_idx, {}).setdefault("function_call", {})
            if isinstance(fc_dict, dict):
                fc_dict[fc_field] = val
        else:
            buckets.setdefault(msg_idx, {})[sub] = val

    for (msg_idx, tc_idx), tc_data in sorted(tc_buckets.items()):
        msg_bucket = buckets.setdefault(msg_idx, {})
        existing = msg_bucket.setdefault("tool_calls", [])
        if isinstance(existing, list):
            existing.append(tc_data)

    results: list[tuple[dict[str, Any], list[tuple[dict[str, Any], str, Any]]]] = []
    for msg_idx in sorted(buckets):
        raw_entry = dict(buckets[msg_idx])
        if "role" not in raw_entry:
            raw_entry["role"] = default_role
        msg, calls = _normalize_otel_message(raw_entry, msg_idx)
        if msg is not None:
            results.append((msg, calls))
    return results


def _extract_otel_span_tools(attrs: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    for key in ("gen_ai.tool.definitions", "gen_ai.request.tools", "llm.tools"):
        if key in attrs:
            parsed = _maybe_parse_json(attrs[key])
            if norm := _try_normalize_inline_tools(parsed):
                return norm
    fn_buckets: dict[int, dict[str, Any]] = {}
    for key, val in attrs.items():
        if m := _OTEL_FUNC_DEF_KEY_RE.match(key):
            fn_buckets.setdefault(int(m.group(1)), {})[m.group(2)] = _maybe_parse_json(
                val
            )
    if fn_buckets:
        raw_list = [fn_buckets[i] for i in sorted(fn_buckets)]
        return _try_normalize_inline_tools(raw_list)
    return None


def _extract_otel_span_io(
    span: Mapping[str, Any],
    attrs: Mapping[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[tuple[dict[str, Any], list[tuple[dict[str, Any], str, Any]]]],
]:
    """Extract normalized ``(input_messages, output_messages_with_calls)`` from an OTel GenAI span."""
    input_messages: list[dict[str, Any]] = []
    output_entries: list[
        tuple[dict[str, Any], list[tuple[dict[str, Any], str, Any]]]
    ] = []

    # 1. OTel GenAI v1.37+ gen_ai.input.messages / gen_ai.output.messages
    for in_key in (
        "gen_ai.input.messages",
        "gen_ai.prompt.messages",
        "llm.input_messages",
    ):
        raw_in = _maybe_parse_json(attrs.get(in_key))
        if isinstance(raw_in, list):
            for idx, item in enumerate(raw_in):
                if isinstance(item, Mapping):
                    msg, _ = _normalize_otel_message(item, idx)
                    if msg is not None:
                        input_messages.append(msg)
            if input_messages:
                break

    for out_key in ("gen_ai.output.messages", "llm.output_messages"):
        raw_out = _maybe_parse_json(attrs.get(out_key))
        if isinstance(raw_out, list):
            for idx, item in enumerate(raw_out):
                if isinstance(item, Mapping):
                    entry_map = dict(item)
                    if "role" not in entry_map:
                        entry_map["role"] = "assistant"
                    msg, calls = _normalize_otel_message(entry_map, idx)
                    if msg is not None:
                        output_entries.append((msg, calls))
            if output_entries:
                break

    # 2. OpenLLMetry / OTel v1.26-v1.30 indexed gen_ai.prompt.* and gen_ai.completion.*
    if not input_messages:
        indexed_in = _extract_indexed_otel_messages(
            attrs, _OTEL_PROMPT_KEY_RE, default_role="user"
        )
        input_messages.extend(m for m, _ in indexed_in)
    if not output_entries:
        output_entries.extend(
            _extract_indexed_otel_messages(
                attrs, _OTEL_COMPLETION_KEY_RE, default_role="assistant"
            )
        )

    # 3. Span events (gen_ai.system.message, gen_ai.user.message, gen_ai.assistant.message, gen_ai.tool.message, gen_ai.choice)
    raw_events = span.get("events")
    if isinstance(raw_events, list) and raw_events:
        ev_msgs: list[
            tuple[str, dict[str, Any], list[tuple[dict[str, Any], str, Any]]]
        ] = []
        choice_entries: list[
            tuple[dict[str, Any], list[tuple[dict[str, Any], str, Any]]]
        ] = []
        for e_idx, ev in enumerate(raw_events):
            if not isinstance(ev, Mapping):
                continue
            ev_name = str(ev.get("name") or "").strip().lower()
            ev_attrs = _decode_otlp_attrs(ev.get("attributes"))
            body_raw = _maybe_parse_json(ev.get("body", ev_attrs.get("body")))
            body_map = dict(body_raw) if isinstance(body_raw, Mapping) else {}
            merged = {**body_map, **ev_attrs}

            if ev_name == "gen_ai.system.message":
                msg, calls = _normalize_otel_message(
                    {"role": "system", **merged}, e_idx
                )
                if msg is not None:
                    ev_msgs.append((ev_name, msg, calls))
            elif ev_name == "gen_ai.user.message":
                msg, calls = _normalize_otel_message({"role": "user", **merged}, e_idx)
                if msg is not None:
                    ev_msgs.append((ev_name, msg, calls))
            elif ev_name == "gen_ai.tool.message":
                msg, calls = _normalize_otel_message({"role": "tool", **merged}, e_idx)
                if msg is not None:
                    ev_msgs.append((ev_name, msg, calls))
            elif ev_name == "gen_ai.assistant.message":
                msg, calls = _normalize_otel_message(
                    {"role": "assistant", **merged}, e_idx
                )
                if msg is not None:
                    ev_msgs.append((ev_name, msg, calls))
            elif ev_name == "gen_ai.choice":
                choice_msg_raw = _maybe_parse_json(merged.get("message"))
                if isinstance(choice_msg_raw, Mapping):
                    c_payload = {"role": "assistant", **dict(choice_msg_raw)}
                else:
                    c_payload = {"role": "assistant", **merged}
                msg, calls = _normalize_otel_message(c_payload, e_idx)
                if msg is not None:
                    choice_entries.append((msg, calls))

        if not output_entries and choice_entries:
            output_entries.extend(choice_entries)

        if ev_msgs:
            # If no explicit output was provided via attributes or gen_ai.choice,
            # treat trailing gen_ai.assistant.message event(s) as the span's output.
            trailing_split = len(ev_msgs)
            if not output_entries:
                while (
                    trailing_split > 0
                    and ev_msgs[trailing_split - 1][0] == "gen_ai.assistant.message"
                ):
                    trailing_split -= 1
                if trailing_split < len(ev_msgs):
                    for _, msg, calls in ev_msgs[trailing_split:]:
                        output_entries.append((msg, calls))
            if not input_messages:
                input_messages.extend(m for _, m, _ in ev_msgs[:trailing_split])

    return input_messages, output_entries


def _span_sort_key(
    item: tuple[int, dict[str, Any], dict[str, Any], str],
) -> tuple[int, int]:
    order_idx, span, _, _ = item
    raw_ts = (
        span.get("start_time_unix_nano")
        or span.get("startTimeUnixNano")
        or span.get("start_time")
    )
    if isinstance(raw_ts, int):
        return (raw_ts, order_idx)
    if isinstance(raw_ts, str):
        try:
            return (int(raw_ts), order_idx)
        except ValueError:
            pass
    return (0, order_idx)


def import_otel_genai(
    source: Path | str | Sequence[Path],
    *,
    default_slice_id: str = "default",
    deduplicate: bool = True,
    tools_path: Path | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    rules_path: Path | None = None,
    rules: RubricRuleSet | None = None,
    out_dir: Path | None = None,
    holdout_fraction: float = 0.5,
    seed: int = 42,
) -> ImportReport:
    """Import OpenTelemetry GenAI semantic convention JSONL spans (flat or OTLP ``resourceSpans``)."""
    attached_tools = _resolve_attached_tools(tools_path, tools)
    resolved_rules = _resolve_rubric_rules(rules_path, rules)

    paths: list[Path] = []
    if isinstance(source, (str, Path)):
        src = Path(source)
        if src.is_file():
            paths = [src]
        elif src.is_dir():
            paths = sorted(src.glob("*.jsonl")) + sorted(src.glob("*.json"))
        else:
            raise AgentHarnessError.from_code(
                ErrorCode.IMPORT_ERROR, f"OTel GenAI source not found: {src}"
            )
    else:
        paths = [Path(p) for p in source]

    if not paths:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, "No OTel GenAI span files found to import."
        )

    skipped: list[dict[str, str]] = []
    by_trace: dict[str, list[tuple[int, dict[str, Any], dict[str, Any], str]]] = {}
    seq_counter = 0

    for path in paths:
        if not path.is_file():
            skipped.append({"session": path.stem, "reason": f"File not found: {path}"})
            continue
        raw_objs = _read_ndjson(path, path.name, skipped)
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
                by_trace.setdefault(trace_id, []).append(
                    (seq_counter, span, attrs, path.name)
                )
                seq_counter += 1

    all_recs: list[CheckpointRecordV1] = []
    sessions: set[str] = set()

    for trace_id, span_items in by_trace.items():
        ordered_spans = sorted(span_items, key=_span_sort_key)
        emitted: list[CheckpointRecordV1] = []
        fallback: CheckpointRecordV1 | None = None
        active_skill: str | None = None
        running_history: list[dict[str, Any]] = []
        cur_tools = (
            copy.deepcopy(attached_tools) if attached_tools is not None else None
        )

        for s_idx, (_, span, attrs, source_file) in enumerate(ordered_spans):
            span_tools = _extract_otel_span_tools(attrs)
            if span_tools is not None:
                cur_tools = span_tools

            in_msgs, out_entries = _extract_otel_span_io(span, attrs)
            if in_msgs:
                turn_history = copy.deepcopy(in_msgs)
            elif running_history:
                turn_history = copy.deepcopy(running_history)
            else:
                continue

            # Detect if a skill was already invoked inside prior input history.
            for hm in turn_history:
                if hm.get("role") == "assistant" and isinstance(
                    hm.get("tool_calls"), list
                ):
                    for rc in hm["tool_calls"]:
                        if isinstance(rc, Mapping):
                            _, nm, args = _norm_call(dict(rc), s_idx)
                            if nm and (hit := _detect_skill(nm, args)):
                                active_skill = hit

            meta: dict[str, Any] = {
                "trace_id": trace_id,
                "source_file": source_file,
            }
            if raw_sys := attrs.get("gen_ai.system") or attrs.get(
                "gen_ai.provider.name"
            ):
                meta["gen_ai_system"] = str(raw_sys)
            if raw_model := attrs.get("gen_ai.request.model") or attrs.get(
                "gen_ai.response.model"
            ):
                meta["gen_ai_request_model"] = str(raw_model)
            if raw_span_id := span.get("span_id") or span.get("spanId"):
                meta["span_id"] = str(raw_span_id)

            names: list[str] = []
            skill_hit: str | None = None
            out_msgs_only: list[dict[str, Any]] = []
            for out_msg, calls in out_entries:
                out_msgs_only.append(out_msg)
                for _, nm, args in calls:
                    names.append(nm)
                    skill_hit = skill_hit or _detect_skill(nm, args)

            if names:
                slc = (
                    "L1_routing"
                    if skill_hit
                    else (
                        f"L2_execution:{active_skill}"
                        if active_skill
                        else default_slice_id
                    )
                )
                tool_schemas = _extract_tool_param_schemas(cur_tools)
                expected_arg_schemas = {
                    n: copy.deepcopy(tool_schemas[n])
                    for n in dict.fromkeys(names)
                    if n in tool_schemas
                }
                extra_tags = ["L1_routing", f"skill:{skill_hit}"] if skill_hit else []
                emitted.append(
                    CheckpointRecordV1(
                        checkpoint_id=f"{trace_id}_t{s_idx}",
                        session_id=trace_id,
                        slice_id=slc,
                        turn_index=s_idx,
                        messages=copy.deepcopy(turn_history),
                        tools=copy.deepcopy(cur_tools),
                        expected_tools=names,
                        allowed_tools=list(dict.fromkeys(names)),
                        expected_tool_arg_schemas=expected_arg_schemas,
                        expected_skill=skill_hit or active_skill,
                        should_trigger_skill=True if skill_hit else None,
                        surface_tags=extra_tags + [f"tool:{n}" for n in names],
                        metadata=meta,
                    )
                )
                if skill_hit:
                    active_skill = skill_hit
            elif out_entries and fallback is None:
                fallback = CheckpointRecordV1(
                    checkpoint_id=f"{trace_id}_t{s_idx}",
                    session_id=trace_id,
                    slice_id=default_slice_id,
                    turn_index=s_idx,
                    messages=copy.deepcopy(turn_history),
                    tools=copy.deepcopy(cur_tools),
                    expected_skill=active_skill,
                    should_trigger_skill=False if active_skill is None else None,
                    metadata=meta,
                )

            running_history = [*turn_history, *out_msgs_only]

        trace_recs = emitted or ([fallback] if fallback is not None else [])
        if not trace_recs:
            skipped.append(
                {
                    "session": trace_id,
                    "reason": "No replayable OTel GenAI turn checkpoints extracted",
                }
            )
            continue
        sessions.add(trace_id)
        all_recs.extend(trace_recs)

    deduped, dropped = _dedupe(all_recs, deduplicate)
    if not deduped:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "No valid checkpoints extracted from OpenTelemetry GenAI spans.",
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
            out_dir=out_dir,
        )
    import_mode, warnings = _build_import_metadata(
        deduped, rules_matched_checkpoints=matched_rules_count
    )
    return ImportReport(
        source_format="otel_genai",
        checkpoints=deduped,
        sessions_imported=len(sessions),
        deduplicated_count=dropped,
        skipped=skipped,
        import_mode=import_mode,
        rules_matched_checkpoints=matched_rules_count,
        warnings=warnings,
    )


def write_checkpoints_jsonl(
    path: Path, checkpoints: Sequence[CheckpointRecordV1]
) -> Path:
    from ..core.fs import atomic_write_text

    out = Path(path)
    atomic_write_text(
        out,
        "".join(rec.model_dump_json() + "\n" for rec in checkpoints),
        encoding="utf-8",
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


def _materialize_two_arm_workspaces(
    repo_root: Path,
    patch_bytes: bytes,
    out_dir: Path,
) -> tuple[Path, Path, str, set[str]]:
    """Fail-closed materialization of ``baseline/`` and patched ``winner/`` workspace trees."""
    src_root = Path(repo_root).resolve()
    if not src_root.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR, f"repo_root not found: {src_root}"
        )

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

    patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    return baseline_dir, winner_dir, patch_sha, expected_files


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
    baseline_dir, winner_dir, patch_sha, _ = _materialize_two_arm_workspaces(
        repo_root, patch_bytes, dest
    )

    cases: list[dict[str, Any]] = []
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


def _normalize_promptfoo_provider_id(model_id: str) -> str:
    clean = model_id.strip()
    if ":" in clean:
        return clean
    if "/" in clean:
        prefix, rest = clean.split("/", 1)
        if prefix.lower() == "gemini":
            return f"google:{rest}"
        return f"{prefix}:{rest}"
    return clean


def _build_promptfoo_assertions(ckpt: CheckpointRecordV1) -> list[dict[str, Any]]:
    assertions: list[dict[str, Any]] = []
    permitted = list(dict.fromkeys([*ckpt.expected_tools, *ckpt.allowed_tools]))
    if permitted:
        permitted_json = json.dumps(permitted)
        assertions.append(
            {
                "type": "javascript",
                "metric": "tool_selection",
                "value": (
                    f"const permitted = new Set({permitted_json});\n"
                    "const calls = Array.isArray(output?.tool_calls) ? output.tool_calls : "
                    "(Array.isArray(output) ? output : []);\n"
                    "const names = calls.map(c => c?.function?.name ?? c?.name).filter(Boolean);\n"
                    "return names.length > 0 && names.every(n => permitted.has(n));"
                ),
            }
        )
    for tool_name, schema in ckpt.expected_tool_arg_schemas.items():
        tool_json = json.dumps(tool_name)
        assertions.append(
            {
                "type": "is-json",
                "metric": f"tool_args_schema:{tool_name}",
                "transform": (
                    "const calls = Array.isArray(output?.tool_calls) ? output.tool_calls : "
                    "(Array.isArray(output) ? output : []);\n"
                    f"const hit = calls.find(c => (c?.function?.name ?? c?.name) === {tool_json});\n"
                    "const raw = hit?.function?.arguments ?? hit?.arguments;\n"
                    "return typeof raw === 'string' ? raw : JSON.stringify(raw ?? {});"
                ),
                "value": copy.deepcopy(schema),
            }
        )
    if ckpt.forbidden_tools:
        forb_json = json.dumps([t.lower() for t in ckpt.forbidden_tools])
        assertions.append(
            {
                "type": "javascript",
                "metric": "forbidden_tools",
                "value": (
                    f"const forbidden = new Set({forb_json});\n"
                    "const calls = Array.isArray(output?.tool_calls) ? output.tool_calls : "
                    "(Array.isArray(output) ? output : []);\n"
                    "const names = calls.map(c => String(c?.function?.name ?? c?.name ?? '').toLowerCase());\n"
                    "return names.every(n => !forbidden.has(n));"
                ),
            }
        )
    if ckpt.should_trigger_skill is False:
        assertions.append(
            {
                "type": "javascript",
                "metric": "no_spurious_skill_trigger",
                "value": (
                    "const skillTools = new Set("
                    + json.dumps(sorted(DEFAULT_SKILL_TOOL_NAMES))
                    + ");\n"
                    "const calls = Array.isArray(output?.tool_calls) ? output.tool_calls : "
                    "(Array.isArray(output) ? output : []);\n"
                    "const names = calls.map(c => String(c?.function?.name ?? c?.name ?? '').toLowerCase());\n"
                    "return names.every(n => !skillTools.has(n));"
                ),
            }
        )
    if not assertions:
        assertions.append(
            {
                "type": "javascript",
                "metric": "non_empty_output",
                "value": "return Boolean(output);",
            }
        )
    return assertions


def export_promptfoo(
    repo_root: Path,
    patch_path: str | Path,
    checkpoints_path: Path | str | Sequence[CheckpointRecordV1],
    out_dir: Path,
    *,
    model_id: str = "openai:gpt-4o-mini",
    surface_type: SurfaceType | str | None = None,
) -> dict[str, Any]:
    """Export fail-closed 2-arm ``baseline/`` & ``winner/`` trees + runnable ``promptfooconfig.yaml``."""
    if isinstance(checkpoints_path, (str, Path)):
        checkpoints = load_checkpoints_jsonl(Path(checkpoints_path))
    else:
        checkpoints = list(checkpoints_path)
    if not checkpoints:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "checkpoints must be non-empty for Promptfoo export.",
        )

    if isinstance(patch_path, Path):
        if not patch_path.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.IMPORT_ERROR, f"Patch file not found: {patch_path}"
            )
        patch_bytes = patch_path.read_bytes()
    else:
        if (
            "\n" not in patch_path
            and "diff --git " not in patch_path
            and patch_path.strip()
        ):
            cand_file = Path(patch_path)
            if cand_file.is_file():
                patch_bytes = cand_file.read_bytes()
            else:
                patch_bytes = patch_path.encode("utf-8")
        else:
            patch_bytes = patch_path.encode("utf-8")

    dest = Path(out_dir).resolve()
    baseline_dir, winner_dir, patch_sha, expected_files = (
        _materialize_two_arm_workspaces(repo_root, patch_bytes, dest)
    )

    changed_files = sorted(
        rel
        for rel in expected_files
        if (baseline_dir / rel).read_bytes() != (winner_dir / rel).read_bytes()
    )
    candidate_files = changed_files or sorted(
        rel for rel in expected_files if rel.lower().endswith((".md", ".json"))
    )

    if surface_type is not None:
        resolved_surface = (
            surface_type
            if isinstance(surface_type, SurfaceType)
            else SurfaceType(str(surface_type))
        )
    elif candidate_files and all(p.lower().endswith(".json") for p in candidate_files):
        resolved_surface = SurfaceType.MCP_TOOLS
    elif any(Path(p).name.lower() == "skill.md" for p in candidate_files):
        resolved_surface = SurfaceType.SKILL_MD
    else:
        resolved_surface = SurfaceType.INSTRUCTIONS_MD

    provider_id = _normalize_promptfoo_provider_id(model_id)
    shared_tools = next((c.tools for c in checkpoints if c.tools is not None), None)

    prompts_cfg: list[dict[str, Any]]
    providers_cfg: list[dict[str, Any]]

    if resolved_surface == SurfaceType.MCP_TOOLS:
        mcp_rel = next(
            (p for p in candidate_files if p.lower().endswith(".json")), None
        )
        base_tools = shared_tools
        win_tools = shared_tools
        if mcp_rel is not None:
            try:
                base_tools = _normalize_tools_schema(
                    json.loads((baseline_dir / mcp_rel).read_text(encoding="utf-8"))
                )
                win_tools = _normalize_tools_schema(
                    json.loads((winner_dir / mcp_rel).read_text(encoding="utf-8"))
                )
            except (json.JSONDecodeError, AgentHarnessError):
                pass
        prompts_cfg = [
            {
                "id": "agent_turn",
                "label": "agent_turn",
                "raw": json.dumps(
                    [{"role": "user", "content": "{{prompt}}"}], ensure_ascii=False
                ),
            }
        ]
        providers_cfg = [
            {
                "id": provider_id,
                "label": "baseline",
                "config": {"tools": base_tools} if base_tools is not None else {},
            },
            {
                "id": provider_id,
                "label": "winner",
                "config": {"tools": win_tools} if win_tools is not None else {},
            },
        ]
    else:
        md_rels = [p for p in candidate_files if not p.lower().endswith(".json")]
        base_system = "\n\n".join(
            (baseline_dir / p).read_text(encoding="utf-8") for p in md_rels
        )
        win_system = "\n\n".join(
            (winner_dir / p).read_text(encoding="utf-8") for p in md_rels
        )
        prompts_cfg = [
            {
                "id": "baseline",
                "label": "baseline (incumbent)",
                "raw": json.dumps(
                    [
                        {"role": "system", "content": base_system},
                        {"role": "user", "content": "{{prompt}}"},
                    ],
                    ensure_ascii=False,
                ),
            },
            {
                "id": "winner",
                "label": "winner (candidate.patch)",
                "raw": json.dumps(
                    [
                        {"role": "system", "content": win_system},
                        {"role": "user", "content": "{{prompt}}"},
                    ],
                    ensure_ascii=False,
                ),
            },
        ]
        prov_entry: dict[str, Any] = {"id": provider_id, "label": provider_id}
        if shared_tools is not None:
            prov_entry["config"] = {"tools": shared_tools}
        providers_cfg = [prov_entry]

    tests_cfg: list[dict[str, Any]] = []
    for ckpt in checkpoints:
        user_msgs = [
            _text(m.get("content")) for m in ckpt.messages if m.get("role") == "user"
        ]
        prompt_text = (
            user_msgs[-1] if user_msgs else _text(ckpt.messages[-1].get("content"))
        )
        vars_obj: dict[str, Any] = {
            "prompt": prompt_text,
            "checkpoint_id": ckpt.checkpoint_id,
            "session_id": ckpt.session_id,
            "slice_id": ckpt.slice_id,
        }
        if ckpt.tools is not None:
            vars_obj["tools"] = copy.deepcopy(ckpt.tools)
        tests_cfg.append(
            {
                "description": f"{ckpt.checkpoint_id} ({ckpt.session_id} / {ckpt.slice_id})",
                "vars": vars_obj,
                "metadata": {
                    "checkpoint_id": ckpt.checkpoint_id,
                    "session_id": ckpt.session_id,
                    "slice_id": ckpt.slice_id,
                    "surface_tags": list(ckpt.surface_tags),
                    "expected_tools": list(ckpt.expected_tools),
                    "allowed_tools": list(ckpt.allowed_tools),
                    "forbidden_tools": list(ckpt.forbidden_tools),
                    "expected_skill": ckpt.expected_skill,
                    "should_trigger_skill": ckpt.should_trigger_skill,
                },
                "assert": _build_promptfoo_assertions(ckpt),
            }
        )

    config_doc: dict[str, Any] = {
        "description": f"PromptPrism 2-arm agent audit ({resolved_surface.value})",
        "metadata": {
            "schema_version": "1.0.0",
            "surface_type": resolved_surface.value,
            "candidate_patch_sha256": patch_sha,
            "arms": {"baseline": "baseline", "winner": "winner"},
        },
        "prompts": prompts_cfg,
        "providers": providers_cfg,
        "tests": tests_cfg,
    }
    config_path = dest / "promptfooconfig.yaml"
    config_path.write_text(
        yaml.safe_dump(config_doc, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return {
        "config_path": str(config_path),
        "baseline_dir": str(baseline_dir),
        "winner_dir": str(winner_dir),
        "case_count": len(tests_cfg),
        "model_id": provider_id,
        "surface_type": resolved_surface.value,
        "candidate_patch_sha256": patch_sha,
    }


__all__ = [
    "ImportReport",
    "SplitResult",
    "import_agent_traces",
    "import_jsonl_transcripts",
    "import_sessions",
    "import_otel_genai",
    "write_checkpoints_jsonl",
    "load_checkpoints_jsonl",
    "split_screen_holdout",
    "export_skills_eval",
    "export_promptfoo",
]
