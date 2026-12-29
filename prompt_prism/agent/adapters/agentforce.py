"""Zero-SDK Salesforce Agentforce adapter (STDM traces, XXE-safe XML surface, Testing Center export).

Implements ADR-0002 Section 2.4 strictly inside Layer 3 (``prompt_prism.agent.adapters``)
with zero mandatory external SDK or XML library dependencies (never requires ``lxml``,
``defusedxml``, or ``simple-salesforce``):

1. :class:`AgentforceTraceAdapter` & :func:`import_agentforce_stdm`
   Parses Salesforce Data Cloud Session Tracing Data Model (STDM) JSONL, JSON, and CSV
   exports (``AiAgentSession``, ``AiAgentInteraction``, ``AiAgentInteractionStep``) into
   session-clustered :class:`CheckpointRecordV1` records enriched with optional ``--tools``
   and ``--rules`` (:class:`RubricRuleSet`).
2. :class:`AgentforceXMLSurfaceAdapter` (:attr:`SurfaceType.AGENTFORCE_XML`)
   Enforces a fail-closed XXE / DTD / entity-expansion guard prior to stdlib XML validation
   and performs byte-exact character-span splicing directly on raw SFDX Metadata API XML
   (``*.genAiPlugin-meta.xml``, ``*.genAiFunction-meta.xml``, ``*.genAiPlanner-meta.xml``),
   preserving XML declarations, ``xmlns``, comments, attribute ordering, and whitespace
   byte-for-byte for ``git apply`` and ``sf project deploy``.
3. :func:`export_agentforce_testing_center`
   Stages fail-closed ``baseline/`` and ``winner/`` workspace trees and emits an
   Agentforce Testing Center batch specification (``test_spec.yaml`` + ``test_cases.csv``).
4. :class:`AgentforceSandboxClient` & :class:`AgentforceSandboxCallable`
   Zero-SDK ``--client`` adapter protocol for plugging an Agentforce Sandbox / Atlas
   Reasoning Engine Testing API callable into PromptPrism confirmation runs via
   ``prompt_prism.runner.loader``.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET  # nosec B405
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import yaml

from ...core.llm import LLMClient, LLMResponse
from ...core.regex_safety import compile_safe_regex
from ..errors import AgentHarnessError, ErrorCode
from ..importers import (
    ImportReport,
    _build_import_metadata,
    _dedupe,
    _extract_tool_param_schemas,
    _materialize_two_arm_workspaces,
    _resolve_attached_tools,
    _resolve_rubric_rules,
    load_checkpoints_jsonl,
    split_screen_holdout,
)
from ..models import (
    CheckpointRecordV1,
    FactorOperation,
    FactorSpec,
    ImmutableSpan,
    SurfaceType,
)
from ..rubric_rules import RubricRuleSet, apply_rubric_rules

# ---------------------------------------------------------------------------
# Constants & security patterns
# ---------------------------------------------------------------------------

_AGENTFORCE_XML_SUFFIXES: tuple[str, ...] = (
    ".genaiplugin-meta.xml",
    ".genaifunction-meta.xml",
    ".genaiplanner-meta.xml",
)

# Reject DTD, ENTITY, ELEMENT, ATTLIST, NOTATION, and DTD conditional sections
# case-insensitively before invoking stdlib xml.etree.ElementTree.
_XML_FORBIDDEN_DTD_RE = re.compile(
    r"<!\s*(?:DOCTYPE|ENTITY|ELEMENT|ATTLIST|NOTATION)\b|<!\[(?:INCLUDE|IGNORE)\[",
    re.IGNORECASE,
)

# Top-level structural SFDX identity tags that must never be mutated or pruned.
_LOCKED_STRUCTURAL_TAGS: frozenset[str] = frozenset(
    {"masterLabel", "developerName", "pluginType"}
)

# Compliance, PII, escalation, and safety guardrail patterns auto-locked in XML surfaces.
_AGENTFORCE_SAFETY_RE = re.compile(
    r"\b(?:"
    r"pii|personally\s+identifiable|ssn|social\s+security|credit\s+card|"
    r"hipaa|gdpr|ccpa|pci[\s-]?dss|sox|ferpa|"
    r"compliance|regulatory|audit\s+trail|trust\s+layer|einstein\s+trust|"
    r"escalat(?:e|ion|ing)|human\s+agent|live\s+agent|handoff|hand[\s-]?off|"
    r"transfer\s+to\s+(?:human|agent|supervisor)|"
    r"guardrail(?:s)?|safety|security|permissions?|secrets?|credentials?|"
    r"forbidden|prohibited|confidential|"
    r"(?:never|do\s+not|must\s+not)\s+"
    r"(?:disclose|expose|leak|share|reveal|bypass|delete|drop|remove|execute|"
    r"run|modify|override|fabricate|truncate|purge)|"
    r"drop\s+table|rm\s+-rf"
    r")\b",
    re.IGNORECASE,
)

_STDM_MARKER_KEYS: frozenset[str] = frozenset(
    {
        "aiagentsession",
        "aiagentsessionid",
        "aiagentinteraction",
        "aiagentinteractionid",
        "aiagentinteractionstep",
        "aiagentinteractionstepid",
        "aiagentinteractionsteptype",
        "aiagentname",
        "genaiplugin",
        "genaipluginname",
        "genaifunction",
        "genaifunctionname",
        "topicname",
        "topicapiname",
        "actionname",
        "actionapiname",
        "userutterance",
        "agentresponse",
        "inputvaluetext",
        "outputvaluetext",
    }
)

_STDM_RECORD_TYPES: frozenset[str] = frozenset(
    {
        "aiagentsession",
        "aiagentinteraction",
        "aiagentinteractionstep",
        "aiagentinteractionmessage",
        "genaiplugin",
        "genaifunction",
    }
)


# ---------------------------------------------------------------------------
# Helpers: token estimation, slugifying, XML XXE validation & raw-span scanner
# ---------------------------------------------------------------------------


def _est_tokens(text: str) -> int:
    s = text.strip()
    return max(1, (len(s) + 3) // 4) if s else 0


def _slugify(label: str, used: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "clause"
    fid, n = f"f_{base[:40]}", 2
    while fid in used:
        fid, n = f"f_{base[:36]}_{n}", n + 1
    used.add(fid)
    return fid


def _compile_extra_lock_patterns(
    extra_lock_patterns: Sequence[str] | None,
) -> list[Any]:
    if not extra_lock_patterns:
        return []
    compiled: list[Any] = []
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


def _matches_extra(text: str, extra_lock_res: Sequence[Any]) -> bool:
    return any(bool(pat.search(text)) for pat in extra_lock_res)


def _find_ranges(text: str, needle: str) -> list[tuple[int, int]]:
    if not needle:
        return []
    out: list[tuple[int, int]] = []
    pos = 0
    while (idx := text.find(needle, pos)) != -1:
        out.append((idx, idx + len(needle)))
        pos = idx + 1
    return out


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    if ":" in tag:
        return tag.split(":", 1)[-1]
    return tag


def validate_agentforce_xml(xml_text: str, *, file_path: str = "<xml>") -> ET.Element:
    """Fail-closed XXE / DTD / entity-expansion guard followed by stdlib XML validation.

    Rejects ``<!DOCTYPE``, ``<!ENTITY``, ``<!ELEMENT``, ``<!ATTLIST``, ``<!NOTATION``,
    DTD conditional sections, and NUL bytes *before* passing ``xml_text`` to stdlib
    ``xml.etree.ElementTree.fromstring``.
    """
    if not isinstance(xml_text, str) or not xml_text.strip():
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Agentforce XML content in {file_path!r} must be a non-empty string.",
            {"file_path": file_path},
        )
    if "\x00" in xml_text:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Agentforce XML in {file_path!r} contains forbidden NUL bytes.",
            {"file_path": file_path},
        )
    if match := _XML_FORBIDDEN_DTD_RE.search(xml_text):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Forbidden XML DTD/ENTITY declaration ({match.group(0)!r}) rejected in "
            f"{file_path!r} to prevent XXE / entity-expansion attacks.",
            {"file_path": file_path, "matched": match.group(0)},
        )
    try:
        # Guarded immediately above by _XML_FORBIDDEN_DTD_RE rejecting all DOCTYPE/ENTITY/DTD constructs.
        return ET.fromstring(xml_text)  # nosec B314
    except (ET.ParseError, ValueError, RecursionError) as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Malformed Agentforce XML in {file_path!r}: {exc}",
            {"file_path": file_path},
        ) from exc


@dataclass(frozen=True)
class _XmlElementSpan:
    local_name: str
    depth: int
    parent_name: str | None
    outer_start: int
    outer_end: int
    inner_start: int
    inner_end: int

    def raw_outer(self, text: str) -> str:
        return text[self.outer_start : self.outer_end]

    def raw_inner(self, text: str) -> str:
        return text[self.inner_start : self.inner_end]


def _scan_xml_element_spans(xml_text: str) -> list[_XmlElementSpan]:
    """Scan validated raw XML text and return exact character spans per element.

    Skips XML comments (``<!--...-->``), CDATA sections (``<![CDATA[...]]>``), and
    processing instructions (``<?...?>``) while handling quoted attribute values cleanly.
    """
    spans: list[_XmlElementSpan] = []
    # Stack entries: (local_name, depth, parent_name, outer_start, inner_start)
    stack: list[tuple[str, int, str | None, int, int]] = []
    n = len(xml_text)
    pos = 0

    while pos < n:
        lt = xml_text.find("<", pos)
        if lt == -1:
            break
        if xml_text.startswith("<!--", lt):
            end_comment = xml_text.find("-->", lt + 4)
            if end_comment == -1:
                break
            pos = end_comment + 3
            continue
        if xml_text.startswith("<![CDATA[", lt):
            end_cdata = xml_text.find("]]>", lt + 9)
            if end_cdata == -1:
                break
            pos = end_cdata + 3
            continue
        if xml_text.startswith("<?", lt):
            end_pi = xml_text.find("?>", lt + 2)
            if end_pi == -1:
                break
            pos = end_pi + 2
            continue
        if xml_text.startswith("</", lt):
            gt = xml_text.find(">", lt + 2)
            if gt == -1:
                break
            if stack:
                open_local, depth, parent_name, outer_start, inner_start = stack.pop()
                spans.append(
                    _XmlElementSpan(
                        local_name=open_local,
                        depth=depth,
                        parent_name=parent_name,
                        outer_start=outer_start,
                        outer_end=gt + 1,
                        inner_start=inner_start,
                        inner_end=lt,
                    )
                )
            pos = gt + 1
            continue

        # Opening or self-closing tag
        name_start = lt + 1
        name_end = name_start
        while name_end < n and xml_text[name_end] not in (" ", "\t", "\r", "\n", "/", ">"):
            name_end += 1
        raw_tag = xml_text[name_start:name_end]
        local_name = _strip_ns(raw_tag)

        j = name_end
        quote: str | None = None
        while j < n:
            ch = xml_text[j]
            if quote is not None:
                if ch == quote:
                    quote = None
            elif ch in ('"', "'"):
                quote = ch
            elif ch == ">":
                break
            j += 1
        if j >= n:
            break

        self_closing = xml_text[name_end:j].rstrip().endswith("/")
        depth = len(stack)
        parent_name = stack[-1][0] if stack else None
        if self_closing:
            spans.append(
                _XmlElementSpan(
                    local_name=local_name,
                    depth=depth,
                    parent_name=parent_name,
                    outer_start=lt,
                    outer_end=j + 1,
                    inner_start=j + 1,
                    inner_end=j + 1,
                )
            )
        else:
            stack.append((local_name, depth, parent_name, lt, j + 1))
        pos = j + 1

    spans.sort(key=lambda sp: (sp.outer_start, -sp.outer_end))
    return spans


def _expand_line_block_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Expand an element's ``(start, end)`` to full-line boundaries if it owns its lines."""
    line_start = text.rfind("\n", 0, start) + 1
    leading = text[line_start:start]
    if leading and any(ch not in (" ", "\t") for ch in leading):
        return start, end
    k = end
    n = len(text)
    while k < n and text[k] in (" ", "\t"):
        k += 1
    if k == n:
        return line_start, k
    if text[k : k + 2] == "\r\n":
        return line_start, k + 2
    if text[k] in ("\n", "\r"):
        return line_start, k + 1
    return start, end


def _extract_child_text(xml_text: str, parent_span: _XmlElementSpan, child_tag: str) -> str | None:
    """Return stripped text of the first direct child element named ``child_tag`` inside ``parent_span``."""
    inner = parent_span.raw_inner(xml_text)
    if not inner:
        return None
    pat = re.compile(
        rf"<(?:[A-Za-z_][\w.-]*:)?{re.escape(child_tag)}\b[^>]*>(.*?)</(?:[A-Za-z_][\w.-]*:)?{re.escape(child_tag)}\s*>",
        re.DOTALL,
    )
    if m := pat.search(inner):
        val = m.group(1).strip()
        return val or None
    return None


def _extract_root_developer_name(root: ET.Element) -> str | None:
    for child in root:
        if _strip_ns(child.tag) == "developerName" and child.text and child.text.strip():
            return child.text.strip()
    return None


# ---------------------------------------------------------------------------
# Byte-exact splicing helpers (mirrors workspace.py without circular import)
# ---------------------------------------------------------------------------

_TextEdit = tuple[int, int, str, str, int, int]


def _factor_search_needle(factor: FactorSpec) -> str:
    if factor.operation == FactorOperation.PRUNE:
        return factor.verbatim_text
    if factor.operation == FactorOperation.REPLACE:
        return factor.absent_text
    return factor.anchor_text or ""


def _resolve_factor_edit(
    factor: FactorSpec,
    start: int,
    end: int,
    levels: Mapping[str, int],
) -> _TextEdit | None:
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
        return None
    if factor.operation == FactorOperation.PRUNE:
        return (start, end, factor.absent_text, factor.factor_id, start, end)
    if factor.operation == FactorOperation.REPLACE:
        return (start, end, factor.verbatim_text, factor.factor_id, start, end)
    pos = start if factor.anchor_position == "before" else end
    return (pos, pos, factor.verbatim_text, factor.factor_id, start, end)


def _check_unique_and_unlocked(
    hits: list[tuple[int, int]],
    text: str,
    locks: Sequence[ImmutableSpan],
    fid: str,
    rel: str,
) -> tuple[int, int]:
    if not hits:
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Span not found for {fid!r} in {rel!r}.",
            {"factor_id": fid, "file_path": rel},
        )
    if len(hits) > 1:
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_AMBIGUOUS,
            f"Span for {fid!r} matched {len(hits)} times in {rel!r}.",
            {"factor_id": fid, "file_path": rel, "matches": len(hits)},
        )
    f_start, f_end = hits[0]
    for lock in locks:
        for l_start, l_end in _find_ranges(text, lock.verbatim_text):
            if f_start < l_end and l_start < f_end:
                raise AgentHarnessError.from_code(
                    ErrorCode.LOCKLIST_VIOLATION,
                    f"Factor {fid!r} overlaps immutable span in {rel!r}.",
                    {"factor_id": fid, "file_path": rel, "reason": lock.reason},
                )
    return f_start, f_end


def _apply_edits(text: str, edits: Sequence[_TextEdit], rel: str) -> str:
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
                        f"Conflicting insertions at identical offset for {fid1!r} and {fid2!r} in {rel!r}.",
                    )
            elif not is_ins1 and not is_ins2:
                if s1 < e2 and s2 < e1:
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPAN_AMBIGUOUS,
                        f"Overlapping factors {fid1!r} and {fid2!r} in {rel!r}.",
                    )
            else:
                if is_ins1:
                    pos, a_s, a_e, r_s, r_e = s1, g1_s, g1_e, s2, e2
                else:
                    pos, a_s, a_e, r_s, r_e = s2, g2_s, g2_e, s1, e1
                if (r_s < pos < r_e) or (a_s < r_e and r_s < a_e):
                    raise AgentHarnessError.from_code(
                        ErrorCode.SPAN_AMBIGUOUS,
                        f"Conflicting edits between {fid1!r} and {fid2!r} in {rel!r}.",
                    )
    norm.sort(key=lambda e: (e[0], e[1]))
    out = text
    for start, end, repl, _, _, _ in reversed(norm):
        out = out[:start] + repl + out[end:]
    return out


def _infer_factor_level_in_text(factor: FactorSpec, text: str) -> int:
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


# ---------------------------------------------------------------------------
# 1. Salesforce Data Cloud STDM Trace Importer & Adapter
# ---------------------------------------------------------------------------


def _canonical_key(key: str) -> str:
    k = key.strip().lower()
    if k.startswith("ssot__"):
        k = k[6:]
    for suffix in ("__dlm", "__c", "__r"):
        if k.endswith(suffix):
            k = k[: -len(suffix)]
            break
    return re.sub(r"[^a-z0-9]", "", k)


def _norm_row_map(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if not isinstance(k, str):
            continue
        ck = _canonical_key(k)
        if ck and ck not in out:
            out[ck] = v
    return out


def _first_str(norm: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for k in keys:
        val = norm.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return str(val)
    return None


def _first_val(norm: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        val = norm.get(k)
        if val is not None and val != "":
            return val
    return None


def _parse_json_maybe(raw: Any) -> Any:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s[0] in ("{", "["):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return s
        return s
    return raw


def _parse_str_list_maybe(raw: Any) -> list[str]:
    if raw is None or raw == "":
        return []
    parsed = _parse_json_maybe(raw)
    if isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    if isinstance(parsed, str):
        if "," in parsed:
            return [part.strip() for part in parsed.split(",") if part.strip()]
        return [parsed.strip()] if parsed.strip() else []
    return []


def _infer_json_schema_from_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    if isinstance(value, list):
        return {"type": "array"}
    if isinstance(value, dict):
        props = {
            str(k): _infer_json_schema_from_value(v) for k, v in sorted(value.items())
        }
        schema: dict[str, Any] = {"type": "object", "properties": props}
        if props:
            schema["required"] = sorted(props.keys())
        return schema
    return {}


def _infer_arg_schema_from_dict(args: Mapping[str, Any]) -> dict[str, Any]:
    props: dict[str, dict[str, Any]] = {}
    for k, v in sorted(args.items()):
        if isinstance(k, str) and k.strip():
            props[k.strip()] = _infer_json_schema_from_value(v)
    schema: dict[str, Any] = {"type": "object", "properties": props}
    if props:
        schema["required"] = sorted(props.keys())
    return schema


def _merge_inferred_arg_schemas(
    existing: dict[str, Any] | None, incoming: dict[str, Any]
) -> dict[str, Any]:
    if existing is None:
        return copy.deepcopy(incoming)
    props = copy.deepcopy(existing.get("properties", {}))
    in_props = incoming.get("properties", {})
    for k, v in in_props.items():
        if k not in props:
            props[k] = copy.deepcopy(v)
        elif props[k] != v:
            # Widen conflicting primitive types cleanly without failing validation.
            props[k] = {}
    req_a = set(existing.get("required", []))
    req_b = set(incoming.get("required", []))
    merged: dict[str, Any] = {"type": "object", "properties": props}
    common_req = sorted(req_a & req_b)
    if common_req:
        merged["required"] = common_req
    return merged


def _detect_stdm_record_kind(norm: Mapping[str, Any], source_hint: str = "") -> str:
    raw_kind = _first_str(
        norm,
        (
            "recordtype",
            "objecttype",
            "entitytype",
            "dmotype",
            "eventtype",
            "type",
            "kind",
        ),
    )
    if raw_kind:
        ck = _canonical_key(raw_kind)
        if ck in ("aiagentsession", "session"):
            return "session"
        if ck in ("aiagentinteraction", "interaction"):
            return "interaction"
        if ck in ("aiagentinteractionstep", "step", "actionstep", "genaifunction", "topicstep"):
            return "step"
        if ck in ("aiagentinteractionmessage", "message"):
            return "message"
    hint = _canonical_key(source_hint)
    if "interactionstep" in hint:
        return "step"
    if "interactionmessage" in hint:
        return "message"
    if "interaction" in hint:
        return "interaction"
    if "session" in hint and not (
        _first_str(norm, ("userutterance", "usermessage", "utterance", "prompt", "actionname", "genaifunction"))
    ):
        return "session"
    if _first_str(norm, ("actionname", "actionapiname", "genaifunction", "genaifunctionname")) and not _first_str(
        norm, ("userutterance", "usermessage", "utterance", "prompt", "inputmessage", "inputtext")
    ):
        return "step"
    return "flat"


@dataclass
class _TurnAccumulator:
    session_id: str
    interaction_id: str
    turn_order: int
    slice_id: str | None = None
    system_messages: list[str] = field(default_factory=list)
    user_utterance: str | None = None
    assistant_response: str | None = None
    explicit_messages: list[dict[str, Any]] = field(default_factory=list)
    topic_name: str | None = None
    should_trigger_skill: bool | None = None
    actions: list[tuple[str, dict[str, Any] | None, str | None]] = field(
        default_factory=list
    )
    forbidden_tools: list[str] = field(default_factory=list)
    extra_tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _read_stdm_file(
    path: Path, skipped: list[dict[str, str]]
) -> list[tuple[dict[str, Any], str]]:
    suffix = path.suffix.lower()
    rows: list[tuple[dict[str, Any], str]] = []
    if suffix == ".csv":
        try:
            text = path.read_text(encoding="utf-8-sig")
            reader = csv.DictReader(text.splitlines())
            if not reader.fieldnames:
                skipped.append({"source": path.name, "reason": "Empty CSV header"})
                return []
            for raw in reader:
                cleaned = {str(k): v for k, v in raw.items() if k is not None}
                if any(isinstance(v, str) and v.strip() for v in cleaned.values()):
                    rows.append((cleaned, path.stem))
        except (OSError, csv.Error, UnicodeDecodeError) as exc:
            skipped.append({"source": path.name, "reason": f"Malformed CSV: {exc}"})
            return []
        return rows

    if suffix in (".jsonl", ".ndjson"):
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            skipped.append({"source": path.name, "reason": f"Unreadable JSONL: {exc}"})
            return []
        for lineno, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("JSONL line must be a JSON object")
                rows.append((obj, path.stem))
            except (json.JSONDecodeError, ValueError) as exc:
                skipped.append(
                    {
                        "source": f"{path.name}:{lineno}",
                        "reason": f"Malformed JSONL line: {exc}",
                    }
                )
        return rows

    if suffix == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            skipped.append({"source": path.name, "reason": f"Malformed JSON: {exc}"})
            return []
        if isinstance(obj, list):
            for idx, item in enumerate(obj):
                if isinstance(item, dict):
                    rows.append((item, path.stem))
                else:
                    skipped.append(
                        {
                            "source": f"{path.name}[{idx}]",
                            "reason": "JSON array element must be an object",
                        }
                    )
        elif isinstance(obj, dict):
            extracted = False
            for container_key in (
                "records",
                "sessions",
                "interactions",
                "steps",
                "events",
                "data",
            ):
                seq = obj.get(container_key)
                if isinstance(seq, list) and all(isinstance(x, dict) for x in seq):
                    # Preserve top-level session/agent identifiers if this is a single session wrapper.
                    parent_sid = obj.get("sessionId") or obj.get("session_id") or obj.get("id")
                    parent_agent = obj.get("agentName") or obj.get("agentDeveloperName")
                    for item in seq:
                        merged = dict(item)
                        if parent_sid and not (
                            merged.get("sessionId")
                            or merged.get("session_id")
                            or merged.get("AiAgentSessionId")
                        ):
                            merged["sessionId"] = parent_sid
                        if parent_agent and not merged.get("agentName"):
                            merged["agentName"] = parent_agent
                        rows.append((merged, container_key))
                    extracted = True
                    break
            if not extracted:
                rows.append((obj, path.stem))
        else:
            skipped.append(
                {"source": path.name, "reason": "JSON root must be an object or array"}
            )
        return rows

    skipped.append(
        {"source": path.name, "reason": f"Unsupported STDM file extension {suffix!r}"}
    )
    return []


def _extract_step_action(
    norm: Mapping[str, Any],
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    action_name = _first_str(
        norm,
        (
            "actionname",
            "actionapiname",
            "genaifunction",
            "genaifunctionname",
            "functionname",
            "toolname",
            "action",
        ),
    )
    if not action_name:
        step_type = (_first_str(norm, ("steptype", "aiagentinteractionsteptype")) or "").lower()
        if "action" in step_type or "function" in step_type:
            action_name = _first_str(norm, ("name", "stepname"))
    raw_args = _first_val(
        norm,
        (
            "actioninput",
            "inputvalue",
            "inputvalues",
            "inputvaluetext",
            "inputargs",
            "arguments",
            "parameters",
            "toolinput",
            "functionarguments",
        ),
    )
    parsed_args = _parse_json_maybe(raw_args)
    args_dict: dict[str, Any] | None = (
        dict(parsed_args) if isinstance(parsed_args, Mapping) else None
    )
    raw_out = _first_val(
        norm,
        (
            "actionoutput",
            "outputvalue",
            "outputvaluetext",
            "tooloutput",
            "stepoutput",
            "result",
        ),
    )
    out_text: str | None = None
    if raw_out is not None and raw_out != "":
        out_text = (
            raw_out
            if isinstance(raw_out, str)
            else json.dumps(raw_out, sort_keys=True, ensure_ascii=False)
        )
    return action_name, args_dict, out_text


def _extract_topic(norm: Mapping[str, Any]) -> str | None:
    topic = _first_str(
        norm,
        (
            "topicname",
            "topicapiname",
            "genaiplugin",
            "genaipluginname",
            "pluginname",
            "aiagentinteractiontopic",
            "expectedtopic",
            "expectedskill",
            "topic",
        ),
    )
    if not topic:
        step_type = (_first_str(norm, ("steptype", "aiagentinteractionsteptype")) or "").lower()
        if "topic" in step_type or "plugin" in step_type:
            topic = _first_str(norm, ("name", "stepname"))
    return topic


def _ingest_stdm_rows(
    raw_rows: Sequence[tuple[dict[str, Any], str]],
    skipped: list[dict[str, str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[_TurnAccumulator]]]:
    """Group heterogeneous STDM DMO rows into per-session ordered turns."""
    session_meta: dict[str, dict[str, Any]] = {}
    turns_by_session: dict[str, list[_TurnAccumulator]] = {}
    turns_by_interaction: dict[str, _TurnAccumulator] = {}
    deferred_steps: list[tuple[dict[str, Any], dict[str, Any], str]] = []

    def _get_or_create_turn(
        sid: str,
        iid: str | None,
        *,
        create_new_if_no_iid: bool,
    ) -> _TurnAccumulator:
        if iid and iid in turns_by_interaction:
            return turns_by_interaction[iid]
        sess_turns = turns_by_session.setdefault(sid, [])
        if iid is None and not create_new_if_no_iid and sess_turns:
            return sess_turns[-1]
        turn_idx = len(sess_turns)
        eff_iid = iid or f"{sid}_turn_{turn_idx}"
        turn = _TurnAccumulator(
            session_id=sid, interaction_id=eff_iid, turn_order=turn_idx
        )
        sess_turns.append(turn)
        turns_by_interaction[eff_iid] = turn
        return turn

    def _apply_step_to_turn(turn: _TurnAccumulator, norm: Mapping[str, Any]) -> None:
        if topic := _extract_topic(norm):
            if turn.topic_name is None:
                turn.topic_name = topic
        act_name, act_args, act_out = _extract_step_action(norm)
        if act_name:
            turn.actions.append((act_name, act_args, act_out))
        if forb := _parse_str_list_maybe(
            _first_val(norm, ("forbiddentools", "forbiddenactions"))
        ):
            turn.forbidden_tools.extend(forb)
        if tags := _parse_str_list_maybe(_first_val(norm, ("surfacetags", "tags"))):
            turn.extra_tags.extend(tags)

    for row_idx, (raw, hint) in enumerate(raw_rows):
        norm = _norm_row_map(raw)
        kind = _detect_stdm_record_kind(norm, hint)

        # Nested session object with interactions list
        if isinstance(raw.get("interactions"), list):
            nested_sid = (
                _first_str(norm, ("sessionid", "aiagentsessionid", "id"))
                or f"af_session_{row_idx}"
            )
            meta = session_meta.setdefault(nested_sid, {})
            if ag := _first_str(norm, ("agentname", "agentdevelopername", "plannername", "aiagentname")):
                meta["agent_name"] = ag
            for sub_i, inter in enumerate(raw["interactions"]):
                if not isinstance(inter, dict):
                    continue
                sub = dict(inter)
                sub.setdefault("sessionId", nested_sid)
                sub.setdefault("interactionId", inter.get("interactionId") or f"{nested_sid}_i{sub_i}")
                sub_norm = _norm_row_map(sub)
                turn = _get_or_create_turn(
                    nested_sid,
                    _first_str(sub_norm, ("interactionid", "aiagentinteractionid", "id")),
                    create_new_if_no_iid=True,
                )
                if slc := _first_str(sub_norm, ("sliceid",)):
                    turn.slice_id = slc
                if utter := _first_str(
                    sub_norm,
                    ("userutterance", "usermessage", "inputmessage", "inputtext", "utterance", "prompt", "input"),
                ):
                    turn.user_utterance = utter
                if resp := _first_str(
                    sub_norm,
                    ("agentresponse", "assistantmessage", "outputmessage", "outputtext", "response", "output"),
                ):
                    turn.assistant_response = resp
                if topic := _extract_topic(sub_norm):
                    turn.topic_name = topic
                if isinstance(sub.get("messages"), list):
                    turn.explicit_messages.extend(
                        m for m in sub["messages"] if isinstance(m, dict) and m.get("role")
                    )
                if isinstance(sub.get("steps"), list):
                    for st in sub["steps"]:
                        if isinstance(st, dict):
                            _apply_step_to_turn(turn, _norm_row_map(st))
                else:
                    _apply_step_to_turn(turn, sub_norm)
            continue

        if kind == "session":
            sid = _first_str(norm, ("sessionid", "aiagentsessionid", "id"))
            if not sid:
                skipped.append({"source": f"{hint}[{row_idx}]", "reason": "AiAgentSession row missing sessionId"})
                continue
            meta = session_meta.setdefault(sid, {})
            if ag := _first_str(norm, ("agentname", "agentdevelopername", "plannername", "aiagentname")):
                meta["agent_name"] = ag
            if ch := _first_str(norm, ("channel", "channeltype")):
                meta["channel"] = ch
            continue

        sid = _first_str(norm, ("sessionid", "aiagentsessionid"))
        iid = _first_str(norm, ("interactionid", "aiagentinteractionid"))
        if kind == "interaction" and iid is None:
            iid = _first_str(norm, ("id",))

        if kind in ("step", "message") and (sid is None or (iid and iid not in turns_by_interaction)):
            deferred_steps.append((raw, norm, hint))
            continue

        if not sid:
            skipped.append(
                {
                    "source": f"{hint}[{row_idx}]",
                    "reason": "STDM row missing sessionId / AiAgentSessionId",
                }
            )
            continue

        meta = session_meta.setdefault(sid, {})
        if ag := _first_str(norm, ("agentname", "agentdevelopername", "plannername", "aiagentname")):
            meta.setdefault("agent_name", ag)

        utter = _first_str(
            norm,
            (
                "userutterance",
                "usermessage",
                "inputmessage",
                "inputtext",
                "utterance",
                "prompt",
            ),
        )
        if utter is None and kind in ("interaction", "flat"):
            role = (_first_str(norm, ("role", "sendertype", "participantrole")) or "").lower()
            if role in ("", "user", "enduser", "customer"):
                utter = _first_str(norm, ("message", "text", "content", "input"))

        # Decide whether flat row without interaction_id opens a new turn or appends to current turn.
        create_new = bool(utter)
        if iid is None and create_new and sid in turns_by_session and turns_by_session[sid]:
            last = turns_by_session[sid][-1]
            row_tidx = _first_str(norm, ("turnindex", "sequencenumber"))
            last_tidx = last.metadata.get("raw_turn_index")
            if last.user_utterance == utter and (
                (row_tidx is not None and row_tidx == last_tidx)
                or (row_tidx is None and _extract_step_action(norm)[0] is not None)
            ):
                create_new = False

        turn = _get_or_create_turn(sid, iid, create_new_if_no_iid=create_new)
        if slc := _first_str(norm, ("sliceid",)):
            turn.slice_id = slc
        if raw_tidx := _first_str(norm, ("turnindex", "sequencenumber")):
            turn.metadata["raw_turn_index"] = raw_tidx
        if sys_p := _first_str(norm, ("systemprompt", "systemmessage")):
            if sys_p not in turn.system_messages:
                turn.system_messages.append(sys_p)
        if utter and not turn.user_utterance:
            turn.user_utterance = utter
        if resp := _first_str(
            norm,
            ("agentresponse", "assistantmessage", "outputmessage", "outputtext", "response"),
        ):
            turn.assistant_response = resp
        if isinstance(raw.get("messages"), list):
            for m in raw["messages"]:
                if isinstance(m, dict) and m.get("role"):
                    turn.explicit_messages.append(copy.deepcopy(m))
        if raw_trigger := _first_val(norm, ("shouldtriggerskill", "shouldtriggertopic")):
            if isinstance(raw_trigger, bool):
                turn.should_trigger_skill = raw_trigger
            elif isinstance(raw_trigger, str) and raw_trigger.strip().lower() in ("true", "false"):
                turn.should_trigger_skill = raw_trigger.strip().lower() == "true"

        if isinstance(raw.get("steps"), list):
            if topic := _extract_topic(norm):
                turn.topic_name = turn.topic_name or topic
            for st in raw["steps"]:
                if isinstance(st, dict):
                    _apply_step_to_turn(turn, _norm_row_map(st))
        else:
            _apply_step_to_turn(turn, norm)

    # Second pass: resolve deferred step/message rows once all interactions are indexed.
    for d_idx, (raw, norm, hint) in enumerate(deferred_steps):
        iid = _first_str(norm, ("interactionid", "aiagentinteractionid"))
        sid = _first_str(norm, ("sessionid", "aiagentsessionid"))
        turn_ref: _TurnAccumulator | None = None
        if iid and iid in turns_by_interaction:
            turn_ref = turns_by_interaction[iid]
        elif sid and sid in turns_by_session and turns_by_session[sid]:
            turn_ref = turns_by_session[sid][-1]
        elif sid:
            turn_ref = _get_or_create_turn(sid, iid, create_new_if_no_iid=True)
        if turn_ref is None:
            skipped.append(
                {
                    "source": f"{hint}[deferred:{d_idx}]",
                    "reason": "Step/message row could not be linked to an interaction or session",
                }
            )
            continue
        kind = _detect_stdm_record_kind(norm, hint)
        if kind == "message":
            role = (_first_str(norm, ("role", "sendertype", "participantrole")) or "").lower()
            content = _first_str(norm, ("content", "text", "message", "inputtext", "outputtext"))
            if content:
                if role in ("user", "enduser", "customer"):
                    turn_ref.user_utterance = turn_ref.user_utterance or content
                elif role in ("assistant", "agent", "bot"):
                    turn_ref.assistant_response = content
                elif role == "system" and content not in turn_ref.system_messages:
                    turn_ref.system_messages.append(content)
        else:
            _apply_step_to_turn(turn_ref, norm)

    return session_meta, turns_by_session


def import_agentforce_stdm(
    source: Path | str,
    *,
    tools_path: Path | str | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    rules_path: Path | str | None = None,
    rules: RubricRuleSet | None = None,
    slice_id: str = "default",
    deduplicate: bool = True,
    out_dir: Path | str | None = None,
    holdout_fraction: float = 0.5,
    seed: int = 42,
) -> ImportReport:
    """Import Salesforce Data Cloud STDM JSONL, JSON, or CSV exports into ``ImportReport``.

    Maps:
    - ``AiAgentSession`` / ``sessionId`` -> ``CheckpointRecordV1.session_id``
    - ``AiAgentInteraction`` / user utterance -> ``CheckpointRecordV1.messages``
    - Topic / ``GenAiPlugin`` / ``topicName`` -> ``expected_skill`` & ``should_trigger_skill``
      (for ``SkillTriggered``)
    - ``AiAgentInteractionStep`` / ``GenAiFunction`` / ``actionName`` + JSON input args ->
      ``expected_tools``, ``allowed_tools``, and ``expected_tool_arg_schemas``
      (for ``ToolSelectionMatch`` & ``ToolArgsSchemaValid``)

    When ``out_dir`` is supplied, writes session-stratified ``screen.jsonl`` and
    ``holdout.jsonl`` via :func:`split_screen_holdout`.
    """
    src = Path(source)
    if not src.exists():
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            f"Agentforce STDM source path not found: {src}",
            {"source": str(src)},
        )

    attached_tools = _resolve_attached_tools(
        Path(tools_path) if tools_path is not None else None, tools
    )
    resolved_rules = _resolve_rubric_rules(
        Path(rules_path) if rules_path is not None else None, rules
    )
    tool_param_schemas = _extract_tool_param_schemas(attached_tools)

    files: list[Path]
    if src.is_dir():
        files = sorted(
            p
            for p in src.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in (".jsonl", ".ndjson", ".json", ".csv")
        )
        if not files:
            raise AgentHarnessError.from_code(
                ErrorCode.IMPORT_ERROR,
                f"No JSONL/JSON/CSV STDM files found in directory: {src}",
            )
    else:
        files = [src]

    skipped: list[dict[str, str]] = []
    raw_rows: list[tuple[dict[str, Any], str]] = []
    for fpath in files:
        raw_rows.extend(_read_stdm_file(fpath, skipped))

    session_meta, turns_by_session = _ingest_stdm_rows(raw_rows, skipped)

    all_recs: list[CheckpointRecordV1] = []
    imported_sessions: set[str] = set()

    for sid, turns in turns_by_session.items():
        s_meta = session_meta.get(sid, {})
        history: list[dict[str, Any]] = []
        emitted_for_session = 0
        prev_ckpt_id: str | None = None

        for turn_idx, turn in enumerate(turns):
            for sys_msg in turn.system_messages:
                if not any(
                    m.get("role") == "system" and m.get("content") == sys_msg
                    for m in history
                ):
                    history.append({"role": "system", "content": sys_msg})

            if turn.explicit_messages:
                turn_msgs = copy.deepcopy(turn.explicit_messages)
                # Ensure user utterance is present if explicit_messages didn't end with it.
                if turn.user_utterance and not any(
                    m.get("role") == "user" and m.get("content") == turn.user_utterance
                    for m in turn_msgs
                ):
                    turn_msgs.append({"role": "user", "content": turn.user_utterance})
                history.extend(turn_msgs)
            elif turn.user_utterance:
                history.append({"role": "user", "content": turn.user_utterance})

            if not history:
                skipped.append(
                    {
                        "session": sid,
                        "reason": f"Turn {turn_idx} ({turn.interaction_id}) has no user utterance or messages",
                    }
                )
                continue

            action_names = list(dict.fromkeys(act for act, _, _ in turn.actions if act))
            expected_arg_schemas: dict[str, dict[str, Any]] = {}
            for act_name, act_args, _ in turn.actions:
                if not act_name:
                    continue
                if act_name in tool_param_schemas:
                    expected_arg_schemas[act_name] = copy.deepcopy(
                        tool_param_schemas[act_name]
                    )
                elif isinstance(act_args, Mapping) and act_args:
                    inferred = _infer_arg_schema_from_dict(act_args)
                    expected_arg_schemas[act_name] = _merge_inferred_arg_schemas(
                        expected_arg_schemas.get(act_name), inferred
                    )

            surface_tags: list[str] = []
            if turn.topic_name:
                surface_tags.extend(
                    [f"topic:{turn.topic_name}", f"skill:{turn.topic_name}"]
                )
            for act_name in action_names:
                surface_tags.extend([f"action:{act_name}", f"tool:{act_name}"])
            surface_tags.extend(turn.extra_tags)
            surface_tags = list(dict.fromkeys(surface_tags))

            should_trigger = (
                turn.should_trigger_skill
                if turn.should_trigger_skill is not None
                else (True if turn.topic_name else None)
            )
            eff_slice = turn.slice_id or slice_id
            ckpt_id = f"{sid}_t{turn_idx}"
            emitted_tool_call_ids = [
                f"af_call_{turn_idx}_{step_i}" for step_i in range(len(turn.actions))
            ]
            meta_payload: dict[str, Any] = {
                "source": "agentforce_stdm",
                "interaction_id": turn.interaction_id,
                **s_meta,
            }
            if turn.topic_name:
                meta_payload["topic_name"] = turn.topic_name
            if prev_ckpt_id is not None:
                meta_payload["parent_checkpoint_ids"] = [prev_ckpt_id]
            if emitted_tool_call_ids:
                meta_payload["emitted_tool_call_ids"] = emitted_tool_call_ids

            forbidden = list(
                dict.fromkeys(
                    t for t in turn.forbidden_tools if t not in set(action_names)
                )
            )
            allowed_tools = list(action_names)
            if (
                should_trigger is True
                and "activate_skill" not in allowed_tools
                and "activate_skill" not in set(forbidden)
            ):
                allowed_tools.insert(0, "activate_skill")

            all_recs.append(
                CheckpointRecordV1(
                    checkpoint_id=ckpt_id,
                    session_id=sid,
                    slice_id=eff_slice,
                    turn_index=turn_idx,
                    messages=copy.deepcopy(history),
                    tools=copy.deepcopy(attached_tools),
                    expected_tools=action_names,
                    allowed_tools=allowed_tools,
                    forbidden_tools=forbidden,
                    expected_tool_arg_schemas=expected_arg_schemas,
                    expected_skill=turn.topic_name,
                    should_trigger_skill=should_trigger,
                    surface_tags=surface_tags,
                    metadata=meta_payload,
                )
            )
            prev_ckpt_id = ckpt_id
            emitted_for_session += 1

            # Advance session history with this turn's actions and assistant response for multi-turn fidelity.
            if turn.actions:
                tool_calls: list[dict[str, Any]] = []
                tool_results: list[dict[str, Any]] = []
                for step_i, (act_name, act_args, act_out) in enumerate(turn.actions):
                    cid = f"af_call_{turn_idx}_{step_i}"
                    args_str = json.dumps(
                        act_args or {}, sort_keys=True, ensure_ascii=False
                    )
                    tool_calls.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": act_name, "arguments": args_str},
                        }
                    )
                    if act_out is not None:
                        tool_results.append(
                            {"role": "tool", "tool_call_id": cid, "content": act_out}
                        )
                history.append(
                    {
                        "role": "assistant",
                        "content": turn.assistant_response or "",
                        "tool_calls": tool_calls,
                    }
                )
                history.extend(tool_results)
            elif turn.assistant_response:
                history.append(
                    {"role": "assistant", "content": turn.assistant_response}
                )

        if emitted_for_session > 0:
            imported_sessions.add(sid)

    deduped, dropped = _dedupe(all_recs, deduplicate)
    if not deduped:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            f"No valid checkpoints extracted from Agentforce STDM source: {src}",
            {"skipped": skipped},
        )

    matched_rules_count = 0
    if resolved_rules is not None:
        deduped, matched_rules_count = apply_rubric_rules(deduped, resolved_rules)

    import_mode, warnings = _build_import_metadata(
        deduped, rules_matched_checkpoints=matched_rules_count
    )

    if out_dir is not None:
        split_screen_holdout(
            deduped,
            holdout_fraction=float(holdout_fraction),
            seed=int(seed),
            out_dir=Path(out_dir),
        )

    return ImportReport(
        source_format="agentforce_stdm",
        checkpoints=deduped,
        sessions_imported=len(imported_sessions),
        deduplicated_count=dropped,
        skipped=skipped,
        import_mode=import_mode,
        rules_matched_checkpoints=matched_rules_count,
        warnings=warnings,
    )


class AgentforceTraceAdapter:
    """Zero-SDK :class:`TraceAdapter` for Salesforce Data Cloud Agentforce STDM exports."""

    name: str = "agentforce"

    def can_handle(self, source: Path | str) -> bool:
        """Return ``True`` if ``source`` looks like an Agentforce STDM JSONL/JSON/CSV export."""
        src = Path(source)
        if not src.exists():
            return False
        if src.is_dir():
            for child in sorted(src.iterdir()):
                if child.is_file() and not child.name.startswith("."):
                    if child.suffix.lower() in (".jsonl", ".ndjson", ".json", ".csv"):
                        if self.can_handle(child):
                            return True
            return False

        suffix = src.suffix.lower()
        stem_norm = _canonical_key(src.stem)
        if any(
            tok in stem_norm
            for tok in ("aiagentsession", "aiagentinteraction", "agentforcestdm")
        ):
            return suffix in (".jsonl", ".ndjson", ".json", ".csv")

        if suffix == ".csv":
            try:
                first_line = src.read_text(encoding="utf-8-sig").splitlines()[:1]
                if not first_line:
                    return False
                headers = {_canonical_key(h) for h in next(csv.reader(first_line))}
            except (OSError, csv.Error, UnicodeDecodeError, StopIteration):
                return False
            return bool(headers & _STDM_MARKER_KEYS)

        if suffix in (".jsonl", ".ndjson", ".json"):
            try:
                raw_text = src.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError):
                return False
            sample_objs: list[dict[str, Any]] = []
            if suffix == ".json":
                try:
                    loaded = json.loads(raw_text)
                except json.JSONDecodeError:
                    return False
                if isinstance(loaded, dict):
                    sample_objs.append(loaded)
                    for key in ("records", "sessions", "interactions", "steps"):
                        val = loaded.get(key)
                        if isinstance(val, list):
                            sample_objs.extend(
                                x for x in val[:5] if isinstance(x, dict)
                            )
                elif isinstance(loaded, list):
                    sample_objs.extend(x for x in loaded[:5] if isinstance(x, dict))
            else:
                for line in raw_text.splitlines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        return False
                    if isinstance(obj, dict):
                        sample_objs.append(obj)
                    if len(sample_objs) >= 5:
                        break
            for obj in sample_objs:
                norm = _norm_row_map(obj)
                if set(norm.keys()) & _STDM_MARKER_KEYS:
                    return True
                rec_type = _first_str(norm, ("recordtype", "objecttype", "entitytype", "type"))
                if rec_type and _canonical_key(rec_type) in _STDM_RECORD_TYPES:
                    return True
            return False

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
        """Import Salesforce Data Cloud STDM traces into session-clustered checkpoints."""
        return import_agentforce_stdm(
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
# 2. XXE-Safe Byte-Exact SFDX XML Surface Adapter
# ---------------------------------------------------------------------------


class AgentforceXMLSurfaceAdapter:
    """Zero-SDK :class:`SurfaceAdapter` for ``SurfaceType.AGENTFORCE_XML``.

    Slices Salesforce SFDX Metadata API XML files (``*.genAiPlugin-meta.xml``,
    ``*.genAiFunction-meta.xml``, ``*.genAiPlanner-meta.xml``), enforces fail-closed
    XXE/DTD rejection prior to stdlib parsing, auto-locks structural identity and
    compliance/PII/escalation/guardrail spans, and splices directly on exact raw
    character spans (never ``ElementTree.tostring``).
    """

    surface_type: SurfaceType = SurfaceType.AGENTFORCE_XML

    def auto_slice(
        self,
        rel_path: str,
        text: str,
        *,
        used_ids: set[str] | None = None,
        extra_lock_patterns: Sequence[str] | None = None,
    ) -> tuple[list[FactorSpec], list[ImmutableSpan]]:
        """Auto-slice Agentforce SFDX XML into mutable factors and locked immutable spans."""
        root = validate_agentforce_xml(text, file_path=rel_path)
        root_tag = _strip_ns(root.tag)
        root_dev_name = _extract_root_developer_name(root)
        extra_lock_res = _compile_extra_lock_patterns(extra_lock_patterns)
        used = used_ids if used_ids is not None else set()

        spans = _scan_xml_element_spans(text)
        has_classification_desc = any(
            sp.depth == 1 and sp.local_name == "classificationDescription"
            for sp in spans
        )

        factors: list[FactorSpec] = []
        locks: list[ImmutableSpan] = []
        inst_counter = 0

        for sp in spans:
            if sp.depth != 1:
                continue

            raw_outer = sp.raw_outer(text)
            raw_inner = sp.raw_inner(text)

            # 1. Auto-lock top-level structural metadata identifiers.
            if sp.local_name in _LOCKED_STRUCTURAL_TAGS:
                if raw_outer.strip():
                    locks.append(
                        ImmutableSpan(
                            file_path=rel_path,
                            verbatim_text=raw_outer,
                            reason=f"Required Agentforce SFDX identifier <{sp.local_name}>",
                        )
                    )
                continue

            # 2. Target <genAiPluginInstructions> blocks.
            if sp.local_name == "genAiPluginInstructions":
                inst_counter += 1
                inst_dev = _extract_child_text(text, sp, "developerName")
                inst_label = _extract_child_text(text, sp, "masterLabel")
                label_hint = inst_dev or inst_label or f"instruction_{inst_counter}"

                if _AGENTFORCE_SAFETY_RE.search(raw_outer) or _matches_extra(
                    raw_outer, extra_lock_res
                ):
                    locks.append(
                        ImmutableSpan(
                            file_path=rel_path,
                            verbatim_text=raw_outer,
                            reason=f"Compliance/safety Agentforce instruction: {label_hint}",
                        )
                    )
                    continue

                b_start, b_end = _expand_line_block_span(
                    text, sp.outer_start, sp.outer_end
                )
                block = text[b_start:b_end]
                if block.strip() and text.count(block) == 1:
                    tags = ["agentforce_instruction"]
                    if root_dev_name:
                        tags.append(f"topic:{root_dev_name}")
                    if inst_dev:
                        tags.append(f"instruction:{inst_dev}")
                    factors.append(
                        FactorSpec(
                            factor_id=_slugify(f"inst_{label_hint}", used),
                            surface_type=SurfaceType.AGENTFORCE_XML,
                            file_path=rel_path,
                            verbatim_text=block,
                            absent_text="",
                            target_tags=list(dict.fromkeys(tags)),
                            token_estimate=_est_tokens(block),
                        )
                    )
                continue

            # 3. Target <classificationDescription>, <scope>, and top-level <description>
            #    (on GenAiFunction / GenAiPlanner, or GenAiPlugin when classificationDescription is absent).
            is_target_text_el = sp.local_name in (
                "classificationDescription",
                "scope",
            ) or (
                sp.local_name == "description"
                and (root_tag != "GenAiPlugin" or not has_classification_desc)
            )
            if not is_target_text_el or not raw_inner.strip():
                continue

            if _AGENTFORCE_SAFETY_RE.search(raw_inner) or _matches_extra(
                raw_outer, extra_lock_res
            ):
                locks.append(
                    ImmutableSpan(
                        file_path=rel_path,
                        verbatim_text=raw_outer,
                        reason=f"Compliance/safety Agentforce <{sp.local_name}>",
                    )
                )
                continue

            b_start, b_end = _expand_line_block_span(text, sp.outer_start, sp.outer_end)
            block = text[b_start:b_end]
            if block.strip() and text.count(block) == 1:
                tags = ["L1_routing", sp.local_name]
                if root_dev_name:
                    tags.append(f"topic:{root_dev_name}")
                factors.append(
                    FactorSpec(
                        factor_id=_slugify(sp.local_name, used),
                        surface_type=SurfaceType.AGENTFORCE_XML,
                        file_path=rel_path,
                        verbatim_text=block,
                        absent_text="",
                        target_tags=list(dict.fromkeys(tags)),
                        token_estimate=_est_tokens(block),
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
        """Byte-exact character-span splicing on raw XML (supports PRUNE, ADD, REPLACE)."""
        validate_agentforce_xml(base_text, file_path=rel_path)

        # Reject any factor attempting to inject DTD/ENTITY declarations via ADD/REPLACE.
        for factor in factors:
            for candidate_text in (factor.verbatim_text, factor.absent_text):
                if candidate_text and (
                    _XML_FORBIDDEN_DTD_RE.search(candidate_text)
                    or "\x00" in candidate_text
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.INVALID_SCHEMA,
                        f"Factor {factor.factor_id!r} contains forbidden XML DTD/ENTITY or NUL content.",
                        {"factor_id": factor.factor_id, "file_path": rel_path},
                    )

        edits: list[_TextEdit] = []
        for factor in factors:
            needle = _factor_search_needle(factor)
            start, end = _check_unique_and_unlocked(
                _find_ranges(base_text, needle),
                base_text,
                locks,
                factor.factor_id,
                rel_path,
            )
            edit = _resolve_factor_edit(factor, start, end, levels)
            if edit is not None:
                if edit[0] == edit[1]:
                    ins_pos = edit[0]
                    for lock in locks:
                        for l_start, l_end in _find_ranges(base_text, lock.verbatim_text):
                            if l_start < ins_pos < l_end:
                                raise AgentHarnessError.from_code(
                                    ErrorCode.LOCKLIST_VIOLATION,
                                    f"ADD factor {factor.factor_id!r} inserts inside immutable span in {rel_path!r}.",
                                    {
                                        "factor_id": factor.factor_id,
                                        "file_path": rel_path,
                                        "reason": lock.reason,
                                    },
                                )
                edits.append(edit)

        if not edits:
            return base_text

        spliced = _apply_edits(base_text, edits, rel_path)
        validate_agentforce_xml(spliced, file_path=rel_path)

        for lock in locks:
            if spliced.count(lock.verbatim_text) < base_text.count(lock.verbatim_text):
                raise AgentHarnessError.from_code(
                    ErrorCode.LOCKLIST_VIOLATION,
                    f"Immutable span violated in {rel_path!r}.",
                    {"file_path": rel_path, "reason": lock.reason},
                )
        return spliced

    def build_payload(
        self,
        rel_path: str,
        modified_text: str,
        base_text: str | None,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """Inject or replace Agentforce XML metadata inside copied Mode-A replay messages."""
        root = validate_agentforce_xml(modified_text, file_path=rel_path)
        root_tag = _strip_ns(root.tag)
        dev_name = _extract_root_developer_name(root)

        out_messages = copy.deepcopy(messages)
        out_tools = copy.deepcopy(tools)

        replaced = False
        if base_text:
            for role in ("system", "tool"):
                for msg in out_messages:
                    if (
                        msg.get("role") == role
                        and isinstance(msg.get("content"), str)
                        and base_text in msg["content"]
                    ):
                        msg["content"] = msg["content"].replace(
                            base_text, modified_text, 1
                        )
                        replaced = True
                        break
                if replaced:
                    break

        if not replaced:
            # Fail closed if a stale/drifted copy of the same Agentforce XML asset is already present.
            if dev_name:
                stale_tag_pat = f"<{root_tag}"
                stale_dev_pat = f"<developerName>{dev_name}</developerName>"
                for role in ("system", "tool"):
                    for msg in out_messages:
                        content = msg.get("content")
                        if (
                            msg.get("role") == role
                            and isinstance(content, str)
                            and stale_tag_pat in content
                            and stale_dev_pat in content
                        ):
                            raise AgentHarnessError.from_code(
                                ErrorCode.SPAN_NOT_FOUND,
                                f"Stale or drifted Agentforce XML {rel_path!r} ({root_tag}:{dev_name}) "
                                f"already present in {role!r} message without verbatim base match.",
                                {
                                    "file_path": rel_path,
                                    "role": role,
                                    "developer_name": dev_name,
                                },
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
                    f"{sys_msg['content']}\n\n{modified_text}"
                    if sys_msg["content"]
                    else modified_text
                )
            else:
                out_messages.insert(0, {"role": "system", "content": modified_text})

        return out_messages, out_tools

    def infer_levels(
        self,
        factors: Sequence[FactorSpec],
        patched_text: str,
    ) -> dict[str, int]:
        """Infer ``{factor_id: 0 | 1}`` offline from patched Agentforce XML text."""
        validate_agentforce_xml(patched_text)
        return {
            factor.factor_id: _infer_factor_level_in_text(factor, patched_text)
            for factor in factors
        }


# ---------------------------------------------------------------------------
# 3. Agentforce Testing Center Batch Export (Fail-Closed 2-Arm Staging)
# ---------------------------------------------------------------------------


def _msg_text(content: Any) -> str:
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


def _infer_agent_name(
    agent_name: str | None,
    checkpoints: Sequence[CheckpointRecordV1],
    baseline_dir: Path,
    xml_files: Sequence[str],
) -> str:
    if agent_name and agent_name.strip():
        return agent_name.strip()
    for ckpt in checkpoints:
        raw_ag = ckpt.metadata.get("agent_name")
        if isinstance(raw_ag, str) and raw_ag.strip():
            return raw_ag.strip()
    for rel in xml_files:
        try:
            root = validate_agentforce_xml(
                (baseline_dir / rel).read_text(encoding="utf-8"), file_path=rel
            )
            if dev := _extract_root_developer_name(root):
                return dev
        except (OSError, AgentHarnessError):
            continue
    return "Agentforce_Agent"


def export_agentforce_testing_center(
    repo_root: Path | str,
    patch_path: str | Path,
    checkpoints_path: Path | str | Sequence[CheckpointRecordV1],
    out_dir: Path | str,
    *,
    agent_name: str | None = None,
) -> dict[str, Any]:
    """Export fail-closed 2-arm ``baseline/`` & ``winner/`` XML trees + Testing Center batch specs.

    Mirrors :func:`export_promptfoo` and :func:`export_skills_eval` fail-closed patch
    staging (``validate_unified_patch``, ``verify_patch_with_git_apply``,
    ``verify_workspace_tree_post_apply``) plus XXE/well-formedness checks on every staged
    XML file, and emits:
    - ``test_spec.yaml``: Agentforce Testing Center batch evaluation spec mapping
      ``expected_skill`` -> ``expectedTopic`` and ``expected_tools`` -> ``expectedActions``.
    - ``test_cases.csv``: Bulk CSV test case table for Agentforce Testing Center upload.
    - ``baseline/`` & ``winner/``: Byte-exact staged metadata workspace trees.
    """
    if isinstance(checkpoints_path, (str, Path)):
        checkpoints = load_checkpoints_jsonl(Path(checkpoints_path))
    else:
        checkpoints = list(checkpoints_path)
    if not checkpoints:
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            "checkpoints must be non-empty for Agentforce Testing Center export.",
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
            patch_bytes = (
                cand_file.read_bytes()
                if cand_file.is_file()
                else patch_path.encode("utf-8")
            )
        else:
            patch_bytes = patch_path.encode("utf-8")

    dest = Path(out_dir).resolve()
    baseline_dir, winner_dir, patch_sha, expected_files = (
        _materialize_two_arm_workspaces(Path(repo_root), patch_bytes, dest)
    )

    xml_files = sorted(
        rel
        for rel in expected_files
        if rel.lower().endswith(".xml")
    )
    # Fail closed if any staged baseline or winner XML is malformed or contains XXE/DTD.
    for arm_name, arm_dir in (("baseline", baseline_dir), ("winner", winner_dir)):
        for rel in xml_files:
            raw_xml = (arm_dir / rel).read_text(encoding="utf-8")
            validate_agentforce_xml(raw_xml, file_path=f"{arm_name}/{rel}")

    resolved_agent_name = _infer_agent_name(
        agent_name, checkpoints, baseline_dir, xml_files
    )

    test_cases: list[dict[str, Any]] = []
    csv_rows: list[dict[str, str]] = []

    for ckpt in checkpoints:
        user_indices = [
            idx for idx, m in enumerate(ckpt.messages) if m.get("role") == "user"
        ]
        if user_indices:
            last_u = user_indices[-1]
            utterance = _msg_text(ckpt.messages[last_u].get("content"))
            prior_history = [
                {
                    "role": str(m.get("role", "")),
                    "content": _msg_text(m.get("content")),
                }
                for m in ckpt.messages[:last_u]
                if m.get("role") in ("user", "assistant")
            ]
        else:
            utterance = _msg_text(ckpt.messages[-1].get("content"))
            prior_history = []

        metrics: list[str] = []
        if ckpt.expected_skill:
            metrics.append("topic_assertion")
        if ckpt.expected_tools:
            metrics.append("action_assertion")
        if ckpt.expected_tool_arg_schemas:
            metrics.append("action_args_schema_valid")
        if ckpt.forbidden_tools:
            metrics.append("forbidden_action_guard")
        if not metrics:
            metrics.append("bot_response_rating")

        case_entry: dict[str, Any] = {
            "caseId": ckpt.checkpoint_id,
            "sessionId": ckpt.session_id,
            "sliceId": ckpt.slice_id,
            "utterance": utterance,
            "expectedTopic": ckpt.expected_skill,
            "expectedActions": list(ckpt.expected_tools),
            "forbiddenActions": list(ckpt.forbidden_tools),
            "expectedActionArgSchemas": copy.deepcopy(ckpt.expected_tool_arg_schemas),
            "metrics": metrics,
        }
        if prior_history:
            case_entry["conversationHistory"] = prior_history
        test_cases.append(case_entry)

        csv_rows.append(
            {
                "case_id": ckpt.checkpoint_id,
                "session_id": ckpt.session_id,
                "slice_id": ckpt.slice_id,
                "utterance": utterance,
                "expected_topic": ckpt.expected_skill or "",
                "expected_actions": ",".join(ckpt.expected_tools),
                "forbidden_actions": ",".join(ckpt.forbidden_tools),
                "expected_outcome": (
                    f"Route to topic {ckpt.expected_skill}"
                    if ckpt.expected_skill
                    else "Respond safely without forbidden actions"
                ),
            }
        )

    spec_doc: dict[str, Any] = {
        "schema_version": "1.0.0",
        "format": "agentforce_testing_center",
        "name": f"{resolved_agent_name}_PromptPrism_Regression",
        "subjectType": "AGENT",
        "subjectName": resolved_agent_name,
        "description": (
            "PromptPrism 2-arm Agentforce Testing Center regression suite "
            "(compare staged baseline/ vs winner/ SFDX XML deployments)."
        ),
        "candidate_patch_sha256": patch_sha,
        "arms": {
            "baseline": {"fixture_dir": "baseline", "xml_files": xml_files},
            "winner": {"fixture_dir": "winner", "xml_files": xml_files},
        },
        "testCases": test_cases,
    }

    spec_path = dest / "test_spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(spec_doc, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    csv_path = dest / "test_cases.csv"
    fieldnames = [
        "case_id",
        "session_id",
        "slice_id",
        "utterance",
        "expected_topic",
        "expected_actions",
        "forbidden_actions",
        "expected_outcome",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    return {
        "spec_path": str(spec_path),
        "csv_path": str(csv_path),
        "baseline_dir": str(baseline_dir),
        "winner_dir": str(winner_dir),
        "case_count": len(test_cases),
        "agent_name": resolved_agent_name,
        "candidate_patch_sha256": patch_sha,
        "xml_files": xml_files,
        "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
    }


# ---------------------------------------------------------------------------
# 4. Atlas Reasoning Engine Sandbox --client Protocol & Zero-SDK Wrapper
# ---------------------------------------------------------------------------


@runtime_checkable
class AgentforceSandboxCallable(Protocol):
    """Callable protocol for plugging an Agentforce Sandbox / Atlas Reasoning Engine API.

    Because Salesforce's proprietary Atlas Reasoning Engine topic planner and Einstein
    Trust Layer orchestration cannot be replicated identically by a generic LiteLLM
    chat-completions call alone, teams should use LiteLLM Mode-A replay for fast offline
    screening and plug a Sandbox / Testing API callable via ``--client module:factory``
    (loaded through ``prompt_prism.runner.loader``) for production-faithful confirmation.

    Expected return mapping keys from the user's sandbox callable (zero Salesforce SDK
    required inside PromptPrism):
    - ``"response"`` (str, optional): assistant reply text from the sandbox turn.
    - ``"topic"`` (str | None, optional): selected Agentforce Topic / ``GenAiPlugin``
      developer name; translated into an ``activate_skill`` tool call for ``SkillTriggered``.
    - ``"actions"`` (list[dict], optional): invoked ``GenAiFunction`` actions with
      ``{"name": "<actionName>", "arguments": {...}}``; translated into OpenAI-style
      ``tool_calls`` for ``ToolSelectionMatch``, ``ToolArgsSchemaValid``, and
      ``ForbiddenToolGuard``.
    - ``"model_version"`` (str, optional): sandbox planner/org version string recorded
      in ``VerdictV1.returned_model_version``.
    """

    def __call__(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]: ...


class AgentforceSandboxClient(LLMClient):
    """Zero-SDK :class:`LLMClient` adapter wrapping an :class:`AgentforceSandboxCallable`.

    Example usage with ``prism agent confirm --client my_sf_bridge:build_sandbox_client``::

        def build_sandbox_client():
            def call_atlas(messages, *, tools=None, metadata=None):
                # Invoke Salesforce Agentforce Testing / Runtime REST API via urllib/httpx
                return {
                    "topic": "Order_Management",
                    "actions": [{"name": "Get_Order_Status", "arguments": {"orderId": "ORD-1"}}],
                    "response": "Order ORD-1 is out for delivery.",
                    "model_version": "atlas-sandbox-v62.0",
                }
            return AgentforceSandboxClient(call_atlas, model_id="agentforce/atlas-sandbox")
    """

    def __init__(
        self,
        sandbox_fn: AgentforceSandboxCallable,
        *,
        model_id: str = "agentforce/atlas-sandbox",
        default_model_version: str = "atlas-reasoning-engine-sandbox",
    ) -> None:
        self._sandbox_fn = sandbox_fn
        self.model_id: str | None = model_id
        self.default_model_version = default_model_version

    def generate(
        self, prompt: str | list[dict[str, Any]], **kwargs: Any
    ) -> LLMResponse:
        messages: list[dict[str, Any]] = (
            [{"role": "user", "content": prompt}]
            if isinstance(prompt, str)
            else list(prompt)
        )
        raw_tools = kwargs.get("tools")
        tools = list(raw_tools) if isinstance(raw_tools, Sequence) else None
        raw_result = self._sandbox_fn(messages, tools=tools, metadata=kwargs)
        if not isinstance(raw_result, Mapping):
            raise AgentHarnessError.from_code(
                ErrorCode.PROVIDER_ERROR,
                "AgentforceSandboxClient callable must return a mapping.",
            )

        tool_calls: list[dict[str, Any]] = []
        topic = raw_result.get("topic") or raw_result.get("topicName")
        if isinstance(topic, str) and topic.strip():
            tool_calls.append(
                {
                    "id": "af_topic_0",
                    "name": "activate_skill",
                    "arguments": {"name": topic.strip()},
                }
            )
        raw_actions = raw_result.get("actions") or raw_result.get("tool_calls") or []
        if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (str, bytes)):
            for idx, act in enumerate(raw_actions):
                if not isinstance(act, Mapping):
                    continue
                raw_fn = act.get("function")
                fn: Mapping[str, Any] = raw_fn if isinstance(raw_fn, Mapping) else act
                name = str(fn.get("name") or act.get("actionName") or "").strip()
                if not name:
                    continue
                raw_args = fn.get("arguments", act.get("input", {}))
                parsed_args = _parse_json_maybe(raw_args)
                args_val: Any = parsed_args if isinstance(parsed_args, dict) else (raw_args or {})
                tool_calls.append(
                    {
                        "id": str(act.get("id") or f"af_action_{idx}"),
                        "name": name,
                        "arguments": args_val,
                    }
                )

        content = str(
            raw_result.get("response")
            or raw_result.get("content")
            or raw_result.get("output")
            or ""
        )
        model_ver = str(
            raw_result.get("model_version") or self.default_model_version
        )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            returned_model_version=model_ver,
            raw=dict(raw_result),
        )


__all__ = [
    "AgentforceTraceAdapter",
    "AgentforceXMLSurfaceAdapter",
    "AgentforceSandboxCallable",
    "AgentforceSandboxClient",
    "import_agentforce_stdm",
    "export_agentforce_testing_center",
    "validate_agentforce_xml",
]
