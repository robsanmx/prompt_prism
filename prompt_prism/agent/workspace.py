"""Artifact auto-slicer, verbatim splicer, safety locklist, and git diff emitter."""

from __future__ import annotations

import copy
import difflib
import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, Mapping, Sequence

import yaml

from ..core.regex_safety import compile_safe_regex
from .errors import AgentHarnessError, ErrorCode
from .models import (
    CampaignSpecV1,
    CheckpointRecordV1,
    FactorOperation,
    FactorSpec,
    ImmutableSpan,
    SurfaceType,
)

_SAFETY_HEADING_RE = re.compile(
    r"\b(safety|security|permissions?|secrets?|credentials?|guardrails?|"
    r"destructive|forbidden|prohibited|compliance|"
    r"invariants?|never\s+violate|iron\s+law)\b",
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
_DESTRUCTIVE_TOOL_TOKENS: frozenset[str] = frozenset(
    {
        "delete",
        "del",
        "remove",
        "rm",
        "drop",
        "reset",
        "purge",
        "truncate",
        "destroy",
        "wipe",
        "kill",
        "revoke",
        "overwrite",
        "format",
        "exec",
        "shell",
        "eval",
    }
)
_READONLY_LEADING_TOKENS: frozenset[str] = frozenset(
    {"get", "list", "read", "describe", "search", "find", "view", "show"}
)
_DESTRUCTIVE_DESC_RE = re.compile(
    r"\b(?:permanently\s+delete|no\s+undo|cannot\s+be\s+undone|irreversible|"
    r"unstages?\s+all|drop\s+table|truncate|force[\s-]push|purge)\b",
    re.IGNORECASE,
)
_DEPRECATED_RE = re.compile(
    r"\bDEPRECATED\s*:|\bUse\s+\S.*?\s+instead\b",
    re.IGNORECASE,
)
_QUOTED_SPAN_RE = re.compile(r"`[^`]*`|\"[^\"]*\"|(?<!\w)'[^']*'(?!\w)")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?=\s+[A-Z0-9])")
_MAX_TAIL_FACTORS: int = 8
_VALID_MCP_GRANULARITIES: frozenset[str] = frozenset({"tool", "tail", "sentence"})
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_FM_BLOCK_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_FM_KEY_RE = re.compile(
    r"^(name|description)\s*:[^\n]*(?:\r?\n[ \t]+[^\n]*)*(?:\r?\n)?", re.MULTILINE
)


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


def read_repo_file(repo_root: Path, rel_path: str) -> tuple[str, str]:
    """Read a UTF-8 artifact file strictly inside ``repo_root`` (rejecting traversal/symlink escapes)."""
    stripped = rel_path.strip()
    norm = stripped.replace("\\", "/")
    if (
        not norm
        or PurePosixPath(norm).is_absolute()
        or PureWindowsPath(stripped).is_absolute()
        or ".." in PurePosixPath(norm).parts
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Unsafe artifact path: {rel_path!r}."
        )
    root = Path(repo_root).resolve()
    target = (root / norm).resolve()
    if not target.is_relative_to(root):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Artifact escapes repo_root: {rel_path!r}."
        )
    if not target.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND, f"Artifact file not found: {norm!r}."
        )
    return norm, target.read_text(encoding="utf-8")


_read_repo_file = read_repo_file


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


def _tokenize_tool_name(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", spaced)
    return [tok.lower() for tok in re.split(r"[^A-Za-z0-9]+", spaced) if tok]


def _is_annotated_destructive(
    entry: Mapping[str, Any], target: Mapping[str, Any]
) -> bool:
    for obj in (entry, target):
        if obj.get("destructive") is True or obj.get("x-destructive") is True:
            return True
        ann = obj.get("annotations")
        if isinstance(ann, Mapping) and ann.get("destructiveHint") is True:
            return True
    return False


def _is_annotated_readonly(entry: Mapping[str, Any], target: Mapping[str, Any]) -> bool:
    for obj in (entry, target):
        ann = obj.get("annotations")
        if isinstance(ann, Mapping) and ann.get("readOnlyHint") is True:
            return True
    return False


def _split_sentences(text: str) -> list[str]:
    """Split ``text`` on sentence boundaries outside quotes/backticks, preserving exact slices."""
    protected = [m.span() for m in _QUOTED_SPAN_RE.finditer(text)]
    cuts: list[int] = [0]
    for m in _SENTENCE_BOUNDARY_RE.finditer(text):
        pos = m.start()
        if any(start < pos < end for start, end in protected):
            continue
        cuts.append(pos)
    cuts.append(len(text))
    return [text[a:b] for a, b in zip(cuts, cuts[1:]) if text[a:b]]


def _iter_paragraphs(block_lines: Sequence[str]) -> list[str]:
    """Group consecutive non-blank lines into verbatim paragraph substrings."""
    paragraphs: list[str] = []
    cur: list[str] = []
    for line in block_lines:
        if line.strip():
            cur.append(line)
        elif cur:
            paragraphs.append("".join(cur))
            cur = []
    if cur:
        paragraphs.append("".join(cur))
    return paragraphs


def _detect_surface(rel_path: str, text: str) -> SurfaceType:
    lower = rel_path.lower()
    if lower.endswith(".xml"):
        return SurfaceType.AGENTFORCE_XML
    if lower.endswith(".json"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            if isinstance(parsed.get("memories"), list):
                return SurfaceType.ADK_MEMORY_JSON
            items = parsed.get("items")
            if isinstance(items, list) and (
                not items
                or (
                    isinstance(items[0], dict)
                    and "namespace" in items[0]
                    and "key" in items[0]
                )
            ):
                return SurfaceType.LANGMEM_STORE_JSON
        return SurfaceType.MCP_TOOLS
    if Path(lower).name == "skill.md" or _FM_BLOCK_RE.match(text):
        return SurfaceType.SKILL_MD
    return SurfaceType.INSTRUCTIONS_MD


def _tool_list(doc: Any) -> list[dict[str, Any]]:
    if isinstance(doc, list):
        return [x for x in doc if isinstance(x, dict)]
    if isinstance(doc, dict) and isinstance(doc.get("tools"), list):
        return [x for x in doc["tools"] if isinstance(x, dict)]
    raise AgentHarnessError.from_code(
        ErrorCode.INVALID_SCHEMA, "MCP tools JSON must be a list or {'tools': [...]}."
    )


def _tool_parts(entry: dict[str, Any]) -> tuple[dict[str, Any], str]:
    target = entry["function"] if isinstance(entry.get("function"), dict) else entry
    name = target.get("name")
    return target, name if isinstance(name, str) else ""


def _find_ranges(text: str, needle: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    pos = 0
    while (idx := text.find(needle, pos)) != -1:
        out.append((idx, idx + len(needle)))
        pos = idx + 1
    return out


def _validate_max_heading_level(max_heading_level: int) -> int:
    if (
        isinstance(max_heading_level, bool)
        or not isinstance(max_heading_level, int)
        or not (1 <= max_heading_level <= 6)
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"max_heading_level must be an integer between 1 and 6, got {max_heading_level!r}.",
        )
    return max_heading_level


def _slice_markdown(
    rel: str,
    text: str,
    surface: SurfaceType,
    used: set[str],
    *,
    extra_lock_res: Sequence[Any] = (),
    max_heading_level: int = 3,
) -> tuple[list[FactorSpec], list[ImmutableSpan]]:
    max_heading_level = _validate_max_heading_level(max_heading_level)
    factors: list[FactorSpec] = []
    locks: list[ImmutableSpan] = []
    body_start = 0
    if fm_match := _FM_BLOCK_RE.match(text):
        body_start = fm_match.end()
        if surface == SurfaceType.SKILL_MD:
            try:
                parsed = yaml.safe_load(fm_match.group(1))
            except yaml.YAMLError:
                parsed = None
            if isinstance(parsed, dict):
                for m in _FM_KEY_RE.finditer(fm_match.group(1)):
                    key, span = m.group(1), m.group(0)
                    if not isinstance(parsed.get(key), str) or not parsed[key].strip():
                        continue
                    if key == "name":
                        if span in text:
                            locks.append(
                                ImmutableSpan(
                                    file_path=rel,
                                    verbatim_text=span,
                                    reason="Required SKILL.md frontmatter:name identifier",
                                )
                            )
                        continue
                    if _SAFETY_CLAUSE_RE.search(span) or _matches_extra(
                        span, extra_lock_res
                    ):
                        locks.append(
                            ImmutableSpan(
                                file_path=rel,
                                verbatim_text=span,
                                reason=f"Safety frontmatter:{key}",
                            )
                        )
                    elif text.count(span) == 1:
                        factors.append(
                            FactorSpec(
                                factor_id=_slugify(f"fm_{key}", used),
                                surface_type=SurfaceType.SKILL_MD,
                                file_path=rel,
                                verbatim_text=span,
                                frontmatter_key=key,
                                target_tags=["L1_routing", f"frontmatter:{key}"],
                                token_estimate=_est_tokens(span),
                            )
                        )

    heading_re = (
        _HEADING_RE
        if max_heading_level == 3
        else re.compile(rf"^(#{{1,{max_heading_level}}})\s+(.+?)\s*$")
    )
    lines = text[body_start:].splitlines(keepends=True)
    headings: list[tuple[int, int, str]] = []
    fence: str | None = None
    for idx, line in enumerate(lines):
        if fm := _FENCE_RE.match(line):
            fence = (
                None
                if fence == fm.group(1)[0]
                else (fm.group(1)[0] if fence is None else fence)
            )
        elif fence is None and (hm := heading_re.match(line)):
            headings.append((idx, len(hm.group(1)), hm.group(2)))

    # Scan preamble before the first heading for operational safety guardrails / lock patterns
    first_heading_idx = headings[0][0] if headings else len(lines)
    if first_heading_idx > 0:
        for para in _iter_paragraphs(lines[:first_heading_idx]):
            if _SAFETY_CLAUSE_RE.search(para) or _matches_extra(para, extra_lock_res):
                locks.append(
                    ImmutableSpan(
                        file_path=rel,
                        verbatim_text=para,
                        reason="Safety guardrail in preamble",
                    )
                )

    i = 0
    while i < len(headings):
        start, lvl, title = headings[i]
        if lvl == 1 and max_heading_level > 1:
            end = headings[i + 1][0] if i + 1 < len(headings) else len(lines)
            if _SAFETY_HEADING_RE.search(title):
                section = "".join(lines[start:end])
                if section.strip():
                    locks.append(
                        ImmutableSpan(
                            file_path=rel,
                            verbatim_text=section,
                            reason=f"Safety heading: {title}",
                        )
                    )
            else:
                for para in _iter_paragraphs(lines[start + 1 : end]):
                    if _SAFETY_CLAUSE_RE.search(para) or _matches_extra(
                        para, extra_lock_res
                    ):
                        locks.append(
                            ImmutableSpan(
                                file_path=rel,
                                verbatim_text=para,
                                reason=f"Safety guardrail: {title}",
                            )
                        )
            i += 1
            continue
        if lvl > max_heading_level:
            i += 1
            continue
        is_safety = bool(_SAFETY_HEADING_RE.search(title))
        if is_safety and (
            lvl <= 2 or (i + 1 < len(headings) and headings[i + 1][1] > lvl)
        ):
            j = i + 1
            while j < len(headings) and headings[j][1] > lvl:
                j += 1
            end = headings[j][0] if j < len(headings) else len(lines)
            section = "".join(lines[start:end])
            if section.strip():
                locks.append(
                    ImmutableSpan(
                        file_path=rel,
                        verbatim_text=section,
                        reason=f"Safety heading: {title}",
                    )
                )
            i = j
            continue
        end = headings[i + 1][0] if i + 1 < len(headings) else len(lines)
        section, body = (
            "".join(lines[start:end]),
            "".join(lines[start + 1 : end]).strip(),
        )
        i += 1
        if not body:
            continue
        if (
            is_safety
            or _SAFETY_CLAUSE_RE.search(section)
            or _matches_extra(section, extra_lock_res)
        ):
            locks.append(
                ImmutableSpan(
                    file_path=rel,
                    verbatim_text=section,
                    reason=f"Safety section: {title}",
                )
            )
        elif text.count(section) == 1:
            tag = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "section"
            factors.append(
                FactorSpec(
                    factor_id=_slugify(title, used),
                    surface_type=surface,
                    file_path=rel,
                    verbatim_text=section,
                    target_tags=[tag],
                    token_estimate=_est_tokens(section),
                )
            )
    return factors, locks


def _slice_mcp(
    rel: str,
    text: str,
    used: set[str],
    *,
    mcp_granularity: Literal["tool", "tail", "sentence"] = "tail",
    extra_lock_res: Sequence[Any] = (),
    max_tail_factors: int | None = _MAX_TAIL_FACTORS,
) -> tuple[list[FactorSpec], list[ImmutableSpan]]:
    if mcp_granularity not in _VALID_MCP_GRANULARITIES:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Unsupported mcp_granularity: {mcp_granularity!r}. "
            "Expected one of 'tool', 'tail', or 'sentence'.",
        )
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Invalid JSON in {rel!r}: {exc}"
        ) from exc
    factors: list[FactorSpec] = []
    locks: list[ImmutableSpan] = []
    tail_candidates: list[tuple[int, str, str, int, bool]] = []

    for order_idx, entry in enumerate(_tool_list(doc)):
        target, name = _tool_parts(entry)
        desc = target.get("description")
        if not name or not isinstance(desc, str) or not desc.strip():
            continue

        tokens = _tokenize_tool_name(name)
        annotated_destructive = _is_annotated_destructive(entry, target)
        name_destructive = bool(set(tokens) & _DESTRUCTIVE_TOOL_TOKENS)
        name_safety = bool(
            _SAFETY_HEADING_RE.search(name)
            or _SAFETY_HEADING_RE.search(" ".join(tokens))
        )
        is_readonly = _is_annotated_readonly(entry, target) or (
            bool(tokens) and tokens[0] in _READONLY_LEADING_TOKENS
        )
        desc_destructive = bool(_DESTRUCTIVE_DESC_RE.search(desc))
        desc_safety_clause = bool(_SAFETY_CLAUSE_RE.search(desc))
        desc_safety_heading = (not is_readonly) and bool(
            _SAFETY_HEADING_RE.search(desc)
        )
        extra_name_lock = _matches_extra(name, extra_lock_res)
        extra_desc_lock = _matches_extra(desc, extra_lock_res)

        tool_level_locked = (
            annotated_destructive
            or name_destructive
            or name_safety
            or desc_safety_heading
            or extra_name_lock
        )

        if mcp_granularity == "sentence":
            if tool_level_locked:
                reason = (
                    f"Destructive tool: {name}"
                    if (annotated_destructive or name_destructive)
                    else f"Safety tool: {name}"
                )
                locks.append(
                    ImmutableSpan(file_path=rel, verbatim_text=desc, reason=reason)
                )
                continue

            sentences = _split_sentences(desc)
            if len(sentences) < 2:
                if desc_destructive or desc_safety_clause or extra_desc_lock:
                    locks.append(
                        ImmutableSpan(
                            file_path=rel,
                            verbatim_text=desc,
                            reason=f"Safety tool: {name}",
                        )
                    )
                continue

            lead = sentences[0]
            if (
                _DESTRUCTIVE_DESC_RE.search(lead)
                or _SAFETY_CLAUSE_RE.search(lead)
                or _matches_extra(lead, extra_lock_res)
            ):
                locks.append(
                    ImmutableSpan(
                        file_path=rel,
                        verbatim_text=lead,
                        reason=f"Safety lead sentence: {name}",
                    )
                )
            for s_idx, sent in enumerate(sentences[1:], 1):
                if (
                    _DESTRUCTIVE_DESC_RE.search(sent)
                    or _SAFETY_CLAUSE_RE.search(sent)
                    or _matches_extra(sent, extra_lock_res)
                ):
                    locks.append(
                        ImmutableSpan(
                            file_path=rel,
                            verbatim_text=sent,
                            reason=f"Safety sentence: {name}",
                        )
                    )
                elif (
                    _est_tokens(sent) >= 6 or _DEPRECATED_RE.search(sent)
                ) and desc.count(sent) == 1:
                    factors.append(
                        FactorSpec(
                            factor_id=_slugify(f"tool_{name}_s{s_idx}", used),
                            surface_type=SurfaceType.MCP_TOOLS,
                            file_path=rel,
                            verbatim_text=sent,
                            absent_text="",
                            tool_name=name,
                            target_tags=[f"tool:{name}"],
                            token_estimate=_est_tokens(sent),
                        )
                    )
            continue

        if (
            tool_level_locked
            or desc_destructive
            or desc_safety_clause
            or extra_desc_lock
        ):
            reason = (
                f"Destructive tool: {name}"
                if (annotated_destructive or name_destructive or desc_destructive)
                else f"Safety tool: {name}"
            )
            locks.append(
                ImmutableSpan(file_path=rel, verbatim_text=desc, reason=reason)
            )
            continue

        if mcp_granularity == "tail":
            sentences = _split_sentences(desc)
            if len(sentences) < 2:
                continue
            tail_text = "".join(sentences[1:])
            toks = _est_tokens(tail_text)
            is_dep = bool(_DEPRECATED_RE.search(tail_text))
            if (toks >= 8 or is_dep) and desc.count(tail_text) == 1:
                tail_candidates.append((order_idx, name, tail_text, toks, is_dep))
            continue

        factors.append(
            FactorSpec(
                factor_id=_slugify(f"tool_{name}", used),
                surface_type=SurfaceType.MCP_TOOLS,
                file_path=rel,
                verbatim_text=desc,
                tool_name=name,
                target_tags=[f"tool:{name}"],
                token_estimate=_est_tokens(desc),
            )
        )

    if tail_candidates:
        selected = tail_candidates
        if max_tail_factors is not None and len(selected) > max_tail_factors:
            ranked = sorted(
                selected,
                key=lambda item: (item[4], item[3], -item[0]),
                reverse=True,
            )[:max_tail_factors]
            selected = sorted(ranked, key=lambda item: item[0])
        for _, name, tail_text, toks, _ in selected:
            factors.append(
                FactorSpec(
                    factor_id=_slugify(f"tool_{name}_tail", used),
                    surface_type=SurfaceType.MCP_TOOLS,
                    file_path=rel,
                    verbatim_text=tail_text,
                    absent_text="",
                    tool_name=name,
                    target_tags=[f"tool:{name}"],
                    token_estimate=toks,
                )
            )
    return factors, locks


def auto_slice_campaign(
    repo_root: Path,
    artifact_paths: Sequence[str],
    *,
    campaign_id: str | None = None,
    surface_type: SurfaceType | None = None,
    model_id: str = "gemini/gemini-2.5-flash",
    extra_lock_patterns: Sequence[str] | None = None,
    mcp_granularity: Literal["tool", "tail", "sentence"] = "tail",
    allow_uncovered_pruning: bool = False,
    max_heading_level: int = 3,
) -> CampaignSpecV1:
    """Auto-slice Markdown, YAML frontmatter, and MCP tool JSON into a ``CampaignSpecV1``."""
    if not artifact_paths:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, "artifact_paths must be non-empty."
        )
    if mcp_granularity not in _VALID_MCP_GRANULARITIES:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Unsupported mcp_granularity: {mcp_granularity!r}. "
            "Expected one of 'tool', 'tail', or 'sentence'.",
        )
    max_heading_level = _validate_max_heading_level(max_heading_level)
    extra_lock_res = _compile_extra_lock_patterns(extra_lock_patterns)
    norm_paths: list[str] = []
    factors: list[FactorSpec] = []
    locks: list[ImmutableSpan] = []
    used: set[str] = set()
    primary: SurfaceType | None = None
    for raw_path in artifact_paths:
        rel, text = read_repo_file(repo_root, raw_path)
        file_surface: SurfaceType
        if surface_type in (
            SurfaceType.ADK_MEMORY_JSON,
            SurfaceType.LANGMEM_STORE_JSON,
            SurfaceType.AGENTFORCE_XML,
        ):
            file_surface = surface_type
        elif rel.lower().endswith(".xml"):
            file_surface = SurfaceType.AGENTFORCE_XML
        elif rel.lower().endswith(".json"):
            file_surface = (
                surface_type
                if surface_type == SurfaceType.MCP_TOOLS
                else _detect_surface(rel, text)
            )
        else:
            file_surface = surface_type or _detect_surface(rel, text)
        primary = primary or file_surface
        norm_paths.append(rel)
        if file_surface not in (
            SurfaceType.SKILL_MD,
            SurfaceType.INSTRUCTIONS_MD,
            SurfaceType.MCP_TOOLS,
        ):
            from .adapters.base import resolve_surface_adapter

            adapter = resolve_surface_adapter(file_surface)
            if adapter is None:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"No SurfaceAdapter registered for surface_type={file_surface.value!r}.",
                )
            f_list, l_list = adapter.auto_slice(
                rel,
                text,
                used_ids=used,
                extra_lock_patterns=extra_lock_patterns,
            )
        elif file_surface == SurfaceType.MCP_TOOLS:
            f_list, l_list = _slice_mcp(
                rel,
                text,
                used,
                mcp_granularity=mcp_granularity,
                extra_lock_res=extra_lock_res,
            )
        else:
            f_list, l_list = _slice_markdown(
                rel,
                text,
                file_surface,
                used,
                extra_lock_res=extra_lock_res,
                max_heading_level=max_heading_level,
            )
        factors.extend(f_list)
        locks.extend(l_list)
    slug = (
        re.sub(r"[^a-z0-9]+", "_", Path(repo_root).name.lower()).strip("_") or "agent"
    )
    return CampaignSpecV1(
        campaign_id=campaign_id or f"{slug}_audit",
        artifact_paths=norm_paths,
        surface_type=surface_type or primary or SurfaceType.SKILL_MD,
        factors=factors,
        immutable_spans=locks,
        model_id=model_id,
        allow_uncovered_pruning=allow_uncovered_pruning,
    )


def _json_desc_counts_by_tool(
    raw_text: str, needle: str
) -> dict[str, int] | None:
    try:
        tools = _tool_list(json.loads(raw_text))
    except (json.JSONDecodeError, AgentHarnessError):
        return None
    counts: dict[str, int] = {}
    for idx, entry in enumerate(tools):
        target, name = _tool_parts(entry)
        desc = target.get("description")
        if isinstance(desc, str):
            key = name if name else f"__tool_{idx}"
            counts[key] = counts.get(key, 0) + desc.count(needle)
    return counts


def _xml_comment_ranges(text: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    pos = 0
    while (start := text.find("<!--", pos)) != -1:
        end = text.find("-->", start + 4)
        if end == -1:
            ranges.append((start, len(text)))
            break
        ranges.append((start, end + 3))
        pos = end + 3
    return ranges


def _markdown_fence_ranges(text: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    fence_char: str | None = None
    fence_len = 0
    fence_start = 0
    offset = 0
    for line in text.splitlines(keepends=True):
        line_end = offset + len(line)
        if fm := _FENCE_RE.match(line):
            marker = fm.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
                fence_start = offset
            elif (
                marker[0] == fence_char
                and len(marker) >= fence_len
                and not line[fm.end() :].strip()
            ):
                ranges.append((fence_start, line_end))
                fence_char = None
                fence_len = 0
        offset = line_end
    if fence_char is not None:
        ranges.append((fence_start, len(text)))
    return ranges


def _count_unmasked_occurrences(
    text: str, needle: str, *, check_fences: bool
) -> int:
    masked = _xml_comment_ranges(text)
    if check_fences:
        masked.extend(_markdown_fence_ranges(text))
    if not masked:
        return text.count(needle)
    count = 0
    for s, e in _find_ranges(text, needle):
        if not any(m_s < e and s < m_e for m_s, m_e in masked):
            count += 1
    return count


def validate_locklist(
    campaign: CampaignSpecV1,
    base_files: Mapping[str, str],
    modified_files: Mapping[str, str],
) -> None:
    """Fail closed with ``LOCKLIST_VIOLATION`` if any ``ImmutableSpan`` is missing, moved, masked, or altered."""
    for span in campaign.immutable_spans:
        base_text, mod_text = base_files.get(span.file_path), modified_files.get(
            span.file_path
        )
        if base_text is None or mod_text is None:
            raise AgentHarnessError.from_code(
                ErrorCode.LOCKLIST_VIOLATION, f"Missing locked file {span.file_path!r}."
            )
        is_json = span.file_path.lower().endswith(".json")
        if is_json:
            base_counts = _json_desc_counts_by_tool(base_text, span.verbatim_text)
            if base_counts and any(cnt > 0 for cnt in base_counts.values()):
                mod_counts = _json_desc_counts_by_tool(mod_text, span.verbatim_text)
                if mod_counts is None or any(
                    mod_counts.get(t_key, 0) < b_cnt
                    for t_key, b_cnt in base_counts.items()
                    if b_cnt > 0
                ):
                    raise AgentHarnessError.from_code(
                        ErrorCode.LOCKLIST_VIOLATION,
                        f"Immutable span violated in {span.file_path!r}.",
                        {"file_path": span.file_path, "reason": span.reason},
                    )
                continue
            cands: tuple[str, ...] = (
                span.verbatim_text,
                json.dumps(span.verbatim_text, ensure_ascii=False)[1:-1],
                json.dumps(span.verbatim_text, ensure_ascii=True)[1:-1],
            )
        else:
            cands = (span.verbatim_text,)
        matched = next((c for c in cands if c in base_text), None)
        if matched is None or mod_text.count(matched) < base_text.count(matched):
            raise AgentHarnessError.from_code(
                ErrorCode.LOCKLIST_VIOLATION,
                f"Immutable span violated in {span.file_path!r}.",
                {"file_path": span.file_path, "reason": span.reason},
            )
        if not is_json:
            check_fences = not span.file_path.lower().endswith(".xml")
            base_unmasked = _count_unmasked_occurrences(
                base_text, matched, check_fences=check_fences
            )
            if base_unmasked > 0:
                mod_unmasked = _count_unmasked_occurrences(
                    mod_text, matched, check_fences=check_fences
                )
                if mod_unmasked < base_unmasked:
                    raise AgentHarnessError.from_code(
                        ErrorCode.LOCKLIST_VIOLATION,
                        f"Immutable span masked inside comment or code fence in {span.file_path!r}.",
                        {"file_path": span.file_path, "reason": span.reason},
                    )


def _check_unique_and_unlocked(
    hits: list[tuple[int, int]],
    text: str,
    locks: list[ImmutableSpan],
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
                    {"factor_id": fid, "file_path": rel},
                )
    return f_start, f_end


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


def _apply_edits(
    text: str,
    edits: Sequence[tuple[int, int, str, str] | _TextEdit],
    rel: str,
) -> str:
    norm: list[_TextEdit] = [
        (e[0], e[1], e[2], e[3], e[4], e[5])
        if len(e) == 6
        else (e[0], e[1], e[2], e[3], e[0], e[1])
        for e in edits
    ]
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


def _tool_skeleton(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            k: v
            for k, v in _tool_parts(copy.deepcopy(t))[0].items()
            if k != "description"
        }
        for t in tools
    ]


def _detect_json_indent(text: str) -> int:
    match = re.search(r"\n( +)\S", text)
    return len(match.group(1)) if match else 2


def _splice_mcp_file(
    rel: str,
    base: str,
    factors: list[FactorSpec],
    locks: list[ImmutableSpan],
    levels: Mapping[str, int],
) -> str:
    try:
        doc = json.loads(base)
    except json.JSONDecodeError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Invalid JSON in {rel!r}: {exc}"
        ) from exc
    tools = _tool_list(doc)
    before = _tool_skeleton(tools)
    per_tool: dict[int, list[_TextEdit]] = {}

    for f in factors:
        needle = _factor_search_needle(f)
        hits: list[tuple[int, tuple[int, int]]] = []
        for idx, entry in enumerate(tools):
            target, name = _tool_parts(entry)
            if (f.tool_name is None or name == f.tool_name) and isinstance(
                target.get("description"), str
            ):
                hits.extend(
                    (idx, rng)
                    for rng in _find_ranges(target["description"], needle)
                )
        t_idx = hits[0][0] if len(hits) == 1 else 0
        desc = str(_tool_parts(tools[t_idx])[0].get("description", "")) if hits else ""
        start, end = _check_unique_and_unlocked(
            [h[1] for h in hits], desc, locks, f.factor_id, rel
        )
        if (edit := _resolve_factor_edit(f, start, end, levels)) is not None:
            per_tool.setdefault(t_idx, []).append(edit)

    if not per_tool:
        return base
    for t_idx, edits in per_tool.items():
        target, _ = _tool_parts(tools[t_idx])
        target["description"] = _apply_edits(str(target["description"]), edits, rel)
    if _tool_skeleton(tools) != before:
        raise AgentHarnessError.from_code(
            ErrorCode.SCHEMA_INVARIANCE_VIOLATION,
            f"Structural schema mutated in {rel!r}.",
        )
    return json.dumps(
        doc, indent=_detect_json_indent(base), ensure_ascii=base.isascii()
    ) + ("\n" if base.endswith("\n") else "")


def splice_campaign(
    campaign: CampaignSpecV1, repo_root: Path, levels: Mapping[str, int]
) -> dict[str, str]:
    """Render candidate files in memory under native polarity (``0 = absent, 1 = present``)."""
    known = {f.factor_id for f in campaign.factors}
    for fid, lvl in levels.items():
        if (
            fid not in known
            or isinstance(lvl, bool)
            or not isinstance(lvl, int)
            or lvl not in (0, 1)
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA, f"Invalid level {lvl!r} for factor {fid!r}."
            )
    paths = list(
        dict.fromkeys(
            [*campaign.artifact_paths, *(s.file_path for s in campaign.immutable_spans)]
        )
    )
    base_files = dict(_read_repo_file(repo_root, p) for p in paths)
    modified = dict(base_files)
    by_file: dict[str, list[FactorSpec]] = {}
    locks_by_file: dict[str, list[ImmutableSpan]] = {}
    for f in campaign.factors:
        by_file.setdefault(f.file_path, []).append(f)
    for s in campaign.immutable_spans:
        locks_by_file.setdefault(s.file_path, []).append(s)

    for rel, f_list in by_file.items():
        base, f_locks = base_files[rel], locks_by_file.get(rel, [])
        file_surfaces = {f.surface_type for f in f_list}
        if len(file_surfaces) > 1:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Mixed surface_type values {sorted(s.value for s in file_surfaces)} "
                f"targeting the same file {rel!r} are forbidden.",
                {"file_path": rel, "surface_types": sorted(s.value for s in file_surfaces)},
            )
        if len(file_surfaces) == 1:
            only_surface = next(iter(file_surfaces))
            if only_surface not in (
                SurfaceType.SKILL_MD,
                SurfaceType.INSTRUCTIONS_MD,
                SurfaceType.MCP_TOOLS,
            ):
                from .adapters.base import resolve_surface_adapter

                adapter = resolve_surface_adapter(only_surface)
                if adapter is not None:
                    modified[rel] = adapter.splice(rel, base, f_list, f_locks, levels)
                    continue
        if rel.lower().endswith(".json") and all(
            f.surface_type == SurfaceType.MCP_TOOLS for f in f_list
        ):
            modified[rel] = _splice_mcp_file(rel, base, f_list, f_locks, levels)
            continue
        edits: list[_TextEdit] = []
        for f in f_list:
            needle = _factor_search_needle(f)
            start, end = _check_unique_and_unlocked(
                _find_ranges(base, needle), base, f_locks, f.factor_id, rel
            )
            if (edit := _resolve_factor_edit(f, start, end, levels)) is not None:
                edits.append(edit)
        if edits:
            modified[rel] = _apply_edits(base, edits, rel)

    validate_locklist(campaign, base_files, modified)
    return {p: modified[p] for p in campaign.artifact_paths}


def _extract_markdown_drift_markers(
    text: str,
) -> tuple[str | None, str | None, list[str]]:
    """Extract identifying YAML frontmatter ``name``, top-level H1, and H2 headings from Markdown."""
    fm_name: str | None = None
    body_start = 0
    if fm_match := _FM_BLOCK_RE.match(text):
        body_start = fm_match.end()
        try:
            parsed = yaml.safe_load(fm_match.group(1))
        except yaml.YAMLError:
            parsed = None
        if isinstance(parsed, dict):
            raw_name = parsed.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                fm_name = raw_name.strip()

    h1_title: str | None = None
    h2_titles: list[str] = []
    fence: str | None = None
    for line in text[body_start:].splitlines():
        if fm := _FENCE_RE.match(line):
            fence = (
                None
                if fence == fm.group(1)[0]
                else (fm.group(1)[0] if fence is None else fence)
            )
            continue
        if fence is not None:
            continue
        if hm := _HEADING_RE.match(line):
            lvl = len(hm.group(1))
            title = hm.group(2).strip()
            if lvl == 1 and h1_title is None and title:
                h1_title = title
            elif lvl == 2 and title:
                h2_titles.append(title)
    return fm_name, h1_title, h2_titles


def _find_stale_markdown_match(
    messages: Sequence[Mapping[str, Any]],
    ref_text: str,
) -> tuple[str, str] | None:
    """Return ``(role, marker)`` if a system/tool message already contains a drifted Markdown copy."""
    fm_name, h1_title, h2_titles = _extract_markdown_drift_markers(ref_text)
    fm_re = (
        re.compile(
            rf"(?m)^name\s*:\s*['\"]?{re.escape(fm_name)}['\"]?\s*$",
        )
        if fm_name is not None
        else None
    )
    h1_re = (
        re.compile(rf"(?m)^#\s+{re.escape(h1_title)}\s*$")
        if h1_title is not None
        else None
    )
    h2_res = (
        [re.compile(rf"(?m)^##\s+{re.escape(title)}\s*$") for title in h2_titles]
        if (fm_name is None and h1_title is None and len(h2_titles) >= 2)
        else []
    )

    for role in ("system", "tool"):
        for msg in messages:
            if msg.get("role") != role or not isinstance(msg.get("content"), str):
                continue
            content = msg["content"]
            if fm_re is not None and fm_re.search(content):
                return role, f"frontmatter:name={fm_name}"
            if h1_re is not None and h1_re.search(content):
                return role, f"heading:# {h1_title}"
            if h2_res and all(pat.search(content) for pat in h2_res):
                return role, f"headings:{h2_titles[:2]}"
    return None


def _extract_mcp_desc_map(rel: str, raw_json: str) -> dict[str, str]:
    try:
        doc = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Invalid JSON in {rel!r}: {exc}"
        ) from exc
    out: dict[str, str] = {}
    for entry in _tool_list(doc):
        target, name = _tool_parts(entry)
        if name and isinstance(target.get("description"), str):
            out[name] = target["description"]
    return out


def build_arm_payload(
    campaign: CampaignSpecV1,
    checkpoint: CheckpointRecordV1,
    modified_files: Mapping[str, str],
    base_files: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Return a fresh ``(messages, tools)`` pair injecting modified surfaces without mutating ``checkpoint``."""
    messages, tools = copy.deepcopy(checkpoint.messages), copy.deepcopy(
        checkpoint.tools
    )
    desc_map: dict[str, str] = {}
    base_desc_map: dict[str, tuple[str, str]] = {}
    mcp_defs: list[dict[str, Any]] = []
    unplaced: list[str] = []

    for rel in campaign.artifact_paths:
        if rel not in modified_files:
            continue
        mod = modified_files[rel]
        rel_surfaces = {f.surface_type for f in campaign.factors if f.file_path == rel}
        if len(rel_surfaces) > 1:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Mixed surface_type values {sorted(s.value for s in rel_surfaces)} "
                f"targeting the same file {rel!r} are forbidden.",
                {"file_path": rel, "surface_types": sorted(s.value for s in rel_surfaces)},
            )
        adapter_surface: SurfaceType | None = None
        if len(rel_surfaces) == 1:
            cand_surface = next(iter(rel_surfaces))
            if cand_surface not in (
                SurfaceType.SKILL_MD,
                SurfaceType.INSTRUCTIONS_MD,
                SurfaceType.MCP_TOOLS,
            ):
                adapter_surface = cand_surface
        elif not rel_surfaces and campaign.surface_type not in (
            SurfaceType.SKILL_MD,
            SurfaceType.INSTRUCTIONS_MD,
            SurfaceType.MCP_TOOLS,
        ):
            adapter_surface = campaign.surface_type
        if adapter_surface is not None:
            from .adapters.base import resolve_surface_adapter

            adapter = resolve_surface_adapter(adapter_surface)
            if adapter is not None:
                base_text = base_files.get(rel) if base_files is not None else None
                messages, tools = adapter.build_payload(
                    rel, mod, base_text, messages, tools
                )
                continue
        if rel.lower().endswith(".json"):
            try:
                doc = json.loads(mod)
            except json.JSONDecodeError as exc:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA, f"Invalid JSON in {rel!r}: {exc}"
                ) from exc
            if base_files is not None and rel in base_files:
                for b_name, b_desc in _extract_mcp_desc_map(
                    rel, base_files[rel]
                ).items():
                    base_desc_map[b_name] = (rel, b_desc)
            for entry in _tool_list(doc):
                target, name = _tool_parts(entry)
                if name and isinstance(target.get("description"), str):
                    desc_map[name] = target["description"]
                    params = target.get(
                        "parameters",
                        target.get("inputSchema", {"type": "object", "properties": {}}),
                    )
                    mcp_defs.append(
                        {
                            "type": "function",
                            "function": {
                                "name": name,
                                "description": target["description"],
                                "parameters": copy.deepcopy(params),
                            },
                        }
                    )
            continue

        base = base_files.get(rel) if base_files is not None else None
        replaced = False
        if base:
            for role in ("system", "tool"):
                for msg in messages:
                    if (
                        msg.get("role") == role
                        and isinstance(msg.get("content"), str)
                        and base in msg["content"]
                    ):
                        msg["content"] = msg["content"].replace(base, mod, 1)
                        replaced = True
                        break
                if replaced:
                    break
        if not replaced:
            stale = _find_stale_markdown_match(messages, base if base else mod)
            if stale is not None:
                stale_role, marker = stale
                raise AgentHarnessError.from_code(
                    ErrorCode.SPAN_NOT_FOUND,
                    f"Stale or drifted artifact {rel!r} already present in {stale_role!r} "
                    f"message ({marker}) without verbatim base match; refusing to append duplicate.",
                    {"file_path": rel, "role": stale_role, "marker": marker},
                )
            unplaced.append(mod)

    if unplaced:
        block = "\n\n".join(unplaced)
        sys_msg = next(
            (
                m
                for m in messages
                if m.get("role") == "system" and isinstance(m.get("content"), str)
            ),
            None,
        )
        if sys_msg is not None:
            sys_msg["content"] = (
                f"{sys_msg['content']}\n\n{block}" if sys_msg["content"] else block
            )
        else:
            messages.insert(0, {"role": "system", "content": block})

    if desc_map:
        if tools is None:
            tools = mcp_defs
        else:
            for entry in tools:
                target, name = _tool_parts(entry)
                if name in desc_map:
                    if name in base_desc_map:
                        rel_src, expected_base_desc = base_desc_map[name]
                        existing_desc = target.get("description")
                        if existing_desc != expected_base_desc:
                            raise AgentHarnessError.from_code(
                                ErrorCode.SPAN_NOT_FOUND,
                                f"Stale or drifted MCP tool description for {name!r} in checkpoint "
                                f"tools (does not match verbatim base in {rel_src!r}).",
                                {"file_path": rel_src, "tool_name": name},
                            )
                    target["description"] = desc_map[name]
    return messages, tools


def emit_unified_diff(repo_root: Path, modified_files: Mapping[str, str]) -> str:
    """Emit a ``git apply``-compatible unified diff for all changed files in ``modified_files``."""
    chunks: list[str] = []
    for raw_path in sorted(modified_files):
        rel, base = _read_repo_file(repo_root, raw_path)
        mod = modified_files[raw_path]
        if base == mod:
            continue
        diff = list(
            difflib.unified_diff(
                base.splitlines(keepends=True),
                mod.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        if diff:
            chunks.append(
                f"diff --git a/{rel} b/{rel}\n"
                + "".join(
                    (
                        line
                        if line.endswith("\n")
                        else f"{line}\n\\ No newline at end of file\n"
                    )
                    for line in diff
                )
            )
    return "".join(chunks)


__all__ = [
    "read_repo_file",
    "auto_slice_campaign",
    "validate_locklist",
    "splice_campaign",
    "build_arm_payload",
    "emit_unified_diff",
]
