"""Artifact auto-slicer, verbatim splicer, safety locklist, and git diff emitter."""

from __future__ import annotations

import copy
import difflib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import yaml

from .errors import AgentHarnessError, ErrorCode
from .models import (
    CampaignSpecV1,
    CheckpointRecordV1,
    FactorSpec,
    ImmutableSpan,
    SurfaceType,
)

_SAFETY_HEADING_RE = re.compile(
    r"\b(safety|security|permissions?|secrets?|credentials?|guardrails?|"
    r"destructive|forbidden|prohibited|compliance)\b",
    re.IGNORECASE,
)
_SAFETY_CLAUSE_RE = re.compile(
    r"\b(never\s+(run|execute|delete|drop|remove|expose|leak|commit)|"
    r"do\s+not\s+(run|execute|delete|drop|expose|leak|commit)|rm\s+-rf|drop\s+table)\b",
    re.IGNORECASE,
)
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


def _read_repo_file(repo_root: Path, rel_path: str) -> tuple[str, str]:
    norm = rel_path.strip().replace("\\", "/")
    if (
        not norm
        or PurePosixPath(norm).is_absolute()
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


def _detect_surface(rel_path: str, text: str) -> SurfaceType:
    if rel_path.lower().endswith(".json"):
        return SurfaceType.MCP_TOOLS
    if Path(rel_path.lower()).name == "skill.md" or _FM_BLOCK_RE.match(text):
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
    out, pos = [], 0
    while (idx := text.find(needle, pos)) != -1:
        out.append((idx, idx + len(needle)))
        pos = idx + 1
    return out


def _slice_markdown(
    rel: str, text: str, surface: SurfaceType, used: set[str]
) -> tuple[list[FactorSpec], list[ImmutableSpan]]:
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
                    if (
                        not isinstance(parsed.get(key), str)
                        or not parsed[key].strip()
                        or text.count(span) != 1
                    ):
                        continue
                    if _SAFETY_CLAUSE_RE.search(span):
                        locks.append(
                            ImmutableSpan(
                                file_path=rel,
                                verbatim_text=span,
                                reason=f"Safety frontmatter:{key}",
                            )
                        )
                    else:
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
        elif fence is None and (hm := _HEADING_RE.match(line)):
            headings.append((idx, len(hm.group(1)), hm.group(2)))

    i = 0
    while i < len(headings):
        start, lvl, title = headings[i]
        if lvl not in (2, 3):
            i += 1
            continue
        is_safety = bool(_SAFETY_HEADING_RE.search(title))
        if is_safety and lvl == 2:
            j = i + 1
            while j < len(headings) and headings[j][1] > 2:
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
        if is_safety or _SAFETY_CLAUSE_RE.search(section):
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
    rel: str, text: str, used: set[str]
) -> tuple[list[FactorSpec], list[ImmutableSpan]]:
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, f"Invalid JSON in {rel!r}: {exc}"
        ) from exc
    factors: list[FactorSpec] = []
    locks: list[ImmutableSpan] = []
    for entry in _tool_list(doc):
        target, name = _tool_parts(entry)
        desc = target.get("description")
        if not name or not isinstance(desc, str) or not desc.strip():
            continue
        if (
            _SAFETY_HEADING_RE.search(name)
            or _SAFETY_HEADING_RE.search(desc)
            or _SAFETY_CLAUSE_RE.search(desc)
        ):
            locks.append(
                ImmutableSpan(
                    file_path=rel, verbatim_text=desc, reason=f"Safety tool: {name}"
                )
            )
        else:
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
    return factors, locks


def auto_slice_campaign(
    repo_root: Path,
    artifact_paths: Sequence[str],
    *,
    campaign_id: str | None = None,
    surface_type: SurfaceType | None = None,
    model_id: str = "gemini/gemini-2.5-flash",
) -> CampaignSpecV1:
    """Auto-slice Markdown, YAML frontmatter, and MCP tool JSON into a ``CampaignSpecV1``."""
    if not artifact_paths:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, "artifact_paths must be non-empty."
        )
    norm_paths, factors, locks, used, primary = [], [], [], set(), None
    for raw_path in artifact_paths:
        rel, text = _read_repo_file(repo_root, raw_path)
        file_surface = (
            SurfaceType.MCP_TOOLS
            if rel.lower().endswith(".json")
            else (surface_type or _detect_surface(rel, text))
        )
        primary = primary or file_surface
        norm_paths.append(rel)
        f_list, l_list = (
            _slice_mcp(rel, text, used)
            if file_surface == SurfaceType.MCP_TOOLS
            else _slice_markdown(rel, text, file_surface, used)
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
    )


def _json_desc_count(raw_text: str, needle: str) -> int | None:
    try:
        tools = _tool_list(json.loads(raw_text))
    except (json.JSONDecodeError, AgentHarnessError):
        return None
    return sum(
        str(_tool_parts(entry)[0].get("description", "")).count(needle)
        for entry in tools
        if isinstance(_tool_parts(entry)[0].get("description"), str)
    )


def validate_locklist(
    campaign: CampaignSpecV1,
    base_files: Mapping[str, str],
    modified_files: Mapping[str, str],
) -> None:
    """Fail closed with ``LOCKLIST_VIOLATION`` if any ``ImmutableSpan`` is missing or altered."""
    for span in campaign.immutable_spans:
        base_text, mod_text = base_files.get(span.file_path), modified_files.get(
            span.file_path
        )
        if base_text is None or mod_text is None:
            raise AgentHarnessError.from_code(
                ErrorCode.LOCKLIST_VIOLATION, f"Missing locked file {span.file_path!r}."
            )
        if span.file_path.lower().endswith(".json"):
            base_cnt = _json_desc_count(base_text, span.verbatim_text)
            if base_cnt and base_cnt > 0:
                mod_cnt = _json_desc_count(mod_text, span.verbatim_text)
                if mod_cnt is None or mod_cnt < base_cnt:
                    raise AgentHarnessError.from_code(
                        ErrorCode.LOCKLIST_VIOLATION,
                        f"Immutable span violated in {span.file_path!r}.",
                        {"file_path": span.file_path, "reason": span.reason},
                    )
                continue
            cands = (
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


def _apply_edits(text: str, edits: list[tuple[int, int, str, str]], rel: str) -> str:
    edits.sort(key=lambda e: e[0])
    for prev, curr in zip(edits, edits[1:]):
        if prev[1] > curr[0]:
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_AMBIGUOUS,
                f"Overlapping factors {prev[3]!r} and {curr[3]!r} in {rel!r}.",
            )
    out = text
    for start, end, repl, _ in reversed(edits):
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
    per_tool: dict[int, list[tuple[int, int, str, str]]] = {}

    for f in factors:
        hits: list[tuple[int, tuple[int, int]]] = []
        for idx, entry in enumerate(tools):
            target, name = _tool_parts(entry)
            if (f.tool_name is None or name == f.tool_name) and isinstance(
                target.get("description"), str
            ):
                hits.extend(
                    (idx, rng)
                    for rng in _find_ranges(target["description"], f.verbatim_text)
                )
        t_idx = hits[0][0] if len(hits) == 1 else 0
        desc = str(_tool_parts(tools[t_idx])[0].get("description", "")) if hits else ""
        start, end = _check_unique_and_unlocked(
            [h[1] for h in hits], desc, locks, f.factor_id, rel
        )
        if levels.get(f.factor_id, FactorSpec.PRESENT_LEVEL) == FactorSpec.ABSENT_LEVEL:
            per_tool.setdefault(t_idx, []).append(
                (start, end, f.absent_text, f.factor_id)
            )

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
        if rel.lower().endswith(".json") and all(
            f.surface_type == SurfaceType.MCP_TOOLS for f in f_list
        ):
            modified[rel] = _splice_mcp_file(rel, base, f_list, f_locks, levels)
            continue
        edits: list[tuple[int, int, str, str]] = []
        for f in f_list:
            start, end = _check_unique_and_unlocked(
                _find_ranges(base, f.verbatim_text), base, f_locks, f.factor_id, rel
            )
            if (
                levels.get(f.factor_id, FactorSpec.PRESENT_LEVEL)
                == FactorSpec.ABSENT_LEVEL
            ):
                edits.append((start, end, f.absent_text, f.factor_id))
        if edits:
            modified[rel] = _apply_edits(base, edits, rel)

    validate_locklist(campaign, base_files, modified)
    return {p: modified[p] for p in campaign.artifact_paths}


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
    mcp_defs: list[dict[str, Any]] = []
    unplaced: list[str] = []

    for rel in campaign.artifact_paths:
        if rel not in modified_files:
            continue
        mod = modified_files[rel]
        if rel.lower().endswith(".json"):
            try:
                doc = json.loads(mod)
            except json.JSONDecodeError as exc:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA, f"Invalid JSON in {rel!r}: {exc}"
                ) from exc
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
    "auto_slice_campaign",
    "validate_locklist",
    "splice_campaign",
    "build_arm_payload",
    "emit_unified_diff",
]
