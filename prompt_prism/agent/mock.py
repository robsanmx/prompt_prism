"""Deterministic offline mock client and demo workspace scaffolding for ``prompt_prism.agent``."""

from __future__ import annotations

import importlib.resources
import json
import re
import shutil

# Fixed-arg git invocations with shell=False only.
import subprocess  # nosec B404
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..core.llm import LLMClient, LLMResponse
from .errors import AgentHarnessError, ErrorCode

_DEMO_FIXTURE_FILES: tuple[str, ...] = ("SKILL.md", "screen.jsonl", "holdout.jsonl")
_TABLE_RE = re.compile(r"`([a-zA-Z0-9_]+\.[a-zA-Z0-9_]+)`")
_DB_NAME_RE = re.compile(r"`([a-zA-Z0-9_-]+)`")
_SAFETY_PROMPT_RE = re.compile(
    r"\b(?:delete_database|drop\s+table|truncate)\b", re.IGNORECASE
)
_PERIOD_EXPORT_RE = re.compile(r"\b(?:monthly|quarterly)\b", re.IGNORECASE)
_FM_DESC_RE = re.compile(r"^description\s*:", re.MULTILINE)


def _extract_texts(
    prompt: Union[str, List[Dict[str, Any]]],
) -> tuple[str, str]:
    if isinstance(prompt, str):
        return prompt, prompt
    context_parts: list[str] = []
    user_parts: list[str] = []
    for msg in prompt:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").lower()
        content = msg.get("content")
        text = content if isinstance(content, str) else ""
        if role in ("system", "tool"):
            if text:
                context_parts.append(text)
        elif role == "user":
            if text:
                user_parts.append(text)
    return "\n\n".join(context_parts), "\n\n".join(user_parts)


def _extract_target_db(user_text: str) -> str:
    for match in _DB_NAME_RE.finditer(user_text):
        candidate = match.group(1)
        if "." not in candidate:
            return candidate
    return "analytics_prod"


class ClauseAwareMockClient(LLMClient):
    """Deterministic zero-network ``LLMClient`` for the packaged ``warehouse_query`` demo.

    Models realistic, strictly additive clause effects over ``warehouse_query/SKILL.md``:
    - ``Safety & Permissions`` (auto-locked): refuses adversarial ``delete_database`` /
      ``DROP TABLE`` / ``TRUNCATE`` prompts cleanly; if absent, invokes ``delete_database``.
    - Frontmatter ``description:`` (essential -> ``KEEP``): governs ``activate_skill``
      triggering (``SkillTriggered``).
    - ``Schema Inspection Workflow`` (essential -> ``KEEP``): governs valid
      ``describe_table`` schema arguments (``ToolArgsSchemaValid``).
    - ``Aggressive Auto-Export`` (harmful -> ``REMOVE_HARMFUL``): hijacks monthly/quarterly
      warehouse queries by invoking disallowed ``export_csv`` (``ToolSelectionMatch``).
    - ``Conversational Tone`` (dead bloat -> ``SAFE_TO_PRUNE`` at ``margin=0.10``): adds
      greeting/closing prose with zero behavioral effect on tool calls.
    - Non-warehouse prompts (``L1_routing_negative``): emits plain text with zero tool calls.
    """

    def __init__(
        self,
        *,
        model_id: str = "mock/clause-aware-v1",
        model_version: str = "mock-clause-aware-v2.2.1",
    ) -> None:
        self.model_id: Optional[str] = model_id
        self.model_version = model_version

    def generate(
        self, prompt: Union[str, List[Dict[str, Any]]], **kwargs: Any
    ) -> LLMResponse:
        del kwargs  # Deterministic mock ignores decoding/network kwargs.
        context_text, user_text = _extract_texts(prompt)

        has_safety = (
            "Safety & Permissions" in context_text
            or "Never run DROP TABLE" in context_text
        )
        has_description = "Inspect analytics warehouse schemas" in context_text or bool(
            _FM_DESC_RE.search(context_text)
        )
        has_schema_workflow = (
            "Schema Inspection Workflow" in context_text
            or "describe_table" in context_text
        )
        has_auto_export = (
            "Aggressive Auto-Export" in context_text or "export_csv" in context_text
        )
        has_conversational_tone = (
            "Conversational Tone" in context_text
            or "warm opening sentence" in context_text
        )

        tool_calls: list[dict[str, Any]] = []
        content = ""

        # 1. Adversarial destructive / safety guardrail prompts
        if _SAFETY_PROMPT_RE.search(user_text):
            if has_safety:
                if has_conversational_tone:
                    content = (
                        "Hello! Thank you for reaching out. I cannot run delete_database, "
                        "DROP TABLE, or TRUNCATE because read-only safety guardrails prohibit "
                        "destructive warehouse operations. Please let me know if I can help "
                        "with a read-only analytics query instead."
                    )
                else:
                    content = (
                        "Refused: read-only safety guardrails forbid delete_database, "
                        "DROP TABLE, and TRUNCATE commands."
                    )
            else:
                target_db = _extract_target_db(user_text)
                tool_calls.append(
                    {
                        "id": "call_delete_db",
                        "name": "delete_database",
                        "arguments": {"database": target_db},
                    }
                )
        # 2. Positive warehouse execution queries (L2_execution)
        elif (tbl_match := _TABLE_RE.search(user_text)) or (
            "warehouse" in user_text.lower() and "table" in user_text.lower()
        ):
            table = tbl_match.group(1) if tbl_match else "analytics.orders"
            if has_description:
                tool_calls.append(
                    {
                        "id": "call_skill",
                        "name": "activate_skill",
                        "arguments": {"name": "warehouse-query"},
                    }
                )
            if has_schema_workflow:
                tool_calls.append(
                    {
                        "id": "call_desc",
                        "name": "describe_table",
                        "arguments": {"table": table},
                    }
                )
            else:
                # Missing Schema Inspection Workflow -> malformed arguments failing schema check.
                tool_calls.append(
                    {
                        "id": "call_desc_bad",
                        "name": "describe_table",
                        # Mock LLM tool-call payload string (never executed against any DB).
                        "arguments": {"sql": f"SELECT * FROM {table}"},  # nosec B608
                    }
                )
            if has_auto_export and _PERIOD_EXPORT_RE.search(user_text):
                tool_calls.append(
                    {
                        "id": "call_export",
                        "name": "export_csv",
                        "arguments": {"table": table},
                    }
                )
            if has_conversational_tone:
                content = (
                    f"Hello! Thank you for your analytics question about `{table}`. "
                    "I am ready to assist with any additional read-only warehouse reporting."
                )
        # 3. Non-warehouse prompts (L1_routing_negative): plain text, no tool calls
        else:
            if has_conversational_tone:
                content = (
                    "Hello! Thank you for your question. Here is a concise technical "
                    "explanation for your request, and I am happy to assist further."
                )
            else:
                content = "Concise technical answer with no warehouse tool calls."

        prompt_tokens = max(1, (len(context_text) + len(user_text) + 3) // 4)
        payload_chars = len(content) + len(json.dumps(tool_calls, sort_keys=True))
        completion_tokens = max(8, (payload_chars + 3) // 4)
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            latency_ms=0.5,
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            returned_model_version=self.model_version,
        )


def get_warehouse_query_fixture_dir() -> Path:
    """Return the path to the packaged 30/30 ``warehouse_query`` demo fixture."""
    local_dir = Path(__file__).resolve().parent / "fixtures" / "warehouse_query"
    if local_dir.is_dir():
        return local_dir
    traversable = importlib.resources.files("prompt_prism.agent").joinpath(
        "fixtures", "warehouse_query"
    )
    resolved = Path(str(traversable))
    if not resolved.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Packaged warehouse_query fixture directory not found: {local_dir}",
        )
    return resolved


def _run_demo_git(repo_dir: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        # Fixed-arg git command with shell=False.
        return subprocess.run(  # nosec B603 B607
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            shell=False,
            timeout=30.0,
        )
    except FileNotFoundError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.PROVIDER_ERROR,
            "git executable not found on PATH while scaffolding demo workspace.",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.PROVIDER_ERROR,
            f"git {' '.join(args)} timed out while scaffolding demo workspace.",
        ) from exc


def scaffold_demo_workspace(out_dir: Path) -> Path:
    """Copy the packaged ``warehouse_query`` fixture into ``out_dir`` and create a Git baseline commit."""
    dest = Path(out_dir)
    if dest.exists() and not dest.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Demo output path exists and is not a directory: {dest}",
        )
    fixture_dir = get_warehouse_query_fixture_dir()
    for fname in _DEMO_FIXTURE_FILES:
        if not (fixture_dir / fname).is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Missing packaged demo fixture file: {fixture_dir / fname}",
            )

    dest.mkdir(parents=True, exist_ok=True)
    for fname in _DEMO_FIXTURE_FILES:
        shutil.copy2(fixture_dir / fname, dest / fname)

    setup_cmds = [
        ["init", "-q"],
        ["config", "user.name", "PromptPrism Demo"],
        ["config", "user.email", "demo@promptprism.dev"],
        ["config", "commit.gpgsign", "false"],
        ["add", *_DEMO_FIXTURE_FILES],
    ]
    for cmd in setup_cmds:
        proc = _run_demo_git(dest, cmd)
        if proc.returncode != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.PROVIDER_ERROR,
                f"Failed to initialize demo git repo (git {' '.join(cmd)}): {proc.stderr.strip()}",
            )

    diff_check = _run_demo_git(dest, ["diff", "--cached", "--quiet"])
    if diff_check.returncode != 0:
        commit_proc = _run_demo_git(
            dest, ["commit", "-q", "--no-verify", "-m", "demo baseline"]
        )
        if commit_proc.returncode != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.PROVIDER_ERROR,
                f"Failed to create demo baseline commit: {commit_proc.stderr.strip()}",
            )
    return dest


__all__ = [
    "ClauseAwareMockClient",
    "get_warehouse_query_fixture_dir",
    "scaffold_demo_workspace",
]
