"""
Response Caching to avoid duplicate LLM calls and unnecessary token costs.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from ..core.llm import LLMResponse
from ..core.sqlite_kv import SQLiteKVCache

SCHEMA_VERSION: int = 2


def _sanitize_json_value(value: Any) -> Any:
    """Replace non-finite floats recursively so JSON serialization with allow_nan=False succeeds."""
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    return value


class ResponseCache:
    """Thread-safe SQLite-backed (or bounded in-memory) LLM response cache."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        enabled: bool = True,
        *,
        max_memory_entries: int = 10_000,
        raise_on_error: bool = False,
    ):
        self.enabled = enabled
        self.db_path: Optional[Path] = Path(db_path) if db_path is not None else None
        self.raise_on_error: bool = bool(raise_on_error)
        self._store: Optional[SQLiteKVCache] = (
            SQLiteKVCache(
                db_path=self.db_path,
                table="response_kv",
                warning_prefix="ResponseCache",
                max_memory_entries=max_memory_entries,
                raise_on_error=self.raise_on_error,
            )
            if self.enabled
            else None
        )

    @staticmethod
    def _detect_format(prompt: Any, prompt_format: Optional[str] = None) -> str:
        if prompt_format is not None:
            if prompt_format not in ("chat", "text"):
                raise ValueError(
                    f"prompt_format must be 'chat' or 'text', got {prompt_format!r}."
                )
            return prompt_format
        return "chat" if isinstance(prompt, list) else "text"

    @classmethod
    def _hash_key(
        cls,
        prompt: Any,
        params: Dict[str, Any],
        *,
        prompt_format: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> str:
        fmt = cls._detect_format(prompt, prompt_format)
        key_payload: Dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "format": fmt,
            "prompt": prompt,
            "params": params,
        }
        if tools is not None:
            key_payload["tools"] = list(tools)
        if tool_choice is not None:
            key_payload["tool_choice"] = tool_choice
        return SQLiteKVCache.hash_key(key_payload)

    def get(
        self,
        prompt: Any,
        params: Optional[Dict[str, Any]] = None,
        *,
        prompt_format: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Optional[LLMResponse]:
        """Look up a cached LLMResponse for ``(prompt, params, format, tools, tool_choice)``."""
        if not self.enabled or self._store is None:
            return None

        key = self._hash_key(
            prompt,
            params or {},
            prompt_format=prompt_format,
            tools=tools,
            tool_choice=tool_choice,
        )
        data = self._store.get_json(key)
        if not isinstance(data, dict) or "content" not in data:
            return None

        raw_tokens = data.get("token_usage")
        tokens: Dict[str, int] = {}
        if isinstance(raw_tokens, dict):
            for k, v in raw_tokens.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    tokens[str(k)] = v

        raw_tool_calls = data.get("tool_calls")
        tool_calls: List[Dict[str, Any]] = (
            [copy.deepcopy(tc) for tc in raw_tool_calls if isinstance(tc, dict)]
            if isinstance(raw_tool_calls, list)
            else []
        )

        raw_model_ver = data.get("returned_model_version")
        returned_model_version: Optional[str] = (
            str(raw_model_ver).strip()
            if raw_model_ver is not None and str(raw_model_ver).strip()
            else None
        )

        raw_meta = data.get("metadata")
        metadata = dict(raw_meta) if isinstance(raw_meta, dict) else {}

        raw_latency = data.get("latency_ms", 0.0)
        try:
            latency_ms = float(raw_latency)
            if not math.isfinite(latency_ms):
                latency_ms = 0.0
        except (TypeError, ValueError):
            latency_ms = 0.0

        return LLMResponse(
            content="" if data["content"] is None else str(data["content"]),
            raw=data.get("raw"),
            latency_ms=latency_ms,
            token_usage=tokens,
            tool_calls=tool_calls,
            returned_model_version=returned_model_version,
            metadata=metadata,
        )

    def set(
        self,
        prompt: Any,
        response: LLMResponse,
        params: Optional[Dict[str, Any]] = None,
        *,
        prompt_format: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> None:
        """Persist a successful LLMResponse under ``(prompt, params, format, tools, tool_choice)``."""
        if not self.enabled or self._store is None or response.error:
            return

        key = self._hash_key(
            prompt,
            params or {},
            prompt_format=prompt_format,
            tools=tools,
            tool_choice=tool_choice,
        )
        latency_ms = (
            float(response.latency_ms)
            if isinstance(response.latency_ms, (int, float))
            and math.isfinite(float(response.latency_ms))
            else 0.0
        )
        payload: Dict[str, Any] = {
            "content": response.content,
            "raw": response.raw,
            "latency_ms": latency_ms,
            "token_usage": dict(response.token_usage),
            "tool_calls": copy.deepcopy(response.tool_calls),
            "returned_model_version": response.returned_model_version,
            "metadata": dict(response.metadata),
        }
        try:
            self._store.set_json(key, payload)
        except ValueError:
            # Fallback if response.raw, tool_calls, or metadata contains non-finite floats.
            payload["raw"] = str(response.raw) if response.raw is not None else None
            payload["tool_calls"] = _sanitize_json_value(payload["tool_calls"])
            payload["metadata"] = _sanitize_json_value(dict(response.metadata))
            self._store.set_json(key, payload)

    def close(self) -> None:
        """Close the underlying SQLite connection if open."""
        if self._store is not None:
            self._store.close()

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
