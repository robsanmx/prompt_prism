"""
Response Caching to avoid duplicate LLM calls and unnecessary token costs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

from ..core.llm import LLMResponse
from ..core.sqlite_kv import SQLiteKVCache

SCHEMA_VERSION: int = 2


class ResponseCache:
    """Thread-safe SQLite-backed (or bounded in-memory) LLM response cache."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        enabled: bool = True,
        *,
        max_memory_entries: int = 10_000,
    ):
        self.enabled = enabled
        self.db_path: Optional[Path] = Path(db_path) if db_path is not None else None
        self._store: Optional[SQLiteKVCache] = (
            SQLiteKVCache(
                db_path=self.db_path,
                table="response_kv",
                warning_prefix="ResponseCache",
                max_memory_entries=max_memory_entries,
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
    ) -> str:
        fmt = cls._detect_format(prompt, prompt_format)
        return SQLiteKVCache.hash_key(
            {
                "schema": SCHEMA_VERSION,
                "format": fmt,
                "prompt": prompt,
                "params": params,
            }
        )

    def get(
        self,
        prompt: Any,
        params: Optional[Dict[str, Any]] = None,
        *,
        prompt_format: Optional[str] = None,
    ) -> Optional[LLMResponse]:
        """Look up a cached LLMResponse for ``(prompt, params, format)``."""
        if not self.enabled or self._store is None:
            return None

        key = self._hash_key(prompt, params or {}, prompt_format=prompt_format)
        data = self._store.get_json(key)
        if not isinstance(data, dict) or "content" not in data:
            return None

        raw_tokens = data.get("token_usage")
        tokens: Dict[str, int] = {}
        if isinstance(raw_tokens, dict):
            for k, v in raw_tokens.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    tokens[str(k)] = v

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
            metadata=metadata,
        )

    def set(
        self,
        prompt: Any,
        response: LLMResponse,
        params: Optional[Dict[str, Any]] = None,
        *,
        prompt_format: Optional[str] = None,
    ) -> None:
        """Persist a successful LLMResponse under ``(prompt, params, format)``."""
        if not self.enabled or self._store is None or response.error:
            return

        key = self._hash_key(prompt, params or {}, prompt_format=prompt_format)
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
            "metadata": dict(response.metadata),
        }
        try:
            self._store.set_json(key, payload)
        except ValueError:
            # Fallback if response.raw or metadata contains non-finite floats.
            payload["raw"] = str(response.raw) if response.raw is not None else None
            payload["metadata"] = {
                str(k): (
                    v if not (isinstance(v, float) and not math.isfinite(v)) else str(v)
                )
                for k, v in response.metadata.items()
            }
            self._store.set_json(key, payload)

    def close(self) -> None:
        """Close the underlying SQLite connection if open."""
        if self._store is not None:
            self._store.close()

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
