"""
Persistent and bounded in-memory caching for LLM-as-a-Judge evaluations to eliminate redundant API calls.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from pydantic import BaseModel, Field

from ..core.sqlite_kv import SQLiteKVCache

SCHEMA_VERSION: int = 3
_LEGACY_V2_SCHEMA_VERSION: int = 2


class JudgeResult(BaseModel):
    """Cached output from an LLM judge evaluation."""

    score: float
    reason: str = ""
    success: bool = True
    token_usage: Dict[str, int] = Field(default_factory=dict)


def _parse_token_usage(raw_usage: Any) -> Dict[str, int]:
    """Safely parse token_usage from a dict or JSON string, returning {} on corruption."""
    parsed: Any = raw_usage
    if isinstance(raw_usage, str):
        if not raw_usage.strip():
            return {}
        try:
            parsed = json.loads(raw_usage)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}
    if not isinstance(parsed, dict):
        return {}
    cleaned: Dict[str, int] = {}
    for k, v in parsed.items():
        if isinstance(v, int) and not isinstance(v, bool):
            cleaned[str(k)] = v
    return cleaned


class JudgeCache:
    """Thread-safe SQLite-backed (or bounded in-memory) cache for LLM judge evaluations."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        *,
        max_memory_entries: int = 10_000,
    ):
        self.db_path: Optional[str] = str(db_path) if db_path is not None else None
        self._store = SQLiteKVCache(
            db_path=db_path,
            table="judge_kv",
            warning_prefix="JudgeCache",
            max_memory_entries=max_memory_entries,
        )
        self._has_legacy_table: bool = (
            self._store.table_exists("judge_cache") if db_path is not None else False
        )

    @staticmethod
    def _hash_key(
        metric_name: str,
        metric_config: str,
        judge_model_id: str,
        input_text: str,
        actual_output: str,
        expected_output: str,
        context: Optional[Sequence[str]] = None,
        retrieval_context: Optional[Sequence[str]] = None,
    ) -> str:
        if not isinstance(judge_model_id, str):
            raise TypeError(
                f"judge_model_id must be a string identifier, got {type(judge_model_id).__name__}"
            )

        payload = [
            SCHEMA_VERSION,
            metric_name,
            metric_config,
            judge_model_id,
            input_text,
            actual_output,
            expected_output,
            list(context) if context is not None else None,
            list(retrieval_context) if retrieval_context is not None else None,
        ]
        return SQLiteKVCache.hash_key(payload)

    @staticmethod
    def _legacy_v2_hash_key(
        metric_name: str,
        metric_config: str,
        judge_model_id: str,
        input_text: str,
        actual_output: str,
        expected_output: str,
        context: Optional[Sequence[str]] = None,
        retrieval_context: Optional[Sequence[str]] = None,
    ) -> str:
        ctx_str = json.dumps(list(context)) if context is not None else ""
        ret_ctx_str = (
            json.dumps(list(retrieval_context)) if retrieval_context is not None else ""
        )
        payload = (
            f"v{_LEGACY_V2_SCHEMA_VERSION}||{metric_name}||{metric_config}||{judge_model_id}||"
            f"{input_text}||{actual_output}||{expected_output}||{ctx_str}||{ret_ctx_str}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_legacy_v2(
        self,
        metric_name: str,
        metric_config: str,
        judge_model_id: str,
        input_text: str,
        actual_output: str,
        expected_output: str,
        context: Optional[Sequence[str]],
        retrieval_context: Optional[Sequence[str]],
    ) -> Optional[JudgeResult]:
        """Read-only backward-compatibility lookup against legacy v1/v2 ``judge_cache`` tables."""
        legacy_key = self._legacy_v2_hash_key(
            metric_name=metric_name,
            metric_config=metric_config,
            judge_model_id=judge_model_id,
            input_text=input_text,
            actual_output=actual_output,
            expected_output=expected_output,
            context=context,
            retrieval_context=retrieval_context,
        )
        row = self._store.query_one(
            "SELECT score, reason, success, token_usage FROM judge_cache WHERE hash_key = ?",
            (legacy_key,),
        )
        if row is None or row[0] is None:
            return None
        try:
            score_val = float(row[0])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score_val):
            return None
        return JudgeResult(
            score=score_val,
            reason="" if row[1] is None else str(row[1]),
            success=bool(row[2]),
            token_usage=_parse_token_usage(row[3]),
        )

    def get(
        self,
        metric_name: str,
        metric_config: str = "",
        judge_model_id: str = "default",
        input_text: str = "",
        actual_output: str = "",
        expected_output: str = "",
        context: Optional[Sequence[str]] = None,
        retrieval_context: Optional[Sequence[str]] = None,
    ) -> Optional[JudgeResult]:
        """Look up a cached judge result."""
        key = self._hash_key(
            metric_name=metric_name,
            metric_config=metric_config,
            judge_model_id=judge_model_id,
            input_text=input_text,
            actual_output=actual_output,
            expected_output=expected_output,
            context=context,
            retrieval_context=retrieval_context,
        )

        data = self._store.get_json(key)
        if isinstance(data, dict) and data.get("score") is not None:
            try:
                score_val = float(data["score"])
            except (TypeError, ValueError):
                score_val = float("nan")
            if math.isfinite(score_val):
                return JudgeResult(
                    score=score_val,
                    reason="" if data.get("reason") is None else str(data["reason"]),
                    success=bool(data.get("success", True)),
                    token_usage=_parse_token_usage(data.get("token_usage")),
                )

        if self._has_legacy_table:
            return self._read_legacy_v2(
                metric_name=metric_name,
                metric_config=metric_config,
                judge_model_id=judge_model_id,
                input_text=input_text,
                actual_output=actual_output,
                expected_output=expected_output,
                context=context,
                retrieval_context=retrieval_context,
            )

        return None

    def set(
        self,
        metric_name: str,
        metric_config: str = "",
        judge_model_id: str = "default",
        input_text: str = "",
        actual_output: str = "",
        expected_output: str = "",
        context: Optional[Sequence[str]] = None,
        retrieval_context: Optional[Sequence[str]] = None,
        score: float = 0.0,
        reason: str = "",
        success: bool = True,
        token_usage: Optional[Dict[str, int]] = None,
    ) -> None:
        """Store a judge result after validating that ``score`` is finite."""
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            raise ValueError(f"JudgeCache cannot cache non-finite score: {score!r}.")

        key = self._hash_key(
            metric_name=metric_name,
            metric_config=metric_config,
            judge_model_id=judge_model_id,
            input_text=input_text,
            actual_output=actual_output,
            expected_output=expected_output,
            context=context,
            retrieval_context=retrieval_context,
        )
        payload = {
            "metric_name": metric_name,
            "judge_model": judge_model_id,
            "score": float(score),
            "reason": "" if reason is None else str(reason),
            "success": bool(success),
            "token_usage": _parse_token_usage(token_usage),
        }
        self._store.set_json(key, payload)

    def close(self) -> None:
        """Close the underlying SQLite connection if open."""
        self._store.close()

    def __enter__(self) -> JudgeCache:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
