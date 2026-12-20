"""Core LLM client protocol, response model, and callable adapter."""

from __future__ import annotations

import inspect
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union

from pydantic import BaseModel, Field, field_validator

from .retry import (
    DEFAULT_NON_RETRYABLE_EXCEPTIONS,
    PERMANENT_HTTP_STATUS_CODES,
    _extract_retry_after,
    _extract_status_code,
)


class LLMResponse(BaseModel):
    """Structured response from an LLM call.

    Backward-compatible with string-only callers while exposing structured
    agent fields:
      - ``tool_calls``: normalized list of tool-call dicts with ``id``, ``name``,
        ``arguments`` (parsed ``dict`` when valid JSON object, else raw ``str``),
        and optional ``raw_arguments``.
      - ``token_usage``: integer token counts (e.g. ``prompt_tokens``,
        ``completion_tokens``, ``total_tokens``, ``cache_read_tokens``,
        ``cache_creation_tokens``).
      - ``returned_model_version``: provider-reported model version string,
        automatically synchronized with ``metadata["returned_model_version"]``
        when non-empty (and never polluting ``metadata`` when absent).
    """

    content: str = ""
    raw: Any = None
    latency_ms: float = 0.0
    token_usage: Dict[str, int] = Field(default_factory=dict)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    returned_model_version: Optional[str] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("content", mode="before")
    @classmethod
    def _coerce_none_content(cls, value: Any) -> Any:
        if value is None:
            return ""
        return value

    def model_post_init(self, __context: Any) -> None:
        if self.returned_model_version is not None:
            cleaned = str(self.returned_model_version).strip()
            self.returned_model_version = cleaned or None
            if self.returned_model_version is not None:
                self.metadata["returned_model_version"] = self.returned_model_version
        elif "returned_model_version" in self.metadata:
            raw_ver = self.metadata.get("returned_model_version")
            if raw_ver is not None:
                cleaned = str(raw_ver).strip()
                if cleaned:
                    self.returned_model_version = cleaned
                    self.metadata["returned_model_version"] = cleaned

    @property
    def has_tool_calls(self) -> bool:
        """Return True if the response contains one or more tool calls."""
        return bool(self.tool_calls)


class LLMClient:
    """Abstract base class for synchronous LLM clients."""

    model_id: Optional[str] = None

    def generate(
        self, prompt: Union[str, List[Dict[str, Any]]], **kwargs: Any
    ) -> LLMResponse:
        """Synchronously generate a response for the given prompt."""
        raise NotImplementedError("Subclasses of LLMClient must implement generate().")


class CallableLLM(LLMClient):
    """Wraps a Python callable ``fn(prompt, ...) -> str | LLMResponse | Any`` as an LLMClient.

    Inspects ``fn``'s signature once at initialization so accepted keyword arguments
    are forwarded cleanly and an internal ``TypeError`` raised inside ``fn`` never
    triggers a duplicate invocation.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        model_id: Optional[str] = None,
        reraise: Tuple[Type[BaseException], ...] = (PermissionError, ImportError),
    ):
        self.fn = fn
        self.model_id = (
            model_id if model_id is not None else getattr(fn, "model_id", None)
        )
        self._reraise: Tuple[Type[BaseException], ...] = tuple(reraise)
        self._accepts_var_kwargs: bool = False
        self._accepted_kwargs: frozenset[str] = frozenset()
        try:
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            accepted: set[str] = set()
            for idx, param in enumerate(params):
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    self._accepts_var_kwargs = True
                elif param.kind == inspect.Parameter.KEYWORD_ONLY:
                    accepted.add(param.name)
                elif param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD and idx > 0:
                    accepted.add(param.name)
            self._accepted_kwargs = frozenset(accepted)
        except (TypeError, ValueError):
            self._accepts_var_kwargs = False
            self._accepted_kwargs = frozenset()

    def generate(
        self, prompt: Union[str, List[Dict[str, Any]]], **kwargs: Any
    ) -> LLMResponse:
        start_t = time.perf_counter()
        try:
            if self._accepts_var_kwargs:
                call_kwargs = kwargs
            elif kwargs and self._accepted_kwargs:
                call_kwargs = {
                    k: v for k, v in kwargs.items() if k in self._accepted_kwargs
                }
            else:
                call_kwargs = {}

            res = self.fn(prompt, **call_kwargs) if call_kwargs else self.fn(prompt)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0

            if isinstance(res, LLMResponse):
                if res.latency_ms == 0.0:
                    res.latency_ms = elapsed_ms
                return res

            if res is None:
                content = ""
            elif isinstance(res, str):
                content = res
            else:
                content = str(res)

            est_tokens = max(1, len(content) // 4) if content else 0
            return LLMResponse(
                content=content,
                raw=res,
                latency_ms=elapsed_ms,
                token_usage={"estimated_tokens": est_tokens},
            )
        except BaseException as e:
            if isinstance(e, (KeyboardInterrupt, SystemExit)) or (
                self._reraise and isinstance(e, self._reraise)
            ):
                raise
            if not isinstance(e, Exception):
                raise
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            status_code = _extract_status_code(e)
            retry_after = _extract_retry_after(e)
            is_permanent = isinstance(e, DEFAULT_NON_RETRYABLE_EXCEPTIONS) or (
                status_code in PERMANENT_HTTP_STATUS_CODES
            )
            err_meta: Dict[str, Any] = {
                "exception_type": type(e).__qualname__,
                "retryable": not is_permanent,
            }
            if status_code is not None:
                err_meta["status_code"] = status_code
            if retry_after is not None:
                err_meta["retry_after"] = retry_after
            return LLMResponse(
                content="",
                raw=None,
                latency_ms=elapsed_ms,
                error=str(e),
                metadata=err_meta,
            )


__all__ = [
    "LLMResponse",
    "LLMClient",
    "CallableLLM",
]
