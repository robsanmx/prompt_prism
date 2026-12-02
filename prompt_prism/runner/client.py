"""
LLM client adapters (MockLLM, LiteLLMClient) and core LLMClient re-exports.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Union

from ..core.llm import CallableLLM, LLMClient, LLMResponse


class MockLLM(LLMClient):
    """Deterministic mock LLM client for offline testing and validation.

    Returns ``default_response`` or delegates to ``response_generator(prompt, kwargs)``
    after an optional ``latency_ms`` delay.
    """

    def __init__(
        self,
        default_response: str = "Mock response",
        factor_effects: Optional[Dict[str, float]] = None,
        base_quality: float = 0.5,
        noise_std: float = 0.05,
        latency_ms: float = 10.0,
        response_generator: Optional[
            Callable[[Union[str, List[Dict[str, str]]], Dict[str, Any]], str]
        ] = None,
        model_id: Optional[str] = None,
    ):
        self.default_response = default_response
        self.factor_effects = factor_effects or {}
        self.base_quality = base_quality
        self.noise_std = noise_std
        self.latency_ms = latency_ms
        self.response_generator = response_generator
        self.model_id = model_id

    def generate(
        self, prompt: Union[str, List[Dict[str, str]]], **kwargs: Any
    ) -> LLMResponse:
        time.sleep(self.latency_ms / 1000.0)

        if self.response_generator:
            content = self.response_generator(prompt, kwargs)
        else:
            content = self.default_response

        return LLMResponse(
            content=content,
            raw={"simulated": True},
            latency_ms=self.latency_ms,
            token_usage={
                "prompt_tokens": 50,
                "completion_tokens": 20,
                "total_tokens": 70,
            },
        )


class LiteLLMClient(LLMClient):
    """LLMClient backed by LiteLLM (``prompt-prism[cloud]`` optional extra)."""

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = 60.0,
        extra_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("LiteLLMClient requires a non-empty model string.")
        if timeout is not None:
            timeout_val = float(timeout)
            if not math.isfinite(timeout_val) or timeout_val <= 0.0:
                raise ValueError(
                    f"LiteLLMClient timeout must be a finite positive number, got {timeout!r}."
                )
        else:
            timeout_val = None
        try:
            import litellm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Using --model requires the optional 'cloud' dependency (litellm). "
                "Install it with: pip install 'prompt-prism[cloud]' "
                "(or pass --client module:callable instead)."
            ) from exc

        self._litellm = litellm
        self.model_id = model.strip()
        self.temperature = float(temperature)
        self.max_tokens = max_tokens
        self.timeout: Optional[float] = timeout_val
        self.extra_kwargs = dict(extra_kwargs or {})

    def generate(
        self, prompt: Union[str, List[Dict[str, str]]], **kwargs: Any
    ) -> LLMResponse:
        start_t = time.perf_counter()
        messages: List[Dict[str, str]] = (
            prompt
            if isinstance(prompt, list)
            else [{"role": "user", "content": str(prompt)}]
        )
        call_kwargs: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.timeout is not None:
            call_kwargs["timeout"] = self.timeout
        if self.max_tokens is not None:
            call_kwargs["max_tokens"] = self.max_tokens
        call_kwargs.update(self.extra_kwargs)
        call_kwargs.update(kwargs)

        try:
            resp = self._litellm.completion(**call_kwargs)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            content = self._extract_content(resp)
            usage = self._extract_usage(resp)
            return LLMResponse(
                content=content,
                raw=resp,
                latency_ms=elapsed_ms,
                token_usage=usage,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            return LLMResponse(
                content="",
                raw=None,
                latency_ms=elapsed_ms,
                error=str(exc),
            )

    @staticmethod
    def _extract_content(resp: Any) -> str:
        choices = (
            resp.get("choices")
            if isinstance(resp, dict)
            else getattr(resp, "choices", None)
        )
        if not choices:
            return ""
        first = choices[0]
        msg = (
            first.get("message")
            if isinstance(first, dict)
            else getattr(first, "message", None)
        )
        if msg is None:
            return ""
        text = (
            msg.get("content")
            if isinstance(msg, dict)
            else getattr(msg, "content", None)
        )
        return "" if text is None else str(text)

    @staticmethod
    def _extract_usage(resp: Any) -> Dict[str, int]:
        usage = (
            resp.get("usage")
            if isinstance(resp, dict)
            else getattr(resp, "usage", None)
        )
        if usage is None:
            return {}
        out: Dict[str, int] = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = (
                usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
            )
            if isinstance(val, int) and not isinstance(val, bool):
                out[key] = val
        return out


__all__ = [
    "LLMResponse",
    "LLMClient",
    "CallableLLM",
    "MockLLM",
    "LiteLLMClient",
]
