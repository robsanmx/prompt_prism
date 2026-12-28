"""
LLM client adapters (MockLLM, LiteLLMClient) and core LLMClient re-exports.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Union

from ..core.llm import CallableLLM, LLMClient, LLMResponse
from ..core.retry import (
    DEFAULT_NON_RETRYABLE_EXCEPTIONS,
    PERMANENT_HTTP_STATUS_CODES,
    _extract_retry_after,
    _extract_status_code,
)

# Official Google Gemini placeholder signature (base64("skip_thought_signature_validator"))
# required when replaying synthetic or cross-provider assistant tool_calls history on Gemini 3.x.
_GEMINI_SKIP_THOUGHT_SIGNATURE = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="
_THOUGHT_SIG_ID_SEPARATOR = "__thought__"

PromptCacheMode = Literal["off", "auto", "anthropic"]
VALID_PROMPT_CACHE_MODES: tuple[str, ...] = ("off", "auto", "anthropic")
_ANTHROPIC_CACHE_CONTROL: Dict[str, str] = {"type": "ephemeral"}


def _is_anthropic_model(model_id: str) -> bool:
    """Return True when ``model_id`` targets an Anthropic Claude model."""
    norm = model_id.strip().lower()
    return norm.startswith(("anthropic/", "claude-"))


def is_anthropic_prompt_cache_active(
    model_id: str, prompt_cache: PromptCacheMode
) -> bool:
    """Return True when Anthropic ephemeral prompt caching should be injected."""
    if prompt_cache == "anthropic":
        return True
    if prompt_cache == "auto":
        return _is_anthropic_model(model_id)
    return False


def _prepare_anthropic_cached_messages(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Attach Anthropic ephemeral ``cache_control`` to the last static ``system`` block.

    Returns ``messages`` unchanged when no patchable ``role="system"`` message exists,
    and deep-copies before modifying so caller message lists/dicts are never mutated.
    """
    target_idx: Optional[int] = None
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "system":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content:
            target_idx = idx
        elif isinstance(content, list) and any(isinstance(b, dict) for b in content):
            target_idx = idx
    if target_idx is None:
        return messages

    patched = copy.deepcopy(messages)
    sys_msg = patched[target_idx]
    content = sys_msg.get("content")
    if isinstance(content, str):
        sys_msg["content"] = [
            {
                "type": "text",
                "text": content,
                "cache_control": dict(_ANTHROPIC_CACHE_CONTROL),
            }
        ]
    elif isinstance(content, list):
        block_idx: Optional[int] = None
        for idx, block in enumerate(content):
            if isinstance(block, dict):
                if block.get("type") == "text" or block_idx is None:
                    block_idx = idx
        if block_idx is not None and "cache_control" not in content[block_idx]:
            content[block_idx]["cache_control"] = dict(_ANTHROPIC_CACHE_CONTROL)
    return patched


def _prepare_anthropic_cached_tools(
    tools: Optional[List[Dict[str, Any]]],
) -> Optional[List[Dict[str, Any]]]:
    """Attach Anthropic ephemeral ``cache_control`` onto the last ``tools[]`` entry without mutating caller dicts."""
    if not tools:
        return tools
    patched = copy.deepcopy(tools)
    last_tool = patched[-1]
    if isinstance(last_tool, dict):
        fn = last_tool.get("function")
        has_fn_cc = isinstance(fn, dict) and "cache_control" in fn
        if "cache_control" not in last_tool and not has_fn_cc:
            last_tool["cache_control"] = dict(_ANTHROPIC_CACHE_CONTROL)
    return patched


def _anthropic_prefix_key(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[Sequence[Dict[str, Any]]],
) -> str:
    """Compute a stable short key for the static ``(system, tools)`` prefix."""
    sys_parts = [
        m.get("content")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "system"
    ]
    blob = json.dumps(
        {"sys": sys_parts, "tools": tools or []},
        sort_keys=True,
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _is_gemini_model(model_id: str) -> bool:
    """Return True when ``model_id`` targets a Google Gemini model."""
    norm = model_id.strip().lower()
    if norm.startswith(("gemini/", "vertex_ai/gemini", "google/gemini", "gemini-")):
        return True
    return False


def _tool_call_has_thought_signature(tc: Dict[str, Any]) -> bool:
    """Return True if an OpenAI-format assistant tool call already carries a Gemini thought signature."""
    psf = tc.get("provider_specific_fields")
    if isinstance(psf, dict) and psf.get("thought_signature"):
        return True
    fn = tc.get("function")
    if isinstance(fn, dict):
        fn_psf = fn.get("provider_specific_fields")
        if isinstance(fn_psf, dict) and fn_psf.get("thought_signature"):
            return True
    tc_id = tc.get("id")
    if isinstance(tc_id, str) and _THOUGHT_SIG_ID_SEPARATOR in tc_id:
        return True
    return False


def _prepare_gemini_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach Gemini's dummy thought_signature to unsigned historical assistant tool_calls.

    Returns ``messages`` unchanged when no tool call requires patching, and deep-copies
    before modifying so caller message lists and cache keys are never mutated.
    """
    needs_patch = False
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if isinstance(tc, dict) and not _tool_call_has_thought_signature(tc):
                    needs_patch = True
                    break
        if needs_patch:
            break
    if not needs_patch:
        return messages

    patched = copy.deepcopy(messages)
    for msg in patched:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if isinstance(tc, dict) and not _tool_call_has_thought_signature(tc):
                    existing = tc.get("provider_specific_fields")
                    psf = dict(existing) if isinstance(existing, dict) else {}
                    psf["thought_signature"] = _GEMINI_SKIP_THOUGHT_SIGNATURE
                    tc["provider_specific_fields"] = psf
    return patched


def _is_unsupported_params_error(exc: Exception, litellm_mod: Any) -> bool:
    """Return True if ``exc`` is LiteLLM's ``UnsupportedParamsError``."""
    err_cls = getattr(litellm_mod, "UnsupportedParamsError", None)
    if isinstance(err_cls, type) and issubclass(err_cls, BaseException):
        if isinstance(exc, err_cls):
            return True
    return type(exc).__name__ == "UnsupportedParamsError"


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read a key from a dict or an attribute from an object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_non_bool_int(val: Any) -> Optional[int]:
    """Return ``val`` if it is a plain non-bool ``int``, else ``None``."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _normalize_tool_call(
    raw_id: Any,
    raw_name: Any,
    raw_args: Any,
) -> Dict[str, Any]:
    """Normalize a provider tool call into ``{id, name, arguments, raw_arguments}``.

    ``arguments`` is a parsed ``dict`` when valid JSON object (or already a ``dict``),
    or falls back to the raw string if unparseable or non-object JSON.
    """
    call_id = "" if raw_id is None else str(raw_id)
    name = "" if raw_name is None else str(raw_name)

    parsed_args: Union[Dict[str, Any], str]
    raw_args_str: str

    if isinstance(raw_args, dict):
        parsed_args = copy.deepcopy(raw_args)
        try:
            raw_args_str = json.dumps(raw_args, sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError):
            raw_args_str = str(raw_args)
    elif raw_args is None:
        parsed_args = {}
        raw_args_str = ""
    elif isinstance(raw_args, str):
        raw_args_str = raw_args
        if not raw_args.strip():
            parsed_args = {}
        else:
            try:
                loaded = json.loads(raw_args)
                parsed_args = loaded if isinstance(loaded, dict) else raw_args
            except (json.JSONDecodeError, TypeError, ValueError):
                parsed_args = raw_args
    else:
        raw_args_str = str(raw_args)
        parsed_args = raw_args_str

    return {
        "id": call_id,
        "name": name,
        "arguments": parsed_args,
        "raw_arguments": raw_args_str,
    }


class MockLLM(LLMClient):
    """Deterministic mock LLM client for offline testing and validation.

    Returns ``default_response`` or delegates to ``response_generator(prompt, kwargs)``
    after an optional ``latency_ms`` delay.
    """

    def __init__(
        self,
        default_response: str = "Mock response",
        latency_ms: float = 10.0,
        response_generator: Optional[
            Callable[
                [Union[str, List[Dict[str, Any]]], Dict[str, Any]],
                Union[str, LLMResponse],
            ]
        ] = None,
        model_id: Optional[str] = None,
    ):
        self.default_response = default_response
        self.latency_ms = latency_ms
        self.response_generator = response_generator
        self.model_id = model_id

    def generate(
        self, prompt: Union[str, List[Dict[str, Any]]], **kwargs: Any
    ) -> LLMResponse:
        time.sleep(self.latency_ms / 1000.0)

        if self.response_generator:
            generated = self.response_generator(prompt, kwargs)
            if isinstance(generated, LLMResponse):
                if generated.latency_ms == 0.0:
                    generated.latency_ms = self.latency_ms
                return generated
            content = "" if generated is None else str(generated)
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
        temperature: Optional[float] = 0.0,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = 60.0,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        prompt_cache: PromptCacheMode = "off",
        extra_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("LiteLLMClient requires a non-empty model string.")
        if (
            not isinstance(prompt_cache, str)
            or prompt_cache not in VALID_PROMPT_CACHE_MODES
        ):
            raise ValueError(
                f"LiteLLMClient prompt_cache must be one of {VALID_PROMPT_CACHE_MODES}, "
                f"got {prompt_cache!r}."
            )
        if timeout is not None:
            timeout_val = float(timeout)
            if not math.isfinite(timeout_val) or timeout_val <= 0.0:
                raise ValueError(
                    f"LiteLLMClient timeout must be a finite positive number, got {timeout!r}."
                )
        else:
            timeout_val = None
        try:
            import litellm
        except ImportError as exc:
            raise ImportError(
                "Using --model requires the optional 'cloud' dependency (litellm). "
                "Install it with: pip install 'prompt-prism[cloud]' "
                "(or pass --client module:callable instead)."
            ) from exc

        self._litellm = litellm
        self.model_id = model.strip()
        self.temperature: Optional[float] = (
            None if temperature is None else float(temperature)
        )
        self.max_tokens = max_tokens
        self.timeout: Optional[float] = timeout_val
        self.tools: Optional[List[Dict[str, Any]]] = (
            copy.deepcopy(list(tools)) if tools is not None else None
        )
        self.tool_choice: Optional[Any] = (
            copy.deepcopy(tool_choice) if tool_choice is not None else None
        )
        self.prompt_cache: PromptCacheMode = prompt_cache
        self.extra_kwargs = dict(extra_kwargs or {})
        self._prefix_locks_guard = threading.Lock()
        self._prefix_locks: Dict[str, threading.Lock] = {}
        self._warmed_prefixes: set[str] = set()

    def _get_prefix_lock(self, key: str) -> threading.Lock:
        with self._prefix_locks_guard:
            lock = self._prefix_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._prefix_locks[key] = lock
            return lock

    def generate(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        *,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        messages: List[Dict[str, Any]] = (
            prompt
            if isinstance(prompt, list)
            else [{"role": "user", "content": str(prompt)}]
        )
        if self.model_id and _is_gemini_model(self.model_id):
            messages = _prepare_gemini_messages(messages)

        eff_tools = (
            copy.deepcopy(list(tools))
            if tools is not None
            else (copy.deepcopy(self.tools) if self.tools is not None else None)
        )
        use_anthropic_cache = bool(
            self.model_id
            and is_anthropic_prompt_cache_active(self.model_id, self.prompt_cache)
        )
        prefix_key: Optional[str] = None
        if use_anthropic_cache:
            messages = _prepare_anthropic_cached_messages(messages)
            eff_tools = _prepare_anthropic_cached_tools(eff_tools)
            prefix_key = _anthropic_prefix_key(messages, eff_tools)

        call_kwargs: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
        }
        if self.temperature is not None:
            call_kwargs["temperature"] = self.temperature
        if self.timeout is not None:
            call_kwargs["timeout"] = self.timeout
        if self.max_tokens is not None:
            call_kwargs["max_tokens"] = self.max_tokens
        call_kwargs.update(self.extra_kwargs)

        if eff_tools is not None:
            call_kwargs["tools"] = eff_tools

        eff_tool_choice = (
            copy.deepcopy(tool_choice)
            if tool_choice is not None
            else (
                copy.deepcopy(self.tool_choice)
                if self.tool_choice is not None
                else None
            )
        )
        if eff_tool_choice is not None:
            call_kwargs["tool_choice"] = eff_tool_choice

        call_kwargs.update(kwargs)
        if "temperature" in call_kwargs and call_kwargs["temperature"] is None:
            call_kwargs.pop("temperature")

        # Serialize only the FIRST call for each unique Anthropic cached prefix so
        # concurrent workers hit the warm ephemeral cache instead of racing creation.
        if prefix_key is not None and prefix_key not in self._warmed_prefixes:
            plock = self._get_prefix_lock(prefix_key)
            with plock:
                if prefix_key not in self._warmed_prefixes:
                    resp_obj = self._execute_completion(call_kwargs)
                    if not resp_obj.error:
                        self._warmed_prefixes.add(prefix_key)
                    return resp_obj

        return self._execute_completion(call_kwargs)

    def _execute_completion(self, call_kwargs: Dict[str, Any]) -> LLMResponse:
        start_t = time.perf_counter()
        try:
            try:
                resp = self._litellm.completion(**call_kwargs)
            except Exception as first_exc:
                if _is_unsupported_params_error(
                    first_exc, self._litellm
                ) and not call_kwargs.get("drop_params"):
                    retry_kwargs = dict(call_kwargs)
                    retry_kwargs["drop_params"] = True
                    resp = self._litellm.completion(**retry_kwargs)
                else:
                    raise
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            content = self._extract_content(resp)
            usage = self._extract_usage(resp)
            tool_calls = self._extract_tool_calls(resp)
            returned_model_version = self._extract_model_version(resp)
            metadata: Dict[str, Any] = {}
            finish_reason = self._extract_finish_reason(resp)
            if finish_reason is not None:
                metadata["finish_reason"] = finish_reason
            return LLMResponse(
                content=content,
                raw=resp,
                latency_ms=elapsed_ms,
                token_usage=usage,
                tool_calls=tool_calls,
                returned_model_version=returned_model_version,
                metadata=metadata,
            )
        except (KeyboardInterrupt, SystemExit, PermissionError, ImportError):
            raise
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            status_code = _extract_status_code(exc)
            retry_after = _extract_retry_after(exc)
            is_permanent = isinstance(exc, DEFAULT_NON_RETRYABLE_EXCEPTIONS) or (
                status_code in PERMANENT_HTTP_STATUS_CODES
            )
            err_meta: Dict[str, Any] = {
                "exception_type": type(exc).__qualname__,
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
                error=str(exc),
                metadata=err_meta,
            )

    @staticmethod
    def _extract_content(resp: Any) -> str:
        choices = _get_field(resp, "choices")
        if choices:
            first = choices[0]
            msg = _get_field(first, "message")
            if msg is None:
                return ""
            text = _get_field(msg, "content")
            if text is None:
                return ""
            if isinstance(text, list):
                parts: List[str] = []
                for block in text:
                    if isinstance(block, str):
                        parts.append(block)
                    elif isinstance(block, dict):
                        btype = block.get("type")
                        if btype == "text" or (btype is None and "text" in block):
                            parts.append(str(block.get("text", "")))
                return "".join(parts)
            return str(text)

        # Fallback: native Anthropic content blocks list (when choices is absent)
        top_content = _get_field(resp, "content")
        if isinstance(top_content, list):
            parts = []
            for block in top_content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif (
                    not isinstance(block, dict) and _get_field(block, "type") == "text"
                ):
                    parts.append(str(_get_field(block, "text", "")))
            return "".join(parts)
        return ""

    @staticmethod
    def _extract_tool_calls(resp: Any) -> List[Dict[str, Any]]:
        """Extract and normalize tool calls across OpenAI, Anthropic, and Gemini LiteLLM shapes."""
        out: List[Dict[str, Any]] = []
        choices = _get_field(resp, "choices")
        if choices:
            first = choices[0]
            msg = _get_field(first, "message")
            if msg is not None:
                raw_tool_calls = _get_field(msg, "tool_calls")
                if raw_tool_calls:
                    for tc in raw_tool_calls:
                        fn = _get_field(tc, "function")
                        if fn is not None:
                            out.append(
                                _normalize_tool_call(
                                    _get_field(tc, "id"),
                                    _get_field(fn, "name"),
                                    _get_field(fn, "arguments"),
                                )
                            )
                        else:
                            raw_args = _get_field(tc, "arguments")
                            if raw_args is None:
                                raw_args = _get_field(tc, "input")
                            out.append(
                                _normalize_tool_call(
                                    _get_field(tc, "id"),
                                    _get_field(tc, "name"),
                                    raw_args,
                                )
                            )
                    return out

                # Legacy single function_call field
                fn_call = _get_field(msg, "function_call")
                if fn_call is not None:
                    out.append(
                        _normalize_tool_call(
                            _get_field(fn_call, "id"),
                            _get_field(fn_call, "name"),
                            _get_field(fn_call, "arguments"),
                        )
                    )
                    return out

                # Anthropic-style tool_use blocks embedded inside message.content list
                msg_content = _get_field(msg, "content")
                if isinstance(msg_content, list):
                    for block in msg_content:
                        if _get_field(block, "type") == "tool_use":
                            out.append(
                                _normalize_tool_call(
                                    _get_field(block, "id"),
                                    _get_field(block, "name"),
                                    _get_field(block, "input"),
                                )
                            )
                    if out:
                        return out

        # Native Anthropic top-level content list with tool_use blocks
        top_content = _get_field(resp, "content")
        if isinstance(top_content, list):
            for block in top_content:
                if _get_field(block, "type") == "tool_use":
                    out.append(
                        _normalize_tool_call(
                            _get_field(block, "id"),
                            _get_field(block, "name"),
                            _get_field(block, "input"),
                        )
                    )
            if out:
                return out

        # Native Gemini candidates[].content.parts[] function_call / functionCall fallback
        candidates = _get_field(resp, "candidates")
        if candidates:
            cand_content = _get_field(candidates[0], "content")
            parts = _get_field(cand_content, "parts")
            if parts:
                for part in parts:
                    fc = _get_field(part, "function_call") or _get_field(
                        part, "functionCall"
                    )
                    if fc is not None:
                        out.append(
                            _normalize_tool_call(
                                _get_field(fc, "id"),
                                _get_field(fc, "name"),
                                _get_field(fc, "args"),
                            )
                        )
        return out

    @staticmethod
    def _extract_finish_reason(resp: Any) -> Optional[str]:
        choices = _get_field(resp, "choices")
        if choices:
            fr = _get_field(choices[0], "finish_reason")
            if fr is not None and str(fr).strip():
                return str(fr).strip()
        stop_reason = _get_field(resp, "stop_reason")
        if stop_reason is not None and str(stop_reason).strip():
            return str(stop_reason).strip()
        return None

    @staticmethod
    def _extract_model_version(resp: Any) -> Optional[str]:
        """Extract provider-reported model version across OpenAI, Anthropic, and Gemini shapes."""
        # Prefer explicit modelVersion / model_version (Gemini API returns this alongside alias model)
        for key in ("model_version", "modelVersion"):
            val = _get_field(resp, key)
            if isinstance(val, str) and val.strip():
                return val.strip()

        # Check LiteLLM provider_specific_fields / _hidden_params for provider-returned model version
        provider_fields = _get_field(resp, "provider_specific_fields")
        if provider_fields is not None:
            for key in ("modelVersion", "model_version", "model"):
                val = _get_field(provider_fields, key)
                if isinstance(val, str) and val.strip():
                    return val.strip()

        hidden = _get_field(resp, "_hidden_params")
        if hidden is not None:
            for key in ("model_version", "modelVersion", "response_model"):
                val = _get_field(hidden, key)
                if isinstance(val, str) and val.strip():
                    return val.strip()

        # Standard OpenAI / Anthropic / LiteLLM resp.model field
        model_val = _get_field(resp, "model")
        if isinstance(model_val, str) and model_val.strip():
            return model_val.strip()

        return None

    @staticmethod
    def _extract_usage(resp: Any) -> Dict[str, int]:
        """Extract token usage including Anthropic/Gemini/OpenAI cache token counts."""
        usage = _get_field(resp, "usage")
        if usage is None:
            # Native Gemini usage_metadata / usageMetadata fallback
            usage_meta = _get_field(resp, "usage_metadata") or _get_field(
                resp, "usageMetadata"
            )
            if usage_meta is None:
                return {}
            out_meta: Dict[str, int] = {}
            for dst, keys in (
                ("prompt_tokens", ("prompt_token_count", "promptTokenCount")),
                (
                    "completion_tokens",
                    ("candidates_token_count", "candidatesTokenCount"),
                ),
                ("total_tokens", ("total_token_count", "totalTokenCount")),
                (
                    "cache_read_tokens",
                    ("cached_content_token_count", "cachedContentTokenCount"),
                ),
            ):
                for src in keys:
                    v = _as_non_bool_int(_get_field(usage_meta, src))
                    if v is not None:
                        out_meta[dst] = v
                        break
            return out_meta

        out: Dict[str, int] = {}
        # Core token counts (with Anthropic native input_tokens/output_tokens fallbacks)
        core_token_fields: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("prompt_tokens", ("prompt_tokens", "input_tokens")),
            ("completion_tokens", ("completion_tokens", "output_tokens")),
            ("total_tokens", ("total_tokens",)),
        )
        for dst, core_keys in core_token_fields:
            for src in core_keys:
                v = _as_non_bool_int(_get_field(usage, src))
                if v is not None:
                    out[dst] = v
                    break

        prompt_details = _get_field(usage, "prompt_tokens_details")

        # Cache read tokens: direct normalized key -> Anthropic via LiteLLM -> OpenAI/Gemini prompt_tokens_details -> Gemini native
        cache_read: Optional[int] = None
        for src in (
            "cache_read_tokens",
            "cache_read_input_tokens",
            "cached_content_token_count",
            "cachedContentTokenCount",
        ):
            cache_read = _as_non_bool_int(_get_field(usage, src))
            if cache_read is not None:
                break
        if cache_read is None and prompt_details is not None:
            for src in ("cached_tokens", "cache_read_tokens"):
                cache_read = _as_non_bool_int(_get_field(prompt_details, src))
                if cache_read is not None:
                    break
        if cache_read is not None:
            out["cache_read_tokens"] = cache_read

        # Cache creation tokens (Anthropic via LiteLLM)
        cache_create: Optional[int] = None
        for src in ("cache_creation_tokens", "cache_creation_input_tokens"):
            cache_create = _as_non_bool_int(_get_field(usage, src))
            if cache_create is not None:
                break
        if cache_create is None and prompt_details is not None:
            for src in ("cache_creation_tokens", "cache_creation_input_tokens"):
                cache_create = _as_non_bool_int(_get_field(prompt_details, src))
                if cache_create is not None:
                    break
        if cache_create is not None:
            out["cache_creation_tokens"] = cache_create

        return out


__all__ = [
    "LLMResponse",
    "LLMClient",
    "CallableLLM",
    "MockLLM",
    "LiteLLMClient",
    "PromptCacheMode",
    "VALID_PROMPT_CACHE_MODES",
    "is_anthropic_prompt_cache_active",
]
