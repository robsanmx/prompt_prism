"""Offline 3-provider payload contract tests (OpenAI, Anthropic, Gemini),
``LiteLLMClient``, ``ResponseCache``, ``agent/runner.py`` pricing,
and ``scripts/release_check.py`` integrity tests.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
import types
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from prompt_prism.agent.runner import (
    DEFAULT_MODEL_PRICING_PER_1M,
    FALLBACK_PRICING_PER_1M,
    _resolve_pricing,
)
from prompt_prism.core.llm import LLMResponse
from prompt_prism.runner.cache import ResponseCache
from prompt_prism.runner.client import (
    _GEMINI_SKIP_THOUGHT_SIGNATURE,
    LiteLLMClient,
    MockLLM,
    _is_gemini_model,
    _normalize_tool_call,
    _prepare_gemini_messages,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _install_fake_litellm(
    monkeypatch: pytest.MonkeyPatch,
    completion_fn: Any,
    *,
    unsupported_cls: type[Exception] | None = None,
) -> types.ModuleType:
    fake_mod = types.ModuleType("litellm")
    fake_mod.completion = completion_fn  # type: ignore[attr-defined]
    if unsupported_cls is not None:
        fake_mod.UnsupportedParamsError = unsupported_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_mod)
    return fake_mod


def _load_script_module(rel_path: str, mod_name: str) -> types.ModuleType:
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. OpenAI, Anthropic, and Gemini wire-format contracts for LiteLLMClient
# ---------------------------------------------------------------------------


def test_openai_tool_calls_legacy_function_call_and_usage_contracts(monkeypatch):
    """Exercise OpenAI choices[0].message.tool_calls, legacy function_call, and cached_tokens."""
    seen_calls: List[Dict[str, Any]] = []

    openai_tool_payload: Dict[str, Any] = {
        "id": "chatcmpl-openai-1",
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_oa_1",
                            "type": "function",
                            "function": {
                                "name": "describe_table",
                                "arguments": '{"table": "analytics.orders", "limit": 10}',
                            },
                        },
                        {
                            "id": "call_oa_2",
                            "type": "function",
                            "function": {
                                "name": "list_columns",
                                "arguments": '{"schema": "analytics"}',
                            },
                        },
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 420,
            "completion_tokens": 38,
            "total_tokens": 458,
            "prompt_tokens_details": {"cached_tokens": 256},
        },
    }

    def _completion(**kwargs: Any) -> Dict[str, Any]:
        seen_calls.append(dict(kwargs))
        return openai_tool_payload

    _install_fake_litellm(monkeypatch, _completion)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "describe_table",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    client = LiteLLMClient(
        "openai/gpt-4o-mini",
        temperature=0.0,
        max_tokens=256,
        timeout=30.0,
        tools=tools,
        tool_choice="auto",
        extra_kwargs={"seed": 42},
    )
    resp = client.generate("Inspect analytics.orders")

    assert resp.error is None
    assert resp.content == ""
    assert resp.returned_model_version == "gpt-4o-mini-2024-07-18"
    assert resp.metadata["finish_reason"] == "tool_calls"
    assert resp.token_usage == {
        "prompt_tokens": 420,
        "completion_tokens": 38,
        "total_tokens": 458,
        "cache_read_tokens": 256,
    }
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0]["id"] == "call_oa_1"
    assert resp.tool_calls[0]["name"] == "describe_table"
    assert resp.tool_calls[0]["arguments"] == {"table": "analytics.orders", "limit": 10}
    assert resp.tool_calls[1]["name"] == "list_columns"
    assert seen_calls[0]["model"] == "openai/gpt-4o-mini"
    assert seen_calls[0]["seed"] == 42
    assert seen_calls[0]["tool_choice"] == "auto"
    assert seen_calls[0]["tools"] == tools

    # Legacy single function_call field & direct dict tool_calls without nested `function`
    legacy_fn_payload = {
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [
            {
                "finish_reason": "function_call",
                "message": {
                    "role": "assistant",
                    "content": "Calling legacy tool",
                    "function_call": {
                        "id": "legacy_1",
                        "name": "run_sql",
                        "arguments": '{"query": "SELECT 1"}',
                    },
                },
            }
        ],
    }
    assert LiteLLMClient._extract_content(legacy_fn_payload) == "Calling legacy tool"
    legacy_tcs = LiteLLMClient._extract_tool_calls(legacy_fn_payload)
    assert len(legacy_tcs) == 1
    assert legacy_tcs[0]["name"] == "run_sql"
    assert legacy_tcs[0]["arguments"] == {"query": "SELECT 1"}

    # Direct tool_calls shape (no `function` wrapper, `input` fallback)
    flat_tc_payload = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"id": "flat_1", "name": "read_file", "input": {"path": "a.py"}}
                    ],
                }
            }
        ]
    }
    flat_tcs = LiteLLMClient._extract_tool_calls(flat_tc_payload)
    assert flat_tcs == [
        {
            "id": "flat_1",
            "name": "read_file",
            "arguments": {"path": "a.py"},
            "raw_arguments": '{"path": "a.py"}',
        }
    ]


def test_anthropic_top_level_and_message_content_blocks_and_cache_usage(monkeypatch):
    """Exercise Anthropic top-level content:[text, tool_use], message.content lists, and cache usage."""
    # 1. Native Anthropic top-level content list (dict blocks) + stop_reason + cache tokens
    native_anthropic = {
        "id": "msg_01abc",
        "model": "claude-3-5-haiku-20241022",
        "stop_reason": "tool_use",
        "content": [
            {"type": "text", "text": "Checking file first. "},
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "read_text_file",
                "input": {"path": "/workspace/repo/README.md"},
            },
            {"type": "text", "text": "Done."},
        ],
        "usage": {
            "input_tokens": 810,
            "output_tokens": 64,
            "cache_read_input_tokens": 600,
            "cache_creation_input_tokens": 120,
        },
    }
    _install_fake_litellm(monkeypatch, lambda **_kw: native_anthropic)
    client = LiteLLMClient("anthropic/claude-3-5-haiku-latest", temperature=0.0)
    resp = client.generate([{"role": "user", "content": "Read README"}])

    assert resp.error is None
    assert resp.content == "Checking file first. Done."
    assert resp.returned_model_version == "claude-3-5-haiku-20241022"
    assert resp.metadata["finish_reason"] == "tool_use"
    assert resp.token_usage == {
        "prompt_tokens": 810,
        "completion_tokens": 64,
        "cache_read_tokens": 600,
        "cache_creation_tokens": 120,
    }
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0]["id"] == "toolu_01"
    assert resp.tool_calls[0]["name"] == "read_text_file"
    assert resp.tool_calls[0]["arguments"] == {"path": "/workspace/repo/README.md"}

    # 2. Native Anthropic object blocks (attribute access)
    obj_anthropic = types.SimpleNamespace(
        model="claude-3-5-haiku-20241022",
        stop_reason="end_turn",
        content=[
            types.SimpleNamespace(type="text", text="Obj text"),
            types.SimpleNamespace(
                type="tool_use", id="toolu_obj", name="git_status", input={"repo": "."}
            ),
        ],
        usage=types.SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=types.SimpleNamespace(
                cache_read_tokens=50, cache_creation_input_tokens=30
            ),
        ),
    )
    assert LiteLLMClient._extract_content(obj_anthropic) == "Obj text"
    assert LiteLLMClient._extract_tool_calls(obj_anthropic)[0]["name"] == "git_status"
    assert LiteLLMClient._extract_usage(obj_anthropic) == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cache_read_tokens": 50,
        "cache_creation_tokens": 30,
    }

    # 3. LiteLLM-wrapped choices[0].message.content list containing text + tool_use + str blocks
    wrapped_anthropic = {
        "model": "claude-3-5-haiku-20241022",
        "choices": [
            {
                "finish_reason": "tool_use",
                "message": {
                    "role": "assistant",
                    "content": [
                        "Prefix ",
                        {"type": "text", "text": "Middle "},
                        {"text": "Untyped"},
                        {
                            "type": "tool_use",
                            "id": "toolu_wrap_1",
                            "name": "activate_skill",
                            "input": {"skill": "webapp-testing"},
                        },
                    ],
                },
            }
        ],
    }
    assert LiteLLMClient._extract_content(wrapped_anthropic) == "Prefix Middle Untyped"
    wrapped_tcs = LiteLLMClient._extract_tool_calls(wrapped_anthropic)
    assert len(wrapped_tcs) == 1
    assert wrapped_tcs[0]["name"] == "activate_skill"
    assert wrapped_tcs[0]["arguments"] == {"skill": "webapp-testing"}


def test_gemini_tool_calls_cached_tokens_model_version_and_thought_signature(
    monkeypatch,
):
    """Exercise Gemini tool_calls, cached_tokens, pinned model version, and thought_signature patching."""
    captured_kwargs: List[Dict[str, Any]] = []

    gemini_litellm_payload = {
        "model": "gemini/gemini-2.5-flash",
        "modelVersion": "gemini-2.5-flash-001",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_gem_1",
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "arguments": '{"command": "python scripts/with_server.py --help"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 950,
            "completion_tokens": 42,
            "total_tokens": 992,
            "prompt_tokens_details": {"cached_tokens": 700},
        },
    }

    def _completion(**kwargs: Any) -> Dict[str, Any]:
        captured_kwargs.append(kwargs)
        return gemini_litellm_payload

    _install_fake_litellm(monkeypatch, _completion)

    history = [
        {"role": "system", "content": "Follow skill rules."},
        {"role": "user", "content": "Check server helper"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "hist_unsigned",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                },
                {
                    "id": "hist_signed__thought__sig123",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "b.py"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "hist_unsigned", "content": "ok"},
    ]
    client = LiteLLMClient("gemini/gemini-2.5-flash", temperature=None)
    resp = client.generate(
        history, tools=[{"type": "function", "function": {"name": "run_command"}}]
    )

    assert resp.error is None
    assert resp.returned_model_version == "gemini-2.5-flash-001"
    assert resp.token_usage == {
        "prompt_tokens": 950,
        "completion_tokens": 42,
        "total_tokens": 992,
        "cache_read_tokens": 700,
    }
    assert resp.tool_calls[0]["name"] == "run_command"
    assert "temperature" not in captured_kwargs[0]

    # Caller history was NOT mutated; outbound unsigned assistant tool_call got dummy thought_signature
    assert "provider_specific_fields" not in history[2]["tool_calls"][0]
    sent_tcs = captured_kwargs[0]["messages"][2]["tool_calls"]
    assert (
        sent_tcs[0]["provider_specific_fields"]["thought_signature"]
        == _GEMINI_SKIP_THOUGHT_SIGNATURE
    )
    assert "provider_specific_fields" not in sent_tcs[1]

    # Already-signed messages (via top-level or nested function provider_specific_fields) return untouched
    already_signed = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "t1", "provider_specific_fields": {"thought_signature": "sigA"}},
                {
                    "id": "t2",
                    "function": {
                        "name": "f",
                        "provider_specific_fields": {"thought_signature": "sigB"},
                    },
                },
            ],
        }
    ]
    assert _prepare_gemini_messages(already_signed) is already_signed
    assert _is_gemini_model("gemini/gemini-2.5-flash") is True
    assert _is_gemini_model("vertex_ai/gemini-2.5-pro") is True
    assert _is_gemini_model("openai/gpt-4o-mini") is False

    # Native Gemini candidates[].content.parts[] + usageMetadata fallback + provider_specific_fields/_hidden_params version
    native_gemini = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "id": "fc_native",
                                "name": "git_log",
                                "args": {"repo_path": "/repo", "max_count": 5},
                            }
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 512,
            "candidatesTokenCount": 24,
            "totalTokenCount": 536,
            "cachedContentTokenCount": 300,
        },
        "provider_specific_fields": {"modelVersion": "gemini-2.5-flash-pinned"},
    }
    assert LiteLLMClient._extract_tool_calls(native_gemini)[0]["name"] == "git_log"
    assert LiteLLMClient._extract_usage(native_gemini) == {
        "prompt_tokens": 512,
        "completion_tokens": 24,
        "total_tokens": 536,
        "cache_read_tokens": 300,
    }
    assert (
        LiteLLMClient._extract_model_version(native_gemini) == "gemini-2.5-flash-pinned"
    )
    assert (
        LiteLLMClient._extract_model_version(
            {"_hidden_params": {"response_model": "gemini-hidden-v2"}}
        )
        == "gemini-hidden-v2"
    )
    assert LiteLLMClient._extract_model_version({}) is None
    assert LiteLLMClient._extract_usage({}) == {}
    assert LiteLLMClient._extract_content({"choices": [{"message": None}]}) == ""
    assert LiteLLMClient._extract_content({}) == ""
    assert LiteLLMClient._extract_finish_reason({}) is None


def test_litellm_init_validation_unsupported_params_retry_and_normalize_edges(
    monkeypatch,
):
    """Cover LiteLLMClient validation, UnsupportedParamsError retry, MockLLM, and tool arg normalization."""

    class _FakeUnsupportedParamsError(Exception):
        pass

    calls: List[Dict[str, Any]] = []

    def _flaky_params(**kwargs: Any) -> Dict[str, Any]:
        calls.append(dict(kwargs))
        if not kwargs.get("drop_params"):
            raise _FakeUnsupportedParamsError("temperature unsupported")
        return {
            "model": "gpt-4o-mini",
            "choices": [{"finish_reason": "stop", "message": {"content": "recovered"}}],
        }

    _install_fake_litellm(
        monkeypatch, _flaky_params, unsupported_cls=_FakeUnsupportedParamsError
    )

    with pytest.raises(ValueError, match="non-empty model string"):
        LiteLLMClient("   ")
    with pytest.raises(ValueError, match="finite positive"):
        LiteLLMClient("gpt-4o-mini", timeout=-1.0)
    with pytest.raises(ValueError, match="finite positive"):
        LiteLLMClient("gpt-4o-mini", timeout=float("nan"))

    client = LiteLLMClient("gpt-4o-mini", timeout=None)
    resp = client.generate("hello", tool_choice="required", temperature=None)
    assert resp.content == "recovered"
    assert len(calls) == 2
    assert calls[1]["drop_params"] is True
    assert "temperature" not in calls[0]
    assert calls[0]["tool_choice"] == "required"

    # Name-based UnsupportedParamsError fallback + non-unsupported exception error metadata
    class UnsupportedParamsError(Exception):
        pass

    _install_fake_litellm(
        monkeypatch,
        lambda **_kw: (_ for _ in ()).throw(UnsupportedParamsError("already dropped")),
    )
    err_client = LiteLLMClient("gpt-4o-mini")
    err_resp = err_client.generate("hello", drop_params=True)
    assert err_resp.error == "already dropped"
    assert err_resp.metadata["exception_type"].endswith("UnsupportedParamsError")
    assert err_resp.metadata["retryable"] is True

    # Fatal PermissionError propagates without wrapping
    _install_fake_litellm(
        monkeypatch,
        lambda **_kw: (_ for _ in ()).throw(PermissionError("denied")),
    )
    fatal_client = LiteLLMClient("gpt-4o-mini")
    with pytest.raises(PermissionError, match="denied"):
        fatal_client.generate("hello")

    # HTTP 401 error populates status_code & retryable=False
    class _AuthFail(Exception):
        status_code = 401
        retry_after = 2.0

    _install_fake_litellm(
        monkeypatch,
        lambda **_kw: (_ for _ in ()).throw(_AuthFail("invalid key")),
    )
    auth_client = LiteLLMClient("gpt-4o-mini")
    auth_resp = auth_client.generate("hello")
    assert auth_resp.metadata["status_code"] == 401
    assert auth_resp.metadata["retry_after"] == 2.0
    assert auth_resp.metadata["retryable"] is False

    # Missing litellm raises actionable ImportError
    monkeypatch.setitem(sys.modules, "litellm", None)
    with pytest.raises(ImportError, match=r"prompt-prism\[cloud\]"):
        LiteLLMClient("gpt-4o-mini")

    # _normalize_tool_call edge cases (None, whitespace, bad JSON, JSON array, non-str, unserializable dict)
    assert _normalize_tool_call(None, "fn", None)["arguments"] == {}
    assert _normalize_tool_call("1", "fn", "   ")["arguments"] == {}
    assert _normalize_tool_call("2", "fn", "{bad json")["arguments"] == "{bad json"
    assert _normalize_tool_call("3", "fn", "[1, 2]")["arguments"] == "[1, 2]"
    assert _normalize_tool_call("4", "fn", 12345)["arguments"] == "12345"
    unser = _normalize_tool_call("5", "fn", {"bad": object()})
    assert isinstance(unser["raw_arguments"], str)

    # Bool values in token usage are ignored (not treated as ints)
    assert LiteLLMClient._extract_usage(
        {"usage": {"prompt_tokens": True, "completion_tokens": 12}}
    ) == {"completion_tokens": 12}

    # MockLLM paths (default, string generator, None generator, LLMResponse generator)
    m_def = MockLLM(default_response="ok", latency_ms=0.0)
    assert m_def.generate("hi").content == "ok"
    m_str = MockLLM(response_generator=lambda _p, _kw: "gen", latency_ms=0.0)
    assert m_str.generate("hi").content == "gen"
    m_none = MockLLM(response_generator=lambda _p, _kw: None, latency_ms=0.0)
    assert m_none.generate("hi").content == ""
    m_resp = MockLLM(
        response_generator=lambda _p, _kw: LLMResponse(content="direct"), latency_ms=0.0
    )
    assert m_resp.generate("hi").content == "direct"


# ---------------------------------------------------------------------------
# 2. ResponseCache round-trip contracts across 3 providers
# ---------------------------------------------------------------------------


def test_response_cache_roundtrips_three_provider_payloads_and_isolates_tools(tmp_path):
    db_path = tmp_path / "provider_cache.sqlite"
    tools_a = [{"type": "function", "function": {"name": "read_text_file"}}]
    tools_b = [{"type": "function", "function": {"name": "git_status"}}]
    prompt = [{"role": "user", "content": "Inspect workspace"}]

    provider_responses = [
        (
            "openai/gpt-4o-mini",
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "call_oa_1",
                        "name": "read_text_file",
                        "arguments": {"path": "a.py"},
                        "raw_arguments": '{"path": "a.py"}',
                    }
                ],
                token_usage={
                    "prompt_tokens": 420,
                    "completion_tokens": 38,
                    "total_tokens": 458,
                    "cache_read_tokens": 256,
                },
                returned_model_version="gpt-4o-mini-2024-07-18",
                latency_ms=112.5,
                metadata={"finish_reason": "tool_calls"},
            ),
        ),
        (
            "anthropic/claude-3-5-haiku-latest",
            LLMResponse(
                content="Reading file.",
                tool_calls=[
                    {
                        "id": "toolu_01",
                        "name": "read_text_file",
                        "arguments": {"path": "a.py"},
                        "raw_arguments": '{"path": "a.py"}',
                    }
                ],
                token_usage={
                    "prompt_tokens": 810,
                    "completion_tokens": 64,
                    "cache_read_tokens": 600,
                    "cache_creation_tokens": 120,
                },
                returned_model_version="claude-3-5-haiku-20241022",
                latency_ms=145.0,
                metadata={"finish_reason": "tool_use"},
            ),
        ),
        (
            "gemini/gemini-2.5-flash",
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "call_gem_1",
                        "name": "read_text_file",
                        "arguments": {"path": "a.py"},
                        "raw_arguments": '{"path": "a.py"}',
                    }
                ],
                token_usage={
                    "prompt_tokens": 950,
                    "completion_tokens": 42,
                    "total_tokens": 992,
                    "cache_read_tokens": 700,
                },
                returned_model_version="gemini-2.5-flash-001",
                latency_ms=98.0,
                metadata={"finish_reason": "tool_calls"},
            ),
        ),
    ]

    with ResponseCache(db_path=db_path, enabled=True, raise_on_error=True) as cache:
        for model_id, expected in provider_responses:
            params = {"model_id": model_id, "temperature": 0.0}
            cache.set(
                prompt,
                expected,
                params=params,
                tools=tools_a,
                tool_choice="auto",
            )
            # Different tools schema MUST miss
            assert (
                cache.get(prompt, params=params, tools=tools_b, tool_choice="auto")
                is None
            )
            # Error responses MUST never be cached
            cache.set(
                prompt,
                LLMResponse(content="", error="HTTP 401 Unauthorized"),
                params={"model_id": f"{model_id}-err"},
                tools=tools_a,
            )
            assert (
                cache.get(prompt, params={"model_id": f"{model_id}-err"}, tools=tools_a)
                is None
            )

    # Reopen from disk to prove SQLite persistence
    with ResponseCache(db_path=db_path, enabled=True, raise_on_error=True) as cache2:
        for model_id, expected in provider_responses:
            params = {"model_id": model_id, "temperature": 0.0}
            restored = cache2.get(
                prompt, params=params, tools=tools_a, tool_choice="auto"
            )
            assert restored is not None
            assert restored.content == expected.content
            assert restored.tool_calls == expected.tool_calls
            assert restored.token_usage == expected.token_usage
            assert restored.returned_model_version == expected.returned_model_version
            assert restored.metadata == expected.metadata

    # Disabled cache, invalid prompt_format, and non-finite float sanitization fallback
    disabled = ResponseCache(enabled=False)
    assert disabled.get("hi") is None
    disabled.set("hi", LLMResponse(content="x"))
    with pytest.raises(ValueError, match="prompt_format"):
        ResponseCache._detect_format("hi", "xml")

    with ResponseCache(db_path=tmp_path / "nan.sqlite", enabled=True) as nan_cache:
        nan_cache.set(
            "nan_prompt",
            LLMResponse(
                content="ok",
                raw={"score": float("nan")},
                metadata={"arr": [float("inf")]},
            ),
        )
        got_nan = nan_cache.get("nan_prompt")
        assert got_nan is not None and got_nan.content == "ok"


# ---------------------------------------------------------------------------
# 3. agent/runner.py 3-provider pricing resolution contracts
# ---------------------------------------------------------------------------


def test_agent_runner_pricing_covers_all_three_providers():
    assert _resolve_pricing("openai/gpt-4o-mini") == (0.15, 0.60)
    assert _resolve_pricing("gpt-4o") == (2.50, 10.00)
    assert _resolve_pricing("anthropic/claude-3-5-haiku-latest") == (0.80, 4.00)
    assert _resolve_pricing("anthropic/claude-sonnet-4") == (3.00, 15.00)
    assert _resolve_pricing("gemini/gemini-2.5-flash") == (0.30, 2.50)
    assert _resolve_pricing("gemini/gemini-3.5-flash-lite") == (0.30, 2.50)

    # All 3 multi-provider models resolve directly without hitting fallback
    for model_id in (
        "openai/gpt-4o-mini",
        "anthropic/claude-3-5-haiku-latest",
        "gemini/gemini-2.5-flash",
    ):
        assert _resolve_pricing(model_id) != FALLBACK_PRICING_PER_1M

    assert "gpt-4o-mini" in DEFAULT_MODEL_PRICING_PER_1M
    with pytest.warns(UserWarning, match="FALLBACK_PRICING_PER_1M"):
        assert _resolve_pricing("unknown/custom-model-xyz") == FALLBACK_PRICING_PER_1M
    assert _resolve_pricing("unknown/custom", pricing_override=(1.25, 5.0)) == (
        1.25,
        5.0,
    )
    with pytest.raises(ValueError, match="non-negative finite floats"):
        _resolve_pricing("openai/gpt-4o-mini", pricing_override=(-1.0, 2.0))


# ---------------------------------------------------------------------------
# 4. scripts/release_check.py integrity & contamination tests
# ---------------------------------------------------------------------------


def test_release_check_passes_on_current_checkout_and_catches_bad_dist(tmp_path):
    rc_mod = _load_script_module(
        "scripts/release_check.py", "prompt_prism_release_check"
    )

    # 1. Passes on current checkout
    report = rc_mod.run_release_check(repo_root=REPO_ROOT, run_benchmarks=False)
    assert report["ok"] is True, report
    assert report["version_check"]["ok"] is True
    assert report["version_check"]["expected_version"] is not None

    # 2. Catches synthetic version mismatch in CHANGELOG.md
    fake_repo = tmp_path / "repo"
    (fake_repo / "prompt_prism").mkdir(parents=True)
    (fake_repo / ".claude-plugin").mkdir(parents=True)
    (fake_repo / "pyproject.toml").write_text(
        '[project]\nname = "prompt-prism"\nversion = "2.3.0"\n', encoding="utf-8"
    )
    (fake_repo / "prompt_prism" / "_version.py").write_text(
        '_FALLBACK_VERSION = "2.3.0"\n', encoding="utf-8"
    )
    (fake_repo / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": "prompt-prism", "version": "2.3.0"}), encoding="utf-8"
    )
    (fake_repo / ".claude-plugin" / "marketplace.json").write_text(
        json.dumps(
            {
                "name": "prompt-prism-plugins",
                "version": "2.3.0",
                "plugins": [{"name": "prompt-prism", "version": "2.3.0"}],
            }
        ),
        encoding="utf-8",
    )
    (fake_repo / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [2.2.1] - 2026-12-20\n", encoding="utf-8"
    )
    bad_ver = rc_mod.check_versions(fake_repo)
    assert bad_ver["ok"] is False
    assert any("CHANGELOG.md" in err for err in bad_ver["errors"])

    # 3. Clean synthetic .whl + .tar.gz passes --check-dist
    good_dist = tmp_path / "good_dist"
    good_dist.mkdir()
    whl_path = good_dist / "prompt_prism-2.3.0-py3-none-any.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        for member in rc_mod.WHEEL_REQUIRED_PATHS:
            zf.writestr(member, "ok")

    sdist_path = good_dist / "prompt_prism-2.3.0.tar.gz"
    with tarfile.open(sdist_path, "w:gz") as tf:
        for member in rc_mod.SDIST_REQUIRED_PATHS:
            tmp_f = tmp_path / "tmp_member.txt"
            tmp_f.write_text("ok", encoding="utf-8")
            tf.add(tmp_f, arcname=f"prompt_prism-2.3.0/{member}")

    good_dist_res = rc_mod.check_dist(good_dist)
    assert good_dist_res["ok"] is True, good_dist_res

    # 4. Contaminated wheel (.db / .png / graphify-out / .env) fails closed
    bad_dist = tmp_path / "bad_dist"
    bad_dist.mkdir()
    bad_whl = bad_dist / "prompt_prism-2.3.0-py3-none-any.whl"
    with zipfile.ZipFile(bad_whl, "w") as zf:
        for member in rc_mod.WHEEL_REQUIRED_PATHS:
            zf.writestr(member, "ok")
        zf.writestr("prompt_prism/leak.sqlite", "bad")
        zf.writestr("graphify-out/graph.json", "bad")
        zf.writestr(".env", "OPENAI_API_KEY=secret")
        zf.writestr("plot.png", "bad")

    bad_dist_res = rc_mod.check_dist(bad_dist)
    assert bad_dist_res["ok"] is False
    found_paths = {c["path"] for c in bad_dist_res["artifacts"][0]["contaminated"]}
    assert {
        "prompt_prism/leak.sqlite",
        "graphify-out/graph.json",
        ".env",
        "plot.png",
    } == found_paths


# ---------------------------------------------------------------------------
# 5. Multi-provider harness offline fail-loud auth & dry-run contract
# ---------------------------------------------------------------------------


def test_multi_provider_harness_dry_run_and_fail_loud_auth(monkeypatch):
    mp_mod = _load_script_module(
        "benchmarks/real_agent_audit/multi_provider/run_multi_provider.py",
        "prompt_prism_multi_provider_harness",
    )

    # Dry-run succeeds offline with $0 spend across all 9 cells (3 providers x 3 surfaces)
    report = mp_mod.run_dry_run(
        models=mp_mod.DEFAULT_MODELS,
        surfaces=mp_mod.DEFAULT_SURFACES,
        max_total_spend_usd=10.0,
    )
    assert report["ok"] is True
    assert report["run_count"] == 9
    assert len(report["runs"]) == 9
    assert report["max_total_spend_usd"] == 10.0

    # Missing credentials fail loud (never silently skip provider)
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(mp_mod.ProviderAuthError, match="OPENAI_API_KEY"):
        mp_mod.assert_live_provider_credentials(mp_mod.DEFAULT_MODELS)

    # HTTP 401 and 403 fail loud immediately on _FailLoudAuthClient
    for status in (401, 403):

        class _ErrClient:
            def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
                return LLMResponse(
                    content="",
                    error=f"HTTP {status} auth failure",
                    metadata={"status_code": status, "retryable": False},
                )

        wrapped = mp_mod._FailLoudAuthClient(
            _ErrClient(), "anthropic/claude-3-5-haiku-latest"
        )
        with pytest.raises(mp_mod.ProviderAuthError) as exc_info:
            wrapped.generate([{"role": "user", "content": "hi"}])
        assert exc_info.value.status_code == status
