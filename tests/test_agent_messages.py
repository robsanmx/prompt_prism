"""
Comprehensive tests for Task 2: native structured messages[], tools[] schemas,
normalized tool_calls, token_usage (incl. cache tokens), returned_model_version,
ResponseCache keying/round-trip, and Anthropic/Gemini LiteLLM response shapes.
"""

from __future__ import annotations

import copy
import sys
import types
from types import SimpleNamespace
from typing import Any, Dict, List

from prompt_prism.core.factors import Factor, FactorSet
from prompt_prism.core.llm import LLMResponse
from prompt_prism.core.models import DesignMatrix, RunConfig
from prompt_prism.evaluation.metrics import CustomMetric
from prompt_prism.experiment import Experiment
from prompt_prism.runner.cache import ResponseCache
from prompt_prism.runner.client import LiteLLMClient
from prompt_prism.runner.runner import ExperimentRunner
from prompt_prism.template.composer import PromptComposer, PromptTemplate

SAMPLE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file verbatim (literal {{ template_var }} allowed).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute pytest on a target path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "verbose": {"type": "boolean"},
                },
                "required": ["target"],
            },
        },
    },
]


def _install_fake_litellm(monkeypatch, handler):
    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = handler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    return fake_litellm


def test_llm_response_backward_compat_and_model_version_metadata_sync():
    # 1. String-only caller stays 100% backward-compatible with clean metadata
    plain = LLMResponse(content="plain answer", metadata={"provider": "unit"})
    assert plain.content == "plain answer"
    assert plain.tool_calls == []
    assert plain.has_tool_calls is False
    assert plain.returned_model_version is None
    assert plain.metadata == {"provider": "unit"}

    # 2. Pure tool-call response accepts default/None content
    tc_only = LLMResponse(
        content=None,  # type: ignore[arg-type]
        tool_calls=[
            {"id": "call_1", "name": "read_file", "arguments": {"path": "a.py"}}
        ],
    )
    assert tc_only.content == ""
    assert tc_only.has_tool_calls is True
    assert tc_only.tool_calls[0]["name"] == "read_file"

    # 3. returned_model_version -> metadata sync
    r1 = LLMResponse(
        content="ok", returned_model_version="  claude-sonnet-4-6-20260219  "
    )
    assert r1.returned_model_version == "claude-sonnet-4-6-20260219"
    assert r1.metadata["returned_model_version"] == "claude-sonnet-4-6-20260219"

    # 4. metadata["returned_model_version"] -> returned_model_version sync
    r2 = LLMResponse(
        content="ok",
        metadata={
            "returned_model_version": "gemini-2.5-flash-001",
            "finish_reason": "stop",
        },
    )
    assert r2.returned_model_version == "gemini-2.5-flash-001"
    assert r2.metadata["returned_model_version"] == "gemini-2.5-flash-001"
    assert r2.metadata["finish_reason"] == "stop"

    # 5. Explicit returned_model_version takes precedence over stale metadata value
    r3 = LLMResponse(
        content="ok",
        returned_model_version="new-ver",
        metadata={"returned_model_version": "old-ver"},
    )
    assert r3.returned_model_version == "new-ver"
    assert r3.metadata["returned_model_version"] == "new-ver"

    # 6. Blank returned_model_version normalizes to None without polluting metadata
    r4 = LLMResponse(content="ok", returned_model_version="   ")
    assert r4.returned_model_version is None
    assert "returned_model_version" not in r4.metadata


def test_agent_chat_template_multiturn_messages_and_static_materialization():
    factors = [
        Factor.binary("strict_rule", level_1_content="Always inspect SKILL.md first."),
        Factor.binary("bloat_rule", level_1_content="Be polite and thorough."),
    ]
    fset = FactorSet(factors)
    tmpl = PromptTemplate.agent_chat(
        fset,
        system_prompt="You are a coding agent.",
        messages_key="messages",
        tools=SAMPLE_TOOLS,
        tool_choice="auto",
    )
    composer = PromptComposer(tmpl, fset)

    checkpoint_messages = [
        {"role": "user", "content": "Inspect repo and run tests."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "toolu_01A",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "SKILL.md"}',
                    },
                },
                {
                    "id": "toolu_01B",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "README.md"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_01A",
            "name": "read_file",
            "content": "# Skill\nUse {{ literal_var }} directly.",
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_01B",
            "name": "read_file",
            "content": "# Readme",
        },
        {"role": "user", "content": "First follow-up"},
        {"role": "user", "content": "Second consecutive user message"},
    ]

    req = composer.compose_request(
        RunConfig(run_id=1, factor_levels={"A": 1, "B": 0}),
        data={"messages": checkpoint_messages, "literal_var": "MUST_NOT_EXPAND"},
    )
    msgs = req["messages"]

    # System sections merged cleanly; B=0 omitted
    assert msgs[0]["role"] == "system"
    assert "You are a coding agent." in msgs[0]["content"]
    assert "Always inspect SKILL.md first." in msgs[0]["content"]
    assert "Be polite" not in msgs[0]["content"]

    # Structured checkpoint turns preserved 1:1 without merging parallel tools or consecutive user turns
    assert msgs[1] == {"role": "user", "content": "Inspect repo and run tests."}
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"] is None
    assert len(msgs[2]["tool_calls"]) == 2
    assert msgs[3]["role"] == "tool" and msgs[3]["tool_call_id"] == "toolu_01A"
    assert "{{ literal_var }}" in msgs[3]["content"]
    assert msgs[4]["role"] == "tool" and msgs[4]["tool_call_id"] == "toolu_01B"
    assert msgs[5] == {"role": "user", "content": "First follow-up"}
    assert msgs[6] == {"role": "user", "content": "Second consecutive user message"}
    assert len(msgs) == 7

    # Tools preserved verbatim without Jinja interpolation
    assert req["tools"] == SAMPLE_TOOLS
    assert req["tool_choice"] == "auto"

    # Experiment._materialize_static_template preserves tools & tool_choice
    exp = Experiment(factors=fset, template=tmpl, design="FullFactorial")
    static_tmpl = exp._materialize_static_template({"A": 1, "B": 0})
    assert static_tmpl.tools == SAMPLE_TOOLS
    assert static_tmpl.tool_choice == "auto"


def test_litellm_client_anthropic_parallel_tool_calls_usage_and_version(monkeypatch):
    captured: Dict[str, Any] = {}

    def _fake_anthropic_completion(**kwargs):
        captured.clear()
        captured.update(kwargs)
        # Realistic LiteLLM ModelResponse object shape for Anthropic Claude parallel tool calls
        tc1 = SimpleNamespace(
            id="toolu_01Alpha",
            type="function",
            function=SimpleNamespace(
                name="read_file",
                arguments='{"path": "skills/SKILL.md"}',
            ),
        )
        tc2 = SimpleNamespace(
            id="toolu_01Beta",
            type="function",
            function=SimpleNamespace(
                name="run_tests",
                arguments='{"target": "tests/test_agent.py", "verbose": true}',
            ),
        )
        usage = SimpleNamespace(
            prompt_tokens=1500,
            completion_tokens=85,
            total_tokens=1585,
            cache_read_input_tokens=1200,
            cache_creation_input_tokens=200,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1200),
        )
        return SimpleNamespace(
            model="claude-sonnet-4-6-20260219",
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        role="assistant",
                        content="Let me inspect the skill and run tests.",
                        tool_calls=[tc1, tc2],
                    ),
                )
            ],
            usage=usage,
        )

    _install_fake_litellm(monkeypatch, _fake_anthropic_completion)

    client = LiteLLMClient(
        "anthropic/claude-sonnet-4-6",
        temperature=0.0,
        tools=SAMPLE_TOOLS,
        tool_choice="auto",
    )
    messages = [{"role": "user", "content": "Audit the skill."}]
    resp = client.generate(messages)

    assert resp.error is None
    assert captured["model"] == "anthropic/claude-sonnet-4-6"
    assert captured["tools"] == SAMPLE_TOOLS
    assert captured["tool_choice"] == "auto"
    assert resp.content == "Let me inspect the skill and run tests."
    assert resp.returned_model_version == "claude-sonnet-4-6-20260219"
    assert resp.metadata["returned_model_version"] == "claude-sonnet-4-6-20260219"
    assert resp.metadata["finish_reason"] == "tool_calls"
    assert resp.token_usage == {
        "prompt_tokens": 1500,
        "completion_tokens": 85,
        "total_tokens": 1585,
        "cache_read_tokens": 1200,
        "cache_creation_tokens": 200,
    }
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0] == {
        "id": "toolu_01Alpha",
        "name": "read_file",
        "arguments": {"path": "skills/SKILL.md"},
        "raw_arguments": '{"path": "skills/SKILL.md"}',
    }
    assert resp.tool_calls[1] == {
        "id": "toolu_01Beta",
        "name": "run_tests",
        "arguments": {"target": "tests/test_agent.py", "verbose": True},
        "raw_arguments": '{"target": "tests/test_agent.py", "verbose": true}',
    }

    # Also handle raw Anthropic content blocks (text + tool_use) shape
    def _fake_raw_anthropic(**kwargs):
        return {
            "model": "claude-sonnet-4-6-20260219",
            "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "Checking file."},
                {
                    "type": "tool_use",
                    "id": "toolu_raw_1",
                    "name": "read_file",
                    "input": {"path": "CLAUDE.md"},
                },
            ],
            "usage": {
                "input_tokens": 400,
                "output_tokens": 40,
                "cache_read_input_tokens": 300,
                "cache_creation_input_tokens": 50,
            },
        }

    _install_fake_litellm(monkeypatch, _fake_raw_anthropic)
    raw_client = LiteLLMClient("anthropic/claude-sonnet-4-6")
    raw_resp = raw_client.generate(messages, tools=SAMPLE_TOOLS)
    assert raw_resp.content == "Checking file."
    assert raw_resp.returned_model_version == "claude-sonnet-4-6-20260219"
    assert raw_resp.tool_calls[0]["id"] == "toolu_raw_1"
    assert raw_resp.tool_calls[0]["arguments"] == {"path": "CLAUDE.md"}
    assert raw_resp.token_usage["prompt_tokens"] == 400
    assert raw_resp.token_usage["completion_tokens"] == 40
    assert raw_resp.token_usage["cache_read_tokens"] == 300
    assert raw_resp.token_usage["cache_creation_tokens"] == 50


def test_litellm_client_gemini_parallel_tool_calls_cache_tokens_and_model_version(
    monkeypatch,
):
    captured: Dict[str, Any] = {}

    def _fake_gemini_completion(**kwargs):
        captured.clear()
        captured.update(kwargs)
        # Realistic LiteLLM response shape for Gemini parallel function calls
        return {
            "model": "gemini/gemini-2.5-flash",
            "modelVersion": "gemini-2.5-flash-001",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_gem_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "AGENTS.md"}',
                                },
                            },
                            {
                                "id": None,
                                "type": "function",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": {"target": "tests/", "verbose": False},
                                },
                            },
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 60,
                "total_tokens": 2060,
                "prompt_tokens_details": {"cached_tokens": 1500},
            },
        }

    _install_fake_litellm(monkeypatch, _fake_gemini_completion)
    client = LiteLLMClient("gemini/gemini-2.5-flash")
    resp = client.generate(
        [{"role": "user", "content": "Check AGENTS.md and test."}],
        tools=SAMPLE_TOOLS,
        tool_choice="required",
    )

    assert resp.error is None
    assert captured["tools"] == SAMPLE_TOOLS
    assert captured["tool_choice"] == "required"
    assert resp.content == ""
    # modelVersion takes precedence over alias resp["model"]
    assert resp.returned_model_version == "gemini-2.5-flash-001"
    assert resp.metadata["returned_model_version"] == "gemini-2.5-flash-001"
    assert resp.token_usage == {
        "prompt_tokens": 2000,
        "completion_tokens": 60,
        "total_tokens": 2060,
        "cache_read_tokens": 1500,
    }
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0]["id"] == "call_gem_1"
    assert resp.tool_calls[0]["name"] == "read_file"
    assert resp.tool_calls[0]["arguments"] == {"path": "AGENTS.md"}
    assert resp.tool_calls[1]["id"] == ""
    assert resp.tool_calls[1]["name"] == "run_tests"
    assert resp.tool_calls[1]["arguments"] == {"target": "tests/", "verbose": False}

    # Also test provider_specific_fields.modelVersion + native Gemini candidates fallback
    def _fake_gemini_native(**kwargs):
        return {
            "model": "gemini/gemini-2.5-pro",
            "provider_specific_fields": {
                "modelVersion": "gemini-2.5-pro-preview-06-05"
            },
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "read_file",
                                    "args": {"path": "SKILL.md"},
                                }
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 900,
                "candidatesTokenCount": 30,
                "totalTokenCount": 930,
                "cachedContentTokenCount": 500,
            },
        }

    _install_fake_litellm(monkeypatch, _fake_gemini_native)
    gem_pro = LiteLLMClient("gemini/gemini-2.5-pro")
    pro_resp = gem_pro.generate("Inspect skill", tools=SAMPLE_TOOLS)
    assert pro_resp.returned_model_version == "gemini-2.5-pro-preview-06-05"
    assert pro_resp.tool_calls[0]["name"] == "read_file"
    assert pro_resp.tool_calls[0]["arguments"] == {"path": "SKILL.md"}
    assert pro_resp.token_usage == {
        "prompt_tokens": 900,
        "completion_tokens": 30,
        "total_tokens": 930,
        "cache_read_tokens": 500,
    }


def test_litellm_client_unparseable_and_edge_case_tool_arguments(monkeypatch):
    def _fake_bad_args(**kwargs):
        return {
            "model": "gpt-4o-2024-08-06",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_truncated",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "SKILL.md"',
                                },
                            },
                            {
                                "id": "call_non_object",
                                "type": "function",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": '["not", "a", "dict"]',
                                },
                            },
                            {
                                "id": "call_zero_arg",
                                "type": "function",
                                "function": {
                                    "name": "ping",
                                    "arguments": "",
                                },
                            },
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "total_tokens": 125,
            },
        }

    _install_fake_litellm(monkeypatch, _fake_bad_args)
    client = LiteLLMClient("gpt-4o")
    resp = client.generate("Do something", tools=SAMPLE_TOOLS)

    assert len(resp.tool_calls) == 3
    # Truncated JSON -> raw string fallback
    assert resp.tool_calls[0]["arguments"] == '{"path": "SKILL.md"'
    assert resp.tool_calls[0]["raw_arguments"] == '{"path": "SKILL.md"'
    # Non-dict JSON -> raw string fallback
    assert resp.tool_calls[1]["arguments"] == '["not", "a", "dict"]'
    assert resp.tool_calls[1]["raw_arguments"] == '["not", "a", "dict"]'
    # Empty zero-arg string -> empty dict
    assert resp.tool_calls[2]["arguments"] == {}
    assert resp.tool_calls[2]["raw_arguments"] == ""


def test_response_cache_tools_canonical_keying_and_lossless_roundtrip(tmp_path):
    db_path = tmp_path / "agent_cache.db"
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Read SKILL.md and run tests."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_prev",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "SKILL.md"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_prev",
            "name": "read_file",
            "content": "skill body",
        },
    ]

    # Same tools with different dict key ordering should produce identical cache key
    reordered_tools = [
        {
            "function": {
                "parameters": {
                    "required": ["path"],
                    "properties": {"path": {"type": "string"}},
                    "type": "object",
                },
                "description": SAMPLE_TOOLS[0]["function"]["description"],
                "name": "read_file",
            },
            "type": "function",
        },
        copy.deepcopy(SAMPLE_TOOLS[1]),
    ]
    modified_tools = copy.deepcopy(SAMPLE_TOOLS)
    modified_tools[0]["function"]["description"] = "CHANGED tool description"

    anthropic_resp = LLMResponse(
        content="",
        latency_ms=42.5,
        token_usage={
            "prompt_tokens": 1500,
            "completion_tokens": 80,
            "total_tokens": 1580,
            "cache_read_tokens": 1100,
            "cache_creation_tokens": 150,
        },
        tool_calls=[
            {
                "id": "toolu_1",
                "name": "read_file",
                "arguments": {"path": "SKILL.md"},
                "raw_arguments": '{"path": "SKILL.md"}',
            },
            {
                "id": "toolu_2",
                "name": "run_tests",
                "arguments": '{"target": "unclosed',
                "raw_arguments": '{"target": "unclosed',
            },
        ],
        returned_model_version="claude-sonnet-4-6-20260219",
        metadata={"finish_reason": "tool_calls", "provider": "anthropic"},
    )

    with ResponseCache(db_path=db_path, enabled=True, raise_on_error=True) as cache:
        params = {"model_id": "anthropic/claude-sonnet-4-6", "temperature": 0.0}
        cache.set(
            messages,
            anthropic_resp,
            params=params,
            prompt_format="chat",
            tools=SAMPLE_TOOLS,
            tool_choice="auto",
        )
        # Error response must never be cached
        cache.set(
            messages,
            LLMResponse(content="", error="503 Service Unavailable"),
            params=params,
            prompt_format="chat",
            tools=modified_tools,
            tool_choice="auto",
        )

    # Reopen from disk to prove WAL persistence and lossless deserialization
    with ResponseCache(db_path=db_path, enabled=True, raise_on_error=True) as cache2:
        params = {"model_id": "anthropic/claude-sonnet-4-6", "temperature": 0.0}

        # Exact key hit (and canonical key hit with reordered dict keys)
        hit = cache2.get(
            messages,
            params=params,
            prompt_format="chat",
            tools=reordered_tools,
            tool_choice="auto",
        )
        assert hit is not None
        assert hit.content == ""
        assert hit.latency_ms == 42.5
        assert hit.tool_calls == anthropic_resp.tool_calls
        assert hit.token_usage == anthropic_resp.token_usage
        assert hit.returned_model_version == "claude-sonnet-4-6-20260219"
        assert hit.metadata == {
            "finish_reason": "tool_calls",
            "provider": "anthropic",
            "returned_model_version": "claude-sonnet-4-6-20260219",
        }

        # Tool schema change -> cache miss
        assert (
            cache2.get(
                messages,
                params=params,
                prompt_format="chat",
                tools=modified_tools,
                tool_choice="auto",
            )
            is None
        )
        # Missing tools -> cache miss
        assert (
            cache2.get(
                messages,
                params=params,
                prompt_format="chat",
                tools=None,
                tool_choice="auto",
            )
            is None
        )
        # Different tool_choice -> cache miss
        assert (
            cache2.get(
                messages,
                params=params,
                prompt_format="chat",
                tools=SAMPLE_TOOLS,
                tool_choice="required",
            )
            is None
        )


def test_runner_with_litellm_tools_cache_and_trial_metadata(monkeypatch, tmp_path):
    calls = 0
    seen_tools: List[Any] = []

    def _fake_completion(**kwargs):
        nonlocal calls
        calls += 1
        seen_tools.append(kwargs.get("tools"))
        return {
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
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "SKILL.md"}',
                                },
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": '{"target": "tests/"}',
                                },
                            },
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 800,
                "completion_tokens": 45,
                "total_tokens": 845,
                "prompt_tokens_details": {"cached_tokens": 600},
            },
        }

    _install_fake_litellm(monkeypatch, _fake_completion)
    client = LiteLLMClient("gemini/gemini-2.5-flash")

    fset = FactorSet([Factor.binary("guide", level_1_content="Always run tests too.")])
    tmpl = PromptTemplate.structured_chat(
        fset,
        system_prompt="You are an automated reviewer.",
        input_fields=["task"],
        tools=SAMPLE_TOOLS,
        tool_choice="auto",
    )
    design = DesignMatrix(
        plan_id="2x1",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 1})],
    )
    dataset = [{"id": "s1", "task": "Inspect SKILL.md and verify tests."}]

    def _tool_count_metric(prediction, target=None, input_data=None):
        llm_resp = (input_data or {}).get("__llm_response__")
        return 1.0 if llm_resp and len(llm_resp.tool_calls) == 2 else 0.0

    db_path = tmp_path / "runner_tools.db"
    with ResponseCache(db_path=db_path, enabled=True, raise_on_error=True) as cache:
        runner = ExperimentRunner(
            composer=PromptComposer(tmpl, fset),
            client=client,
            evaluator=[CustomMetric(_tool_count_metric, name="two_tools")],
            cache=cache,
            max_workers=1,
        )
        res1 = runner.run(design=design, dataset=dataset)
        # Second run hits WAL cache cleanly with zero extra LLM calls
        res2 = runner.run(design=design, dataset=dataset)

    assert calls == 1
    assert seen_tools == [SAMPLE_TOOLS]
    for res in (res1, res2):
        assert len(res.trials) == 1
        t = res.trials[0]
        assert t.error is None
        assert t.metrics["two_tools"] == 1.0
        assert t.token_usage == {
            "prompt_tokens": 800,
            "completion_tokens": 45,
            "total_tokens": 845,
            "cache_read_tokens": 600,
        }
        assert t.returned_model_version == "gemini-2.5-flash-001"
        assert t.metadata["returned_model_version"] == "gemini-2.5-flash-001"
        assert len(t.tool_calls) == 2
        assert t.tool_calls == t.metadata["tool_calls"]
        assert t.parsed_response == t.tool_calls

        df = res.to_dataframe()
        assert int(df["prompt_tokens"].iloc[0]) == 800
        assert int(df["completion_tokens"].iloc[0]) == 45
        assert int(df["total_tokens"].iloc[0]) == 845
        assert int(df["cache_read_tokens"].iloc[0]) == 600
        assert df["cache_creation_tokens"].isna().iloc[0]
        assert df["returned_model_version"].iloc[0] == "gemini-2.5-flash-001"
        assert df["tool_calls"].iloc[0] == t.tool_calls


def test_multiturn_agent_runner_trial_prompt_and_dataframe_token_columns(
    monkeypatch, tmp_path
):
    import pandas as pd

    from prompt_prism.core.models import ExperimentResults, Trial

    calls = 0

    def _fake_anthropic_completion(**kwargs):
        nonlocal calls
        calls += 1
        return {
            "model": "claude-sonnet-4-6-20260219",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "toolu_a",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "SKILL.md"}',
                                },
                            },
                            {
                                "id": "toolu_b",
                                "type": "function",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": '{"target": "tests/"}',
                                },
                            },
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 64,
                "total_tokens": 1264,
                "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 100,
            },
        }

    _install_fake_litellm(monkeypatch, _fake_anthropic_completion)
    client = LiteLLMClient("anthropic/claude-sonnet-4-6")

    fset = FactorSet([Factor.binary("safety", level_1_content="Never delete files.")])
    tmpl = PromptTemplate.agent_chat(
        fset,
        system_prompt="Agent instructions.",
        messages_key="messages",
        tools=SAMPLE_TOOLS,
        tool_choice="auto",
    )
    design = DesignMatrix(
        plan_id="2x1",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 1})],
    )
    checkpoint_dataset = [
        {
            "id": "ckpt_1",
            "messages": [
                {"role": "user", "content": "Check repo"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "prev_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "README.md"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "prev_1",
                    "name": "read_file",
                    "content": "readme contents",
                },
                {
                    "role": "tool",
                    "tool_call_id": "prev_2",
                    "name": "read_file",
                    "content": "second parallel tool result",
                },
            ],
        }
    ]

    with ResponseCache(
        db_path=tmp_path / "anthropic_e2e.db", raise_on_error=True
    ) as cache:
        runner = ExperimentRunner(
            composer=PromptComposer(tmpl, fset),
            client=client,
            evaluator=[
                CustomMetric(
                    lambda pred, target=None, input_data=None: 1.0, name="dummy"
                )
            ],
            cache=cache,
            max_workers=1,
        )
        res_live = runner.run(design=design, dataset=checkpoint_dataset)
        res_cached = runner.run(design=design, dataset=checkpoint_dataset)

    assert calls == 1
    for res in (res_live, res_cached):
        t = res.trials[0]
        assert t.error is None
        # Structured multi-turn prompt (including content=None assistant + 2 parallel tool turns) intact on Trial
        assert isinstance(t.prompt, list)
        assert t.prompt[2]["role"] == "assistant" and t.prompt[2]["content"] is None
        assert t.prompt[3]["role"] == "tool" and t.prompt[3]["tool_call_id"] == "prev_1"
        assert t.prompt[4]["role"] == "tool" and t.prompt[4]["tool_call_id"] == "prev_2"

        # Parallel tool_calls & cache tokens intact in DataFrame
        df = res.to_dataframe()
        assert int(df["prompt_tokens"].iloc[0]) == 1200
        assert int(df["completion_tokens"].iloc[0]) == 64
        assert int(df["total_tokens"].iloc[0]) == 1264
        assert int(df["cache_read_tokens"].iloc[0]) == 900
        assert int(df["cache_creation_tokens"].iloc[0]) == 100
        assert df["returned_model_version"].iloc[0] == "claude-sonnet-4-6-20260219"
        assert [tc["id"] for tc in df["tool_calls"].iloc[0]] == ["toolu_a", "toolu_b"]

    # String-only backward compatibility & factor-name collision guard in to_dataframe()
    dm_collision = DesignMatrix(
        plan_id="col",
        factor_ids=["prompt_tokens"],
        runs=[RunConfig(run_id=1, factor_levels={"prompt_tokens": 1})],
    )
    str_trial = Trial(
        run_id=1,
        sample_id="s0",
        factor_levels={"prompt_tokens": 1},
        prompt="hello",
        raw_response="world",
        metrics={"exact_match": 1.0},
        token_usage={"prompt_tokens": 25, "completion_tokens": 5, "total_tokens": 30},
    )
    str_res = ExperimentResults(
        experiment_id="str_only", design=dm_collision, trials=[str_trial]
    )
    df_str = str_res.to_dataframe()
    # Factor column protected; colliding token key stored under token_usage.prompt_tokens
    assert int(df_str["prompt_tokens"].iloc[0]) == 1
    assert int(df_str["token_usage.prompt_tokens"].iloc[0]) == 25
    assert int(df_str["completion_tokens"].iloc[0]) == 5
    assert int(df_str["total_tokens"].iloc[0]) == 30
    assert pd.isna(df_str["cache_read_tokens"].iloc[0])
    # String-only results do not add noisy tool_calls or returned_model_version columns
    assert "tool_calls" not in df_str.columns
    assert "returned_model_version" not in df_str.columns

    # summary_by_run() on metric-less trials does not treat token columns as metrics
    no_metric_res = ExperimentResults(
        experiment_id="no_m",
        design=DesignMatrix(
            plan_id="p",
            factor_ids=["A"],
            runs=[RunConfig(run_id=1, factor_levels={"A": 0})],
        ),
        trials=[
            Trial(
                run_id=1,
                sample_id=1,
                factor_levels={"A": 0},
                token_usage={"prompt_tokens": 10, "total_tokens": 15},
            )
        ],
    )
    assert no_metric_res.summary_by_run().empty
    # Explicit metric_name="total_tokens" still works
    tok_summary = no_metric_res.summary_by_run(metric_name="total_tokens")
    assert float(tok_summary[("total_tokens", "mean")].iloc[0]) == 15.0


def test_litellm_client_gemini_thought_signature_unsupported_params_and_status_code(
    monkeypatch,
):
    from prompt_prism.runner.client import _GEMINI_SKIP_THOUGHT_SIGNATURE

    # 1. Gemini multi-turn tool replay injects dummy thought_signature without mutating caller messages
    seen_calls: List[Dict[str, Any]] = []

    class UnsupportedParamsError(Exception):
        status_code = 400

    def _fake_completion(**kwargs):
        seen_calls.append(kwargs)
        if kwargs.get("model") == "gemini/gemini-3.5-flash-lite" and not kwargs.get(
            "drop_params"
        ):
            raise UnsupportedParamsError("temperature unsupported")
        return {
            "model": kwargs["model"],
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_next",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "SKILL.md"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 12,
                "total_tokens": 112,
            },
        }

    fake_mod = _install_fake_litellm(monkeypatch, _fake_completion)
    fake_mod.UnsupportedParamsError = UnsupportedParamsError

    original_messages = [
        {"role": "system", "content": "Inspect files carefully."},
        {"role": "user", "content": "Check SKILL.md."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_unsigned",
                    "type": "function",
                    "function": {
                        "name": "activate_skill",
                        "arguments": '{"name": "demo"}',
                    },
                },
                {
                    "id": "call_signed__thought__YWJj",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_unsigned", "content": "{}"},
    ]

    # Gemini 3.5 triggers UnsupportedParamsError once, then retries with drop_params=True
    gem_client = LiteLLMClient("gemini/gemini-3.5-flash-lite", temperature=0.0)
    resp = gem_client.generate(original_messages, tools=SAMPLE_TOOLS)
    assert resp.error is None
    assert len(seen_calls) == 2
    assert "drop_params" not in seen_calls[0]
    assert seen_calls[1]["drop_params"] is True
    # Unsigned tool call got dummy thought_signature; already-signed call untouched
    sent_tcs = seen_calls[1]["messages"][2]["tool_calls"]
    assert (
        sent_tcs[0]["provider_specific_fields"]["thought_signature"]
        == _GEMINI_SKIP_THOUGHT_SIGNATURE
    )
    assert "provider_specific_fields" not in sent_tcs[1]
    # Caller's original message list was NOT mutated
    assert "provider_specific_fields" not in original_messages[2]["tool_calls"][0]

    # 2. Anthropic models do NOT receive Gemini thought_signature fields; temperature=None omitted
    seen_calls.clear()
    anth_client = LiteLLMClient("anthropic/claude-haiku-4-5-20251001", temperature=None)
    anth_resp = anth_client.generate(original_messages, tools=SAMPLE_TOOLS)
    assert anth_resp.error is None
    assert len(seen_calls) == 1
    assert "temperature" not in seen_calls[0]
    assert (
        "provider_specific_fields" not in seen_calls[0]["messages"][2]["tool_calls"][0]
    )

    # 3. Provider HTTP exceptions preserve integer status_code in LLMResponse.metadata
    class AuthError(Exception):
        status_code = 401

    def _fail_auth(**kwargs):
        raise AuthError("invalid x-api-key")

    _install_fake_litellm(monkeypatch, _fail_auth)
    err_resp = LiteLLMClient("anthropic/claude-haiku-4-5-20251001").generate("hi")
    assert err_resp.error == "invalid x-api-key"
    assert err_resp.metadata["status_code"] == 401
