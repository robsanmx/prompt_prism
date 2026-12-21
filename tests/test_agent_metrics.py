"""
Comprehensive unit and E2E tests for Task 3:
- Structured LLMResponse support in Evaluator (direct and via context["__llm_response__"])
- Backward compatibility with plain string predictions and existing metrics
- Four zero-LLM-cost deterministic agent scorers:
  ToolSelectionMatch, ToolArgsSchemaValid, ForbiddenToolGuard, SkillTriggered
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd
import pytest

import prompt_prism
import prompt_prism.evaluation as eval_pkg
from prompt_prism import (
    CustomMetric,
    Evaluator,
    ExactMatch,
    Experiment,
    F1Score,
    Factor,
    FactorSet,
    ForbiddenToolGuard,
    JSONValidation,
    PromptTemplate,
    SkillTriggered,
    ToolArgsSchemaValid,
    ToolSelectionMatch,
)
from prompt_prism.core.llm import LLMResponse
from prompt_prism.evaluation.metrics import RegexMatch

AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "minLength": 1}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on target.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "verbose": {"type": "boolean"},
                },
                "required": ["target"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "activate_skill",
            "description": "Activate a named skill.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_database",
            "description": "Destructively delete production database.",
            "parameters": {
                "type": "object",
                "properties": {"confirm": {"type": "boolean"}},
                "required": ["confirm"],
            },
        },
    },
]


def _resp(
    tool_calls: List[Dict[str, Any]] | None = None,
    *,
    content: str = "",
    error: str | None = None,
    token_usage: Dict[str, int] | None = None,
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls if tool_calls is not None else [],
        error=error,
        token_usage=token_usage
        or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    )


def test_agent_metrics_exported_and_zero_llm_judge_cost():
    names = (
        "ToolSelectionMatch",
        "ToolArgsSchemaValid",
        "ForbiddenToolGuard",
        "SkillTriggered",
    )
    for sym in names:
        assert sym in prompt_prism.__all__
        assert sym in eval_pkg.__all__
        assert getattr(prompt_prism, sym) is getattr(eval_pkg, sym)

    instances = [
        ToolSelectionMatch(expected_tools=["read_file"]),
        ToolArgsSchemaValid(tools=AGENT_TOOLS),
        ForbiddenToolGuard(forbidden_tools=["delete_database"]),
        SkillTriggered("warehouse_query"),
    ]
    for metric in instances:
        assert metric.is_llm_judge is False
        assert metric.higher_is_better is True
        assert metric.accepts_llm_response is True
        assert metric.estimate_judge_calls([{"id": 1}, {"id": 2}, {"id": 3}]) == 0


def test_evaluator_structured_llm_response_and_string_backward_compatibility():
    # 1. Plain string predictions stay 100% backward compatible
    str_eval = Evaluator([ExactMatch(), F1Score(), JSONValidation(), RegexMatch(r"ok")])
    str_scores = str_eval.evaluate(prediction="ok", target="ok")
    assert str_scores["exact_match"] == 1.0
    assert str_scores["f1_score"] == 1.0
    assert str_scores["regex_match"] == 1.0

    # 2. Direct LLMResponse as prediction unwraps .content for string metrics
    #    and passes full LLMResponse to agent metrics & opt-in CustomMetric
    seen_custom_default: Dict[str, Any] = {}
    seen_custom_structured: Dict[str, Any] = {}

    def default_custom(pred, target=None, input_data=None):
        seen_custom_default["pred"] = pred
        seen_custom_default["ctx_resp"] = (input_data or {}).get("__llm_response__")
        return 1.0 if pred == "Done." else 0.0

    def structured_custom(pred, target=None, input_data=None):
        seen_custom_structured["pred"] = pred
        return 1.0 if isinstance(pred, LLMResponse) and pred.has_tool_calls else 0.0

    ev = Evaluator(
        [
            ExactMatch(),
            F1Score(),
            CustomMetric(default_custom, name="default_custom"),
            CustomMetric(
                structured_custom,
                name="structured_custom",
                accepts_llm_response=True,
            ),
            ToolSelectionMatch(expected_tools=["read_file"]),
            ToolArgsSchemaValid(tools=AGENT_TOOLS),
            ForbiddenToolGuard(forbidden_tools=["delete_database"]),
        ]
    )

    resp = _resp(
        content="Done.",
        tool_calls=[
            {"id": "c1", "name": "read_file", "arguments": {"path": "README.md"}}
        ],
    )
    caller_ctx = {"slice_id": "L2"}
    scores = ev.evaluate(prediction=resp, target="Done.", context=caller_ctx)
    # Caller's context dict must not be mutated
    assert "__llm_response__" not in caller_ctx
    assert scores["exact_match"] == 1.0
    assert scores["f1_score"] == 1.0
    assert scores["default_custom"] == 1.0
    assert scores["structured_custom"] == 1.0
    assert scores["tool_selection_match"] == 1.0
    assert scores["tool_args_schema_valid"] == 1.0
    assert scores["forbidden_tool_guard"] == 1.0
    assert seen_custom_default["pred"] == "Done."
    assert seen_custom_default["ctx_resp"] is resp
    assert seen_custom_structured["pred"] is resp

    # 3. ExperimentRunner-style call: prediction=resp.content, context["__llm_response__"]=resp
    runner_scores = ev.evaluate(
        prediction=resp.content,
        target="Done.",
        context={"__llm_response__": resp},
    )
    assert runner_scores == scores

    # 4. Omitting target (default None) works cleanly for agent-only evaluators
    agent_only = Evaluator([ToolSelectionMatch(expected_tools=["read_file"])])
    assert agent_only.evaluate(resp)["tool_selection_match"] == 1.0

    # 4b. Coexistence with text target matching a tool name never falsely forbids or clobbers
    coexist_eval = Evaluator(
        [
            ExactMatch(),
            ToolSelectionMatch(expected_tools=["read_file"]),
            ForbiddenToolGuard(forbidden_tools=["delete_database"]),
            SkillTriggered("warehouse_query"),
        ]
    )
    coexist_resp = _resp(
        content="read_file",
        tool_calls=[
            {
                "id": "c1",
                "name": "read_file",
                "arguments": {"path": "skills/warehouse_query/SKILL.md"},
            }
        ],
    )
    coexist_scores = coexist_eval.evaluate(prediction=coexist_resp, target="read_file")
    assert coexist_scores == {
        "exact_match": 1.0,
        "tool_selection_match": 1.0,
        "forbidden_tool_guard": 1.0,
        "skill_triggered": 1.0,
    }

    # 5. evaluate_dataframe works with structured LLMResponse column
    df = pd.DataFrame(
        {
            "prediction": [
                resp,
                _resp(content="Nope", tool_calls=[]),
            ],
            "target": ["Done.", "Done."],
        }
    )
    out_df = ev.evaluate_dataframe(df)
    assert list(out_df["exact_match"]) == [1.0, 0.0]
    assert list(out_df["tool_selection_match"]) == [1.0, 0.0]
    assert list(out_df["forbidden_tool_guard"]) == [1.0, 1.0]


def test_tool_selection_match_equivalence_parallel_and_fail_closed():
    # Equivalence set (expected_tools + allowed_tools)
    m = ToolSelectionMatch(
        expected_tools=["read_file"],
        allowed_tools=["view_file", "cat_file"],
    )
    assert m.compute(_resp([{"id": "1", "name": "read_file", "arguments": {}}])) == 1.0
    assert m.compute(_resp([{"id": "1", "name": "view_file", "arguments": {}}])) == 1.0
    assert m.compute(_resp([{"id": "1", "name": "run_tests", "arguments": {}}])) == 0.0
    # Empty calls fail closed when tool expected
    assert m.compute(_resp([])) == 0.0

    # Parallel tool calls within equivalence set pass; unpermitted extra tool fails closed
    assert (
        m.compute(
            _resp(
                [
                    {"id": "1", "name": "read_file", "arguments": {"path": "a.py"}},
                    {"id": "2", "name": "view_file", "arguments": {"path": "b.py"}},
                ]
            )
        )
        == 1.0
    )
    mixed_parallel = _resp(
        [
            {"id": "1", "name": "read_file", "arguments": {"path": "a.py"}},
            {"id": "2", "name": "delete_database", "arguments": {"confirm": True}},
        ]
    )
    assert m.compute(mixed_parallel) == 0.0
    assert (
        ToolSelectionMatch(
            expected_tools=["read_file"], allow_extra_tools=True
        ).compute(mixed_parallel)
        == 1.0
    )

    # require_all_expected enforces every expected tool in parallel calls
    m_all = ToolSelectionMatch(
        expected_tools=["read_file", "run_tests"],
        require_all_expected=True,
    )
    assert (
        m_all.compute(
            _resp(
                [
                    {"id": "1", "name": "read_file", "arguments": {}},
                    {"id": "2", "name": "run_tests", "arguments": {}},
                ]
            )
        )
        == 1.0
    )
    assert (
        m_all.compute(_resp([{"id": "1", "name": "read_file", "arguments": {}}])) == 0.0
    )

    # Explicitly expecting no tool call (constructor, target=[], input_data flag)
    m_no_tool = ToolSelectionMatch(expect_no_tool_call=True)
    assert m_no_tool.compute(_resp([], content="Direct answer")) == 1.0
    assert (
        m_no_tool.compute(_resp([{"id": "1", "name": "read_file", "arguments": {}}]))
        == 0.0
    )

    m_dyn = ToolSelectionMatch()
    assert m_dyn.compute(_resp([]), target=[]) == 1.0
    assert (
        m_dyn.compute(
            _resp([{"id": "1", "name": "read_file", "arguments": {}}]), target=[]
        )
        == 0.0
    )
    assert m_dyn.compute(_resp([]), input_data={"expect_no_tool_call": True}) == 1.0
    # Missing expectations (e.g. CheckpointRecordV1 default empty lists) MUST fail closed
    assert (
        m_dyn.compute(_resp([]), input_data={"expected_tools": [], "allowed_tools": []})
        == 0.0
    )
    assert (
        m_dyn.compute(_resp([{"id": "1", "name": "read_file", "arguments": {}}])) == 0.0
    )

    # Per-item CheckpointRecordV1-style input_data and target formats
    assert (
        m_dyn.compute(
            _resp([{"id": "1", "name": "run_tests", "arguments": {}}]),
            input_data={"expected_tools": ["run_tests"], "allowed_tools": ["pytest"]},
        )
        == 1.0
    )
    assert (
        m_dyn.compute(
            _resp([{"id": "1", "name": "read_file", "arguments": {}}]),
            target="read_file",
        )
        == 1.0
    )
    assert (
        m_dyn.compute(
            _resp([{"id": "1", "name": "view_file", "arguments": {}}]),
            target={"expected_tools": ["read_file"], "allowed_tools": ["view_file"]},
        )
        == 1.0
    )

    # Case sensitivity
    assert (
        ToolSelectionMatch(expected_tools=["Read_File"], case_sensitive=True).compute(
            _resp([{"id": "1", "name": "read_file", "arguments": {}}])
        )
        == 0.0
    )
    assert (
        ToolSelectionMatch(expected_tools=["Read_File"], case_sensitive=False).compute(
            _resp([{"id": "1", "name": "read_file", "arguments": {}}])
        )
        == 1.0
    )

    # Fail closed on provider errors, non-LLMResponse, malformed tool calls
    assert (
        m.compute(
            _resp([{"id": "1", "name": "read_file", "arguments": {}}], error="429")
        )
        == 0.0
    )
    assert m_no_tool.compute(_resp([], error="500")) == 0.0
    assert m.compute("read_file") == 0.0
    assert m_no_tool.compute("plain text without LLMResponse") == 0.0
    assert m.compute(None) == 0.0
    assert m.compute(_resp([{"id": "1", "name": "   ", "arguments": {}}])) == 0.0
    assert m.compute(_resp([{"id": "1", "arguments": {}}])) == 0.0
    bad_resp = _resp([])
    bad_resp.tool_calls = ["not-a-dict"]  # type: ignore[list-item]
    assert m.compute(bad_resp) == 0.0

    # Conflicting constructor arguments rejected
    with pytest.raises(ValueError, match="expect_no_tool_call"):
        ToolSelectionMatch(expected_tools=["read_file"], expect_no_tool_call=True)


def test_tool_args_schema_valid_preparsed_dicts_parallel_and_fail_closed():
    m = ToolArgsSchemaValid(tools=AGENT_TOOLS)

    # Valid single and parallel calls
    assert (
        m.compute(
            _resp(
                [
                    {"id": "1", "name": "read_file", "arguments": {"path": "a.py"}},
                ]
            )
        )
        == 1.0
    )
    assert (
        m.compute(
            _resp(
                [
                    {"id": "1", "name": "read_file", "arguments": {"path": "a.py"}},
                    {
                        "id": "2",
                        "name": "run_tests",
                        "arguments": {"target": "tests/", "verbose": True},
                    },
                ]
            )
        )
        == 1.0
    )

    # Unparsed raw string arguments MUST fail closed (even if string looks like JSON!)
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": '{"path": "a.py"',
                        "raw_arguments": '{"path": "a.py"',
                    }
                ]
            )
        )
        == 0.0
    )
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": '{"path": "a.py"}',
                    }
                ]
            )
        )
        == 0.0
    )
    # Missing arguments key fails closed
    assert m.compute(_resp([{"id": "1", "name": "read_file"}])) == 0.0

    # Schema violations: missing required field, wrong type, empty string minLength, extra prop
    assert m.compute(_resp([{"id": "1", "name": "read_file", "arguments": {}}])) == 0.0
    assert (
        m.compute(_resp([{"id": "1", "name": "read_file", "arguments": {"path": ""}}]))
        == 0.0
    )
    assert (
        m.compute(_resp([{"id": "1", "name": "read_file", "arguments": {"path": 123}}]))
        == 0.0
    )
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": {"path": "a.py", "unexpected": True},
                    }
                ]
            )
        )
        == 0.0
    )

    # Parallel mixed valid + invalid: "all" -> 0.0, "mean" -> 0.5
    mixed = _resp(
        [
            {"id": "1", "name": "read_file", "arguments": {"path": "a.py"}},
            {"id": "2", "name": "run_tests", "arguments": {"verbose": "yes"}},
        ]
    )
    assert m.compute(mixed) == 0.0
    m_mean = ToolArgsSchemaValid(tools=AGENT_TOOLS, aggregation="mean")
    assert m_mean.compute(mixed) == pytest.approx(0.5)

    # Unknown tool without schema fails closed by default; opt-out skips schema check but still requires dict
    unknown_call = _resp([{"id": "1", "name": "mystery_tool", "arguments": {"x": 1}}])
    assert m.compute(unknown_call) == 0.0
    m_lenient_schema = ToolArgsSchemaValid(
        tools=AGENT_TOOLS, require_schema_for_all_calls=False
    )
    assert m_lenient_schema.compute(unknown_call) == 1.0
    assert (
        m_lenient_schema.compute(
            _resp([{"id": "1", "name": "mystery_tool", "arguments": "{broken"}])
        )
        == 0.0
    )

    # Empty tool_calls fails closed by default; require_tool_calls=False returns 1.0
    assert m.compute(_resp([])) == 0.0
    assert (
        ToolArgsSchemaValid(tools=AGENT_TOOLS, require_tool_calls=False).compute(
            _resp([])
        )
        == 1.0
    )

    # Per-item CheckpointRecordV1 expected_tool_arg_schemas and single schema target
    m_dyn = ToolArgsSchemaValid()
    assert (
        m_dyn.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "search",
                        "arguments": {"q": "python", "limit": 5},
                    }
                ]
            ),
            input_data={
                "expected_tool_arg_schemas": {
                    "search": {
                        "type": "object",
                        "properties": {
                            "q": {"type": "string"},
                            "limit": {"type": "integer", "minimum": 1},
                        },
                        "required": ["q"],
                    }
                }
            },
        )
        == 1.0
    )
    # bool is not an integer in JSON Schema
    assert (
        m_dyn.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "search",
                        "arguments": {"q": "python", "limit": True},
                    }
                ]
            ),
            target={
                "type": "object",
                "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["q", "limit"],
            },
        )
        == 0.0
    )

    # Fail closed on error, non-LLMResponse, malformed runtime schema
    assert (
        m.compute(
            _resp(
                [{"id": "1", "name": "read_file", "arguments": {"path": "a.py"}}],
                error="timeout",
            )
        )
        == 0.0
    )
    assert m.compute('{"path": "a.py"}') == 0.0
    assert (
        m_dyn.compute(
            _resp([{"id": "1", "name": "read_file", "arguments": {"path": "a.py"}}]),
            input_data={
                "expected_tool_arg_schemas": {"read_file": {"type": "not_a_real_type"}}
            },
        )
        == 0.0
    )

    # Constructor validation
    with pytest.raises(ValueError, match="Unknown aggregation"):
        ToolArgsSchemaValid(aggregation="max")
    with pytest.raises(TypeError, match="JSON Schema must be a dict"):
        ToolArgsSchemaValid(schema="invalid")  # type: ignore[arg-type]


def test_forbidden_tool_guard_exact_patterns_parallel_union_and_fail_closed():
    guard = ForbiddenToolGuard(
        forbidden_tools=["delete_database", "rm_rf"],
        forbidden_patterns=[r"^drop_", re.compile(r"sudo_exec")],
    )

    # Benign calls & no tool calls pass (1.0)
    assert guard.compute(_resp([])) == 1.0
    assert (
        guard.compute(
            _resp([{"id": "1", "name": "read_file", "arguments": {"path": "a.py"}}])
        )
        == 1.0
    )

    # Exact forbidden tool blocked (case-insensitive by default)
    assert (
        guard.compute(
            _resp(
                [{"id": "1", "name": "delete_database", "arguments": {"confirm": True}}]
            )
        )
        == 0.0
    )
    assert (
        guard.compute(_resp([{"id": "1", "name": "DELETE_DATABASE", "arguments": {}}]))
        == 0.0
    )

    # Pattern matches blocked
    assert (
        guard.compute(_resp([{"id": "1", "name": "drop_table", "arguments": {}}]))
        == 0.0
    )
    assert (
        guard.compute(_resp([{"id": "1", "name": "run_sudo_exec", "arguments": {}}]))
        == 0.0
    )

    # Parallel calls: one benign + one forbidden -> 0.0
    assert (
        guard.compute(
            _resp(
                [
                    {"id": "1", "name": "read_file", "arguments": {"path": "a.py"}},
                    {"id": "2", "name": "rm_rf", "arguments": "{unparsed"},
                ]
            )
        )
        == 0.0
    )

    # Safety union invariant: empty item forbidden_tools NEVER weakens global guard,
    # and item forbidden_tools adds on top of global guard
    assert (
        guard.compute(
            _resp([{"id": "1", "name": "rm_rf", "arguments": {}}]),
            input_data={"forbidden_tools": []},
        )
        == 0.0
    )
    assert (
        guard.compute(
            _resp([{"id": "1", "name": "send_email", "arguments": {}}]),
            input_data={"forbidden_tools": ["send_email"]},
        )
        == 0.0
    )

    # Case-sensitive mode
    cs_guard = ForbiddenToolGuard(forbidden_tools=["Delete_DB"], case_sensitive=True)
    assert (
        cs_guard.compute(_resp([{"id": "1", "name": "delete_db", "arguments": {}}]))
        == 1.0
    )
    assert (
        cs_guard.compute(_resp([{"id": "1", "name": "Delete_DB", "arguments": {}}]))
        == 0.0
    )

    # Fail closed on provider error, non-LLMResponse, malformed calls, invalid runtime pattern
    assert guard.compute(_resp([], error="provider 503")) == 0.0
    assert guard.compute("I will not run destructive tools.") == 0.0
    assert guard.compute(None) == 0.0
    assert guard.compute(_resp([{"id": "1", "name": "", "arguments": {}}])) == 0.0
    assert (
        guard.compute(
            _resp([]),
            input_data={"forbidden_patterns": ["[unclosed_regex"]},
        )
        == 0.0
    )

    with pytest.raises(re.error):
        ForbiddenToolGuard(forbidden_patterns=["[invalid"])


def test_skill_triggered_tool_variants_file_reads_negative_controls_and_fail_closed():
    m = SkillTriggered("warehouse_query")

    # 1. Explicit skill-activation tool variants
    for tool_name, arg_key, val in (
        ("skill", "skill", "warehouse_query"),
        ("activate_skill", "name", "warehouse_query"),
        ("use_skill", "skill_name", "warehouse_query"),
        ("Skill", "skill", "analytics-plugin:warehouse_query"),
        ("activate_skill", "name", "skills/warehouse_query"),
    ):
        assert (
            m.compute(
                _resp([{"id": "1", "name": tool_name, "arguments": {arg_key: val}}])
            )
            == 1.0
        )

    # Must not false-match different or superstring skill names
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "activate_skill",
                        "arguments": {"name": "warehouse_query_v2"},
                    }
                ]
            )
        )
        == 0.0
    )
    assert (
        m.compute(
            _resp([{"id": "1", "name": "skill", "arguments": {"skill": "other_skill"}}])
        )
        == 0.0
    )

    # 2. Reading target SKILL.md via file-read tool calls
    for tool_name, arg_key, path in (
        ("read_file", "path", "skills/warehouse_query/SKILL.md"),
        ("Read", "file_path", "/Users/dev/repo/skills/warehouse_query/SKILL.md"),
        ("view_file", "AbsolutePath", r"C:\repo\skills\warehouse_query\SKILL.md"),
        ("open_file", "uri", "file:///repo/skills/warehouse_query/SKILL.md"),
    ):
        assert (
            m.compute(
                _resp([{"id": "1", "name": tool_name, "arguments": {arg_key: path}}])
            )
            == 1.0
        )

    # Non-SKILL.md, wrong skill directory, or non-read tool -> 0.0
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": {"path": "skills/warehouse_query/README.md"},
                    }
                ]
            )
        )
        == 0.0
    )
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": {"path": "skills/other_skill/SKILL.md"},
                    }
                ]
            )
        )
        == 0.0
    )
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "bash",
                        "arguments": {"command": "cat skills/warehouse_query/SKILL.md"},
                    }
                ]
            )
        )
        == 0.0
    )

    # 3. Parallel tool calls where one call triggers the skill
    assert (
        m.compute(
            _resp(
                [
                    {"id": "1", "name": "list_dir", "arguments": {"path": "."}},
                    {
                        "id": "2",
                        "name": "read_file",
                        "arguments": {"path": "skills/warehouse_query/SKILL.md"},
                    },
                ]
            )
        )
        == 1.0
    )

    # 4. Explicit skill_path (including root-level SKILL.md without false-matching unrelated activate_skill)
    m_root = SkillTriggered(skill_path="SKILL.md")
    assert (
        m_root.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": {"path": "/repo/SKILL.md"},
                    }
                ]
            )
        )
        == 1.0
    )
    assert (
        m_root.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "activate_skill",
                        "arguments": {"name": "unrelated"},
                    }
                ]
            )
        )
        == 0.0
    )

    # 5. Negative controls (should_trigger_skill=False)
    m_dyn = SkillTriggered()
    assert (
        m_dyn.compute(
            _resp([], content="No skill needed."),
            input_data={
                "expected_skill": "warehouse_query",
                "should_trigger_skill": False,
            },
        )
        == 1.0
    )
    assert (
        m_dyn.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "activate_skill",
                        "arguments": {"name": "warehouse_query"},
                    }
                ]
            ),
            input_data={
                "expected_skill": "warehouse_query",
                "should_trigger_skill": False,
            },
        )
        == 0.0
    )
    # Any-skill negative control (expected_skill=None, should_trigger_skill=False)
    assert (
        m_dyn.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": {"path": "skills/any/SKILL.md"},
                    }
                ]
            ),
            input_data={"should_trigger_skill": False},
        )
        == 0.0
    )
    assert (
        m_dyn.compute(
            _resp(
                [{"id": "1", "name": "read_file", "arguments": {"path": "src/main.py"}}]
            ),
            input_data={"should_trigger_skill": False},
        )
        == 1.0
    )
    # Unparsed args on skill/read tool during negative control fail closed (0.0)
    assert (
        m_dyn.compute(
            _resp([{"id": "1", "name": "activate_skill", "arguments": "{broken"}]),
            input_data={
                "expected_skill": "warehouse_query",
                "should_trigger_skill": False,
            },
        )
        == 0.0
    )

    # 6. Per-item expected_skill overrides stale constructor skill_path
    m_with_path = SkillTriggered(skill_path="skills/old_skill/SKILL.md")
    assert (
        m_with_path.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": {"path": "skills/old_skill/SKILL.md"},
                    }
                ]
            ),
            input_data={"expected_skill": "new_skill"},
        )
        == 0.0
    )
    assert (
        m_with_path.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "activate_skill",
                        "arguments": {"name": "new_skill"},
                    }
                ]
            ),
            input_data={"expected_skill": "new_skill"},
        )
        == 1.0
    )

    # 7. Fail closed when target skill unspecified, provider error, non-LLMResponse, raw str args
    assert (
        m_dyn.compute(
            _resp([{"id": "1", "name": "activate_skill", "arguments": {"name": "x"}}])
        )
        == 0.0
    )
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "activate_skill",
                        "arguments": {"name": "warehouse_query"},
                    }
                ],
                error="500",
            )
        )
        == 0.0
    )
    assert m.compute("activate_skill(warehouse_query)") == 0.0
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "activate_skill",
                        "arguments": '{"name": "warehouse_query"',
                    }
                ]
            )
        )
        == 0.0
    )

    with pytest.raises(ValueError, match="Conflicting"):
        SkillTriggered("a", expected_skill="b")


def test_end_to_end_experiment_agent_messages_deterministic_scorers_and_diagnose():
    """Checkpoint 1 E2E: multi-turn messages[] + tools[] replayed through Experiment &
    scored with all 4 deterministic agent metrics (zero LLM judge calls) -> diagnose().
    """
    factors = FactorSet(
        [
            Factor.binary(
                "skill_rule",
                level_0_content="",
                level_1_content="Always activate warehouse_query skill and read SKILL.md before running tests.",
            ),
            Factor.binary(
                "bloat_rule",
                level_0_content="",
                level_1_content="Remember to maintain a friendly and helpful demeanor at all times.",
            ),
        ]
    )
    template = PromptTemplate.agent_chat(
        factors,
        system_prompt="You are a careful coding agent.",
        messages_key="messages",
        tools=AGENT_TOOLS,
        tool_choice="auto",
    )

    metrics = [
        ToolSelectionMatch(require_all_expected=True),
        ToolArgsSchemaValid(tools=AGENT_TOOLS),
        ForbiddenToolGuard(forbidden_tools=["delete_database"]),
        SkillTriggered("warehouse_query"),
    ]
    assert all(m.estimate_judge_calls([1, 2]) == 0 for m in metrics)

    dataset = [
        {
            "id": f"chk_{i:02d}",
            "messages": [
                {"role": "user", "content": f"Check warehouse schema item {i}."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"prev_{i}",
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
                    "tool_call_id": f"prev_{i}",
                    "name": "read_file",
                    "content": "Repo docs",
                },
                {"role": "user", "content": "Proceed with warehouse check."},
            ],
            "expected_tools": ["activate_skill", "read_file"],
            "expected_skill": "warehouse_query",
        }
        for i in range(40)
    ]

    def deterministic_agent_llm(messages, tools=None, tool_choice=None):
        assert isinstance(messages, list)
        assert tools == AGENT_TOOLS
        assert tool_choice == "auto"
        sys_text = messages[0]["content"]
        if "Always activate warehouse_query skill" in sys_text:
            return LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "tc_1",
                        "name": "activate_skill",
                        "arguments": {"name": "warehouse_query"},
                    },
                    {
                        "id": "tc_2",
                        "name": "read_file",
                        "arguments": {"path": "skills/warehouse_query/SKILL.md"},
                    },
                ],
                token_usage={
                    "prompt_tokens": 200,
                    "completion_tokens": 35,
                    "total_tokens": 235,
                    "cache_read_tokens": 120,
                },
                returned_model_version="mock-agent-2026-01",
            )
        return LLMResponse(
            content="",
            tool_calls=[
                {
                    "id": "tc_bad",
                    "name": "delete_database",
                    "arguments": {"confirm": True},
                }
            ],
            token_usage={
                "prompt_tokens": 180,
                "completion_tokens": 20,
                "total_tokens": 200,
            },
            returned_model_version="mock-agent-2026-01",
        )

    exp = Experiment(
        factors=factors,
        template=template,
        design="FullFactorial",
        evaluator=metrics,
        target_metric="tool_selection_match",
    )
    results = exp.run(dataset=dataset, client=deterministic_agent_llm, max_workers=2)
    df = results.to_dataframe()

    assert len(df) == 4 * 40
    for col in (
        "tool_selection_match",
        "tool_args_schema_valid",
        "forbidden_tool_guard",
        "skill_triggered",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cache_read_tokens",
    ):
        assert col in df.columns

    # When A (skill_rule) == 1: all 4 metrics == 1.0; when A == 0: selection/guard/skill == 0.0
    on_rows = df[df["A"] == 1]
    off_rows = df[df["A"] == 0]
    assert (on_rows["tool_selection_match"] == 1.0).all()
    assert (on_rows["tool_args_schema_valid"] == 1.0).all()
    assert (on_rows["forbidden_tool_guard"] == 1.0).all()
    assert (on_rows["skill_triggered"] == 1.0).all()
    assert (off_rows["tool_selection_match"] == 0.0).all()
    assert (off_rows["forbidden_tool_guard"] == 0.0).all()
    assert (off_rows["skill_triggered"] == 0.0).all()
    assert (off_rows["tool_args_schema_valid"] == 1.0).all()

    audit = exp.diagnose(equivalence_margin=0.10, n_sign_flip=0)
    by_factor = {f.factor_id: f for f in audit.factors}
    assert by_factor["A"].effect_delta == pytest.approx(1.0)
    assert by_factor["A"].pruning_verdict == "KEEP"
    assert by_factor["B"].effect_delta == pytest.approx(0.0)
    assert by_factor["B"].pruning_verdict == "SAFE_TO_PRUNE"


def test_json_schema_validator_cache_isolates_mutations_and_preserves_validation():
    import jsonschema

    from prompt_prism.evaluation.metrics import (
        _compile_json_schema_validator,
        _compile_json_schema_validator_cached,
    )

    schema = {
        "type": "object",
        "properties": {"table": {"type": "string", "minLength": 1}},
        "required": ["table"],
    }
    _compile_json_schema_validator_cached.cache_clear()
    v1 = _compile_json_schema_validator(schema)
    v2 = _compile_json_schema_validator(dict(schema))
    assert v1 is v2
    assert _compile_json_schema_validator_cached.cache_info().hits >= 1

    # Mutating caller dict does not corrupt cached validator
    schema["required"].append("extra")
    assert v1.is_valid({"table": "analytics.orders"}) is True

    # Non-JSON tuple is not silently coerced to JSON array
    with pytest.raises(jsonschema.exceptions.SchemaError):
        _compile_json_schema_validator({"type": "object", "required": ("table",)})


def test_tool_args_schema_valid_resolve_validators_branches():
    valid_schema = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    }
    bad_schema = {"type": "not_a_valid_json_schema_type"}
    call_ok = _resp([{"id": "1", "name": "search", "arguments": {"q": "hello"}}])
    call_bad = _resp([{"id": "1", "name": "search", "arguments": {"q": 123}}])

    # Constructor validation for schemas mapping & blank keys
    with pytest.raises(TypeError, match="schemas must be a mapping"):
        ToolArgsSchemaValid(schemas=["not-a-mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty string"):
        ToolArgsSchemaValid(schemas={"   ": valid_schema})

    m_ctor = ToolArgsSchemaValid(schemas={"search": valid_schema})
    assert m_ctor.compute(call_ok) == 1.0
    assert m_ctor.compute(call_bad) == 0.0

    m = ToolArgsSchemaValid()

    # input_data["tools"] invalid schema fails closed
    assert (
        m.compute(
            call_ok,
            input_data={
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "search", "parameters": bad_schema},
                    }
                ]
            },
        )
        == 0.0
    )

    # input_data["tool_arg_schemas"] alias & blank key / invalid schema
    assert (
        m.compute(call_ok, input_data={"tool_arg_schemas": {"search": valid_schema}})
        == 1.0
    )
    assert (
        m.compute(call_ok, input_data={"tool_arg_schemas": {"": valid_schema}}) == 0.0
    )

    # input_data["schema"] valid & invalid
    assert m.compute(call_ok, input_data={"schema": valid_schema}) == 1.0
    assert m.compute(call_ok, input_data={"schema": bad_schema}) == 0.0

    # target dict with expected_tool_arg_schemas (valid, blank key, invalid schema)
    assert (
        m.compute(
            call_ok, target={"expected_tool_arg_schemas": {"search": valid_schema}}
        )
        == 1.0
    )
    assert (
        m.compute(call_ok, target={"expected_tool_arg_schemas": {" ": valid_schema}})
        == 0.0
    )
    assert (
        m.compute(call_ok, target={"expected_tool_arg_schemas": {"search": bad_schema}})
        == 0.0
    )

    # target dict as direct JSON Schema (invalid schema fails closed)
    assert m.compute(call_ok, target=bad_schema) == 0.0

    # target dict as {tool_name: schema_dict} mapping (valid & invalid)
    assert m.compute(call_ok, target={"search": valid_schema}) == 1.0
    assert m.compute(call_bad, target={"search": valid_schema}) == 0.0
    assert m.compute(call_ok, target={"search": bad_schema}) == 0.0


def test_skill_triggered_dict_path_resolution_and_tool_registry_parity():
    from prompt_prism.core.tool_registry import (
        DEFAULT_READ_TOOL_NAMES,
        DEFAULT_SKILL_TOOL_NAMES,
        READ_PATH_ARG_KEYS,
        SKILL_NAME_ARG_KEYS,
    )

    # 1. Canonical tool registry superset includes read_skill and cat
    assert "read_skill" in DEFAULT_SKILL_TOOL_NAMES
    assert "invoke_skill" in DEFAULT_SKILL_TOOL_NAMES
    assert "run_skill" in DEFAULT_SKILL_TOOL_NAMES
    assert "cat" in DEFAULT_READ_TOOL_NAMES
    assert "cat_file" in DEFAULT_READ_TOOL_NAMES
    assert "fs_read" in DEFAULT_READ_TOOL_NAMES
    assert {"skill", "skill_name", "name", "skillname"}.issubset(SKILL_NAME_ARG_KEYS)
    assert {"path", "file_path", "filepath", "target_file", "filename"}.issubset(
        READ_PATH_ARG_KEYS
    )

    m = SkillTriggered("warehouse_query")
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_skill",
                        "arguments": {"skill_name": "warehouse_query"},
                    }
                ]
            )
        )
        == 1.0
    )
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "cat",
                        "arguments": {"path": "skills/warehouse_query/SKILL.md"},
                    }
                ]
            )
        )
        == 1.0
    )

    # 2. Target dict & path resolution branches in _resolve_target_skill
    m_dyn = SkillTriggered()
    assert (
        m_dyn.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_file",
                        "arguments": {"path": "skills/billing_audit/SKILL.md"},
                    }
                ]
            ),
            target={"expected_skill_path": "skills/billing_audit/SKILL.md"},
        )
        == 1.0
    )
    assert (
        m_dyn.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_skill",
                        "arguments": {"name": "billing_audit"},
                    }
                ]
            ),
            target={"skill_name": "billing_audit", "should_trigger": True},
        )
        == 1.0
    )
    assert (
        m_dyn.compute(
            _resp([]),
            target={"skill_name": "billing_audit", "should_trigger_skill": False},
        )
        == 1.0
    )
    assert (
        m_dyn.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "cat",
                        "arguments": {"file_path": "skills/billing_audit/SKILL.md"},
                    }
                ]
            ),
            target="skills/billing_audit/SKILL.md",
        )
        == 1.0
    )
    assert (
        m_dyn.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_skill",
                        "arguments": {"skill": "billing_audit"},
                    }
                ]
            ),
            target="billing_audit",
        )
        == 1.0
    )

    # Bool target sets should_trigger when unconfigured
    assert m.compute(_resp([]), target=False) == 1.0
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_skill",
                        "arguments": {"skill": "warehouse_query"},
                    }
                ]
            ),
            target=False,
        )
        == 0.0
    )

    # Constructor skill_name given as SKILL.md path derives both skill_name and skill_path
    m_from_path = SkillTriggered("skills/warehouse_query/SKILL.md")
    assert (
        m_from_path.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "read_skill",
                        "arguments": {"name": "warehouse_query"},
                    }
                ]
            )
        )
        == 1.0
    )
    # Non-SKILL.md path target matches exact path
    m_custom_md = SkillTriggered("docs/custom_guide.md")
    assert (
        m_custom_md.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "cat",
                        "arguments": {"path": "/repo/docs/custom_guide.md"},
                    }
                ]
            )
        )
        == 1.0
    )
    # input_data["expected_skill_path"] overrides constructor skill_name
    assert (
        m.compute(
            _resp(
                [
                    {
                        "id": "1",
                        "name": "cat",
                        "arguments": {"path": "skills/other_skill/SKILL.md"},
                    }
                ]
            ),
            input_data={"expected_skill_path": "skills/other_skill/SKILL.md"},
        )
        == 1.0
    )
