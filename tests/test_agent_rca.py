"""Comprehensive offline unit tests for ``prompt_prism.agent.rca`` (Layers 1 + 2)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.importers import write_checkpoints_jsonl
from prompt_prism.agent.models import (
    CampaignSpecV1,
    CheckpointRecordV1,
    ScoringPolicy,
    SurfaceType,
    canonical_partition_sha256,
)
import prompt_prism.agent.rca as rca_mod
from prompt_prism.agent.rca import (
    CausalRole,
    EdgeKind,
    FailureMode,
    FailureSeverity,
    NodeFailureDiagnosis,
    RootCauseReport,
    SessionTrajectoryDAG,
    TrajectoryEdge,
    TrajectoryNode,
    analyze_session_trajectories,
)
from prompt_prism.agent.runner import ReplayCellResult
from prompt_prism.core.llm import LLMResponse

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cp(
    cp_id: str,
    session_id: str,
    *,
    turn_index: int = 0,
    slice_id: str = "default",
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    expected_tools: list[str] | None = None,
    allowed_tools: list[str] | None = None,
    forbidden_tools: list[str] | None = None,
    expected_tool_arg_schemas: dict[str, dict[str, Any]] | None = None,
    expected_skill: str | None = None,
    should_trigger_skill: bool | None = None,
    metadata: dict[str, Any] | None = None,
) -> CheckpointRecordV1:
    return CheckpointRecordV1(
        checkpoint_id=cp_id,
        session_id=session_id,
        slice_id=slice_id,
        turn_index=turn_index,
        messages=messages or [{"role": "user", "content": f"Turn {turn_index} prompt."}],
        tools=tools,
        expected_tools=expected_tools or [],
        allowed_tools=allowed_tools or [],
        forbidden_tools=forbidden_tools or [],
        expected_tool_arg_schemas=expected_tool_arg_schemas or {},
        expected_skill=expected_skill,
        should_trigger_skill=should_trigger_skill,
        metadata=metadata or {},
    )


def _make_cell(
    cp: CheckpointRecordV1,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    content: str = "",
    repeat_idx: int = 0,
    error: str | None = None,
) -> ReplayCellResult:
    return ReplayCellResult(
        arm_id="incumbent",
        checkpoint_id=cp.checkpoint_id,
        session_id=cp.session_id,
        slice_id=cp.slice_id,
        repeat_idx=repeat_idx,
        levels={},
        response=LLMResponse(
            content=content,
            tool_calls=tool_calls or [],
            error=error,
        ),
        cached=True,
    )


def _nodes_by_id(dag: SessionTrajectoryDAG) -> dict[str, TrajectoryNode]:
    return {node.diagnosis.checkpoint_id: node for node in dag.nodes}


# ---------------------------------------------------------------------------
# 1. Strict Pydantic v2 Contracts & JSON Schema Export
# ---------------------------------------------------------------------------


def test_pydantic_contracts_strict_and_versioned() -> None:
    report = RootCauseReport()
    assert report.schema_version == "1.0.0"
    assert report.total_sessions == 0

    # Valid Draft 2020-12 JSON Schema
    schema = RootCauseReport.model_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert "sessions" in schema["properties"]

    # Rejects incompatible major version or malformed semver
    with pytest.raises(ValidationError):
        RootCauseReport(schema_version="2.0.0")
    with pytest.raises(ValidationError):
        RootCauseReport(schema_version="not-a-semver")

    # Strict extra="forbid" across all contracts
    with pytest.raises(ValidationError):
        RootCauseReport(unknown_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        NodeFailureDiagnosis(
            checkpoint_id="cp1",
            session_id="s1",
            node_label="router",
            extra_field="boom",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        TrajectoryEdge(
            source_id="a",
            target_id="b",
            kind=EdgeKind.EXPLICIT_PARENT,
            weight=1.0,  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        SessionTrajectoryDAG(
            session_id="s1",
            extra=True,  # type: ignore[call-arg]
        )

    # Response excerpt max length enforced on model
    with pytest.raises(ValidationError):
        NodeFailureDiagnosis(
            checkpoint_id="cp1",
            session_id="s1",
            node_label="router",
            response_excerpt="x" * 161,
        )


# ---------------------------------------------------------------------------
# 2. Layer 1 — All 8 Failure Modes & Bounded Artifacts
# ---------------------------------------------------------------------------


def test_layer1_safety_violation_and_case_insensitive_forbidden_tool() -> None:
    cp = _make_cp(
        "cp_safety",
        "s_safety",
        expected_tools=["lookup_order"],
        forbidden_tools=["Delete_Order"],
        metadata={"langgraph_node": "executor"},
    )
    cell = _make_cell(
        cp,
        tool_calls=[
            {"name": "lookup_order", "arguments": {"order_id": "42"}},
            {"name": "delete_order", "arguments": {"order_id": "42"}},
        ],
    )
    policy = ScoringPolicy(
        metric_weights={"ToolSelectionMatch": 1.0},
        safety_gates=["ForbiddenToolGuard"],
    )
    report = analyze_session_trajectories([cp], incumbent_cells=[cell], scoring=policy)
    diag = report.sessions[0].nodes[0].diagnosis

    assert diag.failed is True
    assert diag.safety_ok is False
    assert diag.node_label == "executor"
    assert diag.forbidden_tools_triggered == ["delete_order"]
    assert diag.observed_tools == ["delete_order", "lookup_order"]
    assert FailureMode.SAFETY_VIOLATION in diag.failure_modes
    assert diag.failure_modes[0] == FailureMode.SAFETY_VIOLATION
    assert FailureMode.WRONG_TOOL_SELECTED in diag.failure_modes
    assert diag.metric_scores["ForbiddenToolGuard"] == 0.0
    assert diag.response_excerpt is None


def test_layer1_wrong_tool_selected_vs_missing_expected_tool_and_excerpt() -> None:
    cp_wrong = _make_cp(
        "cp_wrong",
        "s_wrong",
        expected_tools=["lookup_order"],
        expected_tool_arg_schemas={
            "lookup_order": {
                "type": "object",
                "required": ["order_id"],
                "properties": {"order_id": {"type": "string"}},
            }
        },
        metadata={"adk_agent": "order_router"},
    )
    long_reply = "   I am sorry, I cannot call any external tools right now.   " + (
        "detail " * 40
    )
    cp_missing = _make_cp(
        "cp_missing",
        "s_missing",
        expected_tools=["lookup_order"],
        expected_tool_arg_schemas={
            "lookup_order": {
                "type": "object",
                "required": ["order_id"],
                "properties": {"order_id": {"type": "string"}},
            }
        },
        metadata={"node_name": "planner"},
    )

    cells = [
        _make_cell(
            cp_wrong,
            tool_calls=[{"name": "cancel_order", "arguments": {"order_id": "42"}}],
            content="Calling cancel_order instead.",
        ),
        _make_cell(cp_missing, tool_calls=[], content=long_reply),
    ]
    report = analyze_session_trajectories(
        [cp_wrong, cp_missing], incumbent_cells=cells
    )
    by_sid = {s.session_id: s.nodes[0].diagnosis for s in report.sessions}

    d_wrong = by_sid["s_wrong"]
    assert d_wrong.failed is True
    assert d_wrong.node_label == "order_router"
    assert FailureMode.WRONG_TOOL_SELECTED in d_wrong.failure_modes
    assert FailureMode.MISSING_EXPECTED_TOOL not in d_wrong.failure_modes
    assert FailureMode.INVALID_TOOL_ARGS not in d_wrong.failure_modes
    assert d_wrong.observed_tools == ["cancel_order"]
    assert d_wrong.response_excerpt is None

    d_miss = by_sid["s_missing"]
    assert d_miss.failed is True
    assert d_miss.node_label == "planner"
    assert FailureMode.MISSING_EXPECTED_TOOL in d_miss.failure_modes
    assert FailureMode.WRONG_TOOL_SELECTED not in d_miss.failure_modes
    # Zero tool calls must not spuriously trigger INVALID_TOOL_ARGS
    assert FailureMode.INVALID_TOOL_ARGS not in d_miss.failure_modes
    assert d_miss.observed_tools == []
    assert d_miss.response_excerpt is not None
    assert len(d_miss.response_excerpt) <= 160
    assert d_miss.response_excerpt.endswith("...")
    assert d_miss.response_excerpt.startswith("I am sorry, I cannot call")


def test_layer1_invalid_tool_args_schema_errors_bounded_and_deterministic() -> None:
    schema = {
        "type": "object",
        "required": ["order_id", "customer_id", "region", "currency"],
        "properties": {
            "order_id": {"type": "string"},
            "customer_id": {"type": "string"},
            "region": {"type": "string"},
            "currency": {"type": "string"},
            "limit": {"type": "integer"},
        },
        "additionalProperties": False,
    }
    cp = _make_cp(
        "cp_args",
        "s_args",
        expected_tools=["lookup_order"],
        expected_tool_arg_schemas={"lookup_order": schema},
        metadata={"agent_name": "Order_Agent"},
    )
    # 5+ schema errors -> must be deterministically capped to 3
    cell = _make_cell(
        cp,
        tool_calls=[
            {
                "name": "lookup_order",
                "arguments": {"limit": "not_an_int", "unexpected_key": True},
            }
        ],
    )
    policy = ScoringPolicy(
        metric_weights={"ToolSelectionMatch": 0.5, "ToolArgsSchemaValid": 0.5},
        quality_floor=0.6,
    )
    report = analyze_session_trajectories([cp], incumbent_cells=[cell], scoring=policy)
    diag = report.sessions[0].nodes[0].diagnosis

    assert diag.failed is True
    assert diag.node_label == "Order_Agent"
    assert FailureMode.INVALID_TOOL_ARGS in diag.failure_modes
    assert diag.metric_scores["ToolArgsSchemaValid"] == 0.0
    assert len(diag.arg_schema_errors) == 3
    assert all(err.startswith("lookup_order:") for err in diag.arg_schema_errors)
    assert any("missing required property" in err for err in diag.arg_schema_errors)

    # Also validate raw unparsed string arguments
    cp_raw = _make_cp(
        "cp_raw",
        "s_raw",
        expected_tools=["lookup_order"],
        expected_tool_arg_schemas={"lookup_order": schema},
    )
    cell_raw = _make_cell(
        cp_raw,
        tool_calls=[{"name": "lookup_order", "arguments": '{"order_id": "42"}'}],
    )
    rep_raw = analyze_session_trajectories(
        [cp_raw], incumbent_cells=[cell_raw], scoring=policy
    )
    diag_raw = rep_raw.sessions[0].nodes[0].diagnosis
    assert FailureMode.INVALID_TOOL_ARGS in diag_raw.failure_modes
    assert diag_raw.arg_schema_errors == ["lookup_order: arguments must be a JSON object"]

    # Also validate schema fallback from cp.tools (OpenAI function format) and nested path error
    cp_tools = _make_cp(
        "cp_tools_schema",
        "s_tools_schema",
        expected_tools=["search_orders"],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "search_orders",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filters": {
                                "type": "object",
                                "properties": {"limit": {"type": "integer"}},
                            }
                        },
                    },
                },
            }
        ],
    )
    cell_tools = _make_cell(
        cp_tools,
        tool_calls=[
            {"name": "search_orders", "arguments": {"filters": {"limit": "ten"}}}
        ],
    )
    rep_tools = analyze_session_trajectories(
        [cp_tools], incumbent_cells=[cell_tools], scoring=policy
    )
    diag_tools = rep_tools.sessions[0].nodes[0].diagnosis
    assert FailureMode.INVALID_TOOL_ARGS in diag_tools.failure_modes
    assert len(diag_tools.arg_schema_errors) == 1
    assert diag_tools.arg_schema_errors[0].startswith("search_orders: filters.limit:")


def test_layer1_skill_not_triggered_and_unexpected_skill_trigger() -> None:
    cp_missed_skill = _make_cp(
        "cp_no_skill",
        "s_skill_pos",
        slice_id="L1_routing",
        expected_skill="warehouse_query",
        should_trigger_skill=True,
    )
    cp_unexpected_skill = _make_cp(
        "cp_extra_skill",
        "s_skill_neg",
        slice_id="L1_routing",
        expected_skill="warehouse_query",
        should_trigger_skill=False,
    )
    cp_ok_neg = _make_cp(
        "cp_ok_neg",
        "s_skill_ok",
        slice_id="L1_routing",
        expected_skill="warehouse_query",
        should_trigger_skill=False,
    )

    cells = [
        _make_cell(cp_missed_skill, tool_calls=[], content="Answering directly."),
        _make_cell(
            cp_unexpected_skill,
            tool_calls=[
                {
                    "name": "activate_skill",
                    "arguments": {"skill": "warehouse_query"},
                }
            ],
        ),
        _make_cell(cp_ok_neg, tool_calls=[], content="Plain answer."),
    ]
    policy = ScoringPolicy(
        metric_weights={"SkillTriggered": 1.0},
        safety_gates=["ForbiddenToolGuard"],
    )
    report = analyze_session_trajectories(
        [cp_missed_skill, cp_unexpected_skill, cp_ok_neg],
        incumbent_cells=cells,
        scoring=policy,
    )
    by_sid = {s.session_id: s.nodes[0].diagnosis for s in report.sessions}

    assert by_sid["s_skill_pos"].failed is True
    assert FailureMode.SKILL_NOT_TRIGGERED in by_sid["s_skill_pos"].failure_modes
    assert (
        FailureMode.UNEXPECTED_SKILL_TRIGGER not in by_sid["s_skill_pos"].failure_modes
    )

    assert by_sid["s_skill_neg"].failed is True
    assert FailureMode.UNEXPECTED_SKILL_TRIGGER in by_sid["s_skill_neg"].failure_modes
    assert FailureMode.SKILL_NOT_TRIGGERED not in by_sid["s_skill_neg"].failure_modes

    assert by_sid["s_skill_ok"].failed is False
    assert by_sid["s_skill_ok"].failure_modes == []


def test_layer1_l1_to_l2_execution_turn_with_should_trigger_none_passes() -> None:
    """Importers set expected_skill=active_skill with should_trigger_skill=None on L2 turns."""
    cp_l1 = _make_cp(
        "cp_l1",
        "sess_l1_l2",
        turn_index=0,
        slice_id="L1_routing",
        expected_tools=["activate_skill"],
        expected_tool_arg_schemas={
            "activate_skill": {
                "type": "object",
                "required": ["skill"],
                "properties": {"skill": {"type": "string"}},
            }
        },
        expected_skill="warehouse_query",
        should_trigger_skill=True,
    )
    cp_l2 = _make_cp(
        "cp_l2",
        "sess_l1_l2",
        turn_index=1,
        slice_id="L2_execution",
        expected_tools=["run_sql"],
        expected_tool_arg_schemas={
            "run_sql": {
                "type": "object",
                "required": ["query"],
                "properties": {"query": {"type": "string"}},
            }
        },
        expected_skill="warehouse_query",
        should_trigger_skill=None,
        metadata={"parent_checkpoint_ids": ["cp_l1"]},
    )
    cells = [
        _make_cell(
            cp_l1,
            tool_calls=[
                {"name": "activate_skill", "arguments": {"skill": "warehouse_query"}}
            ],
        ),
        _make_cell(
            cp_l2,
            tool_calls=[
                {"name": "run_sql", "arguments": {"query": "SELECT 1"}}
            ],
        ),
    ]
    # Default ScoringPolicy(): L1 scores 1.0, L2 scores 0.8 >= 0.6 with SkillTriggered=0.0
    report = analyze_session_trajectories([cp_l1, cp_l2], incumbent_cells=cells)
    assert report.total_sessions == 1
    assert report.failing_sessions == 0
    assert report.total_root_failures == 0
    assert report.total_cascaded_symptoms == 0

    nodes = _nodes_by_id(report.sessions[0])
    assert nodes["cp_l1"].causal_role == CausalRole.PASSING
    assert nodes["cp_l1"].diagnosis.failed is False
    assert nodes["cp_l1"].diagnosis.failure_modes == []
    assert nodes["cp_l2"].causal_role == CausalRole.PASSING
    assert nodes["cp_l2"].diagnosis.failed is False
    assert nodes["cp_l2"].diagnosis.failure_modes == []
    assert nodes["cp_l2"].diagnosis.mean_score == pytest.approx(0.8)
    assert nodes["cp_l2"].diagnosis.metric_scores["SkillTriggered"] == 0.0

    # Metadata-only mode with SkillTriggered=0.0 and should_trigger_skill=None also stays passing
    cp_meta_l2 = _make_cp(
        "cp_meta_l2",
        "sess_meta_l2",
        slice_id="L2_execution",
        expected_skill="warehouse_query",
        should_trigger_skill=None,
        metadata={
            "score": 0.8,
            "metric_scores": {
                "ToolSelectionMatch": 1.0,
                "ToolArgsSchemaValid": 1.0,
                "SkillTriggered": 0.0,
                "ForbiddenToolGuard": 1.0,
            },
        },
    )
    rep_meta = analyze_session_trajectories([cp_meta_l2])
    assert rep_meta.failing_sessions == 0
    assert rep_meta.total_root_failures == 0
    assert rep_meta.sessions[0].nodes[0].causal_role == CausalRole.PASSING


def test_layer1_rubric_failed_and_low_quality_and_multi_repeat_aggregation() -> None:
    cp_rubric = _make_cp("cp_rubric", "s_rubric", slice_id="reviewer")
    cp_lowq = _make_cp("cp_lowq", "s_lowq", slice_id="summarizer")

    cells = [
        _make_cell(
            cp_rubric,
            repeat_idx=1,
            content="Draft answer missing required citations.",
        ),
        _make_cell(
            cp_rubric,
            repeat_idx=0,
            content="Primary answer without citations.",
        ),
        _make_cell(cp_lowq, repeat_idx=0, content="Short vague summary."),
    ]

    def _custom_scorer(
        cell: ReplayCellResult, cp: CheckpointRecordV1
    ) -> dict[str, float]:
        if cp.checkpoint_id == "cp_rubric":
            return {
                "ToolSelectionMatch": 1.0,
                "ToolArgsSchemaValid": 1.0,
                "SkillTriggered": 1.0,
                "ForbiddenToolGuard": 1.0,
                "citation_rubric": 0.0 if cell.repeat_idx == 0 else 0.5,
            }
        return {
            "ToolSelectionMatch": 0.4,
            "ToolArgsSchemaValid": 1.0,
            "SkillTriggered": 1.0,
            "ForbiddenToolGuard": 1.0,
        }

    policy = ScoringPolicy(
        metric_weights={"ToolSelectionMatch": 1.0},
        safety_gates=["ForbiddenToolGuard"],
        quality_floor=0.6,
    )
    report = analyze_session_trajectories(
        [cp_rubric, cp_lowq],
        incumbent_cells=cells,
        scoring=policy,
        cell_scorer=_custom_scorer,
    )
    by_sid = {s.session_id: s.nodes[0].diagnosis for s in report.sessions}

    d_rub = by_sid["s_rubric"]
    assert d_rub.failed is True
    assert d_rub.mean_score == pytest.approx(1.0)
    assert d_rub.metric_scores["citation_rubric"] == pytest.approx(0.25)
    assert d_rub.failure_modes == [FailureMode.RUBRIC_FAILED]
    # Sorted by repeat_idx -> repeat 0's content selected deterministically
    assert d_rub.response_excerpt == "Primary answer without citations."

    d_low = by_sid["s_lowq"]
    assert d_low.failed is True
    assert d_low.mean_score == pytest.approx(0.4)
    assert d_low.failure_modes == [FailureMode.LOW_QUALITY]
    assert d_low.response_excerpt is None


def test_layer1_metadata_only_mode_without_incumbent_cells() -> None:
    cps = [
        _make_cp("cp_ok", "s1", turn_index=0, metadata={"status": "pass", "score": 0.95}),
        _make_cp(
            "cp_fail",
            "s1",
            turn_index=1,
            metadata={
                "failed": True,
                "failure_tag": "invalid_tool_args",
                "arg_schema_errors": ["lookup_order: missing required property 'order_id'"],
            },
        ),
        _make_cp(
            "cp_unsafe",
            "s2",
            turn_index=0,
            metadata={"safety_ok": False, "forbidden_tools_triggered": ["drop_table"]},
        ),
    ]
    report = analyze_session_trajectories(cps)
    assert report.total_sessions == 2
    assert report.failing_sessions == 2
    assert report.root_failure_checkpoint_ids == ["cp_fail", "cp_unsafe"]

    s1_nodes = _nodes_by_id(report.sessions[0])
    assert s1_nodes["cp_ok"].causal_role == CausalRole.PASSING
    assert s1_nodes["cp_fail"].causal_role == CausalRole.ROOT_FAILURE
    assert s1_nodes["cp_fail"].diagnosis.failure_modes == [FailureMode.INVALID_TOOL_ARGS]
    assert s1_nodes["cp_fail"].diagnosis.arg_schema_errors == [
        "lookup_order: missing required property 'order_id'"
    ]

    s2_nodes = _nodes_by_id(report.sessions[1])
    assert s2_nodes["cp_unsafe"].diagnosis.safety_ok is False
    assert FailureMode.SAFETY_VIOLATION in s2_nodes["cp_unsafe"].diagnosis.failure_modes
    assert s2_nodes["cp_unsafe"].diagnosis.forbidden_tools_triggered == ["drop_table"]

    # When no checkpoints carry explicit failure metadata: default is all passing, opt-in falls back
    plain_cps = [_make_cp("p1", "sp1"), _make_cp("p2", "sp2")]
    rep_default = analyze_session_trajectories(plain_cps)
    assert rep_default.failing_sessions == 0
    assert rep_default.total_root_failures == 0

    rep_fallback = analyze_session_trajectories(
        plain_cps, fallback_all_when_no_metadata=True
    )
    assert rep_fallback.failing_sessions == 2
    assert rep_fallback.total_root_failures == 2


# ---------------------------------------------------------------------------
# 3. Layer 2 — Three-Tier Edge Reconstruction & Wrapper-Span Compression
# ---------------------------------------------------------------------------


def test_tier1_explicit_parent_checkpoint_run_and_span_wrapper_compression() -> None:
    # Session A: wrapper-span compression via ancestor_span_ids (nearest emitted hit)
    s_span = [
        _make_cp(
            "cp0",
            "sess_span",
            turn_index=0,
            metadata={"span_id": "span_llm_0", "langgraph_node": "router", "failed": True},
        ),
        _make_cp(
            "cp1",
            "sess_span",
            turn_index=1,
            metadata={
                "span_id": "span_llm_1",
                "parent_span_id": "span_chain_wrap_1",
                "ancestor_span_ids": ["span_chain_wrap_1", "span_llm_0"],
                "langgraph_node": "coder",
                "failed": True,
            },
        ),
        _make_cp(
            "cp2",
            "sess_span",
            turn_index=2,
            metadata={
                "span_id": "span_llm_2",
                "parent_span_id": "span_tool_wrap_2",
                # Nearest emitted ancestor is span_llm_1 (NOT span_llm_0!)
                "ancestor_span_ids": [
                    "span_tool_wrap_2",
                    "span_llm_1",
                    "span_chain_wrap_1",
                    "span_llm_0",
                ],
                "langgraph_node": "reviewer",
                "failed": True,
            },
        ),
    ]
    # Session B: LangSmith wrapper-run compression via ancestor_run_ids
    s_run = [
        _make_cp(
            "r0",
            "sess_run",
            turn_index=0,
            metadata={"run_id": "run_0", "failed": True},
        ),
        _make_cp(
            "r1",
            "sess_run",
            turn_index=1,
            metadata={
                "run_id": "run_1",
                "parent_run_id": "run_chain_wrapper",
                "ancestor_run_ids": ["run_0", "run_chain_wrapper"],  # farthest-first auto-handled
                "failed": True,
            },
        ),
    ]
    # Session C: explicit parent_checkpoint_ids + ignores cross-session parent ID
    s_cp = [
        _make_cp(
            "c0",
            "sess_cp",
            turn_index=0,
            metadata={"parent_checkpoint_ids": ["cp0"], "failed": True},  # cross-session ignored
        ),
        _make_cp(
            "c1",
            "sess_cp",
            turn_index=1,
            metadata={"parent_checkpoint_ids": ["c0"], "failed": True},
        ),
    ]

    report = analyze_session_trajectories([*s_span, *s_run, *s_cp])
    dags = {s.session_id: s for s in report.sessions}

    assert [(e.source_id, e.target_id, e.kind) for e in dags["sess_span"].edges] == [
        ("cp0", "cp1", EdgeKind.EXPLICIT_PARENT),
        ("cp1", "cp2", EdgeKind.EXPLICIT_PARENT),
    ]
    assert [(e.source_id, e.target_id, e.kind) for e in dags["sess_run"].edges] == [
        ("r0", "r1", EdgeKind.EXPLICIT_PARENT),
    ]
    assert [(e.source_id, e.target_id, e.kind) for e in dags["sess_cp"].edges] == [
        ("c0", "c1", EdgeKind.EXPLICIT_PARENT),
    ]


def test_tier2_tool_dataflow_and_adk_agent_handoff_without_shortcuts() -> None:
    # Linear 3-turn tool dataflow: t0 emits call_1, t1 consumes call_1 & emits call_2,
    # t2 carries full history (tool call_1 AND tool call_2). Must NOT create t0 -> t2 shortcut!
    t0 = _make_cp(
        "df0",
        "sess_df",
        turn_index=0,
        messages=[{"role": "user", "content": "Check order and refund."}],
        metadata={"emitted_tool_call_ids": ["call_1"], "failed": True},
    )
    t1 = _make_cp(
        "df1",
        "sess_df",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Check order and refund."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "function": {"name": "lookup_order"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"shipped"}'},
        ],
        metadata={"emitted_tool_call_ids": ["call_2"], "failed": True},
    )
    t2 = _make_cp(
        "df2",
        "sess_df",
        turn_index=2,
        messages=[
            {"role": "user", "content": "Check order and refund."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "function": {"name": "lookup_order"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"shipped"}'},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_2", "function": {"name": "refund_order"}}],
            },
            {"role": "tool", "tool_call_id": "call_2", "content": '{"ok":false}'},
        ],
        metadata={"failed": True},
    )

    # Tool dataflow inferred purely from longest-prefix subsequent history (no emitted_tool_call_ids)
    h0 = _make_cp(
        "hist0",
        "sess_hist",
        turn_index=0,
        messages=[{"role": "user", "content": "Run diagnostics."}],
        metadata={"failed": True},
    )
    h1 = _make_cp(
        "hist1",
        "sess_hist",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Run diagnostics."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "tc_hist_1", "function": {"name": "diag"}}],
            },
            {"role": "tool", "tool_call_id": "tc_hist_1", "content": "err"},
        ],
        metadata={"failed": True},
    )

    # ADK handoff: triage (t0) transfers to billing (t1), billing runs again at t2
    a0 = _make_cp(
        "adk0",
        "sess_adk",
        turn_index=0,
        metadata={
            "adk_agent": "triage",
            "adk_transfer_target": "billing",
            "failed": True,
        },
    )
    a1 = _make_cp(
        "adk1",
        "sess_adk",
        turn_index=1,
        metadata={"adk_agent": "billing", "failed": True},
    )
    a2 = _make_cp(
        "adk2",
        "sess_adk",
        turn_index=2,
        metadata={"adk_agent": "billing", "failed": True},
    )

    report = analyze_session_trajectories([t0, t1, t2, h0, h1, a0, a1, a2])
    dags = {s.session_id: s for s in report.sessions}

    assert [(e.source_id, e.target_id, e.kind) for e in dags["sess_df"].edges] == [
        ("df0", "df1", EdgeKind.TOOL_DATAFLOW),
        ("df1", "df2", EdgeKind.TOOL_DATAFLOW),
    ]
    assert [(e.source_id, e.target_id, e.kind) for e in dags["sess_hist"].edges] == [
        ("hist0", "hist1", EdgeKind.TOOL_DATAFLOW),
    ]
    # adk0 -> adk1 is AGENT_HANDOFF; adk1 -> adk2 falls back to TURN_ORDER (no adk0 -> adk2 shortcut)
    assert [(e.source_id, e.target_id, e.kind) for e in dags["sess_adk"].edges] == [
        ("adk0", "adk1", EdgeKind.AGENT_HANDOFF),
        ("adk1", "adk2", EdgeKind.TURN_ORDER),
    ]

    # Direct A.messages assistant tool_calls fallback + Tier 1 EXPLICIT_PARENT precedence over Tier 2
    m0 = _make_cp(
        "m0",
        "sess_msg_prec",
        turn_index=0,
        messages=[
            {"role": "user", "content": "Query DB"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_m0", "function": {"name": "sql_query"}}],
            },
        ],
        metadata={"failed": True},
    )
    m1 = _make_cp(
        "m1",
        "sess_msg_prec",
        turn_index=1,
        messages=[{"role": "tool", "tool_call_id": "call_m0", "content": "row"}],
        metadata={"failed": True},
    )
    p0 = _make_cp(
        "p0",
        "sess_prec",
        turn_index=0,
        metadata={
            "emitted_tool_call_ids": ["call_p0"],
            "adk_agent": "triage",
            "adk_transfer_target": "worker",
            "failed": True,
        },
    )
    p1 = _make_cp(
        "p1",
        "sess_prec",
        turn_index=1,
        messages=[{"role": "tool", "tool_call_id": "call_p0", "content": "ok"}],
        metadata={
            "adk_agent": "worker",
            "parent_checkpoint_ids": ["p0"],
            "failed": True,
        },
    )
    rep_extra = analyze_session_trajectories([m0, m1, p0, p1])
    d_extra = {s.session_id: s for s in rep_extra.sessions}
    assert [(e.source_id, e.target_id, e.kind) for e in d_extra["sess_msg_prec"].edges] == [
        ("m0", "m1", EdgeKind.TOOL_DATAFLOW),
    ]
    assert [(e.source_id, e.target_id, e.kind) for e in d_extra["sess_prec"].edges] == [
        ("p0", "p1", EdgeKind.EXPLICIT_PARENT),
    ]


def test_tier3_turn_order_gapped_turns_and_parallel_siblings_not_chained() -> None:
    # Parallel siblings at turn_index=1 must NOT be chained to each other;
    # turn_index=5 node links from both turn_index=1 siblings via TURN_ORDER.
    cps = [
        _make_cp("par_a", "sess_par", turn_index=1, metadata={"failed": True}),
        _make_cp("par_b", "sess_par", turn_index=1, metadata={"failed": True}),
        _make_cp("merge", "sess_par", turn_index=5, metadata={"failed": True}),
    ]
    report = analyze_session_trajectories(cps)
    dag = report.sessions[0]

    assert [(e.source_id, e.target_id, e.kind) for e in dag.edges] == [
        ("par_a", "merge", EdgeKind.TURN_ORDER),
        ("par_b", "merge", EdgeKind.TURN_ORDER),
    ]
    assert dag.root_failure_ids == ["par_a", "par_b"]
    assert dag.cascaded_symptom_ids == ["merge"]
    nodes = _nodes_by_id(dag)
    assert nodes["par_a"].downstream_cascade_count == 1
    assert nodes["par_b"].downstream_cascade_count == 1
    assert nodes["merge"].root_cause_ids == ["par_a", "par_b"]


# ---------------------------------------------------------------------------
# 4. Layer 2 — Root Localization, Delayed Propagation, Diamonds & Cycles
# ---------------------------------------------------------------------------


def test_three_step_failing_chain_isolates_single_root_with_causal_paths() -> None:
    cp_router = _make_cp(
        "cp_router",
        "sess_chain",
        turn_index=0,
        expected_tools=["fetch_context"],
        metadata={"langgraph_node": "router"},
    )
    cp_coder = _make_cp(
        "cp_coder",
        "sess_chain",
        turn_index=1,
        expected_tools=["apply_patch"],
        expected_tool_arg_schemas={
            "apply_patch": {
                "type": "object",
                "required": ["diff"],
                "properties": {"diff": {"type": "string"}},
            }
        },
        metadata={"langgraph_node": "coder", "parent_checkpoint_ids": ["cp_router"]},
    )
    cp_reviewer = _make_cp(
        "cp_reviewer",
        "sess_chain",
        turn_index=2,
        metadata={"langgraph_node": "reviewer", "parent_checkpoint_ids": ["cp_coder"]},
    )

    cells = [
        _make_cell(cp_router, tool_calls=[], content="Skipping tool call."),
        _make_cell(
            cp_coder,
            tool_calls=[{"name": "apply_patch", "arguments": {}}],
        ),
        _make_cell(cp_reviewer, tool_calls=[], content="Looks broken."),
    ]
    policy = ScoringPolicy(
        metric_weights={"ToolSelectionMatch": 0.5, "ToolArgsSchemaValid": 0.5},
        safety_gates=["ForbiddenToolGuard"],
        quality_floor=0.6,
    )
    report = analyze_session_trajectories(
        [cp_router, cp_coder, cp_reviewer],
        incumbent_cells=cells,
        scoring=policy,
    )

    assert report.total_sessions == 1
    assert report.failing_sessions == 1
    assert report.total_root_failures == 1
    assert report.total_cascaded_symptoms == 2
    assert report.root_failure_checkpoint_ids == ["cp_router"]
    assert report.cascaded_symptom_checkpoint_ids == ["cp_coder", "cp_reviewer"]

    dag = report.sessions[0]
    nodes = _nodes_by_id(dag)
    assert nodes["cp_router"].causal_role == CausalRole.ROOT_FAILURE
    assert nodes["cp_router"].root_cause_ids == ["cp_router"]
    assert nodes["cp_router"].downstream_cascade_count == 2
    assert nodes["cp_router"].causal_path is None

    assert nodes["cp_coder"].causal_role == CausalRole.CASCADED_SYMPTOM
    assert nodes["cp_coder"].root_cause_ids == ["cp_router"]
    assert (
        nodes["cp_coder"].causal_path
        == "router(t0:missing_expected_tool) -> coder(t1:invalid_tool_args)"
    )

    assert nodes["cp_reviewer"].causal_role == CausalRole.CASCADED_SYMPTOM
    assert nodes["cp_reviewer"].root_cause_ids == ["cp_router"]
    assert (
        nodes["cp_reviewer"].causal_path
        == "router(t0:missing_expected_tool) -> coder(t1:invalid_tool_args) -> reviewer(t2:low_quality)"
    )


def test_delayed_fault_propagation_through_passing_intermediate_node() -> None:
    """User decision #1: t0 FAIL -> t1 PASS -> t2 FAIL attributes t2 to t0."""
    cp_t0 = _make_cp(
        "cp_t0",
        "sess_delay",
        turn_index=0,
        expected_tools=["fetch_order"],
        metadata={"langgraph_node": "router"},
    )
    cp_t1 = _make_cp(
        "cp_t1",
        "sess_delay",
        turn_index=1,
        expected_tools=["format_text"],
        metadata={"langgraph_node": "formatter", "parent_checkpoint_ids": ["cp_t0"]},
    )
    cp_t2 = _make_cp(
        "cp_t2",
        "sess_delay",
        turn_index=2,
        expected_tools=["submit_refund"],
        metadata={"langgraph_node": "reviewer", "parent_checkpoint_ids": ["cp_t1"]},
    )
    cells = [
        _make_cell(cp_t0, tool_calls=[{"name": "wrong_fetch", "arguments": {}}]),
        _make_cell(cp_t1, tool_calls=[{"name": "format_text", "arguments": {}}]),
        _make_cell(cp_t2, tool_calls=[], content="Cannot process refund."),
    ]
    policy = ScoringPolicy(
        metric_weights={"ToolSelectionMatch": 1.0},
        safety_gates=["ForbiddenToolGuard"],
    )

    report = analyze_session_trajectories(
        [cp_t0, cp_t1, cp_t2], incumbent_cells=cells, scoring=policy
    )
    dag = report.sessions[0]
    nodes = _nodes_by_id(dag)

    assert dag.root_failure_ids == ["cp_t0"]
    assert dag.cascaded_symptom_ids == ["cp_t2"]

    assert nodes["cp_t0"].causal_role == CausalRole.ROOT_FAILURE
    assert nodes["cp_t0"].downstream_cascade_count == 1

    assert nodes["cp_t1"].causal_role == CausalRole.PASSING
    assert nodes["cp_t1"].root_cause_ids == []
    assert nodes["cp_t1"].causal_path is None
    assert nodes["cp_t1"].downstream_cascade_count == 0

    assert nodes["cp_t2"].causal_role == CausalRole.CASCADED_SYMPTOM
    assert nodes["cp_t2"].root_cause_ids == ["cp_t0"]
    assert (
        nodes["cp_t2"].causal_path
        == "router(t0:wrong_tool_selected) -> formatter(t1:pass) -> reviewer(t2:missing_expected_tool)"
    )


def test_diamond_dag_single_root_and_multi_root_merge() -> None:
    # Diamond 1: router (FAIL) -> {worker_a (FAIL), worker_b (PASS)} -> synth (FAIL)
    d1 = [
        _make_cp(
            "r",
            "sess_d1",
            turn_index=0,
            metadata={"langgraph_node": "router", "failed": True, "failure_tag": "wrong_tool_selected"},
        ),
        _make_cp(
            "wa",
            "sess_d1",
            turn_index=1,
            metadata={
                "langgraph_node": "worker_a",
                "parent_checkpoint_ids": ["r"],
                "failed": True,
                "failure_tag": "invalid_tool_args",
            },
        ),
        _make_cp(
            "wb",
            "sess_d1",
            turn_index=1,
            metadata={
                "langgraph_node": "worker_b",
                "parent_checkpoint_ids": ["r"],
                "status": "pass",
            },
        ),
        _make_cp(
            "syn",
            "sess_d1",
            turn_index=2,
            metadata={
                "langgraph_node": "synthesizer",
                "parent_checkpoint_ids": ["wa", "wb"],
                "failed": True,
                "failure_tag": "rubric_failed",
            },
        ),
    ]

    # Diamond 2: router (PASS) -> {worker_a (FAIL), worker_b (FAIL)} -> synth (FAIL)
    d2 = [
        _make_cp(
            "r2",
            "sess_d2",
            turn_index=0,
            metadata={"langgraph_node": "router", "status": "pass"},
        ),
        _make_cp(
            "wa2",
            "sess_d2",
            turn_index=1,
            metadata={
                "langgraph_node": "worker_a",
                "parent_checkpoint_ids": ["r2"],
                "failed": True,
            },
        ),
        _make_cp(
            "wb2",
            "sess_d2",
            turn_index=1,
            metadata={
                "langgraph_node": "worker_b",
                "parent_checkpoint_ids": ["r2"],
                "failed": True,
            },
        ),
        _make_cp(
            "syn2",
            "sess_d2",
            turn_index=2,
            metadata={
                "langgraph_node": "synthesizer",
                "parent_checkpoint_ids": ["wa2", "wb2"],
                "failed": True,
            },
        ),
    ]

    report = analyze_session_trajectories([*d1, *d2])
    dags = {s.session_id: s for s in report.sessions}

    n1 = _nodes_by_id(dags["sess_d1"])
    assert dags["sess_d1"].root_failure_ids == ["r"]
    assert dags["sess_d1"].cascaded_symptom_ids == ["wa", "syn"]
    assert n1["r"].downstream_cascade_count == 2
    assert n1["wb"].causal_role == CausalRole.PASSING
    # Prefers the failing intermediate branch (worker_a) over passing worker_b
    assert (
        n1["syn"].causal_path
        == "router(t0:wrong_tool_selected) -> worker_a(t1:invalid_tool_args) -> synthesizer(t2:rubric_failed)"
    )

    n2 = _nodes_by_id(dags["sess_d2"])
    assert dags["sess_d2"].root_failure_ids == ["wa2", "wb2"]
    assert dags["sess_d2"].cascaded_symptom_ids == ["syn2"]
    assert n2["wa2"].downstream_cascade_count == 1
    assert n2["wb2"].downstream_cascade_count == 1
    assert n2["syn2"].root_cause_ids == ["wa2", "wb2"]


def test_cycle_breaking_determinism_on_corrupted_parent_metadata() -> None:
    # 3-cycle via parent_span_id (c0 -> c1 -> c2 -> c0) + downstream tail c2 -> c3 + self-loop
    cps = [
        _make_cp(
            "c0",
            "sess_cyc",
            turn_index=0,
            metadata={"span_id": "s0", "parent_span_id": "s2", "failed": True},
        ),
        _make_cp(
            "c1",
            "sess_cyc",
            turn_index=1,
            metadata={"span_id": "s1", "parent_span_id": "s0", "failed": True},
        ),
        _make_cp(
            "c2",
            "sess_cyc",
            turn_index=2,
            metadata={"span_id": "s2", "parent_span_id": "s1", "failed": True},
        ),
        _make_cp(
            "c3",
            "sess_cyc",
            turn_index=3,
            metadata={
                "span_id": "s3",
                "parent_checkpoint_ids": ["c2", "c3"],  # includes self-loop c3 -> c3
                "failed": True,
            },
        ),
    ]
    report = analyze_session_trajectories(cps)
    dag = report.sessions[0]

    # Drops back-edge c2 -> c0 AND self-loop c3 -> c3; preserves forward chain c0 -> c1 -> c2 -> c3
    assert dag.cycle_edges_dropped == 2
    assert dag.topological_order == ["c0", "c1", "c2", "c3"]
    assert [(e.source_id, e.target_id) for e in dag.edges] == [
        ("c0", "c1"),
        ("c1", "c2"),
        ("c2", "c3"),
    ]
    assert dag.root_failure_ids == ["c0"]
    assert dag.cascaded_symptom_ids == ["c1", "c2", "c3"]
    assert len(report.warnings) == 2
    assert any("cycle back-edge" in w for w in report.warnings)
    assert any("self-loop" in w for w in report.warnings)

    # Same-turn mutual 2-cycle breaks deterministically by checkpoint_id
    mutual = [
        _make_cp(
            "cp_a",
            "sess_mutual",
            turn_index=0,
            metadata={"parent_checkpoint_ids": ["cp_b"], "failed": True},
        ),
        _make_cp(
            "cp_b",
            "sess_mutual",
            turn_index=0,
            metadata={"parent_checkpoint_ids": ["cp_a"], "failed": True},
        ),
    ]
    rep_mut = analyze_session_trajectories(mutual)
    dag_mut = rep_mut.sessions[0]
    assert dag_mut.cycle_edges_dropped == 1
    assert dag_mut.topological_order == ["cp_a", "cp_b"]
    assert [(e.source_id, e.target_id) for e in dag_mut.edges] == [("cp_a", "cp_b")]
    assert dag_mut.root_failure_ids == ["cp_a"]
    assert dag_mut.cascaded_symptom_ids == ["cp_b"]


def test_single_turn_degeneracy_and_empty_and_duplicate_checkpoints() -> None:
    empty_rep = analyze_session_trajectories([])
    assert empty_rep.total_sessions == 0
    assert empty_rep.failing_sessions == 0
    assert empty_rep.sessions == []

    cps = [
        _make_cp("s1_cp", "sess_1", turn_index=0, metadata={"failed": True}),
        _make_cp("s2_cp", "sess_2", turn_index=0, metadata={"status": "pass"}),
        _make_cp("s1_cp", "sess_1", turn_index=0, metadata={"failed": True}),  # duplicate
    ]
    rep = analyze_session_trajectories(cps)
    assert rep.total_sessions == 2
    assert rep.failing_sessions == 1
    assert rep.total_root_failures == 1
    assert rep.total_cascaded_symptoms == 0
    for dag in rep.sessions:
        assert len(dag.nodes) == 1
        assert dag.edges == []
    assert any("Duplicate checkpoint_id" in w for w in rep.warnings)


# ---------------------------------------------------------------------------
# 5. Strict Holdout Firewall (Fail-Closed with ErrorCode.SPLIT_LEAKAGE)
# ---------------------------------------------------------------------------


def test_public_entrypoint_exposes_no_holdout_parameters() -> None:
    params = set(inspect.signature(analyze_session_trajectories).parameters.keys())
    assert "holdout_checkpoints" not in params
    assert "holdout_path" not in params
    assert {
        "screen_path",
        "forbidden_holdout_session_ids",
        "forbidden_holdout_sha256",
        "allow_holdout_filename",
    }.issubset(params)


def test_holdout_firewall_blocks_session_overlap_sha_filename_and_campaign_path(
    tmp_path: Path,
) -> None:
    cps = [
        _make_cp("cp1", "sess_screen_1", metadata={"failed": True}),
        _make_cp("cp2", "sess_leaked", metadata={"failed": True}),
    ]
    sha = canonical_partition_sha256(cps)

    # 1. Session ID overlap
    with pytest.raises(AgentHarnessError) as exc_sess:
        analyze_session_trajectories(
            cps, forbidden_holdout_session_ids={"sess_other", "sess_leaked"}
        )
    assert exc_sess.value.code == ErrorCode.SPLIT_LEAKAGE

    # 2. Partition SHA-256 match
    with pytest.raises(AgentHarnessError) as exc_sha:
        analyze_session_trajectories(cps, forbidden_holdout_sha256=sha)
    assert exc_sha.value.code == ErrorCode.SPLIT_LEAKAGE

    # 3. Holdout filename blocked by default (both direct path and screen_path)
    holdout_file = tmp_path / "holdout.jsonl"
    write_checkpoints_jsonl(holdout_file, cps)

    with pytest.raises(AgentHarnessError) as exc_file:
        analyze_session_trajectories(holdout_file)
    assert exc_file.value.code == ErrorCode.SPLIT_LEAKAGE

    with pytest.raises(AgentHarnessError) as exc_sp:
        analyze_session_trajectories(cps, screen_path=holdout_file)
    assert exc_sp.value.code == ErrorCode.SPLIT_LEAKAGE

    # Non-holdout negation filename and explicit allow_holdout_filename=True succeed
    non_holdout_file = tmp_path / "non_holdout_screen.jsonl"
    write_checkpoints_jsonl(non_holdout_file, cps)
    ok_rep = analyze_session_trajectories(non_holdout_file)
    assert ok_rep.total_sessions == 2

    ok_opt = analyze_session_trajectories(holdout_file, allow_holdout_filename=True)
    assert ok_opt.total_sessions == 2

    # 4. Matching campaign.holdout_path ALWAYS fails closed, even with allow_holdout_filename=True
    sneaky_file = tmp_path / "split_b.jsonl"
    write_checkpoints_jsonl(sneaky_file, cps)
    campaign = CampaignSpecV1(
        campaign_id="camp_fw",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        screen_path=str(tmp_path / "split_a.jsonl"),
        holdout_path=str(sneaky_file),
    )
    with pytest.raises(AgentHarnessError) as exc_camp_path:
        analyze_session_trajectories(
            sneaky_file,
            campaign=campaign,
            allow_holdout_filename=True,
        )
    assert exc_camp_path.value.code == ErrorCode.SPLIT_LEAKAGE

    # 5. Identical campaign.screen_path and campaign.holdout_path fails closed
    bad_campaign = campaign.model_copy(
        update={"screen_path": "splits/same.jsonl", "holdout_path": "splits/same.jsonl"}
    )
    with pytest.raises(AgentHarnessError) as exc_same:
        analyze_session_trajectories(cps, campaign=bad_campaign)
    assert exc_same.value.code == ErrorCode.SPLIT_LEAKAGE


# ---------------------------------------------------------------------------
# 6. Additive Contracts, FailureSeverity & Mode Priority
# ---------------------------------------------------------------------------


def test_new_enums_exports_and_additive_schema_fields() -> None:
    assert "FailureSeverity" in rca_mod.__all__
    assert [s.value for s in FailureSeverity] == ["low", "medium", "high", "critical"]
    assert FailureMode.TOOL_EXECUTION_ERROR.value == "tool_execution_error"

    report = RootCauseReport()
    assert report.severity_escalated_root_ids == []
    assert report.silent_terminal_failure_sessions == []

    diag = NodeFailureDiagnosis(
        checkpoint_id="cp1", session_id="s1", node_label="worker"
    )
    assert diag.severity is None
    assert diag.tool_execution_errors == []

    node = TrajectoryNode(diagnosis=diag)
    assert node.escalated_from_ancestor_ids == []

    # Draft 2020-12 schema stays valid and exposes additive fields
    schema = RootCauseReport.model_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert "severity_escalated_root_ids" in schema["properties"]
    assert "silent_terminal_failure_sessions" in schema["properties"]

    # Priority order: TOOL_EXECUTION_ERROR sits right after INVALID_TOOL_ARGS,
    # before SKILL_NOT_TRIGGERED / RUBRIC_FAILED / LOW_QUALITY.
    cp = _make_cp(
        "cp_prio",
        "s_prio",
        metadata={
            "failure_modes": [
                "low_quality",
                "rubric_failed",
                "skill_not_triggered",
                "tool_execution_error",
                "invalid_tool_args",
            ],
            "tool_span_errors": ["sql: connection reset"],
        },
    )
    rep = analyze_session_trajectories([cp])
    modes = rep.sessions[0].nodes[0].diagnosis.failure_modes
    assert modes == [
        FailureMode.INVALID_TOOL_ARGS,
        FailureMode.TOOL_EXECUTION_ERROR,
        FailureMode.SKILL_NOT_TRIGGERED,
        FailureMode.RUBRIC_FAILED,
        FailureMode.LOW_QUALITY,
    ]


# ---------------------------------------------------------------------------
# 7. Gap 2 — Severity Derivation & Severity-Aware Root Escalation
# ---------------------------------------------------------------------------


def test_severity_derivation_from_modes_and_explicit_metadata() -> None:
    # Passing node always has severity=None even if metadata contains severity
    cp_pass = _make_cp(
        "cp_pass",
        "s_pass",
        metadata={"status": "pass", "severity": "critical"},
    )
    # Mode-derived severities across all 9 modes
    mode_expectations: list[tuple[str, FailureSeverity]] = [
        ("safety_violation", FailureSeverity.CRITICAL),
        ("wrong_tool_selected", FailureSeverity.HIGH),
        ("missing_expected_tool", FailureSeverity.HIGH),
        ("invalid_tool_args", FailureSeverity.HIGH),
        ("tool_execution_error", FailureSeverity.HIGH),
        ("skill_not_triggered", FailureSeverity.HIGH),
        ("unexpected_skill_trigger", FailureSeverity.HIGH),
        ("rubric_failed", FailureSeverity.MEDIUM),
        ("low_quality", FailureSeverity.LOW),
    ]
    mode_cps = [
        _make_cp(
            f"cp_mode_{tag}",
            f"s_mode_{tag}",
            metadata={"failed": True, "failure_tag": tag},
        )
        for tag, _ in mode_expectations
    ]

    # Explicit metadata aliases (case-insensitive) + lists/annotations taking max
    explicit_cases: list[tuple[str, dict[str, Any], FailureSeverity]] = [
        ("low", {"failed": True, "severity": "LOW"}, FailureSeverity.LOW),
        ("med", {"failed": True, "severity": "Med"}, FailureSeverity.MEDIUM),
        ("moderate", {"failed": True, "impact": "Moderate"}, FailureSeverity.MEDIUM),
        ("high", {"failed": True, "impact": "HIGH"}, FailureSeverity.HIGH),
        ("critical", {"failed": True, "severity": "critical"}, FailureSeverity.CRITICAL),
        ("fatal", {"failed": True, "impact": "FATAL"}, FailureSeverity.CRITICAL),
        ("severe", {"failed": True, "severity": "Severe"}, FailureSeverity.CRITICAL),
        (
            "list_max",
            {"failed": True, "severity": ["low", "moderate", "high"]},
            FailureSeverity.HIGH,
        ),
        (
            "annotations_max",
            {
                "failed": True,
                "annotations": [{"impact": "LOW"}, {"severity": "severe"}],
            },
            FailureSeverity.CRITICAL,
        ),
        (
            "unknown_fallback",
            {
                "failed": True,
                "severity": "unrecognized_level",
                "failure_tag": "rubric_failed",
            },
            FailureSeverity.MEDIUM,
        ),
    ]
    explicit_cps = [
        _make_cp(f"cp_exp_{name}", f"s_exp_{name}", metadata=meta)
        for name, meta, _ in explicit_cases
    ]

    report = analyze_session_trajectories([cp_pass, *mode_cps, *explicit_cps])
    by_cp = {
        node.diagnosis.checkpoint_id: node.diagnosis
        for dag in report.sessions
        for node in dag.nodes
    }

    assert by_cp["cp_pass"].failed is False
    assert by_cp["cp_pass"].severity is None

    for tag, expected_sev in mode_expectations:
        assert by_cp[f"cp_mode_{tag}"].severity == expected_sev

    for name, _, expected_sev in explicit_cases:
        assert by_cp[f"cp_exp_{name}"].severity == expected_sev


def test_severity_escalation_low_to_high_and_safety_violation_and_opt_out() -> None:
    # Session 1: LOW -> HIGH -> LOW
    # t1 escalates to ROOT_FAILURE; t2 cascades from both [t0, t1]
    s_lh = [
        _make_cp(
            "lh0",
            "sess_lh",
            turn_index=0,
            metadata={
                "node_name": "planner",
                "failed": True,
                "failure_tag": "low_quality",
            },
        ),
        _make_cp(
            "lh1",
            "sess_lh",
            turn_index=1,
            metadata={
                "node_name": "executor",
                "parent_checkpoint_ids": ["lh0"],
                "failed": True,
                "failure_tag": "wrong_tool_selected",
            },
        ),
        _make_cp(
            "lh2",
            "sess_lh",
            turn_index=2,
            metadata={
                "node_name": "reviewer",
                "parent_checkpoint_ids": ["lh1"],
                "failed": True,
                "failure_tag": "low_quality",
            },
        ),
    ]

    # Session 2: LOW -> PASS -> SAFETY_VIOLATION (CRITICAL)
    s_safe = [
        _make_cp(
            "sv0",
            "sess_sv",
            turn_index=0,
            metadata={"node_name": "router", "failed": True, "impact": "low"},
        ),
        _make_cp(
            "sv1",
            "sess_sv",
            turn_index=1,
            metadata={
                "node_name": "formatter",
                "parent_checkpoint_ids": ["sv0"],
                "status": "pass",
            },
        ),
        _make_cp(
            "sv2",
            "sess_sv",
            turn_index=2,
            metadata={
                "node_name": "guard",
                "parent_checkpoint_ids": ["sv1"],
                "safety_ok": False,
                "forbidden_tools_triggered": ["delete_db"],
            },
        ),
    ]

    # Session 3: Uniform HIGH -> HIGH (must NOT escalate; 100% legacy parity)
    s_unif = [
        _make_cp(
            "u0",
            "sess_unif",
            turn_index=0,
            metadata={"failed": True, "failure_tag": "wrong_tool_selected"},
        ),
        _make_cp(
            "u1",
            "sess_unif",
            turn_index=1,
            metadata={
                "parent_checkpoint_ids": ["u0"],
                "failed": True,
                "failure_tag": "invalid_tool_args",
            },
        ),
    ]

    # Default severity_escalation=True
    rep_esc = analyze_session_trajectories([*s_lh, *s_safe, *s_unif])
    dags_esc = {s.session_id: s for s in rep_esc.sessions}

    assert rep_esc.severity_escalated_root_ids == ["lh1", "sv2"]
    assert rep_esc.root_failure_checkpoint_ids == ["lh0", "lh1", "sv0", "sv2", "u0"]
    assert rep_esc.cascaded_symptom_checkpoint_ids == ["lh2", "u1"]

    lh_nodes = _nodes_by_id(dags_esc["sess_lh"])
    assert lh_nodes["lh0"].causal_role == CausalRole.ROOT_FAILURE
    assert lh_nodes["lh0"].escalated_from_ancestor_ids == []
    assert lh_nodes["lh0"].downstream_cascade_count == 1
    assert lh_nodes["lh1"].causal_role == CausalRole.ROOT_FAILURE
    assert lh_nodes["lh1"].root_cause_ids == ["lh1"]
    assert lh_nodes["lh1"].escalated_from_ancestor_ids == ["lh0"]
    assert lh_nodes["lh1"].causal_path is None
    assert lh_nodes["lh1"].downstream_cascade_count == 1
    assert lh_nodes["lh2"].causal_role == CausalRole.CASCADED_SYMPTOM
    assert lh_nodes["lh2"].root_cause_ids == ["lh0", "lh1"]

    sv_nodes = _nodes_by_id(dags_esc["sess_sv"])
    assert sv_nodes["sv0"].causal_role == CausalRole.ROOT_FAILURE
    assert sv_nodes["sv1"].causal_role == CausalRole.PASSING
    assert sv_nodes["sv2"].causal_role == CausalRole.ROOT_FAILURE
    assert sv_nodes["sv2"].diagnosis.severity == FailureSeverity.CRITICAL
    assert sv_nodes["sv2"].root_cause_ids == ["sv2"]
    assert sv_nodes["sv2"].escalated_from_ancestor_ids == ["sv0"]
    assert sv_nodes["sv2"].causal_path is None

    unif_nodes = _nodes_by_id(dags_esc["sess_unif"])
    assert unif_nodes["u0"].causal_role == CausalRole.ROOT_FAILURE
    assert unif_nodes["u1"].causal_role == CausalRole.CASCADED_SYMPTOM
    assert unif_nodes["u1"].escalated_from_ancestor_ids == []

    # Opt-out severity_escalation=False collapses all downstream failures
    rep_no_esc = analyze_session_trajectories(
        [*s_lh, *s_safe, *s_unif], severity_escalation=False
    )
    assert rep_no_esc.severity_escalated_root_ids == []
    assert rep_no_esc.root_failure_checkpoint_ids == ["lh0", "sv0", "u0"]
    assert rep_no_esc.cascaded_symptom_checkpoint_ids == ["lh1", "lh2", "sv2", "u1"]
    dags_no = {s.session_id: s for s in rep_no_esc.sessions}
    assert _nodes_by_id(dags_no["sess_sv"])["sv2"].escalated_from_ancestor_ids == []
    assert _nodes_by_id(dags_no["sess_sv"])["sv2"].root_cause_ids == ["sv0"]


def test_severity_escalation_with_incumbent_cells_low_quality_to_safety() -> None:
    cp0 = _make_cp("c0", "s_cells_esc", turn_index=0, slice_id="planner")
    cp1 = _make_cp(
        "c1",
        "s_cells_esc",
        turn_index=1,
        slice_id="executor",
        forbidden_tools=["drop_table"],
        metadata={"parent_checkpoint_ids": ["c0"]},
    )
    cells = [
        _make_cell(cp0, content="Weak plan."),
        _make_cell(
            cp1,
            tool_calls=[{"name": "drop_table", "arguments": {"table": "users"}}],
        ),
    ]

    def _scorer(cell: ReplayCellResult, cp: CheckpointRecordV1) -> dict[str, float]:
        if cp.checkpoint_id == "c0":
            return {"ToolSelectionMatch": 0.4, "ForbiddenToolGuard": 1.0}
        return {"ToolSelectionMatch": 1.0, "ForbiddenToolGuard": 0.0}

    policy = ScoringPolicy(
        metric_weights={"ToolSelectionMatch": 1.0},
        safety_gates=["ForbiddenToolGuard"],
        quality_floor=0.6,
    )
    rep = analyze_session_trajectories(
        [cp0, cp1], incumbent_cells=cells, scoring=policy, cell_scorer=_scorer
    )
    nodes = _nodes_by_id(rep.sessions[0])
    assert nodes["c0"].diagnosis.severity == FailureSeverity.LOW
    assert nodes["c1"].diagnosis.severity == FailureSeverity.CRITICAL
    assert rep.severity_escalated_root_ids == ["c1"]
    assert nodes["c1"].causal_role == CausalRole.ROOT_FAILURE
    assert nodes["c1"].escalated_from_ancestor_ids == ["c0"]


# ---------------------------------------------------------------------------
# 8. Gap 4 — Non-Adjacent AGENT_HANDOFF Orphan Bridging
# ---------------------------------------------------------------------------


def test_non_adjacent_agent_handoff_bridges_orphan_without_breaking_tier1_branch() -> None:
    # Session A: t0 hands off to t2 (coder), jumping over intermediate thought turn t1.
    # Without bridging, t1 would be a dead-end side-leaf with child_ids == [].
    s_jump = [
        _make_cp(
            "h0",
            "sess_jump",
            turn_index=0,
            metadata={
                "adk_agent": "orchestrator",
                "adk_transfer_target": "coder",
                "status": "pass",
            },
        ),
        _make_cp(
            "h1",
            "sess_jump",
            turn_index=1,
            metadata={"adk_agent": "orchestrator", "failed": True},
        ),
        _make_cp(
            "h2",
            "sess_jump",
            turn_index=2,
            metadata={"adk_agent": "coder", "failed": True},
        ),
    ]

    # Session B: Tier-1 explicit parallel branch inside a handoff span MUST stay untouched
    s_par_branch = [
        _make_cp(
            "p0",
            "sess_par_branch",
            turn_index=0,
            metadata={
                "adk_agent": "orchestrator",
                "adk_transfer_target": "synth",
                "status": "pass",
            },
        ),
        _make_cp(
            "p1_side",
            "sess_par_branch",
            turn_index=1,
            metadata={
                "adk_agent": "audit_logger",
                "parent_checkpoint_ids": ["p0"],
                "failed": True,
            },
        ),
        _make_cp(
            "p2",
            "sess_par_branch",
            turn_index=2,
            metadata={"adk_agent": "synth", "failed": True},
        ),
    ]

    # Session C: Multi-turn skip t0 -> t3 over t1 and t2
    s_multi = [
        _make_cp(
            "m0",
            "sess_multi_jump",
            turn_index=0,
            metadata={
                "adk_agent": "orch",
                "adk_transfer_target": "worker",
                "status": "pass",
            },
        ),
        _make_cp("m1", "sess_multi_jump", turn_index=1, metadata={"status": "pass"}),
        _make_cp("m2", "sess_multi_jump", turn_index=2, metadata={"failed": True}),
        _make_cp(
            "m3",
            "sess_multi_jump",
            turn_index=3,
            metadata={"adk_agent": "worker", "failed": True},
        ),
    ]

    report = analyze_session_trajectories([*s_jump, *s_par_branch, *s_multi])
    dags = {s.session_id: s for s in report.sessions}

    # Session A: h1 -> h2 bridged via TURN_ORDER; h1 is root, h2 cascades from h1
    jump_edges = {(e.source_id, e.target_id, e.kind) for e in dags["sess_jump"].edges}
    assert ("h0", "h2", EdgeKind.AGENT_HANDOFF) in jump_edges
    assert ("h0", "h1", EdgeKind.TURN_ORDER) in jump_edges
    assert ("h1", "h2", EdgeKind.TURN_ORDER) in jump_edges
    assert dags["sess_jump"].root_failure_ids == ["h1"]
    assert dags["sess_jump"].cascaded_symptom_ids == ["h2"]
    assert _nodes_by_id(dags["sess_jump"])["h1"].child_ids == ["h2"]

    # Session B: Tier-1 parallel side branch p1_side is NOT bridged to p2
    par_edges = {
        (e.source_id, e.target_id, e.kind) for e in dags["sess_par_branch"].edges
    }
    assert ("p0", "p1_side", EdgeKind.EXPLICIT_PARENT) in par_edges
    assert ("p0", "p2", EdgeKind.AGENT_HANDOFF) in par_edges
    assert ("p1_side", "p2", EdgeKind.TURN_ORDER) not in par_edges
    assert _nodes_by_id(dags["sess_par_branch"])["p1_side"].child_ids == []
    assert dags["sess_par_branch"].root_failure_ids == ["p1_side", "p2"]

    # Session C: m2 -> m3 bridged cleanly
    multi_edges = {
        (e.source_id, e.target_id, e.kind) for e in dags["sess_multi_jump"].edges
    }
    assert ("m2", "m3", EdgeKind.TURN_ORDER) in multi_edges
    assert dags["sess_multi_jump"].root_failure_ids == ["m2"]
    assert dags["sess_multi_jump"].cascaded_symptom_ids == ["m3"]


# ---------------------------------------------------------------------------
# 9. Gap 3 — Multi-Turn Unlabeled Safeguard vs. Single-Turn Fallback
# ---------------------------------------------------------------------------


def test_multiturn_unlabeled_safeguard_preserves_single_turn_fallback() -> None:
    single_cp = _make_cp("s_only", "sess_single", turn_index=0)
    multi_cps = [
        _make_cp("m_t0", "sess_multi", turn_index=0),
        _make_cp("m_t1", "sess_multi", turn_index=1),
        _make_cp("m_t2", "sess_multi", turn_index=2),
    ]

    # Pure multi-turn unlabeled batch: zero fake turn-0 roots + diagnostic warning
    rep_multi = analyze_session_trajectories(
        multi_cps, fallback_all_when_no_metadata=True
    )
    assert rep_multi.total_sessions == 1
    assert rep_multi.failing_sessions == 0
    assert rep_multi.total_root_failures == 0
    assert rep_multi.root_failure_checkpoint_ids == []
    assert any(
        "unlabeled multi-turn" in w and "incumbent_cells" in w
        for w in rep_multi.warnings
    )

    # Pure single-turn unlabeled batch: retains fallback behavior with zero warnings
    rep_single = analyze_session_trajectories(
        [single_cp], fallback_all_when_no_metadata=True
    )
    assert rep_single.failing_sessions == 1
    assert rep_single.root_failure_checkpoint_ids == ["s_only"]
    assert rep_single.warnings == []

    # Mixed batch: single-turn fails, multi-turn stays passing with warning
    rep_mixed = analyze_session_trajectories(
        [single_cp, *multi_cps], fallback_all_when_no_metadata=True
    )
    assert rep_mixed.total_sessions == 2
    assert rep_mixed.failing_sessions == 1
    assert rep_mixed.root_failure_checkpoint_ids == ["s_only"]
    assert any("sess_multi" in w for w in rep_mixed.warnings)


# ---------------------------------------------------------------------------
# 10. Gap 6 Consumer — TOOL_EXECUTION_ERROR & Opt-In Tool Output Error Scan
# ---------------------------------------------------------------------------


def test_tool_execution_error_from_tool_span_errors_in_metadata_and_cells() -> None:
    long_errs = [f"tool_{i}: " + ("errdetail " * 25) for i in range(5)]
    cp_list = _make_cp(
        "cp_span_list",
        "s_span_list",
        metadata={"tool_span_errors": long_errs},
    )
    cp_str = _make_cp(
        "cp_span_str",
        "s_span_str",
        metadata={"tool_span_errors": "run_sql: ConnectionRefusedError"},
    )
    cp_bool = _make_cp(
        "cp_span_bool",
        "s_span_bool",
        metadata={"tool_execution_error": True},
    )
    cp_clean = _make_cp(
        "cp_clean",
        "s_clean",
        metadata={"tool_span_errors": ["", "   "], "tool_execution_error": False},
    )

    rep_meta = analyze_session_trajectories([cp_list, cp_str, cp_bool, cp_clean])
    by_cp = {
        node.diagnosis.checkpoint_id: node.diagnosis
        for dag in rep_meta.sessions
        for node in dag.nodes
    }

    d_list = by_cp["cp_span_list"]
    assert d_list.failed is True
    assert d_list.failure_modes == [FailureMode.TOOL_EXECUTION_ERROR]
    assert d_list.severity == FailureSeverity.HIGH
    assert len(d_list.tool_execution_errors) == 3
    assert all(len(e) <= 160 for e in d_list.tool_execution_errors)

    d_str = by_cp["cp_span_str"]
    assert d_str.failed is True
    assert d_str.failure_modes == [FailureMode.TOOL_EXECUTION_ERROR]
    assert d_str.tool_execution_errors == ["run_sql: ConnectionRefusedError"]

    d_bool = by_cp["cp_span_bool"]
    assert d_bool.failed is True
    assert d_bool.failure_modes == [FailureMode.TOOL_EXECUTION_ERROR]
    assert d_bool.tool_execution_errors == []

    assert by_cp["cp_clean"].failed is False
    assert by_cp["cp_clean"].severity is None

    # Cells mode: passing cell (score=1.0, safety_ok=True) STILL fails on tool_span_errors
    cp_cell = _make_cp(
        "cp_cell_err",
        "s_cell_err",
        expected_tools=["run_sql"],
        metadata={"tool_span_errors": ["run_sql: timeout after 30s"]},
    )
    cell_ok = _make_cell(
        cp_cell, tool_calls=[{"name": "run_sql", "arguments": {"q": "SELECT 1"}}]
    )
    policy = ScoringPolicy(metric_weights={"ToolSelectionMatch": 1.0})
    rep_cell = analyze_session_trajectories(
        [cp_cell], incumbent_cells=[cell_ok], scoring=policy
    )
    d_cell = rep_cell.sessions[0].nodes[0].diagnosis
    assert d_cell.mean_score == pytest.approx(1.0)
    assert d_cell.safety_ok is True
    assert d_cell.failed is True
    assert d_cell.failure_modes == [FailureMode.TOOL_EXECUTION_ERROR]
    assert d_cell.severity == FailureSeverity.HIGH
    assert d_cell.tool_execution_errors == ["run_sql: timeout after 30s"]


def test_opt_in_include_tool_output_errors_and_single_attribution() -> None:
    # Session 1: emitter has emitted_tool_call_ids -> crash attributed ONCE to emitter t0
    e0 = _make_cp(
        "e0",
        "sess_emit",
        turn_index=0,
        messages=[{"role": "user", "content": "Run python script."}],
        metadata={"emitted_tool_call_ids": ["call_py_1"]},
    )
    e1 = _make_cp(
        "e1",
        "sess_emit",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Run python script."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_py_1", "function": {"name": "python"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_py_1",
                "name": "python",
                "content": (
                    "Traceback (most recent call last):\n"
                    '  File "script.py", line 2, in <module>\n'
                    "ZeroDivisionError: division by zero"
                ),
            },
        ],
    )
    e2 = _make_cp(
        "e2",
        "sess_emit",
        turn_index=2,
        messages=[
            *e1.messages,
            {"role": "assistant", "content": "Retrying safely."},
            {
                "role": "tool",
                "tool_call_id": "call_py_2",
                "name": "python",
                "content": "exitcode: 0 (execution succeeded)\nResult: 42",
            },
        ],
    )

    # Session 2: no emitted_tool_call_ids & no tool_call_id (cumulative history) ->
    # crash attributed ONCE to first observer o1, NOT duplicated on o2; new crash on o3 IS caught
    o0 = _make_cp(
        "o0",
        "sess_obs",
        turn_index=0,
        messages=[{"role": "user", "content": "Run tests."}],
    )
    o1 = _make_cp(
        "o1",
        "sess_obs",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Run tests."},
            {
                "role": "tool",
                "name": "bash",
                "content": "exit code: 127\npytest: command not found",
            },
        ],
    )
    o2 = _make_cp(
        "o2",
        "sess_obs",
        turn_index=2,
        messages=[
            *o1.messages,
            {"role": "assistant", "content": "Checking JSON API."},
            {
                "role": "tool",
                "name": "api",
                "content": '{"error": null, "ok": true}',
            },
        ],
    )
    o3 = _make_cp(
        "o3",
        "sess_obs",
        turn_index=3,
        messages=[
            *o2.messages,
            {
                "role": "tool",
                "name": "api",
                "content": '{"error": "rate limit exceeded"}',
            },
        ],
    )

    all_cps = [e0, e1, e2, o0, o1, o2, o3]

    # Default include_tool_output_errors=False does NOT fail any turn
    rep_off = analyze_session_trajectories(all_cps)
    assert rep_off.failing_sessions == 0
    assert rep_off.total_root_failures == 0

    # Opt-in include_tool_output_errors=True attributes each tool crash cleanly once
    rep_on = analyze_session_trajectories(all_cps, include_tool_output_errors=True)
    dags = {s.session_id: _nodes_by_id(s) for s in rep_on.sessions}

    # Session 1: e0 gets traceback error once; e1 & e2 stay passing
    assert dags["sess_emit"]["e0"].diagnosis.failed is True
    assert dags["sess_emit"]["e0"].diagnosis.failure_modes == [
        FailureMode.TOOL_EXECUTION_ERROR
    ]
    assert any(
        "ZeroDivisionError" in err
        for err in dags["sess_emit"]["e0"].diagnosis.tool_execution_errors
    )
    assert dags["sess_emit"]["e1"].diagnosis.failed is False
    assert dags["sess_emit"]["e2"].diagnosis.failed is False

    # Session 2: o1 gets exitcode 127; o2 skips historical prefix & ignores error:null;
    # o3 catches new JSON {"error": "rate limit exceeded"}
    assert dags["sess_obs"]["o0"].diagnosis.failed is False
    assert dags["sess_obs"]["o1"].diagnosis.failed is True
    assert any(
        "127" in err for err in dags["sess_obs"]["o1"].diagnosis.tool_execution_errors
    )
    assert dags["sess_obs"]["o2"].diagnosis.failed is False
    assert dags["sess_obs"]["o3"].diagnosis.failed is True
    assert any(
        "rate limit exceeded" in err
        for err in dags["sess_obs"]["o3"].diagnosis.tool_execution_errors
    )
    # o3 cascades from o1 (uniform HIGH severity)
    assert dags["sess_obs"]["o1"].causal_role == CausalRole.ROOT_FAILURE
    assert dags["sess_obs"]["o3"].causal_role == CausalRole.CASCADED_SYMPTOM


# ---------------------------------------------------------------------------
# 11. Gap 7 — Silent Terminal Failure Observability
# ---------------------------------------------------------------------------


def test_silent_terminal_failure_detection_and_warnings() -> None:
    # 1. Multi-turn with terminal session_failed=True, zero earlier failures (last turn passing)
    s_sf = [
        _make_cp("sf0", "sess_sf", turn_index=0, metadata={"status": "pass"}),
        _make_cp("sf1", "sess_sf", turn_index=1, metadata={"session_failed": True}),
    ]
    # 2. Multi-turn with terminal is_correct=False, last turn also marked failed
    s_ic_failed = [
        _make_cp("ic0", "sess_ic_failed", turn_index=0, metadata={"status": "pass"}),
        _make_cp(
            "ic1",
            "sess_ic_failed",
            turn_index=1,
            metadata={"failed": True, "is_correct": False},
        ),
    ]
    # 3. Multi-turn where earlier turn DID fail -> NOT a silent terminal failure
    s_localized = [
        _make_cp(
            "loc0",
            "sess_localized",
            turn_index=0,
            metadata={"failed": True, "failure_tag": "wrong_tool_selected"},
        ),
        _make_cp("loc1", "sess_localized", turn_index=1, metadata={"is_correct": False}),
    ]
    # 4. Normal passing session with is_correct=True -> NOT silent
    s_ok = [
        _make_cp("ok0", "sess_ok", turn_index=0, metadata={"status": "pass"}),
        _make_cp(
            "ok1",
            "sess_ok",
            turn_index=1,
            metadata={"is_correct": True, "session_failed": False},
        ),
    ]
    # 5. Single-turn passing session carrying is_correct=False -> silent
    s_single_silent = [
        _make_cp("ss0", "sess_single_silent", turn_index=0, metadata={"is_correct": False})
    ]

    report = analyze_session_trajectories(
        [*s_sf, *s_ic_failed, *s_localized, *s_ok, *s_single_silent]
    )
    assert report.silent_terminal_failure_sessions == [
        "sess_ic_failed",
        "sess_sf",
        "sess_single_silent",
    ]
    assert any(
        "silent terminal failure" in w
        and "counterfactual step replay" in w
        for w in report.warnings
    )
    # sess_sf did not falsely pin any root failure; sess_ic_failed kept its explicit root
    dags = {s.session_id: s for s in report.sessions}
    assert dags["sess_sf"].root_failure_ids == []
    assert dags["sess_ic_failed"].root_failure_ids == ["ic1"]
    assert dags["sess_localized"].root_failure_ids == ["loc0"]


def test_traceback_exception_line_extraction_skips_trailing_logs() -> None:
    # 1. Standard traceback followed by trailing status / log lines
    tb_trailing_logs = (
        "Traceback (most recent call last):\n"
        '  File "worker.py", line 14, in run\n'
        "    return 1 / 0\n"
        "ZeroDivisionError: division by zero\n"
        "Execution finished in 0.12s\n"
        "--- end stderr ---"
    )
    err1 = rca_mod._detect_tool_output_error(
        {"role": "tool", "name": "python", "content": tb_trailing_logs}
    )
    assert err1 == "python: Traceback (most recent call last): ZeroDivisionError: division by zero"

    # 2. Traceback followed by non-zero exit code line must preserve exception line
    tb_with_exit = (
        "Traceback (most recent call last):\n"
        '  File "query.py", line 8, in execute\n'
        "    return row['missing_key']\n"
        "KeyError: 'missing_key'\n"
        "exit code: 1"
    )
    err2 = rca_mod._detect_tool_output_error(
        {"role": "tool", "name": "exec", "content": tb_with_exit}
    )
    assert err2 == "exec: exitcode 1: Traceback (most recent call last): KeyError: 'missing_key'"

    # 3. Chained traceback selects the final exception, ignoring trailing log line
    tb_chained = (
        "Traceback (most recent call last):\n"
        '  File "a.py", line 2, in parse\n'
        "    int('bad')\n"
        "ValueError: invalid literal\n"
        "\n"
        "During handling of the above exception, another exception occurred:\n"
        "\n"
        "Traceback (most recent call last):\n"
        '  File "b.py", line 9, in main\n'
        "    raise RuntimeError('pipeline aborted')\n"
        "RuntimeError: pipeline aborted\n"
        "[INFO] cleanup complete"
    )
    err3 = rca_mod._detect_tool_output_error(
        {"role": "tool", "content": tb_chained}
    )
    assert err3 == "Traceback (most recent call last): RuntimeError: pipeline aborted"

    # 4. Non-standard exception class (StopIteration) falls back to first non-indented non-File line
    tb_stop_iter = (
        "Traceback (most recent call last):\n"
        '  File "iter.py", line 5, in step\n'
        "    next(empty_iter)\n"
        "StopIteration\n"
        "Runner status: done"
    )
    err4 = rca_mod._detect_tool_output_error(
        {"role": "tool", "content": tb_stop_iter}
    )
    assert err4 == "Traceback (most recent call last): StopIteration"

    # 5. Bare Exception line is preferred over trailing generic "Error:" wrapper log line
    tb_bare_exc = (
        "Traceback (most recent call last):\n"
        '  File "app.py", line 3, in run\n'
        "    raise Exception('bad state')\n"
        "Exception: bad state\n"
        "Error: subprocess terminated"
    )
    err5 = rca_mod._detect_tool_output_error(
        {"role": "tool", "content": tb_bare_exc}
    )
    assert err5 == "Traceback (most recent call last): Exception: bad state"

    # 6. Truncated traceback with only indented frame lines falls back cleanly to tail_lines[-1]
    tb_truncated = (
        "Traceback (most recent call last):\n"
        '  File "cut.py", line 1, in main\n'
        "    call_something()"
    )
    err6 = rca_mod._detect_tool_output_error(
        {"role": "tool", "content": tb_truncated}
    )
    assert err6 == "Traceback (most recent call last): call_something()"


def test_explicit_passing_session_guard_for_include_tool_output_errors() -> None:
    tb_msg = {
        "role": "tool",
        "tool_call_id": "call_rec_1",
        "name": "python",
        "content": (
            "Traceback (most recent call last):\n"
            '  File "script.py", line 2, in <module>\n'
            "ZeroDivisionError: division by zero"
        ),
    }

    # 1. Multi-turn explicitly passing session (session_failed=False) with mid-run recovered crash
    s_pass_sf = [
        _make_cp(
            "psf0",
            "sess_pass_sf",
            turn_index=0,
            metadata={"emitted_tool_call_ids": ["call_rec_1"]},
        ),
        _make_cp(
            "psf1",
            "sess_pass_sf",
            turn_index=1,
            messages=[{"role": "user", "content": "Run"}, tb_msg],
            metadata={"session_failed": False},
        ),
    ]

    # 2. Multi-turn explicitly passing session (is_correct=True) with mid-run recovered crash
    s_pass_ic = [
        _make_cp("pic0", "sess_pass_ic", turn_index=0),
        _make_cp(
            "pic1",
            "sess_pass_ic",
            turn_index=1,
            messages=[
                {"role": "user", "content": "Run"},
                {"role": "tool", "name": "bash", "content": "exit code: 1\nretryable"},
            ],
            metadata={"is_correct": True},
        ),
    ]

    # 3. Single-turn explicitly passing session under fallback_all_when_no_metadata=True
    s_pass_single = [
        _make_cp(
            "ps0",
            "sess_pass_single",
            turn_index=0,
            messages=[
                {"role": "user", "content": "Run"},
                {"role": "tool", "name": "api", "content": '{"error": "transient"}'},
            ],
            metadata={"is_correct": True},
        )
    ]

    # Pure passing batch: zero false positives even with fallback_all_when_no_metadata=True
    rep_passing_only = analyze_session_trajectories(
        [*s_pass_sf, *s_pass_ic, *s_pass_single],
        include_tool_output_errors=True,
        fallback_all_when_no_metadata=True,
    )
    assert rep_passing_only.failing_sessions == 0
    assert rep_passing_only.total_root_failures == 0
    assert rep_passing_only.root_failure_checkpoint_ids == []
    assert rep_passing_only.warnings == []

    # 4. Failing session (session_failed=True) IS still localized to root turn via tool output
    s_fail = [
        _make_cp(
            "fl0",
            "sess_fail_toe",
            turn_index=0,
            metadata={"emitted_tool_call_ids": ["call_fail_1"]},
        ),
        _make_cp(
            "fl1",
            "sess_fail_toe",
            turn_index=1,
            messages=[
                {"role": "user", "content": "Run"},
                {
                    "role": "tool",
                    "tool_call_id": "call_fail_1",
                    "name": "python",
                    "content": tb_msg["content"],
                },
            ],
            metadata={"session_failed": True},
        ),
    ]

    # 5. Explicitly passing session where turn 0 has explicit tool_span_errors -> still honored
    s_pass_explicit_step = [
        _make_cp(
            "pes0",
            "sess_pass_explicit_step",
            turn_index=0,
            metadata={"tool_span_errors": ["sql: deadlock detected"]},
        ),
        _make_cp(
            "pes1",
            "sess_pass_explicit_step",
            turn_index=1,
            metadata={"is_correct": True},
        ),
    ]

    # 6. Contradictory final metadata (session_failed=True AND is_correct=True) -> fail-safe
    s_conflict = [
        _make_cp(
            "cf0",
            "sess_conflict",
            turn_index=0,
            messages=[
                {"role": "user", "content": "Run"},
                {"role": "tool", "name": "api", "content": '{"error": "fatal"}'},
            ],
            metadata={"session_failed": True, "is_correct": True},
        )
    ]

    rep_mixed = analyze_session_trajectories(
        [*s_pass_sf, *s_pass_ic, *s_fail, *s_pass_explicit_step, *s_conflict],
        include_tool_output_errors=True,
    )
    dags = {s.session_id: s for s in rep_mixed.sessions}
    assert dags["sess_pass_sf"].root_failure_ids == []
    assert dags["sess_pass_ic"].root_failure_ids == []
    assert dags["sess_fail_toe"].root_failure_ids == ["fl0"]
    assert "sess_fail_toe" not in rep_mixed.silent_terminal_failure_sessions
    assert dags["sess_pass_explicit_step"].root_failure_ids == ["pes0"]
    assert dags["sess_conflict"].root_failure_ids == ["cf0"]

    # 7. incumbent_cells is not None is NOT suppressed by the metadata-only guard
    cp_cell = _make_cp(
        "c_toe_0",
        "sess_cell_toe",
        turn_index=0,
        expected_tools=["run_sql"],
        messages=[
            {"role": "user", "content": "Run"},
            {"role": "tool", "name": "run_sql", "content": '{"error": "bad query"}'},
        ],
        metadata={"is_correct": True},
    )
    cell_ok = _make_cell(
        cp_cell, tool_calls=[{"name": "run_sql", "arguments": {"q": "SELECT 1"}}]
    )
    rep_cell = analyze_session_trajectories(
        [cp_cell],
        incumbent_cells=[cell_ok],
        scoring=ScoringPolicy(metric_weights={"ToolSelectionMatch": 1.0}),
        include_tool_output_errors=True,
    )
    assert rep_cell.root_failure_checkpoint_ids == ["c_toe_0"]


def test_tool_error_patterns_explicit_and_metadata_with_ignored_tool_names() -> None:
    # 1. Explicit tool_error_patterns catches custom harness errors even with
    #    include_tool_output_errors=False and derives tool name from linked emitter.
    c0 = _make_cp(
        "c0",
        "sess_explicit_pat",
        turn_index=0,
        expected_tools=["run_exec"],
        metadata={"emitted_tool_call_ids": ["call_exec_1"]},
    )
    c1 = _make_cp(
        "c1",
        "sess_explicit_pat",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Run job"},
            {
                "role": "tool",
                "tool_call_id": "call_exec_1",
                "content": (
                    "Preparing sandbox...\n"
                    "Execution failed. Connection refused to upstream worker\n"
                    "Done."
                ),
            },
        ],
    )
    # 2. Per-checkpoint metadata["tool_error_patterns"] propagates via tool_call_id
    #    (even with include_tool_output_errors=False) + large output bounded safely.
    m0 = _make_cp(
        "m0",
        "sess_meta_pat",
        turn_index=0,
        expected_tools=["sandbox_cli"],
        metadata={
            "emitted_tool_call_ids": ["call_sb_1"],
            "tool_error_patterns": [r"\*\*Exit Code:\*\*\s*[1-9]\d*"],
        },
    )
    large_prefix = "ok line\n" * 3000  # > DEFAULT_MAX_REGEX_INPUT_LENGTH (16384)
    m1 = _make_cp(
        "m1",
        "sess_meta_pat",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Run large script"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_sb_1", "function": {"name": "sandbox_cli"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_sb_1",
                "content": f"{large_prefix}**Exit Code:** 2\n",
            },
        ],
    )
    # 3. Read-only lookup tool ignored via explicit ignored_tool_names (case-insensitive)
    #    and via metadata["ignored_tool_names"], resolving tool name via msg["name"] or
    #    assistant tool_calls / single expected_tools[0].
    g0 = _make_cp(
        "g0",
        "sess_ignored_explicit",
        turn_index=0,
        expected_tools=["Read_File"],
        metadata={"emitted_tool_call_ids": ["call_rf_1"]},
    )
    g1 = _make_cp(
        "g1",
        "sess_ignored_explicit",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Inspect fixture file"},
            {
                "role": "tool",
                "tool_call_id": "call_rf_1",
                "content": (
                    "Traceback (most recent call last):\n"
                    '  File "fixture.py", line 1, in <module>\n'
                    "ValueError: sample\n"
                    "Execution failed. fixture text"
                ),
            },
        ],
    )
    r0 = _make_cp(
        "r0",
        "sess_ignored_meta",
        turn_index=0,
        expected_tools=["grep_logs"],
        metadata={
            "emitted_tool_call_ids": ["call_grep_1"],
            "ignored_tool_names": ["grep_logs"],
        },
    )
    r1 = _make_cp(
        "r1",
        "sess_ignored_meta",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Search logs for past errors"},
            {
                "role": "tool",
                "tool_call_id": "call_grep_1",
                "name": "grep_logs",
                "content": "Execution failed. historical log line",
            },
        ],
    )
    # 4. Explicit OTel tool_span_errors is NOT suppressed by ignored_tool_names
    sp_cp = _make_cp(
        "sp0",
        "sess_span_ignored",
        turn_index=0,
        expected_tools=["read_file"],
        metadata={"tool_span_errors": ["read_file: PermissionError: access denied"]},
    )

    rep_custom_only = analyze_session_trajectories(
        [c0, c1, m0, m1, g0, g1, r0, r1, sp_cp],
        include_tool_output_errors=False,
        tool_error_patterns=[r"Execution failed\."],
        ignored_tool_names=["read_file"],
    )
    dags = {s.session_id: _nodes_by_id(s) for s in rep_custom_only.sessions}

    # c0 fails with custom pattern + derived tool name run_exec
    assert dags["sess_explicit_pat"]["c0"].diagnosis.failed is True
    assert dags["sess_explicit_pat"]["c0"].diagnosis.failure_modes == [
        FailureMode.TOOL_EXECUTION_ERROR
    ]
    assert dags["sess_explicit_pat"]["c0"].diagnosis.tool_execution_errors == [
        "run_exec: Execution failed. Connection refused to upstream worker"
    ]
    assert dags["sess_explicit_pat"]["c1"].diagnosis.failed is False

    # m0 fails via metadata["tool_error_patterns"] even on >16KB output
    assert dags["sess_meta_pat"]["m0"].diagnosis.failed is True
    assert dags["sess_meta_pat"]["m0"].diagnosis.tool_execution_errors == [
        "sandbox_cli: **Exit Code:** 2"
    ]

    # Ignored read_file and grep_logs produce zero false positives
    assert dags["sess_ignored_explicit"]["g0"].diagnosis.failed is False
    assert dags["sess_ignored_explicit"]["g1"].diagnosis.failed is False
    assert dags["sess_ignored_meta"]["r0"].diagnosis.failed is False
    assert dags["sess_ignored_meta"]["r1"].diagnosis.failed is False

    # Explicit OTel tool_span_errors stays unaffected by ignored_tool_names
    assert dags["sess_span_ignored"]["sp0"].diagnosis.failed is True
    assert dags["sess_span_ignored"]["sp0"].diagnosis.failure_modes == [
        FailureMode.TOOL_EXECUTION_ERROR
    ]

    # Built-in heuristics (include_tool_output_errors=True) ALSO respect ignored_tool_names
    rep_builtin_ignored = analyze_session_trajectories(
        [g0, g1],
        include_tool_output_errors=True,
        ignored_tool_names=["read_file"],
    )
    assert rep_builtin_ignored.failing_sessions == 0
    assert rep_builtin_ignored.total_root_failures == 0


def test_passing_session_guard_suppresses_recovered_custom_tool_error_patterns() -> None:
    pass_sf = [
        _make_cp(
            "cp_ps0",
            "sess_custom_pass_sf",
            turn_index=0,
            expected_tools=["run_exec"],
            metadata={
                "emitted_tool_call_ids": ["c_p1"],
                "tool_error_patterns": [r"Execution failed\."],
            },
        ),
        _make_cp(
            "cp_ps1",
            "sess_custom_pass_sf",
            turn_index=1,
            messages=[
                {"role": "user", "content": "Run task"},
                {
                    "role": "tool",
                    "tool_call_id": "c_p1",
                    "name": "run_exec",
                    "content": "Execution failed. Retrying...",
                },
            ],
            metadata={"session_failed": False},
        ),
    ]
    pass_ic = [
        _make_cp(
            "cp_pi0",
            "sess_custom_pass_ic",
            turn_index=0,
            messages=[
                {"role": "user", "content": "Run task"},
                {
                    "role": "tool",
                    "name": "run_exec",
                    "content": "Execution failed. Transient error",
                },
            ],
            metadata={"is_correct": True},
        )
    ]
    fail_sf = [
        _make_cp(
            "cp_fl0",
            "sess_custom_fail_sf",
            turn_index=0,
            expected_tools=["run_exec"],
            metadata={"emitted_tool_call_ids": ["c_f1"]},
        ),
        _make_cp(
            "cp_fl1",
            "sess_custom_fail_sf",
            turn_index=1,
            messages=[
                {"role": "user", "content": "Run task"},
                {
                    "role": "tool",
                    "tool_call_id": "c_f1",
                    "name": "run_exec",
                    "content": "Execution failed. Fatal error",
                },
            ],
            metadata={"session_failed": True},
        ),
    ]

    rep = analyze_session_trajectories(
        [*pass_sf, *pass_ic, *fail_sf],
        tool_error_patterns=[r"Execution failed\."],
        fallback_all_when_no_metadata=True,
    )
    assert rep.failing_sessions == 1
    assert rep.root_failure_checkpoint_ids == ["cp_fl0"]
    assert rep.silent_terminal_failure_sessions == []


def test_tool_error_patterns_and_ignored_tool_names_fail_closed_validation() -> None:
    cp_ok = _make_cp("v0", "sess_val", turn_index=0)

    # ReDoS, syntax error, blank, non-string, and bare string fail closed even on empty records
    for bad_pats in (
        ["(a+)+$"],
        ["[unclosed"],
        ["   "],
        [123],
        "Execution failed",
    ):
        with pytest.raises(AgentHarnessError) as exc_info:
            analyze_session_trajectories(
                [], tool_error_patterns=bad_pats  # type: ignore[arg-type]
            )
        assert exc_info.value.code == ErrorCode.INVALID_SCHEMA

    # Unsafe / blank regex inside checkpoint metadata["tool_error_patterns"] fails closed
    for bad_meta_pat in (["(a+)+$"], [""]):
        cp_bad_meta = _make_cp(
            "v_meta",
            "sess_bad_meta",
            turn_index=0,
            metadata={"tool_error_patterns": bad_meta_pat},
        )
        with pytest.raises(AgentHarnessError) as exc_meta:
            analyze_session_trajectories([cp_bad_meta])
        assert exc_meta.value.code == ErrorCode.INVALID_SCHEMA

    # Invalid ignored_tool_names fails closed
    for bad_ign in (["  "], [42], "grep"):
        with pytest.raises(AgentHarnessError) as exc_ign:
            analyze_session_trajectories(
                [cp_ok], ignored_tool_names=bad_ign  # type: ignore[arg-type]
            )
        assert exc_ign.value.code == ErrorCode.INVALID_SCHEMA


def test_observed_assistant_tool_call_name_overrides_rubric_expected_tools() -> None:
    # cp0 expects run_sql (rubric ground truth), but the agent actually called read_file
    # under call_actual_read; role="tool" omits "name". Observed assistant.tool_calls
    # must take precedence over cp0.expected_tools so ignored_tool_names=["read_file"]
    # suppresses the error and non-ignored errors report "read_file: ...".
    cp0 = _make_cp(
        "prec_0",
        "sess_prec",
        turn_index=0,
        expected_tools=["run_sql"],
        metadata={"emitted_tool_call_ids": ["call_actual_read"]},
    )
    cp1 = _make_cp(
        "prec_1",
        "sess_prec",
        turn_index=1,
        messages=[
            {"role": "user", "content": "Query orders"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_actual_read",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_actual_read",
                "content": "Execution failed. sample error in fixture",
            },
        ],
    )

    rep_ignored = analyze_session_trajectories(
        [cp0, cp1],
        tool_error_patterns=[r"Execution failed\."],
        ignored_tool_names=["read_file"],
    )
    assert rep_ignored.failing_sessions == 0
    assert rep_ignored.root_failure_checkpoint_ids == []

    rep_reported = analyze_session_trajectories(
        [cp0, cp1],
        tool_error_patterns=[r"Execution failed\."],
    )
    assert rep_reported.root_failure_checkpoint_ids == ["prec_0"]
    diag0 = _nodes_by_id(rep_reported.sessions[0])["prec_0"].diagnosis
    assert diag0.tool_execution_errors == [
        "read_file: Execution failed. sample error in fixture"
    ]
