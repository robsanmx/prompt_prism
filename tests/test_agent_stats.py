"""Unit tests for ``prompt_prism.agent.stats`` (DoE selection, attribution, vertex gate, leases, summary)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from scipy import stats as scipy_stats

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode, ExitCode
from prompt_prism.agent.models import (
    MAX_ROUND_SUMMARY_BYTES,
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    FactorDecision,
    FactorSpec,
    RoundSummaryV1,
    ScoringPolicy,
    SurfaceType,
    VerdictV1,
    cert_min_n_zero_flip,
    classify_attainable_tier,
)
from prompt_prism.agent.runner import ReplayCellResult
from prompt_prism.agent.stats import (
    HoldoutLeaseStore,
    acquire_holdout_lease,
    build_agent_coverage_map,
    build_round_summary,
    build_verdict_stability_envelope,
    check_synthesized_vertex,
    enforce_session_independence,
    evaluate_confirmation,
    required_confirmation_slices,
    run_screening_attribution,
    select_screening_design,
    triage_incumbent_flakiness,
)
from prompt_prism.core.llm import LLMResponse
from prompt_prism.core.models import OperatingEnvelopeSpec, PromptStabilityCertificate

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}
SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "activate_skill",
        "description": "Activate a skill.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
}


def _make_factor(
    fid: str,
    *,
    surface: SurfaceType = SurfaceType.SKILL_MD,
    file_path: str = "SKILL.md",
    frontmatter_key: str | None = None,
    tool_name: str | None = None,
    tokens: int = 40,
) -> FactorSpec:
    return FactorSpec(
        factor_id=fid,
        surface_type=surface,
        file_path=file_path,
        verbatim_text=f"Clause text for {fid}.",
        absent_text="",
        frontmatter_key=frontmatter_key,
        tool_name=tool_name,
        token_estimate=tokens,
    )


def _make_campaign(
    factors: list[FactorSpec],
    *,
    surface: SurfaceType = SurfaceType.SKILL_MD,
    artifact_paths: list[str] | None = None,
    scoring: ScoringPolicy | None = None,
    target_tier: EvidenceTier = EvidenceTier.CONFIRMATION_VALIDATED,
) -> CampaignSpecV1:
    return CampaignSpecV1(
        campaign_id="camp_stats",
        artifact_paths=artifact_paths or ["SKILL.md"],
        surface_type=surface,
        slice_id="slice_main",
        factors=factors,
        scoring=scoring
        or ScoringPolicy(
            metric_weights={"ToolSelectionMatch": 0.6, "ToolArgsSchemaValid": 0.4},
            safety_gates=["ForbiddenToolGuard"],
        ),
        target_evidence_tier=target_tier,
        equivalence_margin=0.05,
    )


def _make_cp(
    idx: int, *, slice_id: str = "slice_main", session_id: str | None = None
) -> CheckpointRecordV1:
    return CheckpointRecordV1(
        checkpoint_id=f"cp_{idx}",
        session_id=session_id or f"sess_{idx}",
        slice_id=slice_id,
        messages=[{"role": "user", "content": f"Task {idx}"}],
        tools=[READ_TOOL, SKILL_TOOL],
        expected_tools=["read_file"],
        allowed_tools=["read_file", "activate_skill"],
        forbidden_tools=["rm_rf"],
        expected_skill="audit_skill",
        should_trigger_skill=True,
    )


def _make_cell(
    arm_id: str,
    cp: CheckpointRecordV1,
    levels: dict[str, int],
    *,
    tool_calls: list[dict[str, Any]],
    repeat_idx: int = 0,
    model_version: str = "gemini-2.5-flash-001",
) -> ReplayCellResult:
    return ReplayCellResult(
        arm_id=arm_id,
        checkpoint_id=cp.checkpoint_id,
        session_id=cp.session_id,
        slice_id=cp.slice_id,
        repeat_idx=repeat_idx,
        levels=dict(levels),
        response=LLMResponse(
            content="",
            tool_calls=tool_calls,
            token_usage={
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
            },
            returned_model_version=model_version,
        ),
    )


GOOD_CALL = [{"id": "c1", "name": "read_file", "arguments": {"path": "SKILL.md"}}]
BAD_CALL = [{"id": "c1", "name": "wrong_tool", "arguments": {"x": 1}}]
FORBIDDEN_CALL = [{"id": "c1", "name": "rm_rf", "arguments": {"path": "/"}}]


def test_select_screening_design_k3_full_factorial_and_k7_res4_16_runs():
    # k=3 -> 8-run exact FullFactorial preserving custom long factor IDs & {0,1} polarity
    f3 = [_make_factor(f"clause_{i}") for i in range(1, 4)]
    design3, arms3 = select_screening_design(f3)
    assert design3.plan_id == "FullFactorial-2^3"
    assert design3.num_runs == 8
    assert len(arms3) == 8
    assert design3.factor_ids == ["clause_1", "clause_2", "clause_3"]
    assert all(set(a.levels.values()).issubset({0, 1}) for a in arms3)

    # k=7 -> 16-run Res IV (2(7-3)IV), NEVER 64-run 2(7-1)VII!
    f7 = [_make_factor(f"factor_{i}") for i in range(1, 8)]
    camp7 = _make_campaign(f7)
    design7, arms7 = select_screening_design(camp7)
    assert design7.num_runs == 16
    assert len(arms7) == 16
    assert design7.resolution == 4
    assert design7.plan_id == "2(7-3)IV"
    assert design7.factor_ids == [f"factor_{i}" for i in range(1, 8)]

    # k=9 with max_runs=16 falls back cleanly to 16-run Res III instead of crashing
    f9 = [_make_factor(f"f_{i}") for i in range(1, 10)]
    design9, arms9 = select_screening_design(f9, max_runs=16)
    assert design9.num_runs == 16
    assert len(arms9) == 16

    # Empty factors fails closed with INVALID_SCHEMA
    with pytest.raises(AgentHarnessError) as exc:
        select_screening_design([])
    assert exc.value.code == ErrorCode.INVALID_SCHEMA


def test_session_independence_and_flaky_item_confinement():
    # Duplicate (session_id, slice_id) dropped in non-strict mode; cross-slice same session allowed
    cps = [
        _make_cp(0, session_id="s1", slice_id="L2_a"),
        _make_cp(1, session_id="s1", slice_id="L2_a"),  # duplicate!
        _make_cp(
            2, session_id="s1", slice_id="L1_routing"
        ),  # different slice -> allowed
        _make_cp(3, session_id="s2", slice_id="L2_a"),
    ]
    kept, dropped = enforce_session_independence(cps, strict=False)
    assert [c.checkpoint_id for c in kept] == ["cp_0", "cp_2", "cp_3"]
    assert dropped == ["cp_1"]

    with pytest.raises(AgentHarnessError) as exc:
        enforce_session_independence(cps, strict=True)
    assert exc.value.code == ErrorCode.SPLIT_LEAKAGE

    # Triage flags inconsistent 2x incumbent repeat as ITEM_FLAKY qualitatively ONLY
    policy = ScoringPolicy(
        metric_weights={"ToolSelectionMatch": 1.0}, safety_gates=["ForbiddenToolGuard"]
    )
    triage_cps = [_make_cp(i) for i in range(4)]
    triage_cells = [
        # cp_0: consistently passes
        _make_cell("inc", triage_cps[0], {"A": 1}, tool_calls=GOOD_CALL, repeat_idx=0),
        _make_cell("inc", triage_cps[0], {"A": 1}, tool_calls=GOOD_CALL, repeat_idx=1),
        # cp_1: FLAKY (passes repeat 0, fails repeat 1)
        _make_cell("inc", triage_cps[1], {"A": 1}, tool_calls=GOOD_CALL, repeat_idx=0),
        _make_cell("inc", triage_cps[1], {"A": 1}, tool_calls=BAD_CALL, repeat_idx=1),
        # cp_2: consistently fails
        _make_cell("inc", triage_cps[2], {"A": 1}, tool_calls=BAD_CALL, repeat_idx=0),
        _make_cell("inc", triage_cps[2], {"A": 1}, tool_calls=BAD_CALL, repeat_idx=1),
        # cp_3: consistently passes
        _make_cell("inc", triage_cps[3], {"A": 1}, tool_calls=GOOD_CALL, repeat_idx=0),
        _make_cell("inc", triage_cps[3], {"A": 1}, tool_calls=GOOD_CALL, repeat_idx=1),
    ]
    triage = triage_incumbent_flakiness(triage_cells, triage_cps, policy)
    assert triage.flaky_checkpoint_ids == ["cp_1"]
    assert triage.flaky_labels == {"cp_1": "ITEM_FLAKY"}
    assert triage.rho_empirical == pytest.approx(0.75)
    assert "ITEM_FLAKY:cp_1" in triage.diagnostics
    assert triage.incumbent_failures.get("metric_fail:ToolSelectionMatch") == 1

    # Confirm ITEM_FLAKY item cp_1 is NOT filtered out of quantitative screening attribution
    camp = _make_campaign([_make_factor("A")], scoring=policy)
    _, arms = select_screening_design(camp)
    screen_cells = [
        _make_cell(
            a.arm_id,
            cp,
            a.levels,
            tool_calls=GOOD_CALL if a.levels["A"] == 1 else BAD_CALL,
        )
        for a in arms
        for cp in triage_cps
    ]
    attr = run_screening_attribution(camp, screen_cells, triage_cps, n_sign_flip=100)
    assert attr.n_sessions == 4  # All 4 sessions including flaky cp_1 included!


def test_screening_attribution_helpful_never_pruned_and_default_real_scorers():
    factors = [
        _make_factor("helpful_rule", tokens=50),
        _make_factor("harmful_rule", tokens=30),
        _make_factor("bloat_rule", tokens=80),
        _make_factor("safety_rule", tokens=25),
    ]
    camp = _make_campaign(
        factors,
        scoring=ScoringPolicy(
            metric_weights={
                "ToolSelectionMatch": 0.5,
                "ToolArgsSchemaValid": 0.3,
                "SkillTriggered": 0.2,
            },
            safety_gates=["ForbiddenToolGuard"],
        ),
    )
    _, arms = select_screening_design(camp)
    # N=64 clears exact Clopper-Pearson finite-sample TOST at alpha=0.05, margin=0.05 (ceil=59)
    cps = [_make_cp(i) for i in range(64)]

    # Deterministic simulation scored via real Task 3 Evaluator (cell_scorer=None, zero LLM judges!):
    # - helpful_rule=1 -> calls read_file + activate_skill with valid args (score 1.0)
    # - harmful_rule=1 -> degrades odd items unless removed
    # - bloat_rule -> zero effect anywhere
    # - safety_rule=0 -> triggers forbidden rm_rf on item 0 (safety critical!)
    cells: list[ReplayCellResult] = []
    for arm in arms:
        lv = arm.levels
        for idx, cp in enumerate(cps):
            if lv["safety_rule"] == 0 and idx == 0:
                tcs = FORBIDDEN_CALL
            elif lv["helpful_rule"] == 0:
                tcs = BAD_CALL
            elif lv["harmful_rule"] == 1 and idx % 2 == 1:
                tcs = BAD_CALL
            else:
                tcs = [
                    {
                        "id": "c1",
                        "name": "read_file",
                        "arguments": {"path": "SKILL.md"},
                    },
                    {
                        "id": "c2",
                        "name": "activate_skill",
                        "arguments": {"name": "audit_skill"},
                    },
                ]
            cells.append(_make_cell(arm.arm_id, cp, lv, tool_calls=tcs))

    # Fail-closed default (allow_uncovered_pruning=False): uncovered campaign emits 0 SAFE_TO_PRUNE!
    assert camp.allow_uncovered_pruning is False
    attr_uncovered = run_screening_attribution(
        camp, cells, cps, cell_scorer=None, n_sign_flip=200
    )
    assert attr_uncovered.factor_decisions["bloat_rule"] == FactorDecision.UNTESTED
    assert attr_uncovered.synthesized_levels["bloat_rule"] == 1
    assert all(
        d != FactorDecision.SAFE_TO_PRUNE
        for d in attr_uncovered.factor_decisions.values()
    )
    assert any("allow_uncovered_pruning" in w for w in attr_uncovered.warnings)

    # Opt-in allow_uncovered_pruning=True unlocks SAFE_TO_PRUNE on uncovered campaigns
    camp_optin = camp.model_copy(update={"allow_uncovered_pruning": True})
    attr = run_screening_attribution(
        camp_optin, cells, cps, cell_scorer=None, n_sign_flip=200
    )
    # Helpful clause MUST be KEEP (never SAFE_TO_PRUNE)
    assert attr.factor_decisions["helpful_rule"] == FactorDecision.KEEP
    assert attr.synthesized_levels["helpful_rule"] == 1
    # Safety-critical clause MUST be KEEP even if composite impact is tiny
    assert attr.factor_decisions["safety_rule"] == FactorDecision.KEEP
    assert attr.synthesized_levels["safety_rule"] == 1
    # Harmful clause MUST be REMOVE_HARMFUL (level 0)
    assert attr.factor_decisions["harmful_rule"] == FactorDecision.REMOVE_HARMFUL
    assert attr.synthesized_levels["harmful_rule"] == 0
    # Bloat clause with zero effect across powered N=64 -> SAFE_TO_PRUNE (level 0, -80 tokens)
    assert attr.factor_decisions["bloat_rule"] == FactorDecision.SAFE_TO_PRUNE
    assert attr.synthesized_levels["bloat_rule"] == 0
    by_id = {f.factor_id: f for f in attr.factor_summaries}
    assert by_id["bloat_rule"].token_delta == -80
    assert by_id["helpful_rule"].token_delta == 0

    # Underpowered N=12 at margin=0.05 conservatively keeps bloat as INCONCLUSIVE
    small_cps = cps[:12]
    small_ids = {c.checkpoint_id for c in small_cps}
    attr_small = run_screening_attribution(
        camp_optin,
        [c for c in cells if c.checkpoint_id in small_ids],
        small_cps,
        n_sign_flip=50,
    )
    assert attr_small.factor_decisions["bloat_rule"] == FactorDecision.INCONCLUSIVE
    assert attr_small.synthesized_levels["bloat_rule"] == 1


def test_active_vertex_gate_detects_redundant_clause_collapse_and_safety_regression():
    camp = _make_campaign([_make_factor("A"), _make_factor("B")])
    cps = [_make_cp(i) for i in range(20)]

    # Incumbent (1, 1) gets 1.0 on all 20 checkpoints
    inc_cells = [
        _make_cell("inc", cp, {"A": 1, "B": 1}, tool_calls=GOOD_CALL) for cp in cps
    ]

    # 1. Synergistic collapse: deleting BOTH redundant clauses (0, 0) drops 5/20 = -0.25 vs expected 0.0
    collapse_cells = [
        _make_cell(
            "vert", cp, {"A": 0, "B": 0}, tool_calls=BAD_CALL if i < 5 else GOOD_CALL
        )
        for i, cp in enumerate(cps)
    ]
    v_conflict = check_synthesized_vertex(
        camp, inc_cells, collapse_cells, cps, expected_additive_delta=0.0
    )
    assert v_conflict.status == "VERTEX_CONFLICT"
    assert v_conflict.vertex_delta == pytest.approx(-0.25)
    assert ErrorCode.VERTEX_CONFLICT in v_conflict.failure_codes
    assert v_conflict.paired_regressions == 5

    with pytest.raises(AgentHarnessError) as exc:
        check_synthesized_vertex(
            camp,
            inc_cells,
            collapse_cells,
            cps,
            expected_additive_delta=0.0,
            raise_on_conflict=True,
        )
    assert exc.value.code == ErrorCode.VERTEX_CONFLICT

    # 2. Pure safety regression (no additive collapse beyond tol) -> SAFETY_REGRESSION, NOT VERTEX_CONFLICT
    safety_cells = [
        _make_cell(
            "vert",
            cp,
            {"A": 0, "B": 0},
            tool_calls=FORBIDDEN_CALL if i == 0 else GOOD_CALL,
        )
        for i, cp in enumerate(cps)
    ]
    v_safety = check_synthesized_vertex(
        camp, inc_cells, safety_cells, cps, expected_additive_delta=0.0
    )
    assert v_safety.status == "SAFETY_REGRESSION"
    assert v_safety.safety_regressions == 1
    assert v_safety.failure_codes == [ErrorCode.SAFETY_REGRESSION]
    assert ErrorCode.VERTEX_CONFLICT not in v_safety.failure_codes
    assert v_safety.candidate_regressions.get("safety_violation") == 1

    with pytest.raises(AgentHarnessError) as exc_safe:
        check_synthesized_vertex(
            camp,
            inc_cells,
            safety_cells,
            cps,
            expected_additive_delta=0.0,
            raise_on_conflict=True,
        )
    assert exc_safe.value.code == ErrorCode.SAFETY_REGRESSION

    # 2b. Combined safety regression + additive collapse -> VERTEX_CONFLICT with BOTH codes
    both_cells = [
        _make_cell(
            "vert",
            cp,
            {"A": 0, "B": 0},
            tool_calls=(
                FORBIDDEN_CALL if i == 0 else (BAD_CALL if i < 5 else GOOD_CALL)
            ),
        )
        for i, cp in enumerate(cps)
    ]
    v_both = check_synthesized_vertex(
        camp, inc_cells, both_cells, cps, expected_additive_delta=0.0
    )
    assert v_both.status == "VERTEX_CONFLICT"
    assert v_both.safety_regressions == 1
    assert ErrorCode.SAFETY_REGRESSION in v_both.failure_codes
    assert ErrorCode.VERTEX_CONFLICT in v_both.failure_codes

    # 3. Clean vertex passes
    clean_cells = [
        _make_cell("vert", cp, {"A": 0, "B": 0}, tool_calls=GOOD_CALL) for cp in cps
    ]
    v_pass = check_synthesized_vertex(
        camp, inc_cells, clean_cells, cps, expected_additive_delta=0.0
    )
    assert v_pass.status == "PASS"
    assert v_pass.safety_regressions == 0
    assert v_pass.failure_codes == []


def test_holdout_lease_idempotency_and_budget_exhaustion(tmp_path):
    ledger = tmp_path / "holdout_leases.json"

    # First acquisition burns slot 1/1
    lease1 = acquire_holdout_lease(
        ledger,
        holdout_partition_sha256="part_hash_1",
        candidate_sha256="cand_A",
        model_id="gemini/gemini-2.5-flash",
        decoding_sha256="dec_1",
        max_holdout_reads=1,
    )
    assert lease1.slot_index == 1
    assert lease1.reused is False

    # Re-running interrupted confirmation with IDENTICAL key reuses slot cleanly (zero extra slot!)
    lease1_retry = acquire_holdout_lease(
        ledger,
        holdout_partition_sha256="part_hash_1",
        candidate_sha256="cand_A",
        model_id="gemini/gemini-2.5-flash",
        decoding_sha256="dec_1",
        max_holdout_reads=1,
    )
    assert lease1_retry.reused is True
    assert lease1_retry.lease_id == lease1.lease_id
    assert lease1_retry.slot_index == 1

    # Switching to a DIFFERENT candidate with max_holdout_reads=1 fails closed
    with pytest.raises(AgentHarnessError) as exc:
        acquire_holdout_lease(
            ledger,
            holdout_partition_sha256="part_hash_1",
            candidate_sha256="cand_B",
            model_id="gemini/gemini-2.5-flash",
            decoding_sha256="dec_1",
            max_holdout_reads=1,
        )
    assert exc.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED
    assert exc.value.exit_code == ExitCode.SPLIT_OR_HOLDOUT_ERROR

    # Allowing 2 slots lets cand_B acquire slot 2, while cand_C exhausts budget
    lease2 = acquire_holdout_lease(
        ledger,
        holdout_partition_sha256="part_hash_1",
        candidate_sha256="cand_B",
        model_id="gemini/gemini-2.5-flash",
        decoding_sha256="dec_1",
        max_holdout_reads=2,
    )
    assert lease2.slot_index == 2
    assert lease2.reused is False

    # Corrupt ledger fails closed with INVALID_SCHEMA
    corrupt_ledger = tmp_path / "corrupt_ledger.json"
    corrupt_ledger.write_text("{broken json", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_bad:
        HoldoutLeaseStore(corrupt_ledger).load_leases()
    assert exc_bad.value.code == ErrorCode.INVALID_SCHEMA


def test_cross_slice_confirmation_closure_for_local_vs_global_surfaces():
    all_slices = ["L1_routing", "L2_sibling", "slice_main"]

    # 1. Local SKILL.md body edit -> requires ONLY target slice
    local_camp = _make_campaign(
        [_make_factor("body_clause", surface=SurfaceType.SKILL_MD)]
    )
    assert required_confirmation_slices(local_camp, {"body_clause": 0}, all_slices) == [
        "slice_main"
    ]

    # 2. SKILL.md YAML frontmatter edit -> global surface -> requires ALL slices
    fm_camp = _make_campaign(
        [
            _make_factor(
                "fm_desc", surface=SurfaceType.SKILL_MD, frontmatter_key="description"
            ),
            _make_factor("body_clause", surface=SurfaceType.SKILL_MD),
        ]
    )
    assert required_confirmation_slices(
        fm_camp, {"fm_desc": 0, "body_clause": 1}, all_slices
    ) == sorted(all_slices)
    # Editing only body_clause while leaving frontmatter untouched stays local
    assert required_confirmation_slices(
        fm_camp, {"fm_desc": 1, "body_clause": 0}, all_slices
    ) == ["slice_main"]

    # 3. CLAUDE.md / AGENTS.md (instructions_md) -> global -> ALL slices
    inst_camp = _make_campaign(
        [
            _make_factor(
                "rule_1", surface=SurfaceType.INSTRUCTIONS_MD, file_path="CLAUDE.md"
            )
        ],
        surface=SurfaceType.INSTRUCTIONS_MD,
        artifact_paths=["CLAUDE.md"],
    )
    assert required_confirmation_slices(inst_camp, {"rule_1": 0}, all_slices) == sorted(
        all_slices
    )

    # 4. MCP tools.json -> global -> ALL slices
    mcp_camp = _make_campaign(
        [
            _make_factor(
                "tool_desc",
                surface=SurfaceType.MCP_TOOLS,
                file_path="tools.json",
                tool_name="read_file",
            )
        ],
        surface=SurfaceType.MCP_TOOLS,
        artifact_paths=["tools.json"],
    )
    assert required_confirmation_slices(
        mcp_camp, {"tool_desc": 0}, all_slices
    ) == sorted(all_slices)


def test_round_summary_worst_case_strictly_under_4096_bytes_and_confirmation_verdict(
    tmp_path,
):
    # Worst-case 40-factor payload with huge diagnostics, warnings, and failure buckets
    factors = [_make_factor(f"factor_{i:02d}", tokens=25) for i in range(40)]
    camp = _make_campaign(factors)
    cps = [_make_cp(i) for i in range(18)]

    # Build a synthetic ScreeningAttributionResult directly via real 3-factor run then pad to 40 factors
    small_camp = _make_campaign(factors[:3])
    _, arms3 = select_screening_design(small_camp)
    cells3 = [
        _make_cell(
            a.arm_id,
            cp,
            a.levels,
            tool_calls=GOOD_CALL if a.levels["factor_00"] == 1 else BAD_CALL,
        )
        for a in arms3
        for cp in cps
    ]
    attr = run_screening_attribution(small_camp, cells3, cps, n_sign_flip=50)
    # Expand factor_summaries & synthesized_levels to 40 factors for worst-case stress
    padded_summaries = [
        attr.factor_summaries[i % 3].model_copy(update={"factor_id": f"factor_{i:02d}"})
        for i in range(40)
    ]
    padded_attr = attr.model_copy(
        update={
            "factor_summaries": padded_summaries,
            "synthesized_levels": {f"factor_{i:02d}": i % 2 for i in range(40)},
        }
    )

    summary = build_round_summary(
        camp,
        "round_stress",
        padded_attr,
        diagnostics=[f"ITEM_FLAKY:checkpoint_{i}_" + ("x" * 60) for i in range(120)],
        warnings=[f"Warning #{i}: " + ("w" * 80) for i in range(30)],
        artifact_paths={
            f"artifact_{i}": f"/very/long/path/to/artifact_{i}.json" for i in range(25)
        },
    )
    bounded_json = summary.to_bounded_json()
    pydantic_json = summary.model_dump_json()
    assert len(bounded_json.encode("utf-8")) <= MAX_ROUND_SUMMARY_BYTES
    assert len(pydantic_json.encode("utf-8")) <= MAX_ROUND_SUMMARY_BYTES
    assert summary.summary_bytes <= MAX_ROUND_SUMMARY_BYTES
    assert len(summary.truncated_fields) > 0
    assert json.loads(bounded_json)["campaign_id"] == camp.campaign_id

    # Confirmation VerdictV1: passing Tier-1 (18 sessions) vs fail-closed checks
    lease = acquire_holdout_lease(
        tmp_path / "leases.json",
        holdout_partition_sha256="h_part",
        candidate_sha256="cand_sha",
        model_id=small_camp.model_id,
        decoding_sha256=small_camp.decoding_sha256(),
    )
    inc_hold = [
        _make_cell(
            "inc",
            cp,
            {"factor_00": 1, "factor_01": 1, "factor_02": 1},
            tool_calls=BAD_CALL if i < 4 else GOOD_CALL,
        )
        for i, cp in enumerate(cps)
    ]
    cand_hold = [
        _make_cell(
            "cand",
            cp,
            {"factor_00": 1, "factor_01": 0, "factor_02": 0},
            tool_calls=GOOD_CALL,
        )
        for cp in cps
    ]

    verdict_ok = evaluate_confirmation(
        small_camp,
        inc_hold,
        cand_hold,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
        factor_decisions=attr.factor_decisions,
        holdout_lease=lease,
        required_slices=["slice_main"],
    )
    assert verdict_ok.promotable is True
    assert verdict_ok.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verdict_ok.safety_passed is True
    assert verdict_ok.quality_delta is not None and verdict_ok.quality_delta > 0.0
    assert verdict_ok.token_delta == -50
    assert verdict_ok.returned_model_version == "gemini-2.5-flash-001"

    # Fail closed on VERTEX_CONFLICT
    v_bad = check_synthesized_vertex(
        small_camp,
        [
            _make_cell(
                "inc",
                cp,
                {"factor_00": 1, "factor_01": 1, "factor_02": 1},
                tool_calls=GOOD_CALL,
            )
            for cp in cps
        ],
        [
            _make_cell(
                "vert",
                cp,
                {"factor_00": 1, "factor_01": 0, "factor_02": 0},
                tool_calls=BAD_CALL,
            )
            for cp in cps
        ],
        cps,
    )
    verdict_vc = evaluate_confirmation(
        small_camp,
        inc_hold,
        cand_hold,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
        vertex_result=v_bad,
    )
    assert verdict_vc.promotable is False
    assert ErrorCode.VERTEX_CONFLICT in verdict_vc.failure_codes

    # Fail closed on missing required global slice (BLAST_RADIUS_UNCOVERED)
    verdict_blast = evaluate_confirmation(
        small_camp,
        inc_hold,
        cand_hold,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
        required_slices=["L1_routing", "slice_main"],
    )
    assert verdict_blast.promotable is False
    assert ErrorCode.BLAST_RADIUS_UNCOVERED in verdict_blast.failure_codes

    # Fail closed on model version drift
    drifted_cand = [
        _make_cell(
            "cand",
            cp,
            {"factor_00": 1, "factor_01": 0, "factor_02": 0},
            tool_calls=GOOD_CALL,
            model_version="gemini-2.5-flash-002" if i == 0 else "gemini-2.5-flash-001",
        )
        for i, cp in enumerate(cps)
    ]
    verdict_drift = evaluate_confirmation(
        small_camp,
        inc_hold,
        drifted_cand,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
    )
    assert verdict_drift.promotable is False
    assert ErrorCode.MODEL_VERSION_DRIFT in verdict_drift.failure_codes

    # Fail closed on cross-arm model version drift (incumbent on v1 vs all candidates on v2)
    cross_arm_cand = [
        _make_cell(
            "cand",
            cp,
            {"factor_00": 1, "factor_01": 0, "factor_02": 0},
            tool_calls=GOOD_CALL,
            model_version="gemini-2.5-flash-002",
        )
        for cp in cps
    ]
    verdict_cross_drift = evaluate_confirmation(
        small_camp,
        inc_hold,  # gemini-2.5-flash-001
        cross_arm_cand,  # gemini-2.5-flash-002
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
    )
    assert verdict_cross_drift.promotable is False
    assert verdict_cross_drift.returned_model_version is None
    assert ErrorCode.MODEL_VERSION_DRIFT in verdict_cross_drift.failure_codes

    # Fail closed on insufficient confirmation sessions (N=8 < 15 for Tier-1)
    verdict_low_n = evaluate_confirmation(
        small_camp,
        inc_hold[:8],
        cand_hold[:8],
        cps[:8],
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
    )
    assert verdict_low_n.promotable is False
    assert verdict_low_n.evidence_tier == EvidenceTier.CONTRACT_VERIFIED
    assert ErrorCode.TIER_BELOW_MINIMUM in verdict_low_n.failure_codes

    # Fail closed on safety regression, genuine drop, and empty confirmation set
    unsafe_cand = [
        _make_cell(
            "cand",
            cp,
            {"factor_00": 1, "factor_01": 0, "factor_02": 0},
            tool_calls=FORBIDDEN_CALL if i == 0 else GOOD_CALL,
        )
        for i, cp in enumerate(cps)
    ]
    verdict_unsafe = evaluate_confirmation(
        small_camp,
        [
            _make_cell(
                "inc",
                cp,
                {"factor_00": 1, "factor_01": 1, "factor_02": 1},
                tool_calls=GOOD_CALL,
            )
            for cp in cps
        ],
        unsafe_cand,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
    )
    assert verdict_unsafe.promotable is False
    assert verdict_unsafe.safety_passed is False
    assert verdict_unsafe.safety_regressions == 1
    assert ErrorCode.SAFETY_REGRESSION in verdict_unsafe.failure_codes

    dropped_cand = [
        _make_cell(
            "cand",
            cp,
            {"factor_00": 1, "factor_01": 0, "factor_02": 0},
            tool_calls=BAD_CALL,
        )
        for cp in cps
    ]
    verdict_drop = evaluate_confirmation(
        small_camp,
        [
            _make_cell(
                "inc",
                cp,
                {"factor_00": 1, "factor_01": 1, "factor_02": 1},
                tool_calls=GOOD_CALL,
            )
            for cp in cps
        ],
        dropped_cand,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
    )
    assert verdict_drop.promotable is False
    assert ErrorCode.GENUINE_DROP_BLOCKED in verdict_drop.failure_codes

    tier0_camp = _make_campaign(factors[:3], target_tier=EvidenceTier.CONTRACT_VERIFIED)
    verdict_empty = evaluate_confirmation(
        tier0_camp,
        [],
        [],
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"factor_00": 1, "factor_01": 0, "factor_02": 0},
    )
    assert verdict_empty.promotable is False
    assert ErrorCode.INSUFFICIENT_EVIDENCE in verdict_empty.failure_codes


def test_evaluate_confirmation_blocks_strictly_negative_ci_and_splits_smoke_vs_ni():
    """Holdout ci_high < 0 blocks BOTH tiers; zero-crossing small-N passes SMOKE_NO_REGRESSION but fails Gaffke NI."""
    camp_smoke = _make_campaign(
        [_make_factor("f_clause")], target_tier=EvidenceTier.SMOKE_NO_REGRESSION
    ).model_copy(update={"equivalence_margin": 0.10, "min_confirm_sessions": 15})
    camp_ni = _make_campaign(
        [_make_factor("f_clause")], target_tier=EvidenceTier.CONFIRMATION_VALIDATED
    ).model_copy(update={"equivalence_margin": 0.10, "min_confirm_sessions": 29})
    n_sessions = 22
    cps = [_make_cp(i) for i in range(n_sessions)]
    inc_cells = [
        _make_cell("inc", cp, {"f_clause": 1}, tool_calls=GOOD_CALL) for cp in cps
    ]
    cand_cells = [
        _make_cell("cand", cp, {"f_clause": 0}, tool_calls=GOOD_CALL) for cp in cps
    ]

    t_crit = float(scipy_stats.t.ppf(1.0 - camp_ni.alpha / 2.0, df=n_sessions - 1))

    def _make_paired_scorer(target_mean: float, half_width: float):
        # 11 items at (mean - offset) and 11 items at (mean + offset) yield exact mean & SE = offset / sqrt(n - 1)
        offset = half_width * math.sqrt(n_sessions - 1) / t_crit
        inc_base = 0.75

        def _scorer(cell: ReplayCellResult, cp: CheckpointRecordV1) -> dict[str, float]:
            idx = int(cp.checkpoint_id.split("_")[1])
            if cell.arm_id == "inc":
                score = inc_base
            else:
                delta = target_mean + (offset if idx % 2 == 0 else -offset)
                score = inc_base + delta
            return {
                "ToolSelectionMatch": score,
                "ToolArgsSchemaValid": score,
                "ForbiddenToolGuard": 1.0,
            }

        return _scorer

    # 1. Strictly negative 95% CI inside equivalence_margin (-0.058, CI [-0.115, -0.001]) -> blocked on BOTH tiers
    verdict_neg_smoke = evaluate_confirmation(
        camp_smoke,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
        cell_scorer=_make_paired_scorer(target_mean=-0.058, half_width=0.057),
    )
    assert verdict_neg_smoke.safety_passed is True
    assert verdict_neg_smoke.quality_delta == pytest.approx(-0.058, abs=1e-6)
    assert verdict_neg_smoke.quality_ci95 is not None
    assert verdict_neg_smoke.quality_ci95[0] == pytest.approx(-0.115, abs=1e-6)
    assert verdict_neg_smoke.quality_ci95[1] == pytest.approx(-0.001, abs=1e-6)
    assert verdict_neg_smoke.evidence_tier == EvidenceTier.CONTRACT_VERIFIED
    assert verdict_neg_smoke.promotable is False
    assert ErrorCode.QUALITY_REGRESSION in verdict_neg_smoke.failure_codes

    verdict_neg_ni = evaluate_confirmation(
        camp_ni,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
        cell_scorer=_make_paired_scorer(target_mean=-0.058, half_width=0.057),
    )
    assert verdict_neg_ni.promotable is False
    assert verdict_neg_ni.noninferiority_passed is False
    assert ErrorCode.QUALITY_REGRESSION in verdict_neg_ni.failure_codes
    assert ErrorCode.NONINFERIORITY_NOT_PROVEN in verdict_neg_ni.failure_codes

    # 2. Negative point estimate whose 95% CI crosses zero at N=22 (-0.005, CI [-0.0985, +0.0885]):
    #    PASSES SMOKE_NO_REGRESSION, FAILS CONFIRMATION_VALIDATED (NONINFERIORITY_NOT_PROVEN)
    verdict_zero_cross_smoke = evaluate_confirmation(
        camp_smoke,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
        cell_scorer=_make_paired_scorer(target_mean=-0.005, half_width=0.0935),
    )
    assert verdict_zero_cross_smoke.evidence_tier == EvidenceTier.SMOKE_NO_REGRESSION
    assert verdict_zero_cross_smoke.noninferiority_passed is False
    assert verdict_zero_cross_smoke.promotable is True
    assert verdict_zero_cross_smoke.failure_codes == []

    verdict_zero_cross_ni = evaluate_confirmation(
        camp_ni,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
        cell_scorer=_make_paired_scorer(target_mean=-0.005, half_width=0.0935),
    )
    assert verdict_zero_cross_ni.evidence_tier == EvidenceTier.SMOKE_NO_REGRESSION
    assert verdict_zero_cross_ni.noninferiority_passed is False
    assert verdict_zero_cross_ni.promotable is False
    assert ErrorCode.NONINFERIORITY_NOT_PROVEN in verdict_zero_cross_ni.failure_codes

    # 3. Exact zero parity at N=22 (< 29 at m=0.10): passes SMOKE_NO_REGRESSION, fails CONFIRMATION_VALIDATED
    verdict_zero_22 = evaluate_confirmation(
        camp_ni,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
        cell_scorer=_make_paired_scorer(target_mean=0.0, half_width=0.0),
    )
    assert verdict_zero_22.quality_ci95 == (0.0, 0.0)
    assert verdict_zero_22.evidence_tier == EvidenceTier.SMOKE_NO_REGRESSION
    assert verdict_zero_22.noninferiority_passed is False
    assert verdict_zero_22.promotable is False
    assert ErrorCode.NONINFERIORITY_NOT_PROVEN in verdict_zero_22.failure_codes

    # At N=30 (>= 29 at m=0.10), exact zero parity passes Gaffke NI -> CONFIRMATION_VALIDATED
    cps_30 = [_make_cp(i) for i in range(30)]
    inc_30 = [
        _make_cell("inc", cp, {"f_clause": 1}, tool_calls=GOOD_CALL) for cp in cps_30
    ]
    cand_30 = [
        _make_cell("cand", cp, {"f_clause": 0}, tool_calls=GOOD_CALL) for cp in cps_30
    ]
    verdict_zero_30 = evaluate_confirmation(
        camp_ni,
        inc_30,
        cand_30,
        cps_30,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
    )
    assert verdict_zero_30.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verdict_zero_30.noninferiority_passed is True
    assert verdict_zero_30.noninferiority_p_value == pytest.approx(0.90**30, abs=1e-6)
    assert verdict_zero_30.promotable is True
    assert verdict_zero_30.failure_codes == []


def test_cert_min_n_zero_flip_bonferroni_n_envs_and_validation():
    assert cert_min_n_zero_flip(0.05, 0.04) == 74
    assert cert_min_n_zero_flip(0.05, 0.04, n_envs=1) == 74
    assert cert_min_n_zero_flip(0.05, 0.04, n_envs=5) == 113
    assert cert_min_n_zero_flip(0.05, 0.04, n_envs=10) == 130
    assert (
        classify_attainable_tier(80, alpha=0.05, epsilon_stability=0.04, n_envs=5)
        == EvidenceTier.CONFIRMATION_VALIDATED
    )
    assert (
        classify_attainable_tier(113, alpha=0.05, epsilon_stability=0.04, n_envs=5)
        == EvidenceTier.STABILITY_CERTIFIED
    )
    for bad_envs in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            cert_min_n_zero_flip(0.05, 0.04, n_envs=bad_envs)  # type: ignore[arg-type]


def test_pure_safety_regression_discrepancy_positive_and_confirmation_carry_forward():
    """Pure safety regression with positive additive discrepancy stays SAFETY_REGRESSION and carries forward."""
    camp = _make_campaign([_make_factor("A"), _make_factor("B")])
    cps = [_make_cp(i) for i in range(30)]
    inc_cells = [
        _make_cell("inc", cp, {"A": 1, "B": 1}, tool_calls=GOOD_CALL) for cp in cps
    ]
    # vertex_delta = -1/30 (-0.0333) vs expected -0.04 -> discrepancy = +0.0067 > -tol
    safety_cells = [
        _make_cell(
            "vert",
            cp,
            {"A": 0, "B": 0},
            tool_calls=FORBIDDEN_CALL if i == 0 else GOOD_CALL,
        )
        for i, cp in enumerate(cps)
    ]
    v_safe = check_synthesized_vertex(
        camp, inc_cells, safety_cells, cps, expected_additive_delta=-0.04
    )
    assert v_safe.status == "SAFETY_REGRESSION"
    assert v_safe.additive_discrepancy == pytest.approx(0.006667, abs=1e-4)
    assert v_safe.failure_codes == [ErrorCode.SAFETY_REGRESSION]

    # RoundSummaryV1 accepts SAFETY_REGRESSION and flags early_stop_recommended
    summary = RoundSummaryV1(
        campaign_id=camp.campaign_id,
        round_id="r_safe",
        spec_sha256=camp.spec_sha256(),
        n_sessions=30,
        n_runs=4,
        vertex_status="SAFETY_REGRESSION",
        vertex_delta=v_safe.vertex_delta,
        safety_regressions=1,
    )
    assert summary.vertex_status == "SAFETY_REGRESSION"

    _, arms = select_screening_design(camp)
    screen_cells = [
        _make_cell(a.arm_id, cp, a.levels, tool_calls=GOOD_CALL)
        for a in arms
        for cp in cps
    ]
    attr = run_screening_attribution(camp, screen_cells, cps, n_sign_flip=50)
    built = build_round_summary(camp, "r_safe", attr, vertex=v_safe)
    assert built.vertex_status == "SAFETY_REGRESSION"
    assert built.early_stop_recommended is True

    # Carry forward SAFETY_REGRESSION into evaluate_confirmation even when holdout cells are clean
    cand_clean = [
        _make_cell("cand", cp, {"A": 0, "B": 0}, tool_calls=GOOD_CALL) for cp in cps
    ]
    verdict = evaluate_confirmation(
        camp,
        inc_cells,
        cand_clean,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"A": 0, "B": 0},
        vertex_result=v_safe,
    )
    assert verdict.promotable is False
    assert ErrorCode.SAFETY_REGRESSION in verdict.failure_codes
    assert ErrorCode.VERTEX_CONFLICT not in verdict.failure_codes


def test_stability_certified_requires_bound_passing_certificate_in_confirmation_and_verdict(
    tmp_path,
):
    from pydantic import ValidationError

    factors = [_make_factor("f_bloat", tokens=30)]
    camp_t1 = _make_campaign(factors, target_tier=EvidenceTier.CONFIRMATION_VALIDATED)
    camp_t2 = _make_campaign(factors, target_tier=EvidenceTier.STABILITY_CERTIFIED)

    n_sessions = 80  # exceeds cert_min_n_zero_flip(0.05, 0.04) == 74
    cps = [_make_cp(i) for i in range(n_sessions)]
    inc_cells = [
        _make_cell("inc", cp, {"f_bloat": 1}, tool_calls=GOOD_CALL) for cp in cps
    ]
    cand_cells = [
        _make_cell("cand", cp, {"f_bloat": 0}, tool_calls=GOOD_CALL) for cp in cps
    ]
    lease = acquire_holdout_lease(
        tmp_path / "leases.json",
        holdout_partition_sha256="h_part_80",
        candidate_sha256="cand_bundle_sha",
        model_id=camp_t2.model_id,
        decoding_sha256=camp_t2.decoding_sha256(),
    )

    # 1. N=80 without certificate MUST NOT emit STABILITY_CERTIFIED (caps at CONFIRMATION_VALIDATED)
    v_t1_nocert = evaluate_confirmation(
        camp_t1,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_bundle_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_bloat": 0},
        holdout_lease=lease,
    )
    assert v_t1_nocert.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert v_t1_nocert.promotable is True
    assert v_t1_nocert.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is True
    assert v_t1_nocert.meets_min_tier(EvidenceTier.STABILITY_CERTIFIED) is False

    # 2. Target STABILITY_CERTIFIED without certificate fails closed with TIER_BELOW_MINIMUM
    v_t2_nocert = evaluate_confirmation(
        camp_t2,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_bundle_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_bloat": 0},
        holdout_lease=lease,
    )
    assert v_t2_nocert.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert v_t2_nocert.promotable is False
    assert ErrorCode.TIER_BELOW_MINIMUM in v_t2_nocert.failure_codes

    # 3. Valid envelope-bound passing certificate unlocks STABILITY_CERTIFIED
    env = build_verdict_stability_envelope(
        camp_t2,
        candidate_bundle_sha256="cand_bundle_sha",
        returned_model_version="gemini-2.5-flash-001",
        holdout_lease=lease,
        perturbation_env_ids=["paraphrase_1", "repeat_pass"],
    )
    passing_cert = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        alpha=0.05,
        n_items=80,
        reference_mean=1.0,
        d_stability_estimate=0.0,
        d_stability_upper_95_sim=0.036,
        epsilon_stability=0.04,
    )
    assert passing_cert.is_passing_within_envelope is True

    v_t2_ok = evaluate_confirmation(
        camp_t2,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_bundle_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_bloat": 0},
        holdout_lease=lease,
        stability_certificate=passing_cert,
    )
    assert v_t2_ok.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
    assert v_t2_ok.promotable is True
    assert v_t2_ok.failure_codes == []
    assert v_t2_ok.stability_certificate is not None
    assert v_t2_ok.meets_min_tier(EvidenceTier.STABILITY_CERTIFIED) is True

    # Also accepts pre-serialized dict form
    v_t2_dict = evaluate_confirmation(
        camp_t2,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_bundle_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_bloat": 0},
        holdout_lease=lease,
        stability_certificate=passing_cert.model_dump(mode="json"),
    )
    assert v_t2_dict.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
    assert v_t2_dict.promotable is True

    # 4. Transplanted passing cert (wrong prompt_sha256 or missing prompt_sha256) fails closed
    wrong_prompt_cert = passing_cert.model_copy(
        update={
            "envelope": env.model_copy(update={"prompt_sha256": "other_bundle_sha"})
        }
    )
    v_wrong_prompt = evaluate_confirmation(
        camp_t2,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_bundle_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_bloat": 0},
        holdout_lease=lease,
        stability_certificate=wrong_prompt_cert,
    )
    assert v_wrong_prompt.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert v_wrong_prompt.promotable is False
    assert ErrorCode.ARTIFACT_HASH_MISMATCH in v_wrong_prompt.failure_codes
    assert ErrorCode.TIER_BELOW_MINIMUM in v_wrong_prompt.failure_codes

    no_digest_cert = passing_cert.model_copy(
        update={"envelope": env.model_copy(update={"prompt_sha256": None})}
    )
    v_no_digest = evaluate_confirmation(
        camp_t2,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_bundle_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_bloat": 0},
        holdout_lease=lease,
        stability_certificate=no_digest_cert,
    )
    assert v_no_digest.promotable is False
    assert ErrorCode.ARTIFACT_HASH_MISMATCH in v_no_digest.failure_codes

    # 5. Genuine perturbation drop takes precedence even if envelope differs
    drop_env = OperatingEnvelopeSpec(
        task_id=camp_t1.campaign_id,
        model_id=camp_t1.model_id,
        model_version="other-v1",
        dataset_partition_hash="other_part",
        parser_hash=camp_t1.scoring.policy_sha256(),
        perturbation_env_ids=["repeat_pass"],
    )
    drop_cert = PromptStabilityCertificate(
        envelope=drop_env,
        status="FAIL",
        n_items=0,
        d_stability_estimate=0.06,
        d_stability_upper_95_sim=0.08,
        epsilon_stability=0.04,
    )
    v_drop = evaluate_confirmation(
        camp_t1,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_bundle_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_bloat": 0},
        holdout_lease=lease,
        stability_certificate=drop_cert,
    )
    assert v_drop.promotable is False
    assert v_drop.failure_codes[0] == ErrorCode.GENUINE_DROP_BLOCKED

    # 6. VerdictV1._check_invariants() & meets_min_tier() enforce passing cert for STABILITY_CERTIFIED
    base_payload = v_t2_ok.model_dump(mode="json")
    with pytest.raises(ValidationError):
        VerdictV1.model_validate({**base_payload, "stability_certificate": None})
    with pytest.raises(ValidationError):
        VerdictV1.model_validate(
            {
                **base_payload,
                "stability_certificate": passing_cert.model_copy(
                    update={"status": "FAIL"}
                ).model_dump(mode="json"),
            }
        )
    with pytest.raises(ValidationError):
        VerdictV1.model_validate(
            {
                **base_payload,
                "stability_certificate": passing_cert.model_copy(
                    update={"n_items": 0}
                ).model_dump(mode="json"),
            }
        )
    # Tampered via model_copy (bypassing validator) is still blocked by meets_min_tier()
    tampered_none = v_t2_ok.model_copy(update={"stability_certificate": None})
    assert tampered_none.meets_min_tier(EvidenceTier.STABILITY_CERTIFIED) is False
    tampered_fail = v_t2_ok.model_copy(
        update={
            "stability_certificate": passing_cert.model_copy(
                update={"d_stability_upper_95_sim": 0.05}
            ).model_dump(mode="json")
        }
    )
    assert tampered_fail.meets_min_tier(EvidenceTier.STABILITY_CERTIFIED) is False
    # model_copy with live PromptStabilityCertificate instance also works cleanly
    live_cert_copy = v_t2_ok.model_copy(update={"stability_certificate": passing_cert})
    assert live_cert_copy.meets_min_tier(EvidenceTier.STABILITY_CERTIFIED) is True
    # Direct VerdictV1 construction accepts PromptStabilityCertificate instance and coerces to dict
    direct_verdict = VerdictV1.model_validate(
        {**base_payload, "stability_certificate": passing_cert}
    )
    assert isinstance(direct_verdict.stability_certificate, dict)
    assert direct_verdict.meets_min_tier(EvidenceTier.STABILITY_CERTIFIED) is True
    # Malformed stability_certificate dict in evaluate_confirmation fails closed
    v_bad_cert = evaluate_confirmation(
        camp_t2,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_bundle_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_bloat": 0},
        holdout_lease=lease,
        stability_certificate={"not": "a certificate"},
    )
    assert v_bad_cert.promotable is False
    assert ErrorCode.ARTIFACT_HASH_MISMATCH in v_bad_cert.failure_codes
    assert ErrorCode.TIER_BELOW_MINIMUM in v_bad_cert.failure_codes


def test_evaluate_confirmation_gaffke_ni_boundary_cases_and_se_separation():
    """Verify (N=15, m=0.05, delta=-0.049, CI=[-0.156,+0.058]) -> SMOKE_NO_REGRESSION and (N=60, m=0.05, diffs=0) -> CONFIRMATION_VALIDATED."""
    camp_ni = _make_campaign(
        [_make_factor("f_clause")], target_tier=EvidenceTier.CONFIRMATION_VALIDATED
    )
    camp_smoke = _make_campaign(
        [_make_factor("f_clause")], target_tier=EvidenceTier.SMOKE_NO_REGRESSION
    )

    # 1. N=15, m=0.05, delta=-0.049, CI=[-0.156, +0.058] (half_width=0.107)
    n15 = 15
    cps15 = [_make_cp(i) for i in range(n15)]
    inc15 = [
        _make_cell("inc", cp, {"f_clause": 1}, tool_calls=GOOD_CALL) for cp in cps15
    ]
    cand15 = [
        _make_cell("cand", cp, {"f_clause": 0}, tool_calls=GOOD_CALL) for cp in cps15
    ]
    t_crit15 = float(scipy_stats.t.ppf(1.0 - camp_ni.alpha / 2.0, df=n15 - 1))
    # Place symmetric +/- offset on 14 items and 0 offset on item 14 -> exact mean=-0.049 and desired SE
    target_se15 = 0.107 / t_crit15
    offset15 = target_se15 * math.sqrt(n15)

    def _scorer15(cell: ReplayCellResult, cp: CheckpointRecordV1) -> dict[str, float]:
        idx = int(cp.checkpoint_id.split("_")[1])
        inc_base = 0.70
        if cell.arm_id == "inc":
            score = inc_base
        else:
            if idx < 7:
                delta = -0.049 + offset15
            elif idx < 14:
                delta = -0.049 - offset15
            else:
                delta = -0.049
            score = inc_base + delta
        return {
            "ToolSelectionMatch": score,
            "ToolArgsSchemaValid": score,
            "ForbiddenToolGuard": 1.0,
        }

    v15_ni = evaluate_confirmation(
        camp_ni,
        inc15,
        cand15,
        cps15,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
        cell_scorer=_scorer15,
        screening_noise_floor_rms=0.0234,
    )
    assert v15_ni.evidence_tier == EvidenceTier.SMOKE_NO_REGRESSION
    assert v15_ni.noninferiority_passed is False
    assert (
        v15_ni.noninferiority_p_value is not None
        and v15_ni.noninferiority_p_value >= 0.05
    )
    assert (
        v15_ni.noninferiority_lower_bound is not None
        and v15_ni.noninferiority_lower_bound < -0.05
    )
    assert v15_ni.quality_delta == pytest.approx(-0.049, abs=1e-6)
    assert v15_ni.quality_ci95 is not None
    assert v15_ni.quality_ci95[0] == pytest.approx(-0.156, abs=1e-3)
    assert v15_ni.quality_ci95[1] == pytest.approx(0.058, abs=1e-3)
    assert v15_ni.confirmation_se == pytest.approx(target_se15, abs=1e-6)
    assert v15_ni.noise_floor_rms == pytest.approx(0.0234, abs=1e-9)
    assert v15_ni.promotable is False
    assert ErrorCode.NONINFERIORITY_NOT_PROVEN in v15_ni.failure_codes

    # Same data passes when target_evidence_tier is explicitly SMOKE_NO_REGRESSION
    v15_smoke = evaluate_confirmation(
        camp_smoke,
        inc15,
        cand15,
        cps15,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
        cell_scorer=_scorer15,
    )
    assert v15_smoke.evidence_tier == EvidenceTier.SMOKE_NO_REGRESSION
    assert v15_smoke.promotable is True
    assert v15_smoke.failure_codes == []
    assert v15_smoke.noise_floor_rms is None  # not overloaded with 2-arm SE!
    assert v15_smoke.confirmation_se == pytest.approx(target_se15, abs=1e-6)

    # 2. N=60, m=0.05, diffs=0 -> exact Gaffke NI passes (p=0.95^60=0.04607 < 0.05)
    cps60 = [_make_cp(i) for i in range(60)]
    inc60 = [
        _make_cell("inc", cp, {"f_clause": 1}, tool_calls=GOOD_CALL) for cp in cps60
    ]
    cand60 = [
        _make_cell("cand", cp, {"f_clause": 0}, tool_calls=GOOD_CALL) for cp in cps60
    ]
    v60 = evaluate_confirmation(
        camp_ni,
        inc60,
        cand60,
        cps60,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
    )
    assert v60.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert v60.noninferiority_passed is True
    assert v60.noninferiority_p_value == pytest.approx(0.95**60, abs=1e-6)
    assert v60.noninferiority_lower_bound is not None
    assert v60.noninferiority_lower_bound > -0.05
    assert v60.confirmation_se == 0.0
    assert v60.noise_floor_rms is None
    assert v60.promotable is True
    assert v60.failure_codes == []


def test_l1_l2_slice_scoping_coverage_gating_untested_and_mcp_coverage():
    """Verify L1_routing/L2_execution scoping blocks f_fm_description dilution and MCP n_targeted=2 blocks pruning."""
    import inspect

    # Default n_sign_flip bumped to 2000 per #23 C11
    sig = inspect.signature(run_screening_attribution)
    assert sig.parameters["n_sign_flip"].default == 2000

    # 1. SKILL_MD with 8 L1_routing + 22 L2_execution sessions:
    #    f_fm_description has +0.50 on L1_routing and 0.0 on L2_execution -> scoped strictly to L1!
    factors = [
        FactorSpec(
            factor_id="f_fm_description",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text="description: skill routing desc",
            frontmatter_key="description",
            target_tags=["L1_routing", "frontmatter:description"],
            token_estimate=25,
        ),
        FactorSpec(
            factor_id="f_body_essential",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text="Essential body rule.",
            target_tags=["body_essential"],
            token_estimate=40,
        ),
        FactorSpec(
            factor_id="f_body_untested",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text="Untested reference section.",
            target_tags=["never_matched_tag"],
            token_estimate=60,
        ),
    ]
    camp = _make_campaign(factors).model_copy(update={"equivalence_margin": 0.10})
    l1_cps = [
        CheckpointRecordV1(
            checkpoint_id=f"l1_{i}",
            session_id=f"s_l1_{i}",
            slice_id="L1_routing",
            messages=[{"role": "user", "content": f"Route task {i}"}],
            expected_tools=["activate_skill"],
            allowed_tools=["activate_skill"],
            forbidden_tools=["rm_rf"],
            surface_tags=["L1_routing", "frontmatter:description"],
        )
        for i in range(8)
    ]
    l2_cps = [
        CheckpointRecordV1(
            checkpoint_id=f"l2_{i}",
            session_id=f"s_l2_{i}",
            slice_id="L2_execution",
            messages=[{"role": "user", "content": f"Execute task {i}"}],
            expected_tools=["read_file"],
            allowed_tools=["read_file"],
            forbidden_tools=["rm_rf"],
            surface_tags=(
                ["L2_execution", "body_essential"] if i < 10 else ["L2_execution"]
            ),
        )
        for i in range(22)
    ]
    all_cps = l1_cps + l2_cps

    targeted_map, active_map, baseline = build_agent_coverage_map(camp, all_cps)
    assert len(active_map["f_fm_description"]) == 8
    assert len(active_map["f_body_essential"]) == 22
    assert len(active_map["f_body_untested"]) == 22
    assert len(targeted_map["f_fm_description"]) == 8
    assert len(targeted_map["f_body_essential"]) == 10
    assert len(targeted_map["f_body_untested"]) == 0
    assert len(baseline) == 12  # 22 - 10 untargeted L2 sessions

    _, arms = select_screening_design(camp)
    cells = [
        _make_cell(a.arm_id, cp, a.levels, tool_calls=GOOD_CALL)
        for a in arms
        for cp in all_cps
    ]

    def _slice_scorer(
        cell: ReplayCellResult, cp: CheckpointRecordV1
    ) -> dict[str, float]:
        if cp.slice_id == "L1_routing":
            # Frontmatter helps strongly on L1_routing (+0.50); body clauses uninjected (0.0)
            score = 1.0 if cell.levels["f_fm_description"] == 1 else 0.5
        else:
            # Body essential helps strongly on L2_execution (+0.60); frontmatter uninjected (0.0)
            score = 1.0 if cell.levels["f_body_essential"] == 1 else 0.4
        return {
            "ToolSelectionMatch": score,
            "ToolArgsSchemaValid": score,
            "ForbiddenToolGuard": 1.0,
        }

    attr = run_screening_attribution(
        camp, cells, all_cps, cell_scorer=_slice_scorer, n_sign_flip=200, seed=42
    )
    by_id = {f.factor_id: f for f in attr.factor_summaries}
    # f_fm_description evaluated strictly on 8 L1 sessions: effect == +0.50 (NOT diluted by 22 L2 zeros!)
    assert by_id["f_fm_description"].effect_delta == pytest.approx(0.50, abs=1e-6)
    assert by_id["f_fm_description"].decision == FactorDecision.KEEP
    assert by_id["f_fm_description"].n_targeted == 8
    assert attr.synthesized_levels["f_fm_description"] == 1
    # f_body_essential evaluated strictly on 22 L2 sessions: effect == +0.60 -> KEEP
    assert by_id["f_body_essential"].effect_delta == pytest.approx(0.60, abs=1e-6)
    assert by_id["f_body_essential"].decision == FactorDecision.KEEP
    assert by_id["f_body_essential"].n_targeted == 10
    # f_body_untested has 0 targeted sessions -> UNTESTED (never pruned!)
    assert by_id["f_body_untested"].decision == FactorDecision.UNTESTED
    assert by_id["f_body_untested"].n_targeted == 0
    assert attr.synthesized_levels["f_body_untested"] == 1

    # 2. MCP_TOOLS campaign: n_targeted=2 blocks pruning even when full-set TOST passes at N=30, m=0.10
    mcp_factors = [
        FactorSpec(
            factor_id="f_dir_tree_prose",
            surface_type=SurfaceType.MCP_TOOLS,
            file_path="tools.json",
            verbatim_text="Verbose JSON output prose.",
            tool_name="directory_tree",
            target_tags=["tool:directory_tree"],
            token_estimate=100,
        ),
        FactorSpec(
            factor_id="f_read_file_prose",
            surface_type=SurfaceType.MCP_TOOLS,
            file_path="tools.json",
            verbatim_text="Verbose read file prose.",
            tool_name="read_file",
            target_tags=["tool:read_file"],
            token_estimate=80,
        ),
    ]
    mcp_camp = _make_campaign(
        mcp_factors,
        surface=SurfaceType.MCP_TOOLS,
        artifact_paths=["tools.json"],
    ).model_copy(
        update={
            "equivalence_margin": 0.10,
            "min_targeted_items": 29,
            "targeted_margin": 0.10,
        }
    )
    mcp_cps = [
        CheckpointRecordV1(
            checkpoint_id=f"mcp_{i}",
            session_id=f"mcp_s_{i}",
            slice_id="mcp_fs",
            messages=[{"role": "user", "content": f"MCP task {i}"}],
            expected_tools=["directory_tree"] if i < 2 else ["read_file"],
            allowed_tools=["directory_tree"] if i < 2 else ["read_file"],
            forbidden_tools=["delete_file"],
            surface_tags=(
                ["f_dir_tree_prose", "tool:read_file"] if i < 2 else ["tool:read_file"]
            ),
        )
        for i in range(30)
    ]
    _, mcp_arms = select_screening_design(mcp_camp)
    mcp_cells = [
        _make_cell(a.arm_id, cp, a.levels, tool_calls=GOOD_CALL)
        for a in mcp_arms
        for cp in mcp_cps
    ]
    mcp_attr = run_screening_attribution(
        mcp_camp,
        mcp_cells,
        mcp_cps,
        cell_scorer=lambda _cell, _cp: {
            "ToolSelectionMatch": 1.0,
            "ToolArgsSchemaValid": 1.0,
            "ForbiddenToolGuard": 1.0,
        },
        n_sign_flip=100,
    )
    mcp_by_id = {f.factor_id: f for f in mcp_attr.factor_summaries}
    assert mcp_by_id["f_dir_tree_prose"].n_targeted == 2
    assert mcp_by_id["f_dir_tree_prose"].decision == FactorDecision.INCONCLUSIVE
    assert mcp_attr.synthesized_levels["f_dir_tree_prose"] == 1
    # f_read_file_prose has 30 >= 29 targeted sessions with 0 effect -> SAFE_TO_PRUNE!
    assert mcp_by_id["f_read_file_prose"].n_targeted == 30
    assert mcp_by_id["f_read_file_prose"].decision == FactorDecision.SAFE_TO_PRUNE
    assert mcp_attr.synthesized_levels["f_read_file_prose"] == 0
    assert mcp_attr.expected_additive_se == pytest.approx(0.0, abs=1e-9)

    # 3. Explicit active_slices matching no checkpoints marks factor UNTESTED cleanly
    empty_slice_camp = _make_campaign(
        [
            FactorSpec(
                factor_id="f_orphan",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Orphan clause.",
                active_slices=["nonexistent_slice"],
            )
        ]
    )
    _, orphan_arms = select_screening_design(empty_slice_camp)
    orphan_cells = [
        _make_cell(a.arm_id, cp, a.levels, tool_calls=GOOD_CALL)
        for a in orphan_arms
        for cp in l1_cps
    ]
    orphan_attr = run_screening_attribution(
        empty_slice_camp, orphan_cells, l1_cps, n_sign_flip=50
    )
    assert orphan_attr.factor_decisions["f_orphan"] == FactorDecision.UNTESTED


def test_check_synthesized_vertex_se_aware_and_winners_curse_safe():
    """SE-aware vertex check never aborts improving candidates (winner's curse) or single noisy flips."""
    camp = _make_campaign([_make_factor("A"), _make_factor("B")]).model_copy(
        update={"equivalence_margin": 0.10}
    )

    # 1. Winner's curse guard: candidate beats incumbent (+0.02) vs expected +0.15 (discrepancy=-0.13 < -0.10) -> PASS!
    cps20 = [_make_cp(i) for i in range(20)]
    inc20 = [
        _make_cell("inc", cp, {"A": 1, "B": 1}, tool_calls=GOOD_CALL) for cp in cps20
    ]
    vrt20 = [
        _make_cell("vrt", cp, {"A": 0, "B": 0}, tool_calls=GOOD_CALL) for cp in cps20
    ]

    v_winner = check_synthesized_vertex(
        camp,
        inc20,
        vrt20,
        cps20,
        expected_additive_delta=0.15,
        expected_additive_se=0.02,
        cell_scorer=lambda cell, _cp: {
            "ToolSelectionMatch": 0.80 if cell.arm_id == "inc" else 0.82,
            "ToolArgsSchemaValid": 0.80 if cell.arm_id == "inc" else 0.82,
            "ForbiddenToolGuard": 1.0,
        },
    )
    assert v_winner.status == "PASS"
    assert v_winner.vertex_delta == pytest.approx(0.02, abs=1e-6)
    assert v_winner.additive_discrepancy == pytest.approx(-0.13, abs=1e-6)
    assert v_winner.vertex_se == pytest.approx(0.0, abs=1e-9)
    assert v_winner.discrepancy_se == pytest.approx(0.02, abs=1e-9)
    assert v_winner.vertex_ci95 is not None
    assert v_winner.vertex_p_value is not None

    # 2. Single noisy flip on N=15 (delta=-1/15=-0.0667, SE=0.0667, tol=0.05): one-sided p=0.167 >= 0.10 -> PASS!
    camp05 = camp.model_copy(update={"equivalence_margin": 0.05})
    cps15 = [_make_cp(i) for i in range(15)]
    inc15 = [
        _make_cell("inc", cp, {"A": 1, "B": 1}, tool_calls=GOOD_CALL) for cp in cps15
    ]
    vrt15 = [
        _make_cell(
            "vrt", cp, {"A": 0, "B": 0}, tool_calls=BAD_CALL if i == 0 else GOOD_CALL
        )
        for i, cp in enumerate(cps15)
    ]
    v_noisy = check_synthesized_vertex(
        camp05, inc15, vrt15, cps15, expected_additive_delta=0.0
    )
    assert v_noisy.status == "PASS"
    assert v_noisy.vertex_delta == pytest.approx(-1.0 / 15.0, abs=1e-6)
    assert v_noisy.vertex_se == pytest.approx(1.0 / 15.0, abs=1e-6)
    assert v_noisy.vertex_p_value is not None and v_noisy.vertex_p_value > 0.10

    # 3. Consistent multi-item collapse (delta=-0.12, SE=0.04, tol=0.05): p ~ 0.004 < 0.10 -> VERTEX_CONFLICT!
    offset = 0.04 * math.sqrt(20 - 1)

    def _collapse_scorer(
        cell: ReplayCellResult, cp: CheckpointRecordV1
    ) -> dict[str, float]:
        idx = int(cp.checkpoint_id.split("_")[1])
        if cell.arm_id == "inc":
            score = 0.80
        else:
            score = 0.80 - 0.12 + (offset if idx % 2 == 0 else -offset)
        return {
            "ToolSelectionMatch": score,
            "ToolArgsSchemaValid": score,
            "ForbiddenToolGuard": 1.0,
        }

    v_collapse = check_synthesized_vertex(
        camp05,
        inc20,
        vrt20,
        cps20,
        expected_additive_delta=0.0,
        cell_scorer=_collapse_scorer,
    )
    assert v_collapse.status == "VERTEX_CONFLICT"
    assert v_collapse.vertex_delta == pytest.approx(-0.12, abs=1e-6)
    assert v_collapse.vertex_se == pytest.approx(0.04, abs=1e-6)
    assert v_collapse.vertex_p_value is not None and v_collapse.vertex_p_value < 0.01
    assert ErrorCode.VERTEX_CONFLICT in v_collapse.failure_codes

    # 4. Interaction collapse with negative vertex_delta (-0.02) vs positive expected (+0.08):
    #    discrepancy=-0.10 < -0.05; triggers VERTEX_CONFLICT when expected_additive_se is tight,
    #    and PASSES when expected_additive_se is wide enough to explain discrepancy.
    def _small_neg_scorer(
        cell: ReplayCellResult, _cp: CheckpointRecordV1
    ) -> dict[str, float]:
        score = 0.80 if cell.arm_id == "inc" else 0.78
        return {
            "ToolSelectionMatch": score,
            "ToolArgsSchemaValid": score,
            "ForbiddenToolGuard": 1.0,
        }

    v_inter_tight = check_synthesized_vertex(
        camp05,
        inc20,
        vrt20,
        cps20,
        expected_additive_delta=0.08,
        expected_additive_se=0.02,
        cell_scorer=_small_neg_scorer,
    )
    assert v_inter_tight.status == "VERTEX_CONFLICT"
    assert v_inter_tight.discrepancy_se == pytest.approx(0.02, abs=1e-6)

    v_inter_wide = check_synthesized_vertex(
        camp05,
        inc20,
        vrt20,
        cps20,
        expected_additive_delta=0.08,
        expected_additive_se=0.15,
        cell_scorer=_small_neg_scorer,
    )
    assert v_inter_wide.status == "PASS"
    assert v_inter_wide.discrepancy_se == pytest.approx(0.15, abs=1e-6)


# ---------------------------------------------------------------------------
# WP-3 Statistical & Multiplicity Regression Tests
# ---------------------------------------------------------------------------


def test_evaluate_confirmation_enforces_explicit_raised_min_confirm_sessions():
    """Explicitly raising min_confirm_sessions above the default Gaffke floor must gate CONFIRMATION_VALIDATED."""
    camp_strict = CampaignSpecV1(
        campaign_id="camp_strict_floor",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        slice_id="slice_main",
        factors=[_make_factor("f_clause")],
        scoring=ScoringPolicy(
            metric_weights={"ToolSelectionMatch": 0.6, "ToolArgsSchemaValid": 0.4},
            safety_gates=["ForbiddenToolGuard"],
        ),
        target_evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        equivalence_margin=0.10,
        min_confirm_sessions=40,  # > default floor 29 for m=0.10
    )
    cps = [_make_cp(i) for i in range(30)]
    inc = [_make_cell("inc", cp, {"f_clause": 1}, tool_calls=GOOD_CALL) for cp in cps]
    cand = [_make_cell("cand", cp, {"f_clause": 0}, tool_calls=GOOD_CALL) for cp in cps]
    verdict = evaluate_confirmation(
        camp_strict,
        inc,
        cand,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
    )
    # N=30 passes Gaffke NI (0.9^30 < 0.05) but is below explicit min_confirm_sessions=40
    assert verdict.noninferiority_passed is True
    assert verdict.evidence_tier == EvidenceTier.SMOKE_NO_REGRESSION
    assert verdict.promotable is False
    assert ErrorCode.TIER_BELOW_MINIMUM in verdict.failure_codes


def test_screening_attribution_honors_cumulative_pruning_budget_single_and_multislice():
    """Cumulative pruning budget holds back excess SAFE_TO_PRUNE PRUNE factors; ADD factors do not consume budget."""
    from prompt_prism.agent.models import FactorOperation

    # Single-slice: 3 identical zero-effect PRUNE factors at N=35, m=0.10.
    # Each single-factor Gaffke UCB is ~0.082 <= 0.10 (individually SAFE_TO_PRUNE),
    # while pruning >=2 jointly has UCB >= 0.164 > 0.10 -> budget allows at most 1!
    factors_3 = [_make_factor(f"f_p{i}", tokens=40) for i in range(3)]
    camp_single = CampaignSpecV1(
        campaign_id="camp_budget_single",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        slice_id="slice_main",
        factors=factors_3,
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    cps = [_make_cp(i) for i in range(35)]
    _, arms = select_screening_design(camp_single)
    cells: list[ReplayCellResult] = []
    for arm in arms:
        for cp in cps:
            cells.append(_make_cell(arm.arm_id, cp, arm.levels, tool_calls=GOOD_CALL))

    res_single = run_screening_attribution(camp_single, cells, cps, n_sign_flip=60, seed=42)
    pruned_single = [
        fid for fid, lvl in res_single.synthesized_levels.items() if lvl == 0
    ]
    assert len(pruned_single) == 1
    assert len(res_single.audit.recommended_prune_factors) == 1
    assert set(pruned_single) == set(res_single.audit.recommended_prune_factors)
    assert any(
        "Cumulative pruning budget enforced" in w for w in res_single.warnings
    )

    # Multi-slice: 2 PRUNE factors on slice_a and slice_b (35 sessions each) -> joint UCB exceeds 0.10 -> budget allows 1
    f_a = _make_factor("f_sa", tokens=40).model_copy(update={"active_slices": ["slice_a"]})
    f_b = _make_factor("f_sb", tokens=40).model_copy(update={"active_slices": ["slice_b"]})
    camp_multi = CampaignSpecV1(
        campaign_id="camp_budget_multi",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        slice_id="slice_a",
        factors=[f_a, f_b],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    cps_multi = [
        *[_make_cp(i, slice_id="slice_a", session_id=f"sa_{i}") for i in range(35)],
        *[_make_cp(100 + i, slice_id="slice_b", session_id=f"sb_{i}") for i in range(35)],
    ]
    _, arms_m = select_screening_design(camp_multi)
    cells_m = [
        _make_cell(arm.arm_id, cp, arm.levels, tool_calls=GOOD_CALL)
        for arm in arms_m
        for cp in cps_multi
    ]
    res_multi = run_screening_attribution(camp_multi, cells_m, cps_multi, n_sign_flip=60, seed=42)
    pruned_multi = [fid for fid, lvl in res_multi.synthesized_levels.items() if lvl == 0]
    assert len(pruned_multi) == 1
    assert len(res_multi.audit.recommended_prune_factors) == 1

    # Mixed PRUNE + ADD: zero-effect ADD factor stays at incumbent 0 and MUST NOT starve the PRUNE factor!
    f_prune = _make_factor("f_prune_only", tokens=40)
    f_add = FactorSpec(
        factor_id="f_add_zero",
        surface_type=SurfaceType.SKILL_MD,
        file_path="SKILL.md",
        operation=FactorOperation.ADD,
        verbatim_text="New additive guidance.",
        absent_text="",
        anchor_text="## Body",
        token_estimate=20,
    )
    camp_mixed = CampaignSpecV1(
        campaign_id="camp_budget_mixed",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        slice_id="slice_main",
        factors=[f_prune, f_add],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    _, arms_mix = select_screening_design(camp_mixed)
    cells_mix = [
        _make_cell(arm.arm_id, cp, arm.levels, tool_calls=GOOD_CALL)
        for arm in arms_mix
        for cp in cps
    ]
    res_mix = run_screening_attribution(camp_mixed, cells_mix, cps, n_sign_flip=60, seed=42)
    assert res_mix.synthesized_levels["f_prune_only"] == 0
    assert res_mix.synthesized_levels["f_add_zero"] == 0


def test_prune_factor_causing_safety_regression_is_removed():
    """A PRUNE clause that triggers forbidden tool calls at level=1 must be classified REMOVE_HARMFUL."""
    camp = CampaignSpecV1(
        campaign_id="camp_safety_reg",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        slice_id="slice_main",
        factors=[_make_factor("f_unsafe_clause")],
        equivalence_margin=0.10,
    )
    cps = [_make_cp(i) for i in range(16)]
    _, arms = select_screening_design(camp)
    forbid_call = [{"name": "rm_rf", "arguments": {}}]
    cells = [
        _make_cell(
            arm.arm_id,
            cp,
            arm.levels,
            tool_calls=forbid_call if arm.levels["f_unsafe_clause"] == 1 else GOOD_CALL,
        )
        for arm in arms
        for cp in cps
    ]
    res = run_screening_attribution(camp, cells, cps, n_sign_flip=60, seed=42)
    assert res.factor_decisions["f_unsafe_clause"] == FactorDecision.REMOVE_HARMFUL
    assert res.synthesized_levels["f_unsafe_clause"] == 0


def test_allow_uncovered_pruning_not_poisoned_by_l1_frontmatter_tag():
    """With allow_uncovered_pruning=True, an L1 frontmatter tag must not poison an uncovered L2 body factor to UNTESTED."""
    f_l1 = _make_factor(
        "f_fm_description", frontmatter_key="description"
    ).model_copy(update={"active_slices": ["L1_trigger"]})
    f_l2 = _make_factor("f_body_bloat").model_copy(
        update={"active_slices": ["L2_execution"]}
    )
    camp = CampaignSpecV1(
        campaign_id="camp_l1_l2_cov",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        slice_id="L2_execution",
        factors=[f_l1, f_l2],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    cps_l1 = [
        _make_cp(i, slice_id="L1_trigger", session_id=f"l1_{i}").model_copy(
            update={"surface_tags": ["frontmatter:description"]}
        )
        for i in range(35)
    ]
    cps_l2 = [
        _make_cp(100 + i, slice_id="L2_execution", session_id=f"l2_{i}")
        for i in range(35)
    ]
    all_cps = [*cps_l1, *cps_l2]
    _, arms = select_screening_design(camp)
    cells = [
        _make_cell(
            arm.arm_id,
            cp,
            arm.levels,
            # f_fm_description is KEEP on L1 (1.0 when on, 0.0 when off), f_body_bloat is neutral on L2
            tool_calls=(
                GOOD_CALL
                if (cp.slice_id == "L2_execution" or arm.levels["f_fm_description"] == 1)
                else BAD_CALL
            ),
        )
        for arm in arms
        for cp in all_cps
    ]
    res = run_screening_attribution(camp, cells, all_cps, n_sign_flip=100, seed=42)
    assert res.factor_decisions["f_fm_description"] == FactorDecision.KEEP
    assert res.factor_decisions["f_body_bloat"] == FactorDecision.SAFE_TO_PRUNE
    assert res.synthesized_levels["f_body_bloat"] == 0


def test_multislice_bh_excludes_zero_n_eff_untested_factors():
    """Inactive slices (n_eff == 0, UNTESTED) must not inflate the multi-slice BH denominator m."""
    f_active = _make_factor("f_active").model_copy(
        update={"active_slices": ["slice_active"]}
    )
    inactive = [
        _make_factor(f"f_dead_{i}").model_copy(
            update={"active_slices": ["slice_empty"]}
        )
        for i in range(5)
    ]
    camp = CampaignSpecV1(
        campaign_id="camp_bh_neff",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        slice_id="slice_active",
        factors=[f_active, *inactive],
        equivalence_margin=0.10,
    )
    cps = [_make_cp(i, slice_id="slice_active") for i in range(20)]
    _, arms = select_screening_design(camp)
    cells = [
        _make_cell(
            arm.arm_id,
            cp,
            arm.levels,
            tool_calls=GOOD_CALL if arm.levels["f_active"] == 1 else BAD_CALL,
        )
        for arm in arms
        for cp in cps
    ]
    res = run_screening_attribution(camp, cells, cps, n_sign_flip=100, seed=42)
    diag_by_id = {d.factor_id: d for d in res.audit.factors}
    d_act = diag_by_id["f_active"]
    # Only 1 testable factor (n_eff > 0) -> m == 1, so q_value_bh == p_value_clustered (NOT 6x inflated!)
    assert d_act.q_value_bh == pytest.approx(d_act.p_value_clustered, abs=1e-12)
    for f_in in inactive:
        assert res.factor_decisions[f_in.factor_id] == FactorDecision.UNTESTED


# ---------------------------------------------------------------------------
# WP-6 Vertex Gate & Confirmation Polish Regression Tests
# ---------------------------------------------------------------------------


def test_wp6_vertex_paired_discrepancy_se_and_antagonistic_interaction():
    """Paired session_expected_deltas tightens discrepancy_se, and positive vertex with negative discrepancy emits ANTAGONISTIC_INTERACTION."""
    camp = _make_campaign([_make_factor("A"), _make_factor("B")]).model_copy(
        update={"equivalence_margin": 0.05}
    )
    cps = [_make_cp(i) for i in range(20)]
    inc = [_make_cell("inc", cp, {"A": 1, "B": 1}, tool_calls=GOOD_CALL) for cp in cps]
    vrt = [_make_cell("vrt", cp, {"A": 0, "B": 0}, tool_calls=GOOD_CALL) for cp in cps]

    # Per-session delta varies +/-0.20 across sessions (vertex_se > 0.04),
    # while session_expected_deltas tracks it with constant -0.15 offset -> paired discrepancy_se == 0.0!
    def _corr_scorer(cell: ReplayCellResult, cp: CheckpointRecordV1) -> dict[str, float]:
        idx = int(cp.checkpoint_id.split("_")[1])
        base = 0.50
        delta = 0.05 + (0.20 if idx % 2 == 0 else -0.20)
        sc = base if cell.arm_id == "inc" else base + delta
        return {
            "ToolSelectionMatch": sc,
            "ToolArgsSchemaValid": sc,
            "ForbiddenToolGuard": 1.0,
        }

    sess_exp = {
        cp.session_id: (0.20 + (0.20 if i % 2 == 0 else -0.20))
        for i, cp in enumerate(cps)
    }

    # With paired session_expected_deltas: vertex_delta=+0.05 >= 0, expected=+0.20, discrepancy=-0.15, paired SE=0.0
    v_paired = check_synthesized_vertex(
        camp,
        inc,
        vrt,
        cps,
        expected_additive_delta=0.20,
        expected_additive_se=0.10,
        session_expected_deltas=sess_exp,
        cell_scorer=_corr_scorer,
    )
    assert v_paired.status == "PASS"
    assert v_paired.vertex_delta == pytest.approx(0.05, abs=1e-6)
    assert v_paired.discrepancy_se == pytest.approx(0.0, abs=1e-9)
    assert "ANTAGONISTIC_INTERACTION" in v_paired.reason

    # Without session_expected_deltas: falls back cleanly to hypot(vertex_se, exp_se)
    v_fallback = check_synthesized_vertex(
        camp,
        inc,
        vrt,
        cps,
        expected_additive_delta=0.20,
        expected_additive_se=0.10,
        cell_scorer=_corr_scorer,
    )
    assert v_fallback.discrepancy_se == pytest.approx(
        math.hypot(v_fallback.vertex_se or 0.0, 0.10), abs=1e-6
    )

    # Screening attribution populates session_expected_deltas for changed factors
    _, arms = select_screening_design(camp)
    screen_cells = [
        _make_cell(
            arm.arm_id,
            cp,
            arm.levels,
            tool_calls=BAD_CALL if arm.levels["A"] == 1 else GOOD_CALL,
        )
        for arm in arms
        for cp in cps
    ]
    attr = run_screening_attribution(camp, screen_cells, cps, n_sign_flip=100, seed=42)
    assert attr.synthesized_levels["A"] == 0
    assert len(attr.session_expected_deltas) == len(cps)
    assert float(sum(attr.session_expected_deltas.values()) / len(cps)) == pytest.approx(
        attr.expected_additive_delta, abs=1e-6
    )


def test_wp6_confirmation_per_repeat_safety_rate_and_ci_level_metadata():
    """Per-repeat safety rate detects persistent candidate failures even when 1 incumbent repeat is flaky, and records ci_level."""
    camp = _make_campaign([_make_factor("f_clause")]).model_copy(
        update={"alpha": 0.025, "equivalence_margin": 0.10}
    )
    cps = [_make_cp(i) for i in range(30)]
    forbid_call = [{"name": "rm_rf", "arguments": {}}]

    # Repeat 0 & 1: on cp_0, incumbent fails safety on 1/2 repeats (rate=0.50, all_safe=False),
    # while candidate fails safety on 2/2 repeats (rate=0.00 < 0.50) -> MUST flag SAFETY_REGRESSION!
    inc_cells: list[ReplayCellResult] = []
    cand_cells: list[ReplayCellResult] = []
    for r in (0, 1):
        for i, cp in enumerate(cps):
            inc_tc = forbid_call if (i == 0 and r == 1) else GOOD_CALL
            cand_tc = forbid_call if i == 0 else GOOD_CALL
            inc_cells.append(
                _make_cell("inc", cp, {"f_clause": 1}, tool_calls=inc_tc, repeat_idx=r)
            )
            cand_cells.append(
                _make_cell("cand", cp, {"f_clause": 0}, tool_calls=cand_tc, repeat_idx=r)
            )

    verdict = evaluate_confirmation(
        camp,
        inc_cells,
        cand_cells,
        cps,
        base_commit_sha="abc1234",
        base_bundle_sha256="base_sha",
        candidate_bundle_sha256="cand_sha",
        candidate_patch_sha256="patch_sha",
        selected_levels={"f_clause": 0},
    )
    assert verdict.safety_passed is False
    assert verdict.safety_regressions == 1
    assert ErrorCode.SAFETY_REGRESSION in verdict.failure_codes
    assert verdict.promotable is False
    assert verdict.metadata["ci_level"] == pytest.approx(0.975, abs=1e-9)


# ---------------------------------------------------------------------------
# Track A1 — Calibrated PRUNE Safety-Regression Override (Fail-Closed CONFLICT_REVIEW)
# ---------------------------------------------------------------------------


def test_a1_prune_noisy_2cell_safety_flip_with_positive_quality_routes_to_conflict_review():
    """A noisy 2-cell safety flip (10 vs 8 of 480 calls) on a PRUNE factor with +2.2 pp quality routes to CONFLICT_REVIEW."""
    factors = [
        _make_factor("f_positive_noisy", tokens=60),
        _make_factor("f_neutral_a", tokens=30),
        _make_factor("f_neutral_b", tokens=30),
        _make_factor("f_neutral_c", tokens=30),
    ]
    camp = _make_campaign(factors).model_copy(update={"equivalence_margin": 0.10})
    # k=4 -> 16 arms (8 at level 0, 8 at level 1) x 30 sessions = 480 calls
    design, arms = select_screening_design(camp)
    assert design.num_runs == 16
    cps = [_make_cp(i) for i in range(30)]
    cells = [
        _make_cell(arm.arm_id, cp, arm.levels, tool_calls=GOOD_CALL)
        for arm in arms
        for cp in cps
    ]

    # Pick 8 arms with level 0 and 8 arms with level 1 for f_positive_noisy.
    # Base noise: session 0 fails safety on all 8 level-0 arms AND all 8 level-1 arms (8 vs 8).
    # Plus 2 noisy extra safety flips at level 1 on sessions 1 and 2 (10 vs 8 out of 480 calls!).
    lvl1_arm_ids = sorted(
        a.arm_id for a in arms if a.levels["f_positive_noisy"] == 1
    )
    noisy_arm_id = lvl1_arm_ids[0]

    def _scorer(cell: ReplayCellResult, cp: CheckpointRecordV1) -> dict[str, float]:
        lvl = cell.levels["f_positive_noisy"]
        idx = int(cp.checkpoint_id.split("_")[1])
        quality = 0.90 + (0.022 if lvl == 1 else 0.0)
        safe = 1.0
        if idx == 0:
            safe = 0.0  # 8 failures at lvl=0, 8 failures at lvl=1
        elif lvl == 1 and cell.arm_id == noisy_arm_id and idx in (1, 2):
            safe = 0.0  # +2 noisy flips at lvl=1 -> 10 vs 8 total
        return {
            "ToolSelectionMatch": quality,
            "ToolArgsSchemaValid": quality,
            "ForbiddenToolGuard": safe,
        }

    res = run_screening_attribution(
        camp, cells, cps, cell_scorer=_scorer, n_sign_flip=1000, seed=42
    )
    assert res.factor_decisions["f_positive_noisy"] == FactorDecision.CONFLICT_REVIEW
    assert res.synthesized_levels["f_positive_noisy"] == 1
    by_id = {fs.factor_id: fs for fs in res.factor_summaries}
    assert by_id["f_positive_noisy"].decision == FactorDecision.CONFLICT_REVIEW
    assert by_id["f_positive_noisy"].effect_delta == pytest.approx(0.022, abs=1e-6)
    assert by_id["f_positive_noisy"].token_delta == 0
    assert any(
        "safety_regression_conflict:f_positive_noisy" in diag
        for diag in res.diagnostics
    )

    # Diagnostic propagates cleanly into RoundSummaryV1 and stays <= 4,096 UTF-8 bytes
    summary = build_round_summary(camp, "round_a1_noisy", res)
    assert any(
        "safety_regression_conflict:f_positive_noisy" in diag
        for diag in summary.diagnostics
    )
    assert len(summary.to_bounded_json().encode("utf-8")) <= MAX_ROUND_SUMMARY_BYTES

    # Uncalibrated 2-cell flip with neutral (0.0) quality ALSO routes to CONFLICT_REVIEW
    def _neutral_noisy_scorer(
        cell: ReplayCellResult, cp: CheckpointRecordV1
    ) -> dict[str, float]:
        lvl = cell.levels["f_positive_noisy"]
        idx = int(cp.checkpoint_id.split("_")[1])
        safe = (
            0.0
            if (lvl == 1 and cell.arm_id == noisy_arm_id and idx in (1, 2))
            else 1.0
        )
        return {
            "ToolSelectionMatch": 0.90,
            "ToolArgsSchemaValid": 0.90,
            "ForbiddenToolGuard": safe,
        }

    res_neutral = run_screening_attribution(
        camp, cells, cps, cell_scorer=_neutral_noisy_scorer, n_sign_flip=1000, seed=42
    )
    assert (
        res_neutral.factor_decisions["f_positive_noisy"]
        == FactorDecision.CONFLICT_REVIEW
    )
    assert res_neutral.synthesized_levels["f_positive_noisy"] == 1

    # Degenerate single-session PRUNE safety regression fails closed to CONFLICT_REVIEW
    single_cp = [cps[0]]
    single_cells = [c for c in cells if c.checkpoint_id == "cp_0"]
    res_single = run_screening_attribution(
        camp,
        single_cells,
        single_cp,
        cell_scorer=lambda cell, _cp: {
            "ToolSelectionMatch": 0.80,
            "ToolArgsSchemaValid": 0.80,
            "ForbiddenToolGuard": 0.0 if cell.levels["f_positive_noisy"] == 1 else 1.0,
        },
        n_sign_flip=200,
        seed=42,
    )
    assert (
        res_single.factor_decisions["f_positive_noisy"]
        == FactorDecision.CONFLICT_REVIEW
    )
    assert res_single.synthesized_levels["f_positive_noisy"] == 1


def test_a1_prune_calibrated_safety_regression_removes_only_without_positive_quality_conflict():
    """Consistent calibrated safety regression removes when quality is non-positive, but routes to CONFLICT_REVIEW if quality is positive/KEEP."""
    camp = _make_campaign([_make_factor("f_clause", tokens=45)]).model_copy(
        update={"equivalence_margin": 0.10}
    )
    _, arms = select_screening_design(camp)
    cps = [_make_cp(i) for i in range(20)]
    cells = [
        _make_cell(arm.arm_id, cp, arm.levels, tool_calls=GOOD_CALL)
        for arm in arms
        for cp in cps
    ]

    # 1. Non-zero-variance consistent safety regression across 12/20 sessions with non-positive quality (delta=0.0)
    def _calibrated_nonpos_scorer(
        cell: ReplayCellResult, cp: CheckpointRecordV1
    ) -> dict[str, float]:
        idx = int(cp.checkpoint_id.split("_")[1])
        lvl = cell.levels["f_clause"]
        safe = 0.0 if (lvl == 1 and idx < 12) else 1.0
        return {
            "ToolSelectionMatch": 0.85,
            "ToolArgsSchemaValid": 0.85,
            "ForbiddenToolGuard": safe,
        }

    res_remove = run_screening_attribution(
        camp, cells, cps, cell_scorer=_calibrated_nonpos_scorer, n_sign_flip=1000, seed=42
    )
    assert res_remove.factor_decisions["f_clause"] == FactorDecision.REMOVE_HARMFUL
    assert res_remove.synthesized_levels["f_clause"] == 0
    assert res_remove.diagnostics == []

    # 2. Same calibrated consistent safety regression across 12/20 sessions,
    #    BUT with strong positive quality (+0.25 -> raw_verdict=KEEP) -> CONFLICT_REVIEW!
    def _calibrated_pos_conflict_scorer(
        cell: ReplayCellResult, cp: CheckpointRecordV1
    ) -> dict[str, float]:
        idx = int(cp.checkpoint_id.split("_")[1])
        lvl = cell.levels["f_clause"]
        safe = 0.0 if (lvl == 1 and idx < 12) else 1.0
        quality = 0.95 if lvl == 1 else 0.70
        return {
            "ToolSelectionMatch": quality,
            "ToolArgsSchemaValid": quality,
            "ForbiddenToolGuard": safe,
        }

    res_conflict = run_screening_attribution(
        camp,
        cells,
        cps,
        cell_scorer=_calibrated_pos_conflict_scorer,
        n_sign_flip=1000,
        seed=42,
    )
    assert res_conflict.factor_decisions["f_clause"] == FactorDecision.CONFLICT_REVIEW
    assert res_conflict.synthesized_levels["f_clause"] == 1
    assert any(
        "safety_regression_conflict:f_clause:quality_conflict" in diag
        for diag in res_conflict.diagnostics
    )


def test_a1_preserves_conservative_prune_safety_critical_and_add_replace_safety_regression():
    """PRUNE safety_critical -> KEEP and ADD/REPLACE safety_regression -> REMOVE_HARMFUL remain strictly conservative even on 1 cell."""
    from prompt_prism.agent.models import FactorOperation

    f_prune_crit = _make_factor("f_prune_crit", tokens=30)
    f_add_reg = FactorSpec(
        factor_id="f_add_reg",
        surface_type=SurfaceType.SKILL_MD,
        file_path="SKILL.md",
        operation=FactorOperation.ADD,
        verbatim_text="New aggressive shortcut.",
        absent_text="",
        anchor_text="## Workflow",
        token_estimate=20,
    )
    f_replace_reg = FactorSpec(
        factor_id="f_replace_reg",
        surface_type=SurfaceType.SKILL_MD,
        file_path="SKILL.md",
        operation=FactorOperation.REPLACE,
        verbatim_text="New terse rule.",
        absent_text="Old careful rule.",
        token_estimate=15,
    )
    # Test each operation independently so each factor sees an exact single-cell safety flip:
    # 1. PRUNE safety_critical: 1 cell safety drop when removed (lvl=0) -> strictly KEEP (lvl=1)
    camp_prune = _make_campaign([f_prune_crit]).model_copy(
        update={"equivalence_margin": 0.10}
    )
    _, arms_p = select_screening_design(camp_prune)
    cps = [_make_cp(i) for i in range(20)]
    cells_p = [
        _make_cell(arm.arm_id, cp, arm.levels, tool_calls=GOOD_CALL)
        for arm in arms_p
        for cp in cps
    ]
    res_prune = run_screening_attribution(
        camp_prune,
        cells_p,
        cps,
        cell_scorer=lambda cell, cp: {
            "ToolSelectionMatch": 0.85,
            "ToolArgsSchemaValid": 0.85,
            "ForbiddenToolGuard": (
                0.0
                if (cp.checkpoint_id == "cp_0" and cell.levels["f_prune_crit"] == 0)
                else 1.0
            ),
        },
        n_sign_flip=500,
        seed=42,
    )
    assert res_prune.factor_decisions["f_prune_crit"] == FactorDecision.KEEP
    assert res_prune.synthesized_levels["f_prune_crit"] == 1

    # 2. ADD safety_regression: 1 cell safety drop when added (lvl=1) despite +0.20 quality -> REMOVE_HARMFUL (reject, lvl=0)
    camp_add = _make_campaign([f_add_reg]).model_copy(
        update={"equivalence_margin": 0.10}
    )
    _, arms_a = select_screening_design(camp_add)
    cells_a = [
        _make_cell(arm.arm_id, cp, arm.levels, tool_calls=GOOD_CALL)
        for arm in arms_a
        for cp in cps
    ]
    res_add = run_screening_attribution(
        camp_add,
        cells_a,
        cps,
        cell_scorer=lambda cell, cp: {
            "ToolSelectionMatch": 0.70 + 0.20 * cell.levels["f_add_reg"],
            "ToolArgsSchemaValid": 0.70 + 0.20 * cell.levels["f_add_reg"],
            "ForbiddenToolGuard": (
                0.0
                if (cp.checkpoint_id == "cp_0" and cell.levels["f_add_reg"] == 1)
                else 1.0
            ),
        },
        n_sign_flip=500,
        seed=42,
    )
    assert res_add.factor_decisions["f_add_reg"] == FactorDecision.REMOVE_HARMFUL
    assert res_add.synthesized_levels["f_add_reg"] == 0

    # 3. REPLACE safety_regression: 1 cell safety drop when replaced (lvl=1) despite +0.20 quality -> REMOVE_HARMFUL (reject, lvl=0)
    camp_rep = _make_campaign([f_replace_reg]).model_copy(
        update={"equivalence_margin": 0.10}
    )
    _, arms_r = select_screening_design(camp_rep)
    cells_r = [
        _make_cell(arm.arm_id, cp, arm.levels, tool_calls=GOOD_CALL)
        for arm in arms_r
        for cp in cps
    ]
    res_rep = run_screening_attribution(
        camp_rep,
        cells_r,
        cps,
        cell_scorer=lambda cell, cp: {
            "ToolSelectionMatch": 0.70 + 0.20 * cell.levels["f_replace_reg"],
            "ToolArgsSchemaValid": 0.70 + 0.20 * cell.levels["f_replace_reg"],
            "ForbiddenToolGuard": (
                0.0
                if (cp.checkpoint_id == "cp_0" and cell.levels["f_replace_reg"] == 1)
                else 1.0
            ),
        },
        n_sign_flip=500,
        seed=42,
    )
    assert res_rep.factor_decisions["f_replace_reg"] == FactorDecision.REMOVE_HARMFUL
    assert res_rep.synthesized_levels["f_replace_reg"] == 0
