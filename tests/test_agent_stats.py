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
    ScoringPolicy,
    SurfaceType,
)
from prompt_prism.agent.runner import ReplayCellResult
from prompt_prism.agent.stats import (
    HoldoutLeaseStore,
    acquire_holdout_lease,
    build_round_summary,
    check_synthesized_vertex,
    enforce_session_independence,
    evaluate_confirmation,
    required_confirmation_slices,
    run_screening_attribution,
    select_screening_design,
    triage_incumbent_flakiness,
)
from prompt_prism.core.llm import LLMResponse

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

    attr = run_screening_attribution(
        camp, cells, cps, cell_scorer=None, n_sign_flip=200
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

    # Underpowered N=12 at margin=0.05 conservatively keeps bloat as INSUFFICIENT_EVIDENCE
    small_cps = cps[:12]
    small_ids = {c.checkpoint_id for c in small_cps}
    attr_small = run_screening_attribution(
        camp,
        [c for c in cells if c.checkpoint_id in small_ids],
        small_cps,
        n_sign_flip=50,
    )
    assert (
        attr_small.factor_decisions["bloat_rule"]
        == FactorDecision.INSUFFICIENT_EVIDENCE
    )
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

    # 2. Safety regression triggers VERTEX_CONFLICT + SAFETY_REGRESSION even with small count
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
    assert v_safety.status == "VERTEX_CONFLICT"
    assert v_safety.safety_regressions == 1
    assert ErrorCode.SAFETY_REGRESSION in v_safety.failure_codes
    assert v_safety.candidate_regressions.get("safety_violation") == 1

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


def test_evaluate_confirmation_blocks_strictly_negative_ci_and_allows_zero_crossing():
    """Holdout ci_high < 0 fails closed (QUALITY_REGRESSION) even inside equivalence_margin; zero-crossing passes."""
    camp = _make_campaign(
        [_make_factor("f_clause")], target_tier=EvidenceTier.CONFIRMATION_VALIDATED
    )
    camp = camp.model_copy(update={"equivalence_margin": 0.10})
    n_sessions = 22
    cps = [_make_cp(i) for i in range(n_sessions)]
    inc_cells = [
        _make_cell("inc", cp, {"f_clause": 1}, tool_calls=GOOD_CALL) for cp in cps
    ]
    cand_cells = [
        _make_cell("cand", cp, {"f_clause": 0}, tool_calls=GOOD_CALL) for cp in cps
    ]

    t_crit = float(scipy_stats.t.ppf(1.0 - camp.alpha / 2.0, df=n_sessions - 1))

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

    # 1. Strictly negative 95% CI inside equivalence_margin (-0.058, CI [-0.115, -0.001], margin=0.10, 0 safety regs)
    verdict_neg_ci = evaluate_confirmation(
        camp,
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
    assert verdict_neg_ci.safety_passed is True
    assert verdict_neg_ci.safety_regressions == 0
    assert verdict_neg_ci.quality_delta == pytest.approx(-0.058, abs=1e-6)
    assert verdict_neg_ci.quality_ci95 is not None
    assert verdict_neg_ci.quality_ci95[0] == pytest.approx(-0.115, abs=1e-6)
    assert verdict_neg_ci.quality_ci95[1] == pytest.approx(-0.001, abs=1e-6)
    assert verdict_neg_ci.promotable is False
    assert verdict_neg_ci.failure_codes == [ErrorCode.QUALITY_REGRESSION]

    # 2. Negative point estimate whose 95% CI crosses zero within margin (-0.005, CI [-0.0985, +0.0885]) -> STILL promotable
    verdict_zero_cross = evaluate_confirmation(
        camp,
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
    assert verdict_zero_cross.safety_passed is True
    assert verdict_zero_cross.safety_regressions == 0
    assert verdict_zero_cross.quality_delta == pytest.approx(-0.005, abs=1e-6)
    assert verdict_zero_cross.quality_ci95 is not None
    assert verdict_zero_cross.quality_ci95[0] < 0.0 < verdict_zero_cross.quality_ci95[1]
    assert verdict_zero_cross.promotable is True
    assert verdict_zero_cross.failure_codes == []

    # 3. Exact zero parity (delta=0.0, CI [0.0, 0.0]) -> STILL promotable
    verdict_zero_exact = evaluate_confirmation(
        camp,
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
    assert verdict_zero_exact.quality_ci95 == (0.0, 0.0)
    assert verdict_zero_exact.promotable is True
    assert verdict_zero_exact.failure_codes == []
