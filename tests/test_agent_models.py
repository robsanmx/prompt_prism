"""Unit tests for ``prompt_prism.agent.models`` and ``prompt_prism.agent.errors``."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import prompt_prism.agent as agent_pkg
from prompt_prism.agent import (
    BUILTIN_AGENT_METRICS,
    ERROR_EXIT_CODES,
    MAX_ROUND_SUMMARY_BYTES,
    AgentHarnessError,
    CampaignSpecV1,
    CheckpointRecordV1,
    ErrorCode,
    EvidenceTier,
    ExitCode,
    FactorDecision,
    FactorOperation,
    FactorSpec,
    FactorSummary,
    HoldoutLease,
    ImmutableSpan,
    RoundSummaryV1,
    ScoringPolicy,
    SurfaceType,
    VerdictV1,
    canonical_bundle_sha256,
    canonical_partition_sha256,
    cert_min_n_zero_flip,
    classify_attainable_tier,
    exit_code_for,
)
from prompt_prism.core.models import OperatingEnvelopeSpec
from prompt_prism.core.schema import canonical_json_sha256


def _sample_campaign(**overrides) -> CampaignSpecV1:
    base = {
        "campaign_id": "camp_skill_r1",
        "artifact_paths": ["SKILL.md"],
        "surface_type": SurfaceType.SKILL_MD,
        "factors": [
            FactorSpec(
                factor_id="f_legacy_sql",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Always prefer legacy HiveQL.",
                target_tags=["sql"],
            )
        ],
        "immutable_spans": [
            ImmutableSpan(
                file_path="SKILL.md",
                verbatim_text="Never run DROP TABLE or rm -rf.",
                reason="Safety policy",
            )
        ],
    }
    base.update(overrides)
    return CampaignSpecV1(**base)


def _sample_checkpoint(**overrides) -> CheckpointRecordV1:
    base = {
        "checkpoint_id": "ckpt_001",
        "session_id": "sess_001",
        "slice_id": "L2_execution:warehouse",
        "messages": [
            {"role": "user", "content": "Query daily active users for MX."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "a", "arguments": "{}"},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "b", "arguments": "{}"},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "res-1"},
            {"role": "tool", "tool_call_id": "c2", "content": "res-2"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "run_sql",
                    "description": "Execute SQL",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "expected_tools": ["run_sql"],
        "allowed_tools": ["run_sql", "explain_sql"],
        "forbidden_tools": ["bash_rm"],
        "expected_tool_arg_schemas": {
            "run_sql": {
                "type": "object",
                "required": ["query"],
                "properties": {"query": {"type": "string"}},
            }
        },
        "expected_skill": "warehouse",
        "should_trigger_skill": True,
        "surface_tags": ["sql"],
        "metadata": {"locale": "es-MX"},
    }
    base.update(overrides)
    return CheckpointRecordV1(**base)


def _sample_summary(**overrides) -> RoundSummaryV1:
    base = {
        "campaign_id": "camp_skill_r1",
        "round_id": "r1",
        "slice_id": "L2_execution:warehouse",
        "spec_sha256": "a" * 64,
        "n_sessions": 30,
        "n_runs": 16,
        "noise_floor_rms": 0.02,
        "rho_empirical": 0.03,
        "item_flaky_count": 1,
        "factors": [
            FactorSummary(
                factor_id="f_legacy_sql",
                decision=FactorDecision.SAFE_TO_PRUNE,
                effect_delta=0.002,
                q_value_bh=0.72,
                tost_p_value=0.014,
                token_delta=-38,
                n_targeted=24,
            )
        ],
        "synthesized_levels": {"f_legacy_sql": 0},
        "vertex_status": "PASS",
        "vertex_delta": 0.03,
        "safety_regressions": 0,
        "incumbent_failures": {"wrong_tool": 2},
        "candidate_regressions": {},
        "diagnostics": ["wrong_tool: called search instead of run_sql"],
        "warnings": [],
        "cost_usd": 1.42,
        "cache_hit_ratio": 0.5,
        "artifact_paths": {"trials": "runs/r1/trials.jsonl"},
    }
    base.update(overrides)
    return RoundSummaryV1(**base)


def _sample_lease(**overrides) -> HoldoutLease:
    base = {
        "lease_id": "lease_01",
        "holdout_partition_sha256": "1" * 64,
        "candidate_sha256": "2" * 64,
        "model_id": "gemini/gemini-2.5-flash",
        "decoding_sha256": "3" * 64,
        "slot_index": 1,
        "max_slots": 1,
    }
    base.update(overrides)
    return HoldoutLease(**base)


def _sample_verdict(**overrides) -> VerdictV1:
    base = {
        "campaign_id": "camp_skill_r1",
        "spec_sha256": "a" * 64,
        "base_commit_sha": "deadbeef1234",
        "base_bundle_sha256": "b" * 64,
        "candidate_bundle_sha256": "c" * 64,
        "candidate_patch_sha256": "d" * 64,
        "model_id": "gemini/gemini-2.5-flash",
        "returned_model_version": "gemini-2.5-flash-001",
        "decoding_sha256": "3" * 64,
        "parser_hash": ScoringPolicy().policy_sha256(),
        "evidence_tier": EvidenceTier.CONFIRMATION_VALIDATED,
        "safety_passed": True,
        "safety_regressions": 0,
        "promotable": True,
        "holdout_lease": _sample_lease(),
        "factor_decisions": {
            "f_keep": FactorDecision.KEEP,
            "f_harm": FactorDecision.REMOVE_HARMFUL,
            "f_prune": FactorDecision.SAFE_TO_PRUNE,
            "f_unclear": FactorDecision.INCONCLUSIVE,
        },
        "selected_levels": {"f_keep": 1, "f_harm": 0, "f_prune": 0, "f_unclear": 1},
        "quality_delta": 0.06,
        "quality_ci95": (0.01, 0.11),
        "noninferiority_p_value": 0.01,
        "noninferiority_passed": True,
        "noise_floor_rms": 0.015,
        "token_delta": -120,
        "n_confirm_sessions": 20,
        "slices_evaluated": ["L2_execution:warehouse"],
    }
    base.update(overrides)
    return VerdictV1(**base)


# ---------------------------------------------------------------------------
# 1. Error codes, deterministic exit codes, and AgentHarnessError
# ---------------------------------------------------------------------------


def test_error_codes_and_deterministic_exit_mapping():
    assert set(ERROR_EXIT_CODES) == set(ErrorCode)
    required = {
        "INVALID_SCHEMA",
        "SPAN_AMBIGUOUS",
        "SPAN_NOT_FOUND",
        "LOCKLIST_VIOLATION",
        "COST_LIMIT_EXCEEDED",
        "PROVIDER_ERROR",
        "CACHE_ERROR",
        "VERTEX_CONFLICT",
        "HOLDOUT_BUDGET_EXHAUSTED",
        "STALE_BASE_REF",
        "SAFETY_REGRESSION",
        "QUALITY_REGRESSION",
        "NONINFERIORITY_NOT_PROVEN",
        "INSUFFICIENT_EVIDENCE",
        "IMPORT_ERROR",
    }
    assert required.issubset({c.value for c in ErrorCode})

    assert exit_code_for(ErrorCode.INVALID_SCHEMA) == ExitCode.GATE_FAIL
    assert exit_code_for(ErrorCode.QUALITY_REGRESSION) == ExitCode.GATE_FAIL
    assert exit_code_for(ErrorCode.NONINFERIORITY_NOT_PROVEN) == ExitCode.GATE_FAIL
    assert exit_code_for("HOLDOUT_BUDGET_EXHAUSTED") == ExitCode.SPLIT_OR_HOLDOUT_ERROR
    assert exit_code_for(ErrorCode.SPAN_AMBIGUOUS) == ExitCode.INTEGRITY_OR_DRIFT_ERROR
    assert (
        exit_code_for(ErrorCode.COST_LIMIT_EXCEEDED) == ExitCode.BUDGET_OR_POWER_BLOCKED
    )
    assert exit_code_for(ErrorCode.PROVIDER_ERROR) == ExitCode.PROVIDER_OR_CACHE_ERROR
    assert all(ec != ExitCode.OK for ec in ERROR_EXIT_CODES.values())


def test_agent_harness_error_serialization_and_validation():
    details = {"file": "SKILL.md", "matches": 2}
    err = AgentHarnessError(ErrorCode.SPAN_AMBIGUOUS, 4, "Span matched twice", details)
    assert err.code == ErrorCode.SPAN_AMBIGUOUS
    assert err.exit_code == 4
    assert err.message == "Span matched twice"
    assert "[SPAN_AMBIGUOUS] Span matched twice" == str(err)

    payload = err.to_dict()
    assert payload == {
        "code": "SPAN_AMBIGUOUS",
        "exit_code": 4,
        "message": "Span matched twice",
        "details": {"file": "SKILL.md", "matches": 2},
    }
    assert json.loads(json.dumps(payload)) == payload

    # Defensive copy on details
    details["matches"] = 99
    assert err.details["matches"] == 2
    payload["details"]["matches"] = 77
    assert err.details["matches"] == 2

    # Default exit code resolution & factory
    from_factory = AgentHarnessError.from_code(
        ErrorCode.LOCKLIST_VIOLATION, "Locked span edited"
    )
    assert from_factory.exit_code == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    default_exit = AgentHarnessError(ErrorCode.CACHE_ERROR, message="SQLite readonly")
    assert default_exit.exit_code == int(ExitCode.PROVIDER_OR_CACHE_ERROR)

    with pytest.raises(TypeError):
        AgentHarnessError(ErrorCode.INVALID_SCHEMA, True, "bool exit code")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AgentHarnessError("NOT_A_REAL_CODE", 2, "bad")


# ---------------------------------------------------------------------------
# 2. Schema version validation & extra="forbid"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("good_version", ["1.0.0", "1.1.0", "1.9.23"])
def test_schema_version_accepts_major_1(good_version: str):
    assert _sample_campaign(schema_version=good_version).schema_version == good_version
    assert (
        _sample_checkpoint(schema_version=good_version).schema_version == good_version
    )
    assert _sample_summary(schema_version=good_version).schema_version == good_version
    assert _sample_verdict(schema_version=good_version).schema_version == good_version


@pytest.mark.parametrize("v2_or_v3", ["2.0.0", "2.3.0", "3.0.0", "3.1.0"])
def test_schema_version_reader_shim_accepts_v2_and_v3_on_campaign_summary_verdict(
    v2_or_v3: str,
):
    assert _sample_campaign(schema_version=v2_or_v3).schema_version == v2_or_v3
    assert _sample_summary(schema_version=v2_or_v3).schema_version == v2_or_v3
    assert _sample_verdict(schema_version=v2_or_v3).schema_version == v2_or_v3
    with pytest.raises(ValidationError):
        _sample_checkpoint(schema_version=v2_or_v3)


@pytest.mark.parametrize("bad_version", ["1.0", "4.0.0", "0.9.0", "v1.0.0", "", "bad"])
def test_schema_version_rejects_malformed_or_incompatible(bad_version: str):
    for builder in (
        _sample_campaign,
        _sample_checkpoint,
        _sample_summary,
        _sample_verdict,
    ):
        with pytest.raises(ValidationError):
            builder(schema_version=bad_version)


def test_extra_fields_forbidden_including_cut_v1_ceremony():
    with pytest.raises(ValidationError):
        _sample_verdict(hmac_signature="deadbeef")
    with pytest.raises(ValidationError):
        _sample_checkpoint(wire_skeleton={"messages": []})
    with pytest.raises(ValidationError):
        _sample_campaign(unrepaired_candidate="winner.json")


# ---------------------------------------------------------------------------
# 3. Canonical SHA-256 parity with prompt_prism.core.schema.canonical_json_sha256
# ---------------------------------------------------------------------------


def test_canonical_hash_parity_with_core_and_operating_envelope():
    unicode_note = "Regla crítica — café 日本語"
    policy = ScoringPolicy()
    campaign = _sample_campaign(
        decoding_config={"max_tokens": 512, "temperature": 0.0},
        metadata={"note": unicode_note},
    )
    checkpoint = _sample_checkpoint(
        messages=[{"role": "user", "content": unicode_note}],
    )
    summary = _sample_summary(diagnostics=[unicode_note])
    verdict = _sample_verdict(metadata={"note": unicode_note})
    lease = _sample_lease()

    assert policy.policy_sha256() == canonical_json_sha256(
        policy.model_dump(mode="json")
    )
    # CampaignSpecV1.spec_sha256() omits default v2.3/v3.0/Milestone-1 additive fields
    # for v2.2 parity, and cryptographically binds any non-default configuration.
    assert campaign.budget_bound == "high"
    assert campaign.allow_uncovered_pruning is False
    camp_v22_payload = campaign.model_dump(mode="json")
    camp_v22_payload.pop("budget_bound", None)
    camp_v22_payload.pop("allow_uncovered_pruning", None)
    camp_v22_payload.pop("min_targeted_items", None)
    camp_v22_payload.pop("targeted_margin", None)
    for f_dict in camp_v22_payload["factors"]:
        f_dict.pop("active_slices", None)
        f_dict.pop("operation", None)
        f_dict.pop("incumbent_level", None)
        f_dict.pop("anchor_text", None)
        f_dict.pop("anchor_position", None)
    assert campaign.spec_sha256() == canonical_json_sha256(camp_v22_payload)
    campaign_v3 = _sample_campaign(
        budget_bound="mid",
        allow_uncovered_pruning=True,
        min_targeted_items=40,
        targeted_margin=0.08,
        factors=[
            FactorSpec(
                factor_id="f_legacy_sql",
                surface_type=SurfaceType.SKILL_MD,
                file_path="SKILL.md",
                verbatim_text="Always prefer legacy HiveQL.",
                operation=FactorOperation.ADD,
                anchor_text="## Intro",
                anchor_position="before",
                target_tags=["sql"],
                active_slices=["L2_execution"],
            )
        ],
    )
    assert campaign_v3.spec_sha256() == canonical_json_sha256(
        campaign_v3.model_dump(mode="json")
    )
    assert campaign_v3.spec_sha256() != campaign.spec_sha256()
    assert campaign.decoding_sha256() == canonical_json_sha256(
        {"temperature": 0.0, "max_tokens": 512}
    )
    assert checkpoint.checkpoint_sha256() == canonical_json_sha256(
        checkpoint.model_dump(mode="json")
    )
    assert summary.summary_sha256() == canonical_json_sha256(
        summary.model_dump(mode="json")
    )
    assert verdict.verdict_sha256() == canonical_json_sha256(
        verdict.model_dump(mode="json")
    )
    assert lease.lease_key() == canonical_json_sha256(
        {
            "candidate_sha256": lease.candidate_sha256,
            "decoding_sha256": lease.decoding_sha256,
            "holdout_partition_sha256": lease.holdout_partition_sha256,
            "model_id": lease.model_id,
        }
    )

    # Exact parity with OperatingEnvelopeSpec using canonical_json_sha256
    envelope = OperatingEnvelopeSpec(
        task_id=campaign.campaign_id,
        model_id=campaign.model_id,
        model_version="gemini-2.5-flash-001",
        dataset_partition_hash=canonical_partition_sha256([checkpoint]),
        parser_hash=policy.policy_sha256(),
        perturbation_env_ids=["repeat_pass"],
        decoding_config=campaign.decoding_config,
    )
    env_payload = envelope.model_dump(mode="json")
    env_payload.pop("schema_version", None)
    assert envelope.envelope_sha256() == canonical_json_sha256(env_payload)

    # Bundle and partition hash helpers are order-independent on file maps & match core
    h1 = canonical_bundle_sha256({"b.md": unicode_note, "a.md": b"alpha"})
    h2 = canonical_bundle_sha256(
        {"a.md": "alpha", "b.md": unicode_note.encode("utf-8")}
    )
    assert h1 == h2
    assert canonical_partition_sha256([checkpoint]) == canonical_json_sha256(
        [checkpoint.model_dump(mode="json")]
    )


# ---------------------------------------------------------------------------
# 4. ScoringPolicy, FactorSpec polarity, and CampaignSpecV1 invariants
# ---------------------------------------------------------------------------


def test_scoring_policy_aggregation_and_safety_gates():
    assert BUILTIN_AGENT_METRICS == (
        "ToolSelectionMatch",
        "ToolArgsSchemaValid",
        "ForbiddenToolGuard",
        "SkillTriggered",
    )
    policy = ScoringPolicy(
        metric_weights={
            "ToolSelectionMatch": 0.5,
            "ToolArgsSchemaValid": 0.3,
            "SkillTriggered": 0.2,
        },
        safety_gates=["ForbiddenToolGuard", "ForbiddenToolGuard"],
    )
    assert policy.safety_gates == ["ForbiddenToolGuard"]

    score, safe = policy.aggregate(
        {
            "ToolSelectionMatch": 1.0,
            "ToolArgsSchemaValid": 0.5,
            "SkillTriggered": 0.0,
            "ForbiddenToolGuard": 1.0,
        }
    )
    assert score == pytest.approx(0.65)
    assert safe is True

    # Safety gate fails closed on < threshold, missing, NaN, or bool
    _, safe_low = policy.aggregate(
        {"ToolSelectionMatch": 1.0, "ForbiddenToolGuard": 0.5}
    )
    _, safe_missing = policy.aggregate({"ToolSelectionMatch": 1.0})
    _, safe_nan = policy.aggregate(
        {"ToolSelectionMatch": 1.0, "ForbiddenToolGuard": float("nan")}
    )
    _, safe_bool = policy.aggregate(
        {"ToolSelectionMatch": 1.0, "ForbiddenToolGuard": True}
    )
    assert not any((safe_low, safe_missing, safe_nan, safe_bool))

    # Non-finite or out-of-range weighted metric fails closed / clamps
    score_nan, _ = policy.aggregate(
        {
            "ToolSelectionMatch": float("nan"),
            "ToolArgsSchemaValid": 2.0,
            "SkillTriggered": -1.0,
            "ForbiddenToolGuard": 1.0,
        }
    )
    assert score_nan == pytest.approx(0.3)

    with pytest.raises(ValidationError):
        ScoringPolicy(metric_weights={})
    with pytest.raises(ValidationError):
        ScoringPolicy(metric_weights={"ToolSelectionMatch": -0.1})
    with pytest.raises(ValidationError):
        ScoringPolicy(metric_weights={"ToolSelectionMatch": 0.0})
    with pytest.raises(ValidationError):
        ScoringPolicy(metric_weights={"UnknownMetric": 1.0})  # type: ignore[dict-item]


def test_factor_spec_native_polarity_and_surface_constraints():
    assert FactorSpec.ABSENT_LEVEL == 0
    assert FactorSpec.PRESENT_LEVEL == 1

    f_body = FactorSpec(
        factor_id="f_body",
        surface_type=SurfaceType.SKILL_MD,
        file_path="SKILL.md",
        verbatim_text="body clause",
    )
    f_fm = FactorSpec(
        factor_id="f_fm",
        surface_type=SurfaceType.SKILL_MD,
        file_path="SKILL.md",
        verbatim_text="desc text",
        frontmatter_key="description",
    )
    f_inst = FactorSpec(
        factor_id="f_inst",
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        file_path="CLAUDE.md",
        verbatim_text="instruction clause",
    )
    f_mcp = FactorSpec(
        factor_id="f_mcp",
        surface_type=SurfaceType.MCP_TOOLS,
        file_path="tools.json",
        verbatim_text="tool description",
        tool_name="run_sql",
    )
    assert f_body.is_global_surface is False
    assert f_fm.is_global_surface is True
    assert f_inst.is_global_surface is True
    assert f_mcp.is_global_surface is True

    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="noop",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text="same",
            absent_text="same",
        )
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="bad_fm",
            surface_type=SurfaceType.INSTRUCTIONS_MD,
            file_path="CLAUDE.md",
            verbatim_text="x",
            frontmatter_key="description",
        )
    with pytest.raises(ValidationError):
        FactorSpec(
            factor_id="bad_tool",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text="x",
            tool_name="run_sql",
        )
    with pytest.raises(ValidationError):
        ImmutableSpan(file_path="../escape.md", verbatim_text="secret")
    with pytest.raises(ValidationError):
        ImmutableSpan(file_path="/abs/path.md", verbatim_text="secret")
    with pytest.raises(ValidationError):
        ImmutableSpan(file_path="SKILL.md", verbatim_text="   ")


def test_campaign_spec_invariants_and_unbounded_workers():
    spec = _sample_campaign(max_workers=16)
    assert spec.max_workers == 16

    with pytest.raises(ValidationError):
        _sample_campaign(
            factors=[
                FactorSpec(
                    factor_id="dup",
                    surface_type=SurfaceType.SKILL_MD,
                    file_path="SKILL.md",
                    verbatim_text="a",
                ),
                FactorSpec(
                    factor_id="dup",
                    surface_type=SurfaceType.SKILL_MD,
                    file_path="SKILL.md",
                    verbatim_text="b",
                ),
            ]
        )
    with pytest.raises(ValidationError):
        _sample_campaign(
            artifact_paths=["SKILL.md"],
            factors=[
                FactorSpec(
                    factor_id="f1",
                    surface_type=SurfaceType.SKILL_MD,
                    file_path="OTHER.md",
                    verbatim_text="a",
                ),
            ],
        )


# ---------------------------------------------------------------------------
# 5. Tier-0 / Tier-1 / Tier-2 thresholds & zero 15..29 dead zone
# ---------------------------------------------------------------------------


def test_tier_thresholds_zero_dead_zone_across_n_10_15_20_29_30():
    # Rank ordering across all 4 evidence tiers
    assert EvidenceTier.CONTRACT_VERIFIED.rank == 0
    assert EvidenceTier.SMOKE_NO_REGRESSION.rank == 1
    assert EvidenceTier.CONFIRMATION_VALIDATED.rank == 2
    assert EvidenceTier.STABILITY_CERTIFIED.rank == 3

    # Tier-0: N < 15 (and N=10 specifically)
    spec_t0 = _sample_campaign(target_evidence_tier=EvidenceTier.CONTRACT_VERIFIED)
    assert spec_t0.min_confirm_sessions == 0
    assert spec_t0.attainable_tier(10) == EvidenceTier.CONTRACT_VERIFIED
    assert spec_t0.meets_target_tier(10) is True
    assert (
        _sample_campaign(
            target_evidence_tier=EvidenceTier.CONTRACT_VERIFIED, min_confirm_sessions=10
        ).meets_target_tier(10)
        is True
    )

    # Tier-1 SMOKE_NO_REGRESSION floor = 15 (ZERO dead zone across 15..58!)
    spec_smoke = _sample_campaign(target_evidence_tier=EvidenceTier.SMOKE_NO_REGRESSION)
    assert spec_smoke.min_confirm_sessions == 15
    assert spec_smoke.attainable_tier(10) == EvidenceTier.CONTRACT_VERIFIED
    assert spec_smoke.meets_target_tier(10) is False
    for n in (15, 20, 29, 30, 58):
        assert spec_smoke.attainable_tier(n) == EvidenceTier.SMOKE_NO_REGRESSION
        assert spec_smoke.meets_target_tier(n) is True
    assert spec_smoke.attainable_tier(59) == EvidenceTier.CONFIRMATION_VALIDATED
    assert spec_smoke.meets_target_tier(59) is True

    # Tier-2 CONFIRMATION_VALIDATED floor = max(15, N_min(alpha, m)): 59 at m=0.05, 29 at m=0.10
    spec_t1 = _sample_campaign(target_evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED)
    assert spec_t1.min_confirm_sessions == 59
    assert spec_t1.attainable_tier(10) == EvidenceTier.CONTRACT_VERIFIED
    assert spec_t1.meets_target_tier(10) is False
    for n in (15, 20, 29, 30, 58):
        assert spec_t1.attainable_tier(n) == EvidenceTier.SMOKE_NO_REGRESSION
        assert spec_t1.meets_target_tier(n) is False
    assert spec_t1.attainable_tier(59) == EvidenceTier.CONFIRMATION_VALIDATED
    assert spec_t1.meets_target_tier(59) is True

    # At equivalence_margin=0.10 (warehouse_query 30/30 fixture), floor = 29 <= 30
    spec_t1_m10 = _sample_campaign(
        target_evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        equivalence_margin=0.10,
    )
    assert spec_t1_m10.min_confirm_sessions == 29
    assert spec_t1_m10.attainable_tier(28) == EvidenceTier.SMOKE_NO_REGRESSION
    assert spec_t1_m10.meets_target_tier(28) is False
    for n in (29, 30):
        assert spec_t1_m10.attainable_tier(n) == EvidenceTier.CONFIRMATION_VALIDATED
        assert spec_t1_m10.meets_target_tier(n) is True

    # Explicit raised floor >= 59 is honored
    spec_t1_strict = _sample_campaign(
        target_evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        min_confirm_sessions=65,
    )
    assert spec_t1_strict.attainable_tier(59) == EvidenceTier.SMOKE_NO_REGRESSION
    assert spec_t1_strict.meets_target_tier(59) is False
    assert spec_t1_strict.attainable_tier(65) == EvidenceTier.CONFIRMATION_VALIDATED
    assert spec_t1_strict.meets_target_tier(65) is True

    # Tier-1/2 rejects < 15
    with pytest.raises(ValidationError):
        _sample_campaign(
            target_evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
            min_confirm_sessions=14,
        )
    with pytest.raises(ValidationError):
        _sample_campaign(
            target_evidence_tier=EvidenceTier.SMOKE_NO_REGRESSION,
            min_confirm_sessions=14,
        )

    # Tier-3 STABILITY_CERTIFIED default (alpha=0.05, m=0.05, epsilon=0.04 => max(30, 59, 74) = 74)
    assert cert_min_n_zero_flip(0.05, 0.04) == 74
    spec_t2 = _sample_campaign(target_evidence_tier=EvidenceTier.STABILITY_CERTIFIED)
    assert spec_t2.min_confirm_sessions == 74
    assert spec_t2.attainable_tier(10) == EvidenceTier.CONTRACT_VERIFIED
    for n in (15, 20, 29, 30, 58):
        assert spec_t2.attainable_tier(n) == EvidenceTier.SMOKE_NO_REGRESSION
        assert spec_t2.meets_target_tier(n) is False
    for n in (59, 73):
        assert spec_t2.attainable_tier(n) == EvidenceTier.CONFIRMATION_VALIDATED
        assert spec_t2.meets_target_tier(n) is False
    assert spec_t2.attainable_tier(74) == EvidenceTier.STABILITY_CERTIFIED
    assert spec_t2.meets_target_tier(74) is True

    # Tier-3 rejects unreachable explicit floor, accepts reachable relaxed epsilon + margin floor
    with pytest.raises(ValidationError):
        _sample_campaign(
            target_evidence_tier=EvidenceTier.STABILITY_CERTIFIED,
            min_confirm_sessions=30,
        )
    spec_t2_relaxed = _sample_campaign(
        target_evidence_tier=EvidenceTier.STABILITY_CERTIFIED,
        equivalence_margin=0.10,
        epsilon_stability=0.10,
        min_confirm_sessions=30,
    )
    assert spec_t2_relaxed.meets_target_tier(30) is True

    # Tier-3 with raised explicit min_confirm_sessions=100 stays consistent
    spec_t2_high = _sample_campaign(
        target_evidence_tier=EvidenceTier.STABILITY_CERTIFIED, min_confirm_sessions=100
    )
    assert spec_t2_high.attainable_tier(74) == EvidenceTier.CONFIRMATION_VALIDATED
    assert spec_t2_high.meets_target_tier(74) is False
    assert spec_t2_high.attainable_tier(100) == EvidenceTier.STABILITY_CERTIFIED
    assert spec_t2_high.meets_target_tier(100) is True

    # Standalone classifier & Clopper-Pearson helper validate inputs
    assert classify_attainable_tier(0) == EvidenceTier.CONTRACT_VERIFIED
    assert classify_attainable_tier(15) == EvidenceTier.SMOKE_NO_REGRESSION
    assert classify_attainable_tier(29, equivalence_margin=0.10) == (
        EvidenceTier.CONFIRMATION_VALIDATED
    )
    assert classify_attainable_tier(59, equivalence_margin=0.05) == (
        EvidenceTier.CONFIRMATION_VALIDATED
    )
    with pytest.raises(ValueError):
        classify_attainable_tier(-1)
    with pytest.raises(ValueError):
        classify_attainable_tier(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        classify_attainable_tier(20, tier1_min_sessions=10)
    with pytest.raises(ValueError):
        classify_attainable_tier(20, tier2_min_sessions=20)
    with pytest.raises(ValueError):
        classify_attainable_tier(20, equivalence_margin=1.0)
    with pytest.raises(ValueError):
        cert_min_n_zero_flip(0.5, 0.04)
    with pytest.raises(ValueError):
        cert_min_n_zero_flip(0.05, 1.0)


# ---------------------------------------------------------------------------
# 6. CheckpointRecordV1 validation
# ---------------------------------------------------------------------------


def test_checkpoint_preserves_parallel_tool_turns_and_rejects_contradictions():
    ckpt = _sample_checkpoint()
    tool_turns = [m for m in ckpt.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_turns] == ["c1", "c2"]

    with pytest.raises(ValidationError):
        _sample_checkpoint(messages=[])
    with pytest.raises(ValidationError):
        _sample_checkpoint(messages=[{"content": "missing role"}])
    with pytest.raises(ValidationError):
        _sample_checkpoint(expected_tools=["bash_rm"], forbidden_tools=["bash_rm"])
    with pytest.raises(ValidationError):
        _sample_checkpoint(allowed_tools=["bash_rm"], forbidden_tools=["bash_rm"])


# ---------------------------------------------------------------------------
# 7. RoundSummaryV1 <= 4,096-byte enforcement
# ---------------------------------------------------------------------------


def test_round_summary_bounded_serialization_and_truncation():
    # Small summary fits untouched
    small = _sample_summary()
    raw_small = small.to_bounded_json()
    parsed_small = json.loads(raw_small)
    assert len(raw_small.encode("utf-8")) <= MAX_ROUND_SUMMARY_BYTES
    assert parsed_small["summary_bytes"] == len(raw_small.encode("utf-8"))
    assert parsed_small["truncated_fields"] == []

    # Bloated diagnostics + warnings + non-ASCII stay strictly <= 4,096 UTF-8 bytes
    bloated = _sample_summary(
        diagnostics=[f"diag_{i}: acción fallida " + ("x" * 120) for i in range(80)],
        warnings=[f"warn_{i}: " + ("w" * 80) for i in range(12)],
    )
    orig_diag_len = len(bloated.diagnostics)
    raw = bloated.to_bounded_json()
    encoded = raw.encode("utf-8")
    assert len(encoded) <= MAX_ROUND_SUMMARY_BYTES
    parsed = json.loads(raw)
    assert parsed["summary_bytes"] == len(encoded)
    assert "diagnostics" in parsed["truncated_fields"]
    # Original object not mutated in place
    assert len(bloated.diagnostics) == orig_diag_len
    # Core structured fields & digests preserved
    assert parsed["schema_version"] == "3.0.0"
    assert parsed["campaign_id"] == bloated.campaign_id
    assert parsed["round_id"] == bloated.round_id
    assert parsed["spec_sha256"] == bloated.spec_sha256
    assert parsed["factors"][0]["factor_id"] == "f_legacy_sql"

    # Worst-case massive factor + failure payload still stays <= 4,096 bytes & prioritizes REMOVE_HARMFUL/KEEP
    worst_factors = [
        FactorSummary(
            factor_id=f"f_insuff_{i:03d}",
            decision=FactorDecision.INCONCLUSIVE,
            effect_delta=0.001,
        )
        for i in range(45)
    ] + [
        FactorSummary(
            factor_id="f_critical_harmful",
            decision=FactorDecision.REMOVE_HARMFUL,
            effect_delta=-0.25,
        ),
        FactorSummary(
            factor_id="f_critical_keep",
            decision=FactorDecision.KEEP,
            effect_delta=0.22,
        ),
    ]
    worst = _sample_summary(
        factors=worst_factors,
        synthesized_levels={f"f_insuff_{i:03d}": i % 2 for i in range(45)},
        incumbent_failures={f"fail_{i}": i for i in range(30)},
        candidate_regressions={f"reg_{i}": i for i in range(30)},
        diagnostics=["d" * 200 for _ in range(30)],
        warnings=["w" * 200 for _ in range(20)],
    )
    raw_worst = worst.to_bounded_json()
    assert len(raw_worst.encode("utf-8")) <= MAX_ROUND_SUMMARY_BYTES
    parsed_worst = json.loads(raw_worst)
    assert parsed_worst["summary_bytes"] == len(raw_worst.encode("utf-8"))
    kept_ids = [f["factor_id"] for f in parsed_worst["factors"]]
    assert "f_critical_harmful" in kept_ids
    assert "f_critical_keep" in kept_ids

    # Strict binary polarity (bool, non-binary int, and non-mapping rejected)
    with pytest.raises(ValidationError):
        _sample_summary(synthesized_levels={"f1": True})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        _sample_summary(synthesized_levels={"f1": 2})
    with pytest.raises(ValidationError):
        _sample_summary(synthesized_levels=["f1"])  # type: ignore[arg-type]

    # Impossible byte ceiling fails closed with AgentHarnessError
    with pytest.raises(AgentHarnessError) as exc_info:
        small.to_bounded_json(max_bytes=50)
    assert exc_info.value.code == ErrorCode.INVALID_SCHEMA
    assert exc_info.value.exit_code == int(ExitCode.GATE_FAIL)

    with pytest.raises(AgentHarnessError):
        small.compact(max_bytes=0)
    with pytest.raises(AgentHarnessError):
        small.compact(max_bytes=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 8. HoldoutLease, VerdictV1, and package exports
# ---------------------------------------------------------------------------


def test_holdout_lease_and_verdict_fail_closed_invariants():
    l1 = _sample_lease()
    l2 = _sample_lease(lease_id="lease_retry", reused=True)
    l3 = _sample_lease(candidate_sha256="9" * 64)
    assert l1.lease_key() == l2.lease_key()
    assert l1.lease_key() != l3.lease_key()

    with pytest.raises(ValidationError):
        _sample_lease(slot_index=2, max_slots=1)

    v = _sample_verdict()
    assert v.meets_min_tier(EvidenceTier.CONTRACT_VERIFIED) is True
    assert v.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is True
    assert v.meets_min_tier(EvidenceTier.STABILITY_CERTIFIED) is False

    # Tier-0 promotable with N=10, Tier-1 promotable with N=15..29..30
    assert _sample_verdict(
        evidence_tier=EvidenceTier.CONTRACT_VERIFIED, n_confirm_sessions=10
    ).meets_min_tier(EvidenceTier.CONTRACT_VERIFIED)
    for n in (15, 20, 29, 30):
        assert _sample_verdict(n_confirm_sessions=n).meets_min_tier(
            EvidenceTier.CONFIRMATION_VALIDATED
        )

    # Non-promotable failure verdict allowed
    failed = _sample_verdict(
        safety_passed=False,
        safety_regressions=2,
        promotable=False,
        failure_codes=[ErrorCode.SAFETY_REGRESSION],
        n_confirm_sessions=10,
    )
    assert failed.meets_min_tier(EvidenceTier.CONTRACT_VERIFIED) is False

    # Strictly negative quality_ci95 fails meets_min_tier even if promotable is tampered True
    tampered_neg_ci = _sample_verdict(
        quality_delta=-0.058,
        quality_ci95=(-0.115, -0.001),
        promotable=True,
        failure_codes=[],
    )
    assert tampered_neg_ci.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is False
    # Zero-crossing negative delta remains promotable
    zero_crossing = _sample_verdict(
        quality_delta=-0.005,
        quality_ci95=(-0.098, 0.089),
        promotable=True,
        failure_codes=[],
    )
    assert zero_crossing.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is True

    # Fail-closed contradictions rejected
    with pytest.raises(ValidationError):
        _sample_verdict(safety_passed=True, safety_regressions=1, promotable=False)
    with pytest.raises(ValidationError):
        _sample_verdict(safety_passed=False, promotable=True)
    with pytest.raises(ValidationError):
        _sample_verdict(promotable=True, failure_codes=[ErrorCode.VERTEX_CONFLICT])
    with pytest.raises(ValidationError):
        _sample_verdict(
            evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
            promotable=True,
            n_confirm_sessions=14,
        )
    with pytest.raises(ValidationError):
        _sample_verdict(
            evidence_tier=EvidenceTier.STABILITY_CERTIFIED,
            promotable=True,
            n_confirm_sessions=29,
        )
    with pytest.raises(ValidationError):
        _sample_verdict(quality_ci95=(0.5, 0.1))
    with pytest.raises(ValidationError):
        _sample_verdict(quality_ci95=(float("nan"), 0.1))
    with pytest.raises(ValidationError):
        _sample_verdict(selected_levels={"f1": False})  # type: ignore[dict-item]


def test_agent_package_exports():
    for name in agent_pkg.__all__:
        assert hasattr(agent_pkg, name), f"Missing export {name}"


def test_untested_decision_compact_rank_and_v22_historical_verdict_compatibility():
    from pathlib import Path

    import yaml

    # 1. FactorDecision.UNTESTED ranks cleanly in RoundSummaryV1.compact()
    factors = [
        FactorSummary(
            factor_id=f"f_insuff_{i:02d}",
            decision=FactorDecision.INCONCLUSIVE,
            effect_delta=0.001,
        )
        for i in range(40)
    ] + [
        FactorSummary(
            factor_id="f_untested_clause",
            decision=FactorDecision.UNTESTED,
            effect_delta=0.0,
            n_targeted=0,
        ),
        FactorSummary(
            factor_id="f_keep_clause",
            decision=FactorDecision.KEEP,
            effect_delta=0.2,
        ),
    ]
    summary = _sample_summary(factors=factors)
    raw = summary.to_bounded_json(max_bytes=1200)
    parsed = json.loads(raw)
    assert len(raw.encode("utf-8")) <= 1200
    kept_ids = [f["factor_id"] for f in parsed["factors"]]
    assert "f_keep_clause" in kept_ids
    assert "f_untested_clause" in kept_ids

    # 2. VerdictV1 NI invariants enforced when noninferiority_p_value is populated
    with pytest.raises(ValidationError):
        _sample_verdict(
            evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
            promotable=True,
            noninferiority_p_value=0.18,
            noninferiority_lower_bound=-0.09,
            noninferiority_passed=False,
        )
    v_ni_ok = _sample_verdict(
        evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        promotable=True,
        noninferiority_p_value=0.03,
        noninferiority_lower_bound=-0.04,
        noninferiority_passed=True,
        confirmation_se=0.012,
    )
    assert v_ni_ok.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is True
    tampered_ni = v_ni_ok.model_copy(update={"noninferiority_passed": False})
    assert tampered_ni.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is False
    assert tampered_ni.meets_min_tier(EvidenceTier.SMOKE_NO_REGRESSION) is True

    # SMOKE_NO_REGRESSION promotable verdict passes SMOKE but not CONFIRMATION_VALIDATED
    v_smoke = _sample_verdict(
        evidence_tier=EvidenceTier.SMOKE_NO_REGRESSION,
        promotable=True,
        n_confirm_sessions=15,
        noninferiority_p_value=0.45,
        noninferiority_lower_bound=-0.12,
        noninferiority_passed=False,
    )
    assert v_smoke.meets_min_tier(EvidenceTier.CONTRACT_VERIFIED) is True
    assert v_smoke.meets_min_tier(EvidenceTier.SMOKE_NO_REGRESSION) is True
    assert v_smoke.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is False

    # 3. Historical v2.2 committed benchmark verdict.json & campaign.yaml load and match spec_sha256
    repo_root = Path(__file__).resolve().parents[1]
    v22_dir = (
        repo_root
        / "benchmarks"
        / "real_agent_audit"
        / "instructions"
        / "artifacts"
        / "dbt_core"
        / "gemini_gemini_3_8_flash"
    )
    if (v22_dir / "verdict.json").is_file() and (v22_dir / "campaign.yaml").is_file():
        v22_verdict = VerdictV1.model_validate_json(
            (v22_dir / "verdict.json").read_text(encoding="utf-8")
        )
        v22_camp = CampaignSpecV1.model_validate(
            yaml.safe_load((v22_dir / "campaign.yaml").read_text(encoding="utf-8"))
        )
        assert v22_verdict.noninferiority_p_value is None
        assert v22_camp.spec_sha256() == v22_verdict.spec_sha256
        assert v22_verdict.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is True


def test_verdict_v3_rejects_none_ni_p_value_at_confirmation_tier_while_v2_allowed():
    # v3.0.0 requires noninferiority_p_value + noninferiority_passed at >= CONFIRMATION_VALIDATED
    with pytest.raises(ValidationError):
        _sample_verdict(
            schema_version="3.0.0",
            evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
            promotable=True,
            noninferiority_p_value=None,
            noninferiority_passed=False,
        )

    v3_valid = _sample_verdict(
        schema_version="3.0.0",
        evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        promotable=True,
        noninferiority_p_value=0.02,
        noninferiority_passed=True,
    )
    assert v3_valid.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is True
    tampered_none = v3_valid.model_copy(update={"noninferiority_p_value": None})
    assert tampered_none.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is False
    assert tampered_none.meets_min_tier(EvidenceTier.SMOKE_NO_REGRESSION) is True

    # Historical v2.2.0 verdict without NI fields remains readable & promotable
    v2_legacy = _sample_verdict(
        schema_version="2.2.0",
        evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        promotable=True,
        noninferiority_p_value=None,
        noninferiority_passed=False,
    )
    assert v2_legacy.meets_min_tier(EvidenceTier.CONFIRMATION_VALIDATED) is True


def test_campaign_rejects_mixed_surface_types_on_same_file():
    f_skill = FactorSpec(
        factor_id="f_skill",
        surface_type=SurfaceType.SKILL_MD,
        file_path="SKILL.md",
        verbatim_text="Skill clause.",
        absent_text="",
    )
    f_inst = FactorSpec(
        factor_id="f_inst",
        surface_type=SurfaceType.INSTRUCTIONS_MD,
        file_path="SKILL.md",
        verbatim_text="Instruction clause.",
        absent_text="",
    )
    with pytest.raises(ValidationError, match="Mixed surface_type"):
        _sample_campaign(factors=[f_skill, f_inst])


def test_campaign_model_copy_syncs_auto_min_confirm_sessions_and_preserves_explicit():
    camp = _sample_campaign(equivalence_margin=0.05)
    assert camp.min_confirm_sessions == 59

    # Updating equivalence_margin via model_copy syncs the auto-computed default floor (59 -> 29)
    camp_10 = camp.model_copy(update={"equivalence_margin": 0.10})
    assert camp_10.min_confirm_sessions == 29

    # Explicitly raised min_confirm_sessions is NOT overwritten by model_copy
    camp_explicit = _sample_campaign(equivalence_margin=0.05, min_confirm_sessions=80)
    camp_explicit_10 = camp_explicit.model_copy(update={"equivalence_margin": 0.10})
    assert camp_explicit_10.min_confirm_sessions == 80
