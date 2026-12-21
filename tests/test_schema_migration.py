"""Golden schema-evolution & migration contract tests for PromptPrism artifacts.

Verifies:
- Frozen TestSet (``manifest.json`` + ``cases.jsonl``) golden v1.0.0 snapshot
  loads cleanly, preserves identical SHA-256 digests across minor optional-field
  additions (v1.1.0), and fails closed on major-version bumps (v2.0.0) or blank
  digests.
- ``stability_cert.json`` (``PromptStabilityCertificate`` + ``OperatingEnvelopeSpec``)
  golden v1.0.0 snapshot accepts minor-version evolution and rejects major-version
  mismatches.
- ``diag.json`` (``CalibratedAttributionAudit``) golden v2.x snapshot accepts
  minor-version evolution and rejects major-version mismatches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pytest
from pydantic import Field

from prompt_prism.analysis.diagnostics import CalibratedAttributionAudit
from prompt_prism.core.models import PromptStabilityCertificate
from prompt_prism.core.schema import validate_schema_version
from prompt_prism.evaluation.checks import CheckSpec
from prompt_prism.testgen.models import (
    TestCase,
    TestSet,
    compute_case_id,
    compute_cases_sha256,
)

GOLDEN_CASES_V1_0_0: List[str] = [
    '{"checks":[{"description":"","kind":"exact","value":"2026-03-01","weight":1.0}],"id":"tc_06740336ea47faaa","inputs":{"query":"Invoice dated 2026-03-01"},"intended_factor":null,"kind":"baseline","reference_fail":null,"reference_pass":null,"review":"accepted","source":"human","split":"discovery","tagger_agrees":null,"tagger_factors":["A"],"target":"2026-03-01","targets_factors":[]}',
    '{"checks":[{"description":"","kind":"exact","value":"null","weight":1.0},{"description":"","kind":"not_contains","value":"unknown","weight":2.0}],"id":"tc_0e5a9bd18e5da6c4","inputs":{"query":"Undated memo"},"intended_factor":"B","kind":"targeted","reference_fail":null,"reference_pass":null,"review":"pending","source":"synthetic","split":"confirmation","tagger_agrees":true,"tagger_factors":["B"],"target":"null","targets_factors":["B"]}',
    '{"checks":[{"description":"","kind":"exact","value":"null","weight":1.0}],"id":"tc_cf0746fe99c6c83e","inputs":{"query":"Rejected duplicate"},"intended_factor":null,"kind":"baseline","reference_fail":null,"reference_pass":null,"review":"rejected","source":"synthetic","split":"discovery","tagger_agrees":null,"tagger_factors":[],"target":"null","targets_factors":[]}',
]

GOLDEN_MANIFEST_V1_0_0: Dict[str, object] = {
    "active_cases_sha256": "9fdd4b50018178d137c879f41b342474dadf5e121ef011de36ff9c64ef3e9ba7",
    "cases_sha256": "798c652242f7f7d5f6b59c3970d45482df62db29a8c7df4e6beb1d2992e39e8f",
    "counts": {
        "active": 2,
        "by_factor": {"A": 1, "B": 1},
        "by_factor_split": {
            "A": {"confirmation": 0, "discovery": 1, "unassigned": 0},
            "B": {"confirmation": 1, "discovery": 0, "unassigned": 0},
        },
        "by_kind": {"baseline": 1, "targeted": 1},
        "by_source": {"human": 1, "synthetic": 1},
        "by_split": {"confirmation": 1, "discovery": 1},
        "judge_check_items": 0,
        "rejected": 1,
        "total": 3,
    },
    "factor_id_to_name": {},
    "factor_roles": {},
    "factors_sha256": "",
    "frozen_at": "2026-01-01T00:00:00+00:00",
    "generator": {},
    "schema_version": "1.0.0",
    "template_sha256": "",
}

GOLDEN_STABILITY_CERT_V1_0_0: Dict[str, object] = {
    "schema_version": "1.0.0",
    "certificate_id": "cert-golden000001",
    "experimental": True,
    "envelope": {
        "schema_version": "1.0.0",
        "task_id": "invoice_extraction",
        "model_id": "gpt-4o-mini",
        "model_version": "2024-07-18",
        "dataset_partition_hash": "abc123def456",
        "parser_hash": "parser-sha-v1",
        "perturbation_env_ids": ["paraphrase", "typos"],
        "algorithm_version": "promptprism_v2.1.0",
        "decoding_config": {"temperature": 0.0, "max_output_tokens": 512, "seed": 42},
    },
    "status": "PASS",
    "n_items": 40,
    "reference_mean": 0.94,
    "d_stability_estimate": 0.005,
    "d_stability_upper_95_sim": 0.012,
    "epsilon_stability": 0.02,
    "missing_cells_count": 0,
    "drift_events": [],
    "worst_env_id": "typos",
    "per_env_drops": {"paraphrase": 0.002, "typos": 0.005},
    "per_env_se": {"paraphrase": 0.003, "typos": 0.004},
    "repeat_noise_se": 0.001,
    "recommended_min_n": 40,
    "diagnostic_note": "Within stability envelope.",
}

GOLDEN_DIAG_V2_0_0: Dict[str, object] = {
    "schema_version": "2.0.0",
    "target_metric": "check_suite",
    "maximize": True,
    "alpha": 0.05,
    "equivalence_margin": 0.02,
    "targeted_margin": 0.15,
    "min_targeted_items": 20,
    "baseline_only_full_set": True,
    "inference_method": "item_clustered_contrast_t_test_with_bh_and_tost",
    "n_items": 20,
    "n_runs": 4,
    "noise_floor": {
        "n_items": 20,
        "rms_observed": 0.04,
        "rms_item_noise": 0.01,
        "rms_signal_corrected": 0.0387,
        "noise_variance_share_pct": 6.25,
        "small_sample_warning": True,
    },
    "factors": [
        {
            "factor_id": "A",
            "mean_level_0": 0.90,
            "mean_level_1": 0.90,
            "effect_delta": 0.0,
            "oriented_effect": 0.0,
            "se_item_clustered": 0.005,
            "t_statistic": 0.0,
            "p_value_clustered": 1.0,
            "q_value_bh": 1.0,
            "p_value_sign_flip": 1.0,
            "ci95_low": -0.01,
            "ci95_high": 0.01,
            "tost_p_value": 0.001,
            "pruning_verdict": "SAFE_TO_PRUNE",
            "token_cost": 18,
            "coverage_source": "synthetic",
        }
    ],
    "estimated_prunable_tokens": 18,
    "test_set_sha256": "798c652242f7f7d5f6b59c3970d45482df62db29a8c7df4e6beb1d2992e39e8f",
    "coverage_source": "synthetic",
    "evidence_tier": "predicted (synthetic tests)",
    "judge_scored_fraction": 0.0,
    "generator_model_id": "gen-v1",
    "model_id": "sut-v1",
    "warnings": [],
}


def _write_golden_testset(
    directory: Path,
    *,
    manifest_override: Optional[Dict[str, object]] = None,
    cases_lines: Optional[List[str]] = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(GOLDEN_MANIFEST_V1_0_0)
    if manifest_override:
        manifest.update(manifest_override)
    lines = GOLDEN_CASES_V1_0_0 if cases_lines is None else cases_lines
    (directory / TestSet.CASES_FILENAME).write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (directory / TestSet.MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return directory


def test_testset_golden_v1_load_minor_forward_compat_and_major_rejection(
    tmp_path: Path,
):
    # 1. Golden v1.0.0 frozen TestSet loads cleanly and passes SHA-256 verification
    ts_dir = _write_golden_testset(tmp_path / "golden_v1")
    loaded = TestSet.load(ts_dir)
    assert loaded.is_frozen
    assert len(loaded.cases) == 3
    assert loaded.manifest.cases_sha256 == GOLDEN_MANIFEST_V1_0_0["cases_sha256"]
    assert (
        loaded.manifest.active_cases_sha256
        == GOLDEN_MANIFEST_V1_0_0["active_cases_sha256"]
    )

    # 2. Minor bump (1.1.0) with extra optional fields in manifest & cases.jsonl succeeds
    v1_1_cases = []
    for raw in GOLDEN_CASES_V1_0_0:
        obj = json.loads(raw)
        obj["future_v1_1_note"] = None
        v1_1_cases.append(json.dumps(obj, sort_keys=True, separators=(",", ":")))
    ts_v11_dir = _write_golden_testset(
        tmp_path / "golden_v1_1",
        manifest_override={
            "schema_version": "1.1.0",
            "future_manifest_field": {"added_in": "1.1.0"},
        },
        cases_lines=v1_1_cases,
    )
    loaded_v11 = TestSet.load(ts_v11_dir)
    assert loaded_v11.manifest.schema_version == "1.1.0"
    assert len(loaded_v11.cases) == 3

    # 3. Adding new optional default-valued fields to CheckSpec & TestCase preserves
    #    exact frozen SHA-256 digests and case IDs (minor schema evolution stability)
    class CheckSpecV11(CheckSpec):
        timeout_seconds: Optional[float] = None

    class TestCaseV11(TestCase):
        checks: List[CheckSpecV11] = Field(default_factory=list)
        curator_notes: Optional[str] = None
        extra_labels: List[str] = Field(default_factory=list)

    upgraded_cases = [
        TestCaseV11.model_validate_json(line) for line in GOLDEN_CASES_V1_0_0
    ]
    assert (
        compute_cases_sha256(upgraded_cases, active_only=False)
        == GOLDEN_MANIFEST_V1_0_0["cases_sha256"]
    )
    assert (
        compute_cases_sha256(upgraded_cases, active_only=True)
        == GOLDEN_MANIFEST_V1_0_0["active_cases_sha256"]
    )
    for orig, upgraded in zip(loaded.cases, upgraded_cases):
        assert (
            compute_case_id(upgraded.inputs, upgraded.target, upgraded.checks)
            == orig.id
        )

    # 4. Major-version bumps and malformed schema_version fail closed on TestSet.load()
    for bad_ver in ("2.0.0", "0.9.0", "1.0", "v1.0.0", "invalid", ""):
        bad_dir = _write_golden_testset(
            tmp_path / f"bad_ver_{bad_ver or 'empty'}",
            manifest_override={"schema_version": bad_ver},
        )
        with pytest.raises(ValueError, match="schema_version"):
            TestSet.load(bad_dir)

    # 5. Blank active_cases_sha256 fails closed on load of a frozen TestSet
    blank_active_dir = _write_golden_testset(
        tmp_path / "blank_active",
        manifest_override={"active_cases_sha256": ""},
    )
    with pytest.raises(ValueError, match="active_cases_sha256 is empty"):
        TestSet.load(blank_active_dir)


def test_stability_certificate_golden_v1_forward_compat_and_major_rejection(
    tmp_path: Path,
):
    cert_path = tmp_path / "stability_cert.json"
    cert_path.write_text(
        json.dumps(GOLDEN_STABILITY_CERT_V1_0_0, indent=2), encoding="utf-8"
    )
    cert = PromptStabilityCertificate.model_validate_json(
        cert_path.read_text(encoding="utf-8")
    )
    assert validate_schema_version(
        cert.schema_version,
        expected_major=1,
        artifact_name="PromptStabilityCertificate",
    ) == (1, 0, 0)
    assert validate_schema_version(
        cert.envelope.schema_version,
        expected_major=1,
        artifact_name="OperatingEnvelopeSpec",
    ) == (1, 0, 0)
    assert cert.is_passing_within_envelope is True

    # Legacy v1.0.0 payload omitting n_items (defaults to 0) loads cleanly but fails closed
    no_n_payload = json.loads(json.dumps(GOLDEN_STABILITY_CERT_V1_0_0))
    no_n_payload.pop("n_items", None)
    no_n_cert = PromptStabilityCertificate.model_validate_json(json.dumps(no_n_payload))
    assert no_n_cert.n_items == 0
    assert no_n_cert.is_passing_within_envelope is False

    # Minor bump (1.1.0) with extra future optional fields parses & validates cleanly
    minor_payload = json.loads(json.dumps(GOLDEN_STABILITY_CERT_V1_0_0))
    minor_payload["schema_version"] = "1.1.0"
    minor_payload["future_cert_field"] = "v1.1-meta"
    minor_payload["envelope"]["schema_version"] = "1.1.0"
    minor_payload["envelope"]["prompt_sha256"] = "deadbeef"
    minor_cert = PromptStabilityCertificate.model_validate_json(
        json.dumps(minor_payload)
    )
    assert validate_schema_version(
        minor_cert.schema_version,
        expected_major=1,
        artifact_name="PromptStabilityCertificate",
    ) == (1, 1, 0)
    assert validate_schema_version(
        minor_cert.envelope.schema_version,
        expected_major=1,
        artifact_name="OperatingEnvelopeSpec",
    ) == (1, 1, 0)

    # Major bump (2.0.0) & malformed versions fail closed
    for bad_ver in ("2.0.0", "0.9.5", "1.0", "v1.0.0"):
        with pytest.raises(ValueError, match="schema_version"):
            validate_schema_version(
                bad_ver, expected_major=1, artifact_name="PromptStabilityCertificate"
            )


def test_diag_audit_golden_v2_forward_compat_and_major_rejection(tmp_path: Path):
    diag_path = tmp_path / "diag.json"
    diag_path.write_text(json.dumps(GOLDEN_DIAG_V2_0_0, indent=2), encoding="utf-8")

    audit = CalibratedAttributionAudit.model_validate_json(
        diag_path.read_text(encoding="utf-8")
    )
    assert validate_schema_version(
        audit.schema_version,
        expected_major=2,
        artifact_name="CalibratedAttributionAudit",
    ) == (2, 0, 0)
    assert audit.target_metric == "check_suite"
    assert len(audit.factors) == 1
    assert audit.factors[0].pruning_verdict == "SAFE_TO_PRUNE"

    # Minor bump (2.2.0) with future optional fields parses & validates cleanly
    minor_diag = json.loads(json.dumps(GOLDEN_DIAG_V2_0_0))
    minor_diag["schema_version"] = "2.2.0"
    minor_diag["future_audit_field"] = {"extra": True}
    minor_diag["factors"][0]["factor_name"] = "persona"
    minor_audit = CalibratedAttributionAudit.model_validate_json(json.dumps(minor_diag))
    assert validate_schema_version(
        minor_audit.schema_version,
        expected_major=2,
        artifact_name="CalibratedAttributionAudit",
    ) == (2, 2, 0)

    # Major bump (3.0.0 / 1.0.0) & malformed versions fail closed for expected_major=2
    for bad_ver in ("3.0.0", "1.0.0", "2.1", "v2.1.0"):
        with pytest.raises(ValueError, match="schema_version"):
            validate_schema_version(
                bad_ver, expected_major=2, artifact_name="CalibratedAttributionAudit"
            )


def test_v3_unified_verdicts_and_legacy_v1_v2_reader_shims():
    from pydantic import ValidationError

    from prompt_prism.agent.models import (
        FactorDecision,
        FactorSummary,
        RoundSummaryV1,
        VerdictV1,
    )
    from prompt_prism.analysis.diagnostics import CalibratedFactorDiagnostic
    from prompt_prism.core.exit_codes import ExitCode
    from prompt_prism.core.verdicts import (
        PRUNING_VERDICTS,
        PruningVerdict,
        normalize_verdict,
    )

    # Unified 7-verdict StrEnum and shared identity with FactorDecision
    assert FactorDecision is PruningVerdict
    assert PRUNING_VERDICTS == frozenset(
        {
            "KEEP",
            "KEEP_TARGETED",
            "REMOVE_HARMFUL",
            "SAFE_TO_PRUNE",
            "UNTESTED",
            "CONFLICT_REVIEW",
            "INCONCLUSIVE",
        }
    )
    assert normalize_verdict("INSUFFICIENT_EVIDENCE") == PruningVerdict.INCONCLUSIVE
    assert (
        normalize_verdict("INCONCLUSIVE_NEED_MORE_ITEMS") == PruningVerdict.INCONCLUSIVE
    )
    assert (
        normalize_verdict(PruningVerdict.KEEP_TARGETED) == PruningVerdict.KEEP_TARGETED
    )
    with pytest.raises(ValueError, match="not a valid PruningVerdict"):
        normalize_verdict("NOT_A_VERDICT")
    with pytest.raises(ValueError, match="Invalid pruning verdict"):
        normalize_verdict(123)  # type: ignore[arg-type]

    # Unified ExitCode aliases
    assert int(ExitCode.OK) == 0
    assert int(ExitCode.GATE_FAIL) == int(ExitCode.INVALID_SCHEMA) == 2
    assert (
        int(ExitCode.SPLIT_OR_DATA_ERROR) == int(ExitCode.SPLIT_OR_HOLDOUT_ERROR) == 3
    )
    assert (
        int(ExitCode.INTEGRITY_OR_DRIFT) == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR) == 4
    )
    assert (
        int(ExitCode.BUDGET_OR_POWER)
        == int(ExitCode.BUDGET_OR_POWER_BLOCKED)
        == int(ExitCode.COST_OR_POWER_ERROR)
        == 5
    )
    assert (
        int(ExitCode.PROVIDER_OR_RUNTIME_ERROR)
        == int(ExitCode.PROVIDER_OR_CACHE_ERROR)
        == 6
    )

    # CalibratedAttributionAudit accepts v2.x & v3.x and normalizes legacy verdict strings
    for legacy_str in ("INCONCLUSIVE_NEED_MORE_ITEMS", "INSUFFICIENT_EVIDENCE"):
        v2_payload = json.loads(json.dumps(GOLDEN_DIAG_V2_0_0))
        v2_payload["factors"][0]["pruning_verdict"] = legacy_str
        loaded_v2 = CalibratedAttributionAudit.model_validate(v2_payload)
        assert loaded_v2.schema_version == "2.0.0"
        assert loaded_v2.factors[0].pruning_verdict == "INCONCLUSIVE"

        diag_single = CalibratedFactorDiagnostic.model_validate(
            v2_payload["factors"][0]
        )
        assert diag_single.pruning_verdict == "INCONCLUSIVE"

    v3_payload = json.loads(json.dumps(GOLDEN_DIAG_V2_0_0))
    v3_payload["schema_version"] = "3.0.0"
    v3_payload["factors"][0]["pruning_verdict"] = "INCONCLUSIVE"
    loaded_v3 = CalibratedAttributionAudit.model_validate(v3_payload)
    assert loaded_v3.schema_version == "3.0.0"
    assert loaded_v3.factors[0].pruning_verdict == "INCONCLUSIVE"

    for bad_major in ("1.0.0", "4.0.0"):
        bad_payload = json.loads(json.dumps(GOLDEN_DIAG_V2_0_0))
        bad_payload["schema_version"] = bad_major
        with pytest.raises(ValidationError):
            CalibratedAttributionAudit.model_validate(bad_payload)

    # Agent FactorSummary / RoundSummaryV1 / VerdictV1 legacy verdict reader shims
    for legacy_str in ("INSUFFICIENT_EVIDENCE", "INCONCLUSIVE_NEED_MORE_ITEMS"):
        fs = FactorSummary.model_validate(
            {"factor_id": "f_legacy", "decision": legacy_str, "effect_delta": 0.0}
        )
        assert fs.decision == FactorDecision.INCONCLUSIVE

        rs = RoundSummaryV1.model_validate(
            {
                "schema_version": "1.0.0",
                "campaign_id": "camp_legacy",
                "round_id": "r1",
                "spec_sha256": "a" * 64,
                "n_sessions": 20,
                "n_runs": 4,
                "noise_floor_rms": 0.01,
                "factors": [
                    {
                        "factor_id": "f_legacy",
                        "decision": legacy_str,
                        "effect_delta": 0.0,
                    }
                ],
                "synthesized_levels": {"f_legacy": 1},
                "vertex_status": "PASS",
            }
        )
        assert rs.factors[0].decision == FactorDecision.INCONCLUSIVE

        verdict = VerdictV1.model_validate(
            {
                "schema_version": "1.0.0",
                "campaign_id": "camp_legacy",
                "spec_sha256": "a" * 64,
                "base_commit_sha": "deadbeef",
                "base_bundle_sha256": "b" * 64,
                "candidate_bundle_sha256": "c" * 64,
                "candidate_patch_sha256": "d" * 64,
                "model_id": "gemini/gemini-2.5-flash",
                "decoding_sha256": "3" * 64,
                "parser_hash": "4" * 64,
                "evidence_tier": "confirmation-validated",
                "safety_passed": True,
                "safety_regressions": 0,
                "promotable": True,
                "factor_decisions": {"f_legacy": legacy_str},
                "selected_levels": {"f_legacy": 1},
                "quality_delta": 0.05,
                "quality_ci95": [0.01, 0.09],
                "noise_floor_rms": 0.01,
                "token_delta": -10,
                "n_confirm_sessions": 20,
                "slices_evaluated": ["default"],
            }
        )
        assert verdict.factor_decisions["f_legacy"] == FactorDecision.INCONCLUSIVE
