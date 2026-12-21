"""
Tests for conditional public API selection reports and fail-closed stability envelope certificates (Task 17).
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from prompt_prism.analysis.selection import (
    CERTIFICATION_ALGORITHM_VERSION,
    PROMOTED_TO_DEFAULT_PUBLIC_API,
    REAL_V4_REGISTERED_VERDICT,
    ExperimentalTwoStageSelector,
    build_selection_report_from_recommendation,
    evaluate_simultaneous_perturbation_certificate,
)
from prompt_prism.core.factors import Factor, Level
from prompt_prism.core.models import (
    OperatingEnvelopeSpec,
    PromptEvidenceState,
    PromptSelectionReport,
    PromptStabilityCertificate,
)
from prompt_prism.evaluation.metrics import ExactMatch
from prompt_prism.experiment import Experiment
from prompt_prism.template.composer import PromptTemplate


def _sample_envelope(**overrides) -> OperatingEnvelopeSpec:
    base = {
        "task_id": "gsm8k_math",
        "model_id": "gemini-2.5-flash",
        "model_version": "gemini-2.5-flash",
        "dataset_partition_hash": "sha256_part_001",
        "parser_hash": "sha256_parser_001",
        "perturbation_env_ids": ["fmt_whitespace", "word_paraphrase_1"],
        "decoding_config": {"temperature": 0.0, "max_output_tokens": 512, "seed": 42},
    }
    base.update(overrides)
    return OperatingEnvelopeSpec(**base)


def _build_small_experiment() -> Experiment:
    factors = [
        Factor(
            id="A",
            name="Role",
            levels=[
                Level(0, "Neutral", ""),
                Level(1, "Expert", "You are a math expert."),
            ],
        ),
        Factor(
            id="B",
            name="Contract",
            levels=[
                Level(0, "Plain", "Answer:"),
                Level(1, "Strict", "Return exact answer:"),
            ],
        ),
        Factor(
            id="C",
            name="Guardrail",
            levels=[Level(0, "None", ""), Level(1, "Check", "Verify arithmetic.")],
        ),
    ]
    return Experiment.from_factors(
        factors=factors,
        data_template="Question: {question}",
        metrics=[ExactMatch()],
        target_metric="exact_match",
    )


def test_promotion_gate_status_is_experimental_opt_in_only():
    assert PROMOTED_TO_DEFAULT_PUBLIC_API is False
    assert REAL_V4_REGISTERED_VERDICT == "FAIL_BOTH"
    with pytest.warns(DeprecationWarning, match="ExperimentalTwoStageSelector"):
        with pytest.raises(ValueError, match="experimental_opt_in=True"):
            ExperimentalTwoStageSelector(experimental_opt_in=False)


@pytest.mark.legacy
def test_existing_strategies_remain_backward_compatible_and_default_to_predicted():
    exp = _build_small_experiment()
    dataset = [
        {"id": f"s{i}", "question": f"What is {i}+{i}?", "target": "42"}
        for i in range(12)
    ]

    def mock_llm(prompt: str) -> str:
        return "42" if "Return exact answer:" in prompt else "wrong"

    exp.run(dataset=dataset, client=mock_llm, max_workers=1)

    for strategy in ("additive", "screen_best", "interaction_2fi"):
        with pytest.warns(DeprecationWarning):
            rep = exp.analyze(
                strategy=strategy,
                include_interactions=(strategy == "interaction_2fi"),
            )
        assert rep.optimal_recommendation is not None
        assert rep.optimal_recommendation.strategy == strategy

        with pytest.warns(DeprecationWarning):
            sel_rep = exp.selection_report(report=rep, strategy=strategy)
        assert sel_rep.evidence_state == PromptEvidenceState.PREDICTED
        assert sel_rep.experimental is False
        assert sel_rep.can_display_passing_stability_badge is False
        assert "STABILITY-CERTIFIED" not in sel_rep.to_markdown()
        assert "`predicted`" in sel_rep.to_markdown()


@pytest.mark.legacy
def test_evidence_states_distinguish_predicted_confirmation_validated_and_stability_certified():
    exp = _build_small_experiment()
    dataset = [{"id": f"s{i}", "question": "Q", "target": "42"} for i in range(10)]
    exp.run(
        dataset=dataset,
        client=lambda p: "42" if "Return exact answer:" in p else "0",
        max_workers=1,
    )
    with pytest.warns(DeprecationWarning):
        rep = exp.analyze(strategy="screen_best")
    assert rep.optimal_recommendation is not None

    env = _sample_envelope()

    # 1. Predicted only (no confirmation split)
    with pytest.warns(DeprecationWarning):
        r_pred = build_selection_report_from_recommendation(rep.optimal_recommendation)
    assert r_pred.evidence_state == "predicted"
    assert r_pred.can_display_passing_stability_badge is False

    # 2. Confirmation-validated (disjoint confirmation scores + envelope, no stability certificate)
    with pytest.warns(DeprecationWarning):
        r_conf = build_selection_report_from_recommendation(
            rep.optimal_recommendation,
            confirmation_scores=[1.0, 1.0, 0.9, 1.0],
            confirmation_envelope=env,
        )
    assert r_conf.evidence_state == "confirmation-validated"
    assert r_conf.confirmation_score == pytest.approx(0.975)
    assert r_conf.can_display_passing_stability_badge is False

    # 3. Stability-certified within matching operating envelope (feasible N=300 for Bonferroni-Gaffke at eps=0.02, E=2)
    jitter = [0.0005 * ((i % 4) - 1.5) for i in range(300)]
    cert_pass = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[0.90] * 300,
        perturbation_scores_by_env={
            "fmt_whitespace": [0.899 + j for j in jitter],
            "word_paraphrase_1": [0.895 - j for j in jitter],
        },
        epsilon_stability=0.02,
        n_bootstrap=200,
        bounded_unit_interval=True,
    )
    assert cert_pass.status == "PASS"
    assert cert_pass.experimental is False
    assert cert_pass.alpha == pytest.approx(0.05)
    assert cert_pass.n_items == 300
    assert cert_pass.diagnostic_note is not None
    assert "Certified PASS" in cert_pass.diagnostic_note
    assert cert_pass.is_passing_within_envelope is True

    with pytest.warns(DeprecationWarning):
        r_cert = build_selection_report_from_recommendation(
            rep.optimal_recommendation,
            confirmation_scores=[0.90] * 40,
            confirmation_envelope=env,
            stability_certificate=cert_pass,
            request_envelope=env,
        )
    assert r_cert.evidence_state == "stability-certified"
    assert r_cert.can_display_passing_stability_badge is True
    assert "STABILITY-CERTIFIED WITHIN ENVELOPE" in r_cert.to_markdown()

    # JSON round-trip serialization check
    restored = PromptSelectionReport.model_validate(
        json.loads(r_cert.model_dump_json())
    )
    assert restored.evidence_state == "stability-certified"
    assert restored.certificate is not None
    assert restored.certificate.certificate_sha256() == cert_pass.certificate_sha256()


@pytest.mark.parametrize(
    "override_field,override_value",
    [
        ("model_id", "other-model"),
        ("model_version", "gemini-2.5-flash-drifted"),
        ("dataset_partition_hash", "tampered_data_hash"),
        ("parser_hash", "tampered_parser_hash"),
        ("perturbation_env_ids", ["fmt_whitespace"]),
        ("algorithm_version", "promptprism_v9.9.9"),
        ("decoding_config", {"temperature": 0.7, "max_output_tokens": 512, "seed": 42}),
    ],
)
def test_out_of_envelope_requests_refuse_validation_and_cannot_display_passing_badge(
    override_field, override_value
):
    env = _sample_envelope()
    cert = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        n_items=40,
        reference_mean=0.88,
        d_stability_estimate=0.002,
        d_stability_upper_95_sim=0.006,
        epsilon_stability=0.02,
    )
    assert cert.is_passing_within_envelope is True

    bad_req = _sample_envelope(**{override_field: override_value})
    val = cert.validate_request(bad_req, has_confirmation_validation=True, strict=False)
    assert val.valid is False
    assert val.can_display_passing_stability_badge is False
    assert val.evidence_state != "stability-certified"
    assert "OUT-OF-ENVELOPE" in val.badge_label

    with pytest.raises(ValueError, match="out of envelope"):
        cert.validate_request(bad_req, strict=True)


def test_experimental_two_stage_end_to_end_and_missing_env_fail_closed():
    exp = _build_small_experiment()
    dataset = [{"id": f"s{i}", "question": "Q", "target": "42"} for i in range(8)]
    exp.run(
        dataset=dataset,
        client=lambda p: "42" if "Return exact answer:" in p else "0",
        max_workers=1,
    )

    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="experimental_opt_in=True"),
    ):
        exp.experimental_select_two_stage(
            validation_scores_by_env={}, experimental_opt_in=False
        )

    # Populate validation scores for all possible candidate run_ids (screen runs + synthetic >=1000)
    with pytest.warns(DeprecationWarning, match="ExperimentalTwoStageSelector"):
        selector = ExperimentalTwoStageSelector(
            experimental_opt_in=True, max_candidates=4, n_bootstrap=80
        )
    df = exp.last_results.to_dataframe()
    run_levels = {
        int(r.run_id): dict(r.factor_levels) for r in exp.last_results.design.runs
    }
    scr_scores = {
        int(rid): grp["exact_match"].tolist() for rid, grp in df.groupby("run_id")
    }
    cands = selector.generate_candidates_from_screen(
        factor_ids=exp.factors.ids,
        run_factor_levels=run_levels,
        screen_scores_by_run=scr_scores,
    )

    val_scores = {
        env_id: {
            rid: ([0.95] * 10 if lvls["B"] == 1 else [0.20] * 10)
            for rid, lvls, _, _ in cands
        }
        for env_id in ("ref", "fmt_whitespace", "word_paraphrase_1")
    }
    env = _sample_envelope()

    # Missing perturbation environment in certificate evaluation fails closed
    bad_cert = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[0.95] * 20,
        perturbation_scores_by_env={
            "fmt_whitespace": [0.95] * 20
        },  # missing word_paraphrase_1
        n_bootstrap=100,
    )
    assert bad_cert.status == "INVALID/OUT_OF_ENVELOPE"
    assert bad_cert.is_passing_within_envelope is False

    with pytest.warns(DeprecationWarning):
        rep = exp.experimental_select_two_stage(
            validation_scores_by_env=val_scores,
            experimental_opt_in=True,
            confirmation_scores=[0.94] * 20,
            confirmation_envelope=env,
            stability_certificate=bad_cert,
            request_envelope=env,
        )
    assert rep.experimental is True
    assert rep.selected_factor_levels["B"] == 1
    assert rep.can_display_passing_stability_badge is False
    assert "STABILITY-CERTIFIED WITHIN ENVELOPE" not in rep.to_markdown()


def test_experiment_diagnose_auto_estimates_tokens_and_reports_noise_floor():
    exp = _build_small_experiment()
    dataset = [{"id": f"s{i}", "question": "Q", "target": "42"} for i in range(16)]
    exp.run(
        dataset=dataset,
        client=lambda p: "42" if "Return exact answer:" in p else "0",
        max_workers=1,
    )

    audit = exp.diagnose(n_sign_flip=200)
    assert audit.n_items == 16
    assert audit.noise_floor.small_sample_warning is True
    assert any(
        f.factor_id == "B" and f.effect_delta == pytest.approx(1.0)
        for f in audit.factors
    )
    assert "Calibrated Attribution" in audit.to_markdown()


def test_envelope_defaults_prompt_sha256_maximize_and_schema_version_hashing():
    """OperatingEnvelopeSpec uses clean v2.1 defaults, binds prompt_sha256 & maximize, and excludes schema_version from hash."""
    tmpl = PromptTemplate.from_factors(
        factors=[Factor.binary("strict", "", "Return ONLY JSON.")],
        data_template="Question: {{ question }}",
    )
    prompt_digest = tmpl.template_sha256()

    env_v10 = _sample_envelope(schema_version="1.0.0", prompt_sha256=prompt_digest)
    env_v11 = _sample_envelope(schema_version="1.1.0", prompt_sha256=prompt_digest)
    env_v15 = _sample_envelope(schema_version="1.5.2", prompt_sha256=prompt_digest)

    assert env_v11.algorithm_version == CERTIFICATION_ALGORITHM_VERSION
    assert "experimental" not in env_v11.algorithm_version
    assert env_v10.envelope_sha256() == env_v11.envelope_sha256()
    assert env_v11.envelope_sha256() == env_v15.envelope_sha256()

    env_other_prompt = _sample_envelope(prompt_sha256="deadbeef" * 8)
    assert env_other_prompt.envelope_sha256() != env_v11.envelope_sha256()

    env_minimize = _sample_envelope(maximize=False, prompt_sha256=prompt_digest)
    assert env_minimize.envelope_sha256() != env_v11.envelope_sha256()

    with pytest.raises(ValueError, match="schema_version"):
        _sample_envelope(schema_version="2.0.0")
    with pytest.raises(ValueError, match="schema_version"):
        _sample_envelope(schema_version="not-a-semver")
    with pytest.raises(ValueError, match="prompt_sha256"):
        _sample_envelope(prompt_sha256="   ")

    # PromptStabilityCertificate defaults to experimental=False and rejects major schema mismatch
    cert = PromptStabilityCertificate(
        envelope=env_v11,
        status="PASS",
        n_items=40,
        reference_mean=0.90,
        d_stability_estimate=0.002,
        d_stability_upper_95_sim=0.008,
        epsilon_stability=0.02,
    )
    assert cert.experimental is False
    assert cert.alpha == pytest.approx(0.05)
    assert cert.n_items == 40
    assert PromptStabilityCertificate(envelope=env_v11).n_items == 0
    assert "Real-v4" not in (PromptStabilityCertificate.__doc__ or "")
    assert "FAIL_BOTH" not in (PromptStabilityCertificate.__doc__ or "")
    assert "PASS_BOTH" not in (PromptStabilityCertificate.__doc__ or "")

    with pytest.raises(ValueError, match="schema_version"):
        PromptStabilityCertificate(
            schema_version="2.0.0",
            envelope=env_v11,
            status="PASS",
        )


def test_validate_request_strict_fail_closed_max_epsilon_prompt_maximize_and_drift():
    """validate_request fails closed on FAIL status (strict=True), max_epsilon, prompt/maximize mismatch, non-finite values, and drift."""
    env = _sample_envelope(prompt_sha256="a" * 64, maximize=True)

    # 1a. status="FAIL" with genuine perturbation drop (d_est >= epsilon) MUST hard-fail
    #     and MUST NOT downgrade to CONFIRMATION_VALIDATED even with has_confirmation_validation=True
    fail_cert = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        reference_mean=0.90,
        d_stability_estimate=0.04,
        d_stability_upper_95_sim=0.06,
        epsilon_stability=0.02,
    )
    assert fail_cert.is_passing_within_envelope is False
    res_fail = fail_cert.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_fail.valid is False
    assert res_fail.can_display_passing_stability_badge is False
    assert "certificate_status_not_pass" in res_fail.mismatch_reasons
    assert any(
        r.startswith("genuine_perturbation_drop:") for r in res_fail.mismatch_reasons
    )
    assert res_fail.evidence_state == PromptEvidenceState.PREDICTED
    assert "STABILITY-CERTIFIED" not in res_fail.badge_label
    with pytest.raises(ValueError, match="genuine_perturbation_drop"):
        fail_cert.validate_request(env, has_confirmation_validation=True, strict=True)

    # 1b. Precision-limited status="FAIL" (d_est < epsilon <= u95_sim) still downgrades to
    #     CONFIRMATION_VALIDATED non-strictly when confirmed, while strict=True still raises
    prec_fail_cert = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        reference_mean=0.90,
        d_stability_estimate=0.01,
        d_stability_upper_95_sim=0.035,
        epsilon_stability=0.02,
    )
    assert prec_fail_cert.is_passing_within_envelope is False
    res_prec = prec_fail_cert.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_prec.valid is False
    assert res_prec.can_display_passing_stability_badge is False
    assert "certificate_status_not_pass" in res_prec.mismatch_reasons
    assert not any(
        r.startswith("genuine_perturbation_drop:") for r in res_prec.mismatch_reasons
    )
    assert res_prec.evidence_state == PromptEvidenceState.CONFIRMATION_VALIDATED
    with pytest.raises(ValueError, match="certificate_status_not_pass"):
        prec_fail_cert.validate_request(
            env, has_confirmation_validation=True, strict=True
        )

    # 2. max_epsilon policy enforcement
    loose_pass_cert = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        n_items=40,
        reference_mean=0.90,
        d_stability_estimate=0.01,
        d_stability_upper_95_sim=0.03,
        epsilon_stability=0.05,
    )
    assert loose_pass_cert.validate_request(env, max_epsilon=0.05, strict=True).valid
    res_eps = loose_pass_cert.validate_request(env, max_epsilon=0.02, strict=False)
    assert res_eps.valid is False
    assert any("epsilon_exceeds_max" in r for r in res_eps.mismatch_reasons)
    with pytest.raises(ValueError, match="epsilon_exceeds_max"):
        loose_pass_cert.validate_request(env, max_epsilon=0.02, strict=True)
    with pytest.raises(ValueError, match="max_epsilon"):
        loose_pass_cert.validate_request(env, max_epsilon=-0.01)

    # 3. prompt_sha256 and maximize mismatches fail closed
    pass_cert = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        n_items=40,
        reference_mean=0.90,
        d_stability_estimate=0.002,
        d_stability_upper_95_sim=0.006,
        epsilon_stability=0.02,
    )
    for bad_env, expected_reason in (
        (_sample_envelope(prompt_sha256="b" * 64), "prompt_sha256_mismatch"),
        (_sample_envelope(prompt_sha256=None), "prompt_sha256_mismatch"),
        (
            _sample_envelope(prompt_sha256="a" * 64, maximize=False),
            "maximize_mismatch",
        ),
    ):
        res_bad = pass_cert.validate_request(
            bad_env, has_confirmation_validation=True, strict=False
        )
        assert res_bad.valid is False
        assert res_bad.evidence_state == PromptEvidenceState.PREDICTED
        assert any(expected_reason in r for r in res_bad.mismatch_reasons)
        with pytest.raises(ValueError, match=expected_reason):
            pass_cert.validate_request(bad_env, strict=True)

    # 4. drift:* events MUST NOT grant CONFIRMATION_VALIDATED
    drift_cert = PromptStabilityCertificate(
        envelope=env,
        status="INVALID/OUT_OF_ENVELOPE",
        drift_events=["model_version_drift:ref:expected=v1,observed=v2"],
    )
    res_drift = drift_cert.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_drift.valid is False
    assert res_drift.evidence_state == PromptEvidenceState.PREDICTED
    assert any(r.startswith("drift:") for r in res_drift.mismatch_reasons)

    # 5. Non-finite bounds, forged alpha, and empty perturbation_env_ids fail closed
    for tampered in (
        PromptStabilityCertificate(
            envelope=env,
            status="PASS",
            d_stability_estimate=0.0,
            d_stability_upper_95_sim=float("-inf"),
            epsilon_stability=0.02,
        ),
        PromptStabilityCertificate(
            envelope=env,
            status="PASS",
            d_stability_estimate=float("nan"),
            d_stability_upper_95_sim=0.005,
            epsilon_stability=0.02,
        ),
        PromptStabilityCertificate(
            envelope=env,
            status="PASS",
            alpha=0.99,
            d_stability_estimate=0.001,
            d_stability_upper_95_sim=0.005,
            epsilon_stability=0.02,
        ),
        PromptStabilityCertificate(
            envelope=_sample_envelope(perturbation_env_ids=[]),
            status="PASS",
            d_stability_estimate=0.001,
            d_stability_upper_95_sim=0.005,
            epsilon_stability=0.02,
        ),
    ):
        assert tampered.is_passing_within_envelope is False
        with pytest.raises(ValueError):
            tampered.validate_request(tampered.envelope, strict=True)

    # 6. Post-construction schema_version mutation caught by validate_request
    mutated = pass_cert.model_copy()
    mutated.schema_version = "2.0.0"
    assert mutated.is_passing_within_envelope is False
    with pytest.raises(ValueError, match="schema_version_invalid"):
        mutated.validate_request(env, strict=True)


def test_certificate_zero_variance_tiny_n_and_clopper_pearson_bounds():
    """Zero-SE and tiny-N samples never auto-pass; bounded [0,1] uses exact Clopper-Pearson bound."""
    env = _sample_envelope()

    # Tiny N < min_paired_groups (N=1, 2, 4, 19) -> INVALID/OUT_OF_ENVELOPE
    for tiny_n in (1, 2, 4, 19):
        cert_tiny = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=[1.0] * tiny_n,
            perturbation_scores_by_env={
                "fmt_whitespace": [1.0] * tiny_n,
                "word_paraphrase_1": [1.0] * tiny_n,
            },
            epsilon_stability=0.02,
            n_bootstrap=100,
        )
        assert cert_tiny.status == "INVALID/OUT_OF_ENVELOPE"
        assert cert_tiny.is_passing_within_envelope is False
        assert cert_tiny.n_items == tiny_n
        assert any("insufficient_paired_groups" in e for e in cert_tiny.drift_events)

    # Cannot lower min_paired_groups below hard floor 5
    with pytest.raises(ValueError, match="min_paired_groups"):
        evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=[1.0] * 4,
            perturbation_scores_by_env={
                "fmt_whitespace": [1.0] * 4,
                "word_paraphrase_1": [1.0] * 4,
            },
            min_paired_groups=4,
            n_bootstrap=100,
        )

    # N=20 and N=40 zero-variance ties in [0, 1] get exact Clopper-Pearson upper bound 1 - (alpha/E)**(1/n_g)
    for n_tie in (20, 40):
        cert_zero = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=[1.0] * n_tie,
            perturbation_scores_by_env={
                "fmt_whitespace": [1.0] * n_tie,
                "word_paraphrase_1": [1.0] * n_tie,
            },
            epsilon_stability=0.02,
            alpha=0.05,
            n_bootstrap=200,
            bounded_unit_interval=True,
        )
        expected_cp = 1.0 - (0.05 / 2.0) ** (1.0 / n_tie)
        assert cert_zero.status == "FAIL"
        assert cert_zero.d_stability_estimate == pytest.approx(0.0)
        assert cert_zero.d_stability_upper_95_sim == pytest.approx(expected_cp)
        assert cert_zero.recommended_min_n == 183
        assert cert_zero.diagnostic_note is not None
        assert "Precision-limited FAIL" in cert_zero.diagnostic_note

    # N=200 zero-variance ties in [0, 1]: 1 - (0.05/2)**(1/200) = 0.01828 < 0.02 -> legitimate PASS
    cert_200 = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[1.0] * 200,
        perturbation_scores_by_env={
            "fmt_whitespace": [1.0] * 200,
            "word_paraphrase_1": [1.0] * 200,
        },
        epsilon_stability=0.02,
        alpha=0.05,
        n_bootstrap=200,
        bounded_unit_interval=True,
    )
    assert cert_200.status == "PASS"
    assert cert_200.d_stability_upper_95_sim == pytest.approx(
        1.0 - (0.05 / 2.0) ** (1.0 / 200)
    )
    assert cert_200.diagnostic_note is not None
    assert "Certified PASS" in cert_200.diagnostic_note

    # Monotonicity under sparse 1-flip: 1/120 adverse flip cannot beat 0/120 Clopper-Pearson floor
    env_single = _sample_envelope(perturbation_env_ids=["fmt_whitespace"])
    cert_0f = evaluate_simultaneous_perturbation_certificate(
        envelope=env_single,
        reference_scores=[1.0] * 120,
        perturbation_scores_by_env={"fmt_whitespace": [1.0] * 120},
        epsilon_stability=0.02,
        alpha=0.05,
        n_bootstrap=300,
        seed=42,
        bounded_unit_interval=True,
    )
    cert_1f = evaluate_simultaneous_perturbation_certificate(
        envelope=env_single,
        reference_scores=[1.0] * 120,
        perturbation_scores_by_env={"fmt_whitespace": [0.0] + [1.0] * 119},
        epsilon_stability=0.02,
        alpha=0.05,
        n_bootstrap=300,
        seed=42,
        bounded_unit_interval=True,
    )
    assert cert_0f.status == "FAIL"
    assert cert_1f.status == "FAIL"
    assert cert_1f.d_stability_upper_95_sim is not None
    assert cert_0f.d_stability_upper_95_sim is not None
    assert cert_1f.d_stability_upper_95_sim > cert_0f.d_stability_upper_95_sim

    # Unbounded zero-variance metric fails closed to INVALID/OUT_OF_ENVELOPE
    env_lat = _sample_envelope(maximize=False)
    cert_unbounded = evaluate_simultaneous_perturbation_certificate(
        envelope=env_lat,
        reference_scores=[120.0] * 40,
        perturbation_scores_by_env={
            "fmt_whitespace": [120.0] * 40,
            "word_paraphrase_1": [120.0] * 40,
        },
        maximize=False,
        epsilon_stability=10.0,
        n_bootstrap=200,
    )
    assert cert_unbounded.status == "INVALID/OUT_OF_ENVELOPE"
    assert cert_unbounded.is_passing_within_envelope is False
    assert any(
        e.startswith("zero_variance_unbounded_metric:")
        for e in cert_unbounded.drift_events
    )


def test_certificate_maximize_false_parameter_validation_and_unregistered_envs():
    """Minimized metrics orient drops properly; invalid alpha/epsilon/maximize and extra envs fail closed."""
    env_min = _sample_envelope(maximize=False)
    rng = np.random.default_rng(7)
    ref_err = np.clip(0.05 + rng.normal(0.0, 0.005, size=260), 0.0, 1.0)
    # Catastrophic error-rate jump from 0.05 to 0.25 -> must FAIL (not false PASS!)
    pert_bad = np.clip(ref_err + 0.20 + rng.normal(0.0, 0.005, size=260), 0.0, 1.0)
    pert_ok = np.clip(ref_err + 0.002 + rng.normal(0.0, 0.001, size=260), 0.0, 1.0)

    cert_bad = evaluate_simultaneous_perturbation_certificate(
        envelope=env_min,
        reference_scores=ref_err,
        perturbation_scores_by_env={
            "fmt_whitespace": pert_ok,
            "word_paraphrase_1": pert_bad,
        },
        maximize=False,
        epsilon_stability=0.02,
        n_bootstrap=200,
        seed=11,
        bounded_unit_interval=True,
    )
    assert cert_bad.status == "FAIL"
    assert cert_bad.worst_env_id == "word_paraphrase_1"
    assert cert_bad.d_stability_estimate is not None
    assert cert_bad.d_stability_estimate > 0.15

    # Small error-rate drift within epsilon -> PASS (N=260 feasible for Bonferroni-Gaffke at eps=0.02, E=2)
    cert_good = evaluate_simultaneous_perturbation_certificate(
        envelope=env_min,
        reference_scores=ref_err,
        perturbation_scores_by_env={
            "fmt_whitespace": pert_ok,
            "word_paraphrase_1": np.clip(
                ref_err + 0.003 + rng.normal(0.0, 0.001, size=260), 0.0, 1.0
            ),
        },
        maximize=False,
        epsilon_stability=0.02,
        n_bootstrap=200,
        seed=11,
        bounded_unit_interval=True,
    )
    assert cert_good.status == "PASS"
    assert cert_good.is_passing_within_envelope is True

    # Mismatched maximize vs envelope.maximize raises ValueError
    with pytest.raises(ValueError, match="envelope.maximize"):
        evaluate_simultaneous_perturbation_certificate(
            envelope=env_min,
            reference_scores=ref_err,
            perturbation_scores_by_env={
                "fmt_whitespace": pert_ok,
                "word_paraphrase_1": pert_ok,
            },
            maximize=True,
            n_bootstrap=200,
        )

    # Invalid alpha / epsilon rejected with ValueError
    env = _sample_envelope()
    for bad_alpha in (0.0, -0.05, 0.5, 0.99, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            evaluate_simultaneous_perturbation_certificate(
                envelope=env,
                reference_scores=[0.9] * 40,
                perturbation_scores_by_env={
                    "fmt_whitespace": [0.9] * 40,
                    "word_paraphrase_1": [0.9] * 40,
                },
                alpha=bad_alpha,
                n_bootstrap=200,
            )

    for bad_eps in (0.0, -0.02, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="epsilon_stability"):
            evaluate_simultaneous_perturbation_certificate(
                envelope=env,
                reference_scores=[0.9] * 40,
                perturbation_scores_by_env={
                    "fmt_whitespace": [0.9] * 40,
                    "word_paraphrase_1": [0.9] * 40,
                },
                epsilon_stability=bad_eps,
                n_bootstrap=200,
            )

    # Empty envelope.perturbation_env_ids fails closed
    empty_env = _sample_envelope(perturbation_env_ids=[])
    cert_empty = evaluate_simultaneous_perturbation_certificate(
        envelope=empty_env,
        reference_scores=[0.9] * 40,
        perturbation_scores_by_env={},
        n_bootstrap=200,
    )
    assert cert_empty.status == "INVALID/OUT_OF_ENVELOPE"
    assert "no_registered_perturbation_environments" in cert_empty.drift_events

    # Unregistered extra perturbation environment fails closed
    cert_extra = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[0.9] * 40,
        perturbation_scores_by_env={
            "fmt_whitespace": [0.9] * 40,
            "word_paraphrase_1": [0.9] * 40,
            "unregistered_attack": [0.1] * 40,
        },
        n_bootstrap=200,
    )
    assert cert_extra.status == "INVALID/OUT_OF_ENVELOPE"
    assert (
        "unregistered_perturbation_env:unregistered_attack" in cert_extra.drift_events
    )
    assert (
        cert_extra.validate_request(
            env, has_confirmation_validation=True, strict=False
        ).evidence_state
        == PromptEvidenceState.PREDICTED
    )


def test_studentized_bootstrap_pivot_right_skewed_conservatism():
    """True studentized bootstrap-t pivot (d_obs - d*_b)/se*_b captures heavy upper tail of right-skewed drops."""
    env = _sample_envelope(perturbation_env_ids=["skewed_env"])
    # Right-skewed per-item drops: mostly 0.00 with 8 sharp adverse drops of +0.08
    # Mean drop = 0.008; per-resample se*_b shrinks when fewer spikes are drawn, inflating (d - d*_b)/se*_b.
    ref = [0.95] * 80
    pert = [0.87] * 8 + [0.95] * 72
    cert = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=ref,
        perturbation_scores_by_env={"skewed_env": pert},
        epsilon_stability=0.02,
        alpha=0.05,
        n_bootstrap=500,
        seed=2026,
        bounded_unit_interval=True,
    )
    assert cert.d_stability_estimate == pytest.approx(0.008)
    assert cert.d_stability_upper_95_sim is not None
    # Normal z_0.95 = 1.645 * se (~0.00269) would give ~0.0124; studentized bootstrap-t accounts for right skew
    se_analytical = float(
        np.std(np.array(ref) - np.array(pert), ddof=1) / math.sqrt(80)
    )
    assert cert.per_env_se["skewed_env"] == pytest.approx(se_analytical)
    assert cert.d_stability_upper_95_sim > 0.008 + 1.645 * se_analytical


@pytest.mark.legacy
def test_experimental_selector_deprecation_clean_notes_and_nan_winner_fix():
    """ExperimentalTwoStageSelector & build_selection_report emit DeprecationWarning, drop internal jargon, and reject NaN winners."""
    with pytest.warns(DeprecationWarning, match="ExperimentalTwoStageSelector"):
        selector = ExperimentalTwoStageSelector(
            experimental_opt_in=True, max_candidates=2, n_bootstrap=60
        )

    cands = [
        (1, {"A": 0}, "nan_cand", 0.99),
        (2, {"A": 1}, "good_cand", 0.85),
    ]
    val_scores = {
        "ref": {
            1: [float("nan")] + [0.99] * 9,
            2: [0.85 + 0.01 * (i % 3) for i in range(10)],
        },
        "fmt_whitespace": {
            1: [0.99] * 10,
            2: [0.84 + 0.01 * (i % 3) for i in range(10)],
        },
    }
    env = _sample_envelope(perturbation_env_ids=["fmt_whitespace"])
    jitter = [0.0005 * ((i % 4) - 1.5) for i in range(40)]
    cert = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[0.90] * 40,
        perturbation_scores_by_env={"fmt_whitespace": [0.898 + j for j in jitter]},
        n_bootstrap=200,
        bounded_unit_interval=True,
    )
    assert cert.experimental is False

    rep = selector.select_on_validation(
        candidates=cands,
        validation_scores_by_env=val_scores,
        confirmation_scores=[0.86] * 10,
        confirmation_envelope=env,
        stability_certificate=cert,
        request_envelope=env,
    )
    # Candidate 2 MUST beat NaN candidate 1
    assert rep.selected_run_id == 2
    assert rep.selected_factor_levels == {"A": 1}
    assert rep.experimental is True
    assert rep.certificate is not None
    assert rep.certificate.experimental is True
    # Original certificate was not mutated in place
    assert cert.experimental is False
    joined_notes = " ".join(rep.notes)
    assert (
        "Experimental opt-in selector; validate on untouched confirmation items before deployment."
        in joined_notes
    )
    assert "Real-v4" not in joined_notes
    assert "FAIL_BOTH" not in joined_notes
    assert "PASS_BOTH" not in joined_notes
    assert "no universal assurance is claimed" not in joined_notes

    # All-NaN candidates raise ValueError
    with pytest.raises(ValueError, match="non-finite"):
        selector.select_on_validation(
            candidates=[(1, {"A": 0}, "nan_only", 0.99)],
            validation_scores_by_env={"ref": {1: [float("nan")] * 5}},
        )

    # Validation input checks: unequal lengths, group_ids mismatch, invalid confirmation_scores
    with pytest.raises(ValueError, match="length mismatch"):
        selector.select_on_validation(
            candidates=cands,
            validation_scores_by_env={"ref": {1: [0.9] * 5, 2: [0.9] * 4}},
        )
    with pytest.raises(ValueError, match="group_ids length"):
        selector.select_on_validation(
            candidates=[(2, {"A": 1}, "good", 0.85)],
            validation_scores_by_env={"ref": {2: [0.9] * 5}},
            group_ids=["g1", "g2"],
        )
    with pytest.raises(ValueError, match="confirmation_scores"):
        selector.select_on_validation(
            candidates=[(2, {"A": 1}, "good", 0.85)],
            validation_scores_by_env={"ref": {2: [0.9] * 5}},
            confirmation_scores=[0.9, float("nan")],
        )

    # build_selection_report_from_recommendation emits DeprecationWarning
    exp = _build_small_experiment()
    exp.run(
        dataset=[{"id": f"s{i}", "question": "Q", "target": "42"} for i in range(6)],
        client=lambda p: "42" if "Return exact answer:" in p else "0",
        max_workers=1,
    )
    with pytest.warns(DeprecationWarning):
        rec = exp.analyze(strategy="screen_best").optimal_recommendation
    assert rec is not None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        build_selection_report_from_recommendation(rec)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


@pytest.mark.legacy
def test_validate_request_blocks_genuine_drop_downgrade_and_preserves_valid_fallbacks():
    """Genuine perturbation drops (d_est >= epsilon) never downgrade to CONFIRMATION_VALIDATED,
    while precision-limited (d_est < epsilon) and absent perturbation data preserve v2.1.0 behavior.
    """
    env = _sample_envelope(prompt_sha256="c" * 64, maximize=True)

    # 1. Exact boundary d_est == epsilon hard-fails in both strict and non-strict modes
    boundary_cert = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        reference_mean=0.90,
        d_stability_estimate=0.02,
        d_stability_upper_95_sim=0.045,
        epsilon_stability=0.02,
    )
    res_boundary = boundary_cert.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_boundary.valid is False
    assert res_boundary.can_display_passing_stability_badge is False
    assert res_boundary.evidence_state == PromptEvidenceState.PREDICTED
    assert any(
        r.startswith("genuine_perturbation_drop:")
        for r in res_boundary.mismatch_reasons
    )
    with pytest.raises(ValueError, match="genuine_perturbation_drop"):
        boundary_cert.validate_request(
            env, has_confirmation_validation=True, strict=True
        )

    # 2. Genuine drop computed via evaluate_simultaneous_perturbation_certificate()
    cert_genuine = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[1.0] * 60,
        perturbation_scores_by_env={
            "fmt_whitespace": [1.0] * 60,
            "word_paraphrase_1": [1.0] * 57 + [0.0] * 3,  # 5 pp genuine drop >= 2 pp
        },
        epsilon_stability=0.02,
        n_bootstrap=200,
        seed=7,
        bounded_unit_interval=True,
    )
    assert cert_genuine.status == "FAIL"
    assert cert_genuine.d_stability_estimate is not None
    assert cert_genuine.d_stability_estimate >= 0.02

    res_genuine = cert_genuine.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_genuine.valid is False
    assert res_genuine.can_display_passing_stability_badge is False
    assert res_genuine.evidence_state == PromptEvidenceState.PREDICTED
    assert any(
        r.startswith("genuine_perturbation_drop:") for r in res_genuine.mismatch_reasons
    )
    with pytest.raises(ValueError, match="genuine_perturbation_drop"):
        cert_genuine.validate_request(
            env, has_confirmation_validation=True, strict=True
        )

    # build_selection_report_from_recommendation also refuses CONFIRMATION_VALIDATED on genuine drop
    exp = _build_small_experiment()
    exp.run(
        dataset=[{"id": f"s{i}", "question": "Q", "target": "42"} for i in range(6)],
        client=lambda p: "42" if "Return exact answer:" in p else "0",
        max_workers=1,
    )
    with pytest.warns(DeprecationWarning):
        rec = exp.analyze(strategy="screen_best").optimal_recommendation
    assert rec is not None
    with pytest.warns(DeprecationWarning):
        rep_genuine = build_selection_report_from_recommendation(
            rec,
            confirmation_scores=[1.0] * 40,
            confirmation_envelope=env,
            stability_certificate=cert_genuine,
            request_envelope=env,
        )
    assert rep_genuine.evidence_state == PromptEvidenceState.PREDICTED
    assert rep_genuine.can_display_passing_stability_badge is False

    # 3. Forged PASS with d_est >= epsilon (even with low U95) and partial bounds (u95=None)
    forged_pass = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        reference_mean=0.90,
        d_stability_estimate=0.04,
        d_stability_upper_95_sim=0.01,
        epsilon_stability=0.02,
    )
    assert forged_pass.is_passing_within_envelope is False
    res_forged = forged_pass.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_forged.valid is False
    assert res_forged.evidence_state == PromptEvidenceState.PREDICTED
    assert any(
        r.startswith("genuine_perturbation_drop:") for r in res_forged.mismatch_reasons
    )
    with pytest.raises(ValueError, match="genuine_perturbation_drop"):
        forged_pass.validate_request(env, has_confirmation_validation=True, strict=True)

    partial_drop = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        reference_mean=0.90,
        d_stability_estimate=0.05,
        d_stability_upper_95_sim=None,
        epsilon_stability=0.02,
    )
    res_partial = partial_drop.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_partial.valid is False
    assert res_partial.evidence_state == PromptEvidenceState.PREDICTED
    assert any(
        r.startswith("genuine_perturbation_drop:") for r in res_partial.mismatch_reasons
    )
    with pytest.raises(ValueError, match="genuine_perturbation_drop"):
        partial_drop.validate_request(
            env, has_confirmation_validation=True, strict=True
        )

    # 4. Branch-1 integrity issues (missing_cells / max_epsilon) cannot bypass genuine-drop rejection
    missing_with_drop = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        missing_cells_count=1,
        d_stability_estimate=0.04,
        d_stability_upper_95_sim=0.06,
        epsilon_stability=0.02,
    )
    res_miss_drop = missing_with_drop.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_miss_drop.valid is False
    assert res_miss_drop.evidence_state == PromptEvidenceState.PREDICTED
    assert any(
        r.startswith("genuine_perturbation_drop:")
        for r in res_miss_drop.mismatch_reasons
    )
    with pytest.raises(ValueError, match="genuine_perturbation_drop"):
        missing_with_drop.validate_request(
            env, has_confirmation_validation=True, strict=True
        )

    loose_drop_cert = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        n_items=40,
        reference_mean=0.90,
        d_stability_estimate=0.03,
        d_stability_upper_95_sim=0.04,
        epsilon_stability=0.05,
    )
    res_tight_drop = loose_drop_cert.validate_request(
        env, has_confirmation_validation=True, max_epsilon=0.02, strict=False
    )
    assert res_tight_drop.valid is False
    assert res_tight_drop.evidence_state == PromptEvidenceState.PREDICTED
    assert any(
        r.startswith("genuine_perturbation_drop:")
        for r in res_tight_drop.mismatch_reasons
    )
    with pytest.raises(ValueError, match="genuine_perturbation_drop"):
        loose_drop_cert.validate_request(
            env, has_confirmation_validation=True, max_epsilon=0.02, strict=True
        )

    # Monotonicity: tightening max_epsilon on an already-failing genuine drop stays PREDICTED
    loose_fail_drop = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        reference_mean=0.90,
        d_stability_estimate=0.06,
        d_stability_upper_95_sim=0.08,
        epsilon_stability=0.05,
    )
    res_mono = loose_fail_drop.validate_request(
        env, has_confirmation_validation=True, max_epsilon=0.02, strict=False
    )
    assert res_mono.valid is False
    assert res_mono.evidence_state == PromptEvidenceState.PREDICTED

    # Contrast: loose epsilon with d_est < max_epsilon preserves CONFIRMATION_VALIDATED fallback
    loose_ok_drop = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        n_items=40,
        reference_mean=0.90,
        d_stability_estimate=0.01,
        d_stability_upper_95_sim=0.03,
        epsilon_stability=0.05,
    )
    res_loose_ok = loose_ok_drop.validate_request(
        env, has_confirmation_validation=True, max_epsilon=0.02, strict=False
    )
    assert res_loose_ok.valid is False
    assert res_loose_ok.evidence_state == PromptEvidenceState.CONFIRMATION_VALIDATED
    assert not any(
        r.startswith("genuine_perturbation_drop:")
        for r in res_loose_ok.mismatch_reasons
    )

    # 5. Valid v2.1.0 fallback preserved when d_est < epsilon (precision-limited FAIL)
    cert_prec = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[1.0] * 40,
        perturbation_scores_by_env={
            "fmt_whitespace": [1.0] * 40,
            "word_paraphrase_1": [1.0] * 40,
        },
        epsilon_stability=0.02,
        n_bootstrap=200,
        seed=7,
        bounded_unit_interval=True,
    )
    assert cert_prec.status == "FAIL"
    assert cert_prec.d_stability_estimate == pytest.approx(0.0)
    res_prec_confirmed = cert_prec.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_prec_confirmed.valid is False
    assert res_prec_confirmed.can_display_passing_stability_badge is False
    assert (
        res_prec_confirmed.evidence_state == PromptEvidenceState.CONFIRMATION_VALIDATED
    )
    res_prec_unconfirmed = cert_prec.validate_request(
        env, has_confirmation_validation=False, strict=False
    )
    assert res_prec_unconfirmed.evidence_state == PromptEvidenceState.PREDICTED
    with pytest.raises(ValueError, match="certificate_status_not_pass"):
        cert_prec.validate_request(env, has_confirmation_validation=True, strict=True)

    # Negative drop (improvement under perturbation) with noisy U95 >= epsilon
    neg_drop_cert = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        reference_mean=0.85,
        d_stability_estimate=-0.01,
        d_stability_upper_95_sim=0.03,
        epsilon_stability=0.02,
    )
    res_neg = neg_drop_cert.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_neg.valid is False
    assert res_neg.evidence_state == PromptEvidenceState.CONFIRMATION_VALIDATED

    # 6. Absent / missing perturbation data preserves v2.1.0 behavior as designed
    absent_bounds_cert = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        d_stability_estimate=None,
        d_stability_upper_95_sim=None,
        epsilon_stability=0.02,
    )
    res_absent = absent_bounds_cert.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_absent.valid is False
    assert res_absent.evidence_state == PromptEvidenceState.CONFIRMATION_VALIDATED
    with pytest.raises(ValueError, match="certificate_status_not_pass"):
        absent_bounds_cert.validate_request(
            env, has_confirmation_validation=True, strict=True
        )

    missing_env_cert = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[0.95] * 30,
        perturbation_scores_by_env={"fmt_whitespace": [0.95] * 30},
        epsilon_stability=0.02,
        n_bootstrap=100,
    )
    assert missing_env_cert.missing_cells_count == 1
    assert missing_env_cert.drift_events == []
    res_missing_env = missing_env_cert.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_missing_env.valid is False
    assert res_missing_env.evidence_state == PromptEvidenceState.CONFIRMATION_VALIDATED
    with pytest.raises(ValueError, match="missing_cells"):
        missing_env_cert.validate_request(
            env, has_confirmation_validation=True, strict=True
        )

    insufficient_n_cert = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=[0.95] * 10,
        perturbation_scores_by_env={
            "fmt_whitespace": [0.95] * 10,
            "word_paraphrase_1": [0.95] * 10,
        },
        epsilon_stability=0.02,
        n_bootstrap=100,
    )
    res_insuff = insufficient_n_cert.validate_request(
        env, has_confirmation_validation=True, strict=False
    )
    assert res_insuff.valid is False
    assert res_insuff.evidence_state == PromptEvidenceState.PREDICTED
    with pytest.raises(ValueError, match="insufficient_paired_groups"):
        insufficient_n_cert.validate_request(
            env, has_confirmation_validation=True, strict=True
        )
