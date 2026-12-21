"""
End-to-End Integration tests for PromptPrism Experiment workflow.
"""

import collections.abc
import subprocess
import sys
import warnings

import pytest

from prompt_prism.analysis.diagnostics import (
    CalibratedAttributionAudit,
    CalibratedFactorDiagnostic,
    NoiseFloorSummary,
)
from prompt_prism.core.factors import Factor
from prompt_prism.core.models import DesignMatrix, RunConfig
from prompt_prism.core.schema import CoverageSpec
from prompt_prism.design.generators import FractionalFactorialGenerator
from prompt_prism.evaluation.check_suite import CheckSuiteMetric
from prompt_prism.evaluation.judge_cache import JudgeCache
from prompt_prism.evaluation.metrics import ExactMatch, F1Score
from prompt_prism.experiment import Experiment
from prompt_prism.runner.client import MockLLM
from prompt_prism.template.composer import PromptComposer, PromptTemplate


@pytest.mark.legacy
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_full_experiment_e2e(tmp_path):
    # 1. Define Factors
    factors = [
        Factor.binary(
            "persona",
            level_0_content="",
            level_1_content="You are an expert catalog specialist.",
        ),
        Factor.binary(
            "few_shot", level_0_content="", level_1_content="Example: Brand=Nike"
        ),
        Factor.binary("cot", level_0_content="", level_1_content="Think step by step."),
        Factor.binary(
            "format_json", level_0_content="PlainText", level_1_content="StrictJSON"
        ),
        Factor.binary(
            "constraints",
            level_0_content="",
            level_1_content="Only extract existing values.",
        ),
    ]

    # 2. Test Dataset
    dataset = [
        {
            "id": 1,
            "title": "Nike Air Max 90 Red",
            "description": "Men sneakers size 42",
            "target": "Brand: Nike, Color: Red",
        },
        {
            "id": 2,
            "title": "Adidas Ultraboost 21",
            "description": "Running shoes black",
            "target": "Brand: Adidas, Color: Black",
        },
        {
            "id": 3,
            "title": "Puma Suede Classic",
            "description": "Retro sneakers blue",
            "target": "Brand: Puma, Color: Blue",
        },
    ]

    # 3. Create simulated response generator that responds better when persona and few_shot are present
    def mock_llm_fn(prompt: str, **kwargs):
        p_str = str(prompt)
        score = 0.3
        if "expert catalog specialist" in p_str:
            score += 0.35
        if "Example: Brand=Nike" in p_str:
            score += 0.30
        if "StrictJSON" in p_str:
            score += 0.10
        return "Brand: Nike, Color: Red" if score >= 0.80 else "Brand: Unknown"

    client = MockLLM(response_generator=lambda prompt, kwargs: mock_llm_fn(prompt))

    # 4. Instantiate Experiment
    exp = Experiment.from_factors(
        factors=factors,
        design="2(5-1)V",
        system_prompt="Extract attributes from product offers.",
        data_template="Offer: {{ title }}\nDescription: {{ description }}",
        metrics=[ExactMatch(), F1Score()],
        target_metric="exact_match",
        title="Sneakers Attribute Extraction PromptPrism",
    )

    # 5. Run Experiment
    results = exp.run(
        dataset=dataset,
        client=client,
        max_workers=2,
    )

    assert len(results.trials) == 16 * 3  # 16 runs * 3 items = 48 trials

    # 6. Analyze ANOVA
    report = exp.analyze()
    assert report.anova_result is not None
    assert report.anova_result.target_metric == "exact_match"

    # 7. Check Optimal Prompt Recommendation
    opt = report.optimal_recommendation
    assert opt is not None
    assert opt.optimal_factor_levels["A"] == 1  # Persona
    assert opt.optimal_factor_levels["B"] == 1  # Few shot

    # 8. Export Reports
    md_path = tmp_path / "report.md"
    html_path = tmp_path / "report.html"
    report.to_markdown(save_path=md_path)
    report.to_html(save_path=html_path)

    assert md_path.exists()
    assert html_path.exists()
    assert "# Sneakers Attribute Extraction PromptPrism" in md_path.read_text()

    # 9. Get Configured Optimal Template
    opt_template = exp.get_optimal_prompt_template()
    assert opt_template is not None
    composed = exp.composer.compose_text(
        run_config=exp.design.runs[0].model_copy(
            update={"factor_levels": opt.optimal_factor_levels}
        ),
        data={"title": "Test Shoe", "description": "Test Desc"},
    )
    assert "expert catalog specialist" in composed
    assert "Example: Brand=Nike" in composed


def _minimizable_experiment():
    """An experiment whose target metric improves when factor A is OFF."""
    from prompt_prism.core.factors import Factor
    from prompt_prism.evaluation.metrics import CustomMetric
    from prompt_prism.runner.client import CallableLLM

    factors = [Factor.binary("verbose", level_1_content="Be verbose.")]

    def client_fn(prompt, **kwargs):
        # Level 1 produces a longer answer; "length" is the metric we minimize.
        return "word " * (5 if "verbose" in str(prompt).lower() else 1)

    def length_metric(prediction, target=None, input_data=None):
        return float(len(str(prediction).split()))

    metric = CustomMetric(length_metric, name="length", higher_is_better=False)
    exp = Experiment.from_factors(
        factors=factors,
        system_prompt="Answer the question.",
        data_template="{{ text }}",
        metrics=[metric],
        target_metric="length",
    )
    dataset = [{"id": i, "text": f"q{i}", "target": "x"} for i in range(4)]
    exp.run(dataset=dataset, client=CallableLLM(client_fn))
    return exp


@pytest.mark.legacy
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_get_optimal_prompt_template_honors_explicit_direction():
    """R35: an explicit maximize must not be dropped because a report is cached."""
    exp = _minimizable_experiment()

    rep_min = exp.analyze()  # auto-detects minimize from higher_is_better=False
    assert rep_min.anova_result.metadata["maximize"] is False
    levels_min = dict(rep_min.optimal_recommendation.optimal_factor_levels)

    # Asking for the opposite direction must re-analyze, not reuse the cached report.
    exp.get_optimal_prompt_template(maximize=True)
    assert exp.last_report.anova_result.metadata["maximize"] is True
    levels_max = dict(exp.last_report.optimal_recommendation.optimal_factor_levels)

    assert (
        levels_min != levels_max
    ), "explicit maximize=True was silently ignored in favour of the cached report"


@pytest.mark.legacy
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_get_optimal_prompt_template_reuses_matching_report():
    """R35: no override, or an agreeing one, keeps today's caching behavior."""
    exp = _minimizable_experiment()
    rep = exp.analyze()
    exp.get_optimal_prompt_template()
    assert exp.last_report is rep

    exp.get_optimal_prompt_template(maximize=False)
    assert exp.last_report is rep


class _CustomFactorSequence(collections.abc.Sequence):
    def __init__(self, items):
        self._items = list(items)

    def __getitem__(self, index):
        return self._items[index]

    def __len__(self):
        return len(self._items)


def test_experiment_init_sequence_pb_fullfactorial_custom_ids_and_mismatch_guards():
    custom_factors = _CustomFactorSequence(
        [
            Factor.binary("persona", id="F_ROLE", level_1_content="Role expert."),
            Factor.binary("strict", id="F_STRICT", level_1_content="Strict JSON."),
            Factor.binary("cot", id="F_COT", level_1_content="Think step by step."),
            Factor.binary("concise", id="F_CONCISE", level_1_content="Be concise."),
        ]
    )
    tmpl = PromptTemplate.from_factors(custom_factors, data_template="Q: {{ q }}")

    # 1. Plackett-Burman string design ID preserves custom factor IDs
    exp_pb = Experiment(factors=custom_factors, template=tmpl, design="PB-8")
    assert exp_pb.design.plan_id == "PB-8"
    assert exp_pb.design.resolution == 3
    assert exp_pb.design.factor_ids == ["F_ROLE", "F_STRICT", "F_COT", "F_CONCISE"]

    # 2. FullFactorial string design ID preserves custom factor IDs
    exp_ff = Experiment(factors=custom_factors, template=tmpl, design="FullFactorial")
    assert exp_ff.design.plan_id == "FullFactorial-2^4"
    assert exp_ff.design.num_runs == 16
    assert exp_ff.design.factor_ids == ["F_ROLE", "F_STRICT", "F_COT", "F_CONCISE"]

    # 3. Fractional factorial plan ID remaps to custom factor IDs so Level 1 actually activates
    exp_frac = Experiment(factors=custom_factors, template=tmpl, design="2(4-1)IV")
    assert exp_frac.design.factor_ids == ["F_ROLE", "F_STRICT", "F_COT", "F_CONCISE"]
    rendered_prompts = [
        exp_frac.composer.compose_text(run_cfg, data={"q": "hello"})
        for run_cfg in exp_frac.design.runs
    ]
    assert any("Role expert." in p for p in rendered_prompts)
    assert any("Strict JSON." in p for p in rendered_prompts)

    # 4. Mismatched DesignMatrix factor IDs fail fast with ValueError
    wrong_id_design = FractionalFactorialGenerator.from_plan_id("2(4-1)IV")
    with pytest.raises(ValueError, match="Factor ID mismatch"):
        Experiment(factors=custom_factors, template=tmpl, design=wrong_id_design)

    # 5. Mismatched DesignMatrix factor count fails fast with ValueError
    wrong_count_design = DesignMatrix(
        plan_id="bad_count",
        factor_ids=["F_ROLE", "F_STRICT"],
        runs=[RunConfig(run_id=1, factor_levels={"F_ROLE": 0, "F_STRICT": 1})],
    )
    with pytest.raises(ValueError, match="Factor count mismatch"):
        Experiment(factors=custom_factors, template=tmpl, design=wrong_count_design)

    # 6. Malformed PB string raises ValueError
    with pytest.raises(ValueError, match="Invalid Plackett-Burman"):
        Experiment(factors=custom_factors, template=tmpl, design="PB-bad")


def _make_diag(fid: str, name: str, verdict: str, delta: float = 0.0):
    return CalibratedFactorDiagnostic(
        factor_id=fid,
        factor_name=name,
        mean_level_0=0.5,
        mean_level_1=0.5 + delta,
        effect_delta=delta,
        oriented_effect=delta,
        se_item_clustered=0.01,
        t_statistic=delta / 0.01,
        p_value_clustered=0.001 if abs(delta) > 0.05 else 0.9,
        q_value_bh=0.005 if abs(delta) > 0.05 else 0.9,
        ci95_low=delta - 0.02,
        ci95_high=delta + 0.02,
        tost_p_value=0.001 if verdict == "SAFE_TO_PRUNE" else 0.5,
        pruning_verdict=verdict,
    )


def test_build_prompt_template_non_mutation_verdicts_and_multi_turn_demos():
    factors = [
        Factor.binary("keep_rule", id="F1", level_1_content="Keep rule."),
        Factor.binary("keep_targeted", id="F2", level_1_content="Edge guardrail."),
        Factor.binary("harmful_rule", id="F3", level_1_content="Harmful clause."),
        Factor.binary("bloat_rule", id="F4", level_1_content="Dead bloat."),
        Factor.binary("conflict_rule", id="F5", level_1_content="Conflict clause."),
        Factor.binary("untested_rule", id="F6", level_1_content="Untested clause."),
        Factor.binary(
            "inconclusive_rule", id="F7", level_1_content="Inconclusive clause."
        ),
        Factor.demo(
            "kept_demo",
            user_content="Demo input?",
            assistant_content="Demo output!",
            id="F8",
            multi_turn=True,
        ),
        Factor.demo(
            "pruned_demo",
            user_content="Pruned input?",
            assistant_content="Pruned output!",
            id="F9",
            multi_turn=True,
        ),
    ]
    tmpl = PromptTemplate.structured_chat(
        factors,
        system_prompt="System header.",
        input_fields=["query"],
    )
    orig_snapshot = [sec.model_dump() for sec in tmpl.sections]

    exp = Experiment(factors=factors, template=tmpl, design="PB-12")
    audit = CalibratedAttributionAudit(
        target_metric="accuracy",
        n_items=50,
        n_runs=12,
        noise_floor=NoiseFloorSummary(
            n_items=50,
            rms_observed=0.1,
            rms_item_noise=0.02,
            rms_signal_corrected=0.098,
            noise_variance_share_pct=4.0,
            small_sample_warning=True,
        ),
        factors=[
            _make_diag("F1", "keep_rule", "KEEP", 0.2),
            _make_diag("F2", "keep_targeted", "KEEP_TARGETED", 0.01),
            _make_diag("F3", "harmful_rule", "REMOVE_HARMFUL", -0.2),
            _make_diag("F4", "bloat_rule", "SAFE_TO_PRUNE", 0.0),
            _make_diag("F5", "conflict_rule", "CONFLICT_REVIEW", -0.05),
            _make_diag("F6", "untested_rule", "UNTESTED", 0.0),
            _make_diag("F7", "inconclusive_rule", "INCONCLUSIVE_NEED_MORE_ITEMS", 0.0),
            _make_diag("F8", "kept_demo", "KEEP", 0.15),
            _make_diag("F9", "pruned_demo", "SAFE_TO_PRUNE", 0.0),
        ],
    )

    static_tmpl = exp.build_prompt_template(audit)

    # Original template must NEVER be mutated
    assert [sec.model_dump() for sec in exp.template.sections] == orig_snapshot
    # Every materialized section has factor_id cleared
    assert all(sec.factor_id is None for sec in static_tmpl.sections)

    # Compose with a fresh factor-less PromptComposer
    msgs = PromptComposer(static_tmpl).compose_messages(
        RunConfig(run_id=0), data={"query": "Live question"}
    )
    # System message has kept/conservative rules, excludes pruned harmful/bloat rules
    sys_msg = msgs[0]["content"]
    assert msgs[0]["role"] == "system"
    assert "System header." in sys_msg
    assert "Keep rule." in sys_msg
    assert "Edge guardrail." in sys_msg
    assert "Conflict clause." in sys_msg
    assert "Untested clause." in sys_msg
    assert "Inconclusive clause." in sys_msg
    assert "Harmful clause." not in sys_msg
    assert "Dead bloat." not in sys_msg

    # Multi-turn kept_demo expanded into native user/assistant chat turns; pruned_demo omitted
    assert msgs[1] == {"role": "user", "content": "Demo input?"}
    assert msgs[2] == {"role": "assistant", "content": "Demo output!"}
    assert msgs[3] == {"role": "user", "content": "<query>Live question</query>"}
    assert len(msgs) == 4

    # Aggressive pruning toggle: keep_inconclusive=False prunes UNTESTED & INCONCLUSIVE but keeps CONFLICT_REVIEW
    aggressive_tmpl = exp.build_prompt_template(
        audit, prune_harmful=True, prune_safe=True, keep_inconclusive=False
    )
    agg_sys = PromptComposer(aggressive_tmpl).compose_messages(
        RunConfig(run_id=0), data={"query": "Q"}
    )[0]["content"]
    assert "Conflict clause." in agg_sys
    assert "Untested clause." not in agg_sys
    assert "Inconclusive clause." not in agg_sys

    # Conservative toggles: prune_harmful=False, prune_safe=False retain those clauses
    keep_all_tmpl = exp.build_prompt_template(
        audit, prune_harmful=False, prune_safe=False, keep_inconclusive=True
    )
    all_msgs = PromptComposer(keep_all_tmpl).compose_messages(
        RunConfig(run_id=0), data={"query": "Q"}
    )
    assert "Harmful clause." in all_msgs[0]["content"]
    assert "Dead bloat." in all_msgs[0]["content"]
    assert any(m["content"] == "Pruned output!" for m in all_msgs)


@pytest.mark.legacy
def test_legacy_get_optimal_prompt_template_warns_non_mutation_and_demo_expansion():
    factors = [
        Factor.binary("persona", level_1_content="You are an expert."),
        Factor.demo(
            "demo_1",
            user_content="Example Q",
            assistant_content="Example A",
            multi_turn=True,
        ),
    ]
    tmpl = PromptTemplate.structured_chat(
        factors, system_prompt="Base.", input_fields=["q"]
    )
    orig_snapshot = [sec.model_dump() for sec in tmpl.sections]

    def client(messages):
        text = str(messages)
        if "You are an expert." in text and "Example A" in text:
            return "yes"
        return "no"

    exp = Experiment(
        factors=factors,
        template=tmpl,
        evaluator=[ExactMatch()],
        target_metric="exact_match",
    )
    dataset = [{"id": f"s{i}", "q": f"q{i}", "target": "yes"} for i in range(8)]
    exp.run(dataset=dataset, client=client, max_workers=1)

    with pytest.warns(DeprecationWarning) as caught:
        opt_tmpl = exp.get_optimal_prompt_template()
    assert any("get_optimal_prompt_template" in str(w.message) for w in caught)

    # Original template untouched; static template has factor_id=None and expanded multi-turn demo
    assert [sec.model_dump() for sec in exp.template.sections] == orig_snapshot
    assert all(sec.factor_id is None for sec in opt_tmpl.sections)
    msgs = PromptComposer(opt_tmpl).compose_messages(
        RunConfig(run_id=0), data={"q": "Real Q"}
    )
    assert {"role": "user", "content": "Example Q"} in msgs
    assert {"role": "assistant", "content": "Example A"} in msgs


def test_suggest_confirmation_design_from_audit_and_legacy_report_deterministic():
    factors = [
        Factor.binary("alpha", id="F1", level_1_content="A"),
        Factor.binary("beta", id="F2", level_1_content="B"),
        Factor.binary("gamma", id="F3", level_1_content="C"),
        Factor.binary("delta", id="F4", level_1_content="D"),
        Factor.binary("eps", id="F5", level_1_content="E"),
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="{{ q }}")
    exp = Experiment(factors=factors, template=tmpl, design="PB-8")

    audit = CalibratedAttributionAudit(
        target_metric="accuracy",
        n_items=40,
        n_runs=8,
        noise_floor=NoiseFloorSummary(
            n_items=40,
            rms_observed=0.1,
            rms_item_noise=0.02,
            rms_signal_corrected=0.098,
            noise_variance_share_pct=4.0,
            small_sample_warning=True,
        ),
        factors=[
            _make_diag("F5", "eps", "CONFLICT_REVIEW", 0.05),
            _make_diag("F3", "gamma", "KEEP_TARGETED", 0.02),
            _make_diag("F1", "alpha", "KEEP", 0.25),
            _make_diag("F2", "beta", "SAFE_TO_PRUNE", 0.0),
            _make_diag("F4", "delta", "REMOVE_HARMFUL", -0.18),
        ],
    )

    # Preserves deterministic self.factors order (F1, F3, F5), NOT audit/set order
    confirm_design = exp.suggest_confirmation_design(audit=audit, max_runs=16)
    assert confirm_design.factor_ids == ["F1", "F3", "F5"]
    assert confirm_design.resolution >= 5

    # Fallback when all factors are pruned -> falls back to all self.factors in order
    all_pruned = audit.model_copy(
        update={
            "factors": [
                _make_diag(f.id, f.name, "SAFE_TO_PRUNE", 0.0) for f in exp.factors
            ]
        }
    )
    fallback_design = exp.suggest_confirmation_design(audit=all_pruned, max_runs=16)
    assert fallback_design.factor_ids == ["F1", "F2", "F3", "F4", "F5"]
    assert fallback_design.resolution >= 5


@pytest.mark.legacy
def test_suggest_confirmation_design_from_legacy_report_deterministic():
    factors = [
        Factor.binary("alpha", id="F1", level_1_content="A"),
        Factor.binary("beta", id="F2", level_1_content="B"),
        Factor.binary("gamma", id="F3", level_1_content="C"),
        Factor.binary("delta", id="F4", level_1_content="D"),
        Factor.binary("eps", id="F5", level_1_content="E"),
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="{{ q }}")
    exp = Experiment(factors=factors, template=tmpl, design="PB-8")

    # Backward compatibility with legacy AnalysisReport (positional & keyword)
    def mock_llm(prompt: str) -> str:
        return "ok" if "A" in prompt else "bad"

    exp.run(
        dataset=[{"id": i, "q": f"q{i}", "target": "ok"} for i in range(6)],
        client=mock_llm,
        max_workers=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        rep = exp.analyze()
        design_pos = exp.suggest_confirmation_design(rep, max_runs=16)
        design_kw = exp.suggest_confirmation_design(report=rep, max_runs=16)
    assert design_pos.factor_ids == design_kw.factor_ids
    assert design_pos.factor_ids == [
        f.id for f in exp.factors if f.id in set(design_pos.factor_ids)
    ]


def test_diagnose_factor_names_demo_tokens_latency_res3_and_coverage_spec():
    factors = [
        Factor.binary("persona", level_1_content="You are an expert."),
        Factor.demo(
            "tiny_demo",
            user_content="Hi",
            assistant_content="Yo",
            multi_turn=True,
        ),
        Factor.binary("extra_rule", level_1_content="Be brief."),
    ]
    tmpl = PromptTemplate.structured_chat(
        factors, system_prompt="Task.", input_fields=["q"]
    )
    exp = Experiment(
        factors=factors,
        template=tmpl,
        design="2(3-1)III",
        evaluator=[ExactMatch()],
        target_metric="exact_match",
    )

    def client(messages):
        text = str(messages)
        return "ok" if "You are an expert." in text else "no"

    dataset = [{"id": f"s{i}", "q": f"q{i}", "target": "ok"} for i in range(10)]
    exp.run(dataset=dataset, client=client, max_workers=1)

    cov_spec = CoverageSpec(
        coverage_map={"persona": [f"s{i}" for i in range(10)]},
        source="human",
    )
    audit = exp.diagnose(
        coverage_spec=cov_spec,
        min_targeted_items=5,
        n_sign_flip=50,
    )
    by_id = {f.factor_id: f for f in audit.factors}

    # 1. Human-readable factor_name populated and rendered in Markdown
    assert by_id["A"].factor_name == "persona"
    assert by_id["B"].factor_name == "tiny_demo"
    md = audit.to_markdown()
    assert "**persona**" in md
    assert "**tiny_demo**" in md

    # 2. Multi-turn demo auto token cost counts message content ("Hi" + "Yo" = 4 chars -> 1 token)
    assert by_id["B"].token_cost == 1

    # 3. Resolution III confounding warning appended to audit.warnings
    assert any("Resolution 3" in w and "confounded" in w for w in audit.warnings)

    # 4. target_metric="latency_ms" defaults to maximize=False in diagnose()
    lat_audit = exp.diagnose(target_metric="latency_ms", n_sign_flip=0)
    assert lat_audit.maximize is False


@pytest.mark.legacy
def test_legacy_analyze_latency_defaults_to_minimize():
    factors = [
        Factor.binary("persona", level_1_content="You are an expert."),
        Factor.binary("extra_rule", level_1_content="Be brief."),
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="{{ q }}")
    exp = Experiment(
        factors=factors,
        template=tmpl,
        evaluator=[ExactMatch()],
        target_metric="exact_match",
    )
    dataset = [{"id": f"s{i}", "q": f"q{i}", "target": "ok"} for i in range(6)]
    exp.run(
        dataset=dataset,
        client=lambda p: "ok" if "You are an expert." in str(p) else "no",
        max_workers=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        lat_rep = exp.analyze(target_metric="latency_ms")
    assert lat_rep.anova_result.metadata["maximize"] is False


def test_experiment_run_judge_warning_arithmetic_and_cache_suppression(tmp_path):
    factors = [
        Factor.binary("a", level_1_content="A"),
        Factor.binary("b", level_1_content="B"),
    ]
    dataset = [
        {
            "id": "m0",
            "q": "q0",
            "checks": [
                {"kind": "llm_judge", "value": "rubric 1"},
                {"kind": "llm_judge", "value": "rubric 2"},
            ],
        },
        {
            "id": "m1",
            "q": "q1",
            "checks": [{"kind": "contains", "value": "ok"}],
        },
    ]

    # Uncached judge: 4 runs x 2 judge checks/run = 8 calls, naming JudgeCache
    uncached_metric = CheckSuiteMetric(
        judge_client=MockLLM(default_response='{"score": 1.0}')
    )
    exp_uncached = Experiment.from_factors(
        factors=factors,
        data_template="{{ q }}",
        metrics=[uncached_metric],
        target_metric="check_suite",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exp_uncached.run(
            dataset=dataset, client=MockLLM(default_response="ok"), max_workers=1
        )
    judge_warns = [
        str(w.message) for w in caught if "Estimated judge calls" in str(w.message)
    ]
    assert len(judge_warns) == 1
    assert "8 (4 runs x 2 judge check(s)/run)" in judge_warns[0]
    assert "JudgeCache" in judge_warns[0]

    # Cached judge: warning suppressed when JudgeCache is configured
    cache = JudgeCache(db_path=str(tmp_path / "judge.sqlite"))
    try:
        cached_metric = CheckSuiteMetric(
            judge_client=MockLLM(default_response='{"score": 1.0}'),
            judge_cache=cache,
        )
        exp_cached = Experiment.from_factors(
            factors=factors,
            data_template="{{ q }}",
            metrics=[cached_metric],
            target_metric="check_suite",
        )
        with warnings.catch_warnings(record=True) as caught_cached:
            warnings.simplefilter("always")
            exp_cached.run(
                dataset=dataset, client=MockLLM(default_response="ok"), max_workers=1
            )
        assert not any("Estimated judge calls" in str(w.message) for w in caught_cached)
    finally:
        cache.close()


def test_root_package_lazy_import_purity_and_trimmed_all():
    script = (
        "import sys, warnings, prompt_prism\n"
        "forbidden = [\n"
        "    'statsmodels', 'matplotlib', 'pandas', 'numpy', 'scipy',\n"
        "    'prompt_prism.visualization.plots', 'prompt_prism.reporting.reporter',\n"
        "    'prompt_prism.analysis.anova', 'prompt_prism.evaluation.deepeval_metrics',\n"
        "    'prompt_prism.evaluation.judge_cache',\n"
        "]\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly loaded: {loaded}'\n"
        "assert 'PROMOTED_TO_DEFAULT_PUBLIC_API' not in prompt_prism.__all__\n"
        "assert 'REAL_V4_REGISTERED_VERDICT' not in prompt_prism.__all__\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    assert prompt_prism.PROMOTED_TO_DEFAULT_PUBLIC_API is False\n"
        "    assert prompt_prism.REAL_V4_REGISTERED_VERDICT == 'FAIL_BOTH'\n"
        "    assert len([x for x in w if issubclass(x.category, DeprecationWarning)]) == 2\n"
        "assert 'statsmodels' not in sys.modules and 'matplotlib' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_diagnose_return_annotation_require_tag_agreement_and_zero_legacy_imports():
    from prompt_prism.evaluation.checks import CheckSpec
    from prompt_prism.testgen.models import TestCase, TestSet

    assert (
        Experiment.diagnose.__annotations__.get("return")
        == "CalibratedAttributionAudit"
    )

    factors = [
        Factor.binary("rule_a", level_1_content="Rule A."),
        Factor.binary("rule_b", level_1_content="Rule B."),
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="{{ text }}")

    cases = [
        TestCase(
            inputs={"text": f"base {i}"},
            target="ok",
            checks=[CheckSpec(kind="exact", value="ok")],
            kind="baseline",
            split="discovery",
        )
        for i in range(10)
    ] + [
        TestCase(
            inputs={"text": f"edge {i}"},
            target="special",
            checks=[CheckSpec(kind="exact", value="special")],
            kind="targeted",
            intended_factor="rule_b",
            tagger_factors=[],
            tagger_agrees=False,
            split="discovery",
        )
        for i in range(10)
    ]
    ts = TestSet.create(cases, factors=factors, template=tmpl, freeze=True)

    def sut(prompt):
        p = str(prompt)
        if "edge " in p:
            return "special" if "Rule B." in p else "wrong"
        return "ok"

    exp = Experiment(
        factors=factors,
        template=tmpl,
        evaluator=[CheckSuiteMetric()],
        target_metric="check_suite",
    )
    exp.run(ts, client=sut, max_workers=1)

    # With require_tag_agreement=True (default), disagreed cases are excluded -> B is UNTESTED
    audit_strict = exp.diagnose(
        min_targeted_items=5,
        require_tag_agreement=True,
        n_sign_flip=0,
    )
    by_strict = {f.factor_id: f for f in audit_strict.factors}
    assert by_strict["B"].n_targeted == 0
    assert by_strict["B"].pruning_verdict == "UNTESTED"

    # With require_tag_agreement=False, disagreed cases are included -> B has 10 targeted items
    audit_relaxed = exp.diagnose(
        min_targeted_items=5,
        require_tag_agreement=False,
        n_sign_flip=0,
    )
    by_relaxed = {f.factor_id: f for f in audit_relaxed.factors}
    assert by_relaxed["B"].n_targeted == 10
    assert by_relaxed["B"].pruning_verdict == "KEEP_TARGETED"

    # Subprocess check: full Experiment -> run -> diagnose -> build_prompt_template never loads statsmodels or matplotlib
    script = (
        "import sys\n"
        "from prompt_prism import ExactMatch, Experiment, Factor\n"
        "factors = [Factor.binary('persona', level_1_content='Expert.'), Factor.binary('bloat', level_1_content='Filler.')]\n"
        "exp = Experiment.from_factors(factors=factors, data_template='{{ q }}', metrics=[ExactMatch()], target_metric='exact_match')\n"
        "ds = [{'id': i, 'q': f'q{i}', 'target': 'ok'} for i in range(25)]\n"
        "exp.run(ds, client=lambda p: 'ok' if 'Expert.' in str(p) else 'no', max_workers=1)\n"
        "audit = exp.diagnose(equivalence_margin=0.15, n_sign_flip=0)\n"
        "tmpl = exp.build_prompt_template(audit)\n"
        "assert all(s.factor_id is None for s in tmpl.sections)\n"
        "for mod in ('statsmodels', 'matplotlib', 'prompt_prism.analysis.anova', 'prompt_prism.reporting.reporter', 'prompt_prism.visualization.plots'):\n"
        "    assert mod not in sys.modules, f'Unexpectedly loaded {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_experiment_run_cache_db_closes_sqlite_on_normal_exit_and_exception(
    tmp_path, monkeypatch
):
    """Experiment.run(cache_db=...) manages ResponseCache via ExitStack and always calls close()."""
    from prompt_prism.runner.cache import ResponseCache

    created_caches = []
    orig_init = ResponseCache.__init__
    orig_close = ResponseCache.close
    close_calls = []

    def _spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created_caches.append(self)

    def _spy_close(self):
        close_calls.append(self)
        return orig_close(self)

    monkeypatch.setattr(ResponseCache, "__init__", _spy_init)
    monkeypatch.setattr(ResponseCache, "close", _spy_close)

    factors = [Factor.binary("rule", level_1_content="Be brief.")]
    exp = Experiment.from_factors(
        factors=factors,
        data_template="{{ q }}",
        metrics=[ExactMatch()],
        target_metric="exact_match",
    )
    ds = [{"id": "s1", "q": "hello", "target": "ok"}]
    db_file = tmp_path / "exp_cache.sqlite"

    # 1. Normal completion path closes cache cleanly
    exp.run(ds, client=lambda _p: "ok", max_workers=1, cache_db=str(db_file))
    assert len(created_caches) == 1
    assert len(close_calls) == 1
    assert created_caches[0]._store is not None
    assert created_caches[0]._store._conn is None

    # 2. Exception path inside runner.run still closes cache cleanly (fresh uncached db)
    db_file_err = tmp_path / "exp_cache_err.sqlite"

    def _boom(_p):
        raise PermissionError("fatal auth failure")

    with pytest.raises(PermissionError, match="fatal auth failure"):
        exp.run(ds, client=_boom, max_workers=1, cache_db=str(db_file_err))
    assert len(created_caches) == 2
    assert len(close_calls) == 2
    assert created_caches[1]._store is not None
    assert created_caches[1]._store._conn is None


def test_materialize_static_template_ast_guard_preserves_dynamic_control_flow():
    """_materialize_static_template inspects Jinja AST and preserves {% if var %} / {% for x in xs %}
    with a UserWarning instead of corrupting control flow with '{{ var }}' truthy string literals.
    """
    factors = [Factor.binary("tone", level_0_content="", level_1_content="Be polite.")]

    # 1. Dynamic {% if flag %} on runtime data variable -> warns & preserves unmutated master_template
    master_if = (
        "{{ tone }} {% if show_hint %}HINT{% else %}NO_HINT{% endif %} Q: {{ query }}"
    )
    tmpl_if = PromptTemplate(master_template=master_if)
    exp_if = Experiment(factors=factors, template=tmpl_if)
    with pytest.warns(UserWarning, match="control flow"):
        mat_if = exp_if._materialize_static_template({"A": 1})
    assert mat_if.master_template == master_if
    # Verify runtime evaluation still honors flag=False (would have returned HINT if folded to "{{ show_hint }}")
    rendered_false = PromptComposer(mat_if, factors).compose_text(
        RunConfig(run_id=0, factor_levels={"A": 1}),
        data={"show_hint": False, "query": "hi"},
    )
    assert "NO_HINT" in rendered_false
    assert "HINT" not in rendered_false.replace("NO_HINT", "")

    # 2. Dynamic {% for item in items %} -> warns & preserves unmutated master_template
    master_for = "{{ tone }} {% for item in items %}[{{ item }}]{% endfor %}"
    tmpl_for = PromptTemplate(master_template=master_for)
    exp_for = Experiment(factors=factors, template=tmpl_for)
    with pytest.warns(UserWarning, match="control flow"):
        mat_for = exp_for._materialize_static_template({"A": 1})
    assert mat_for.master_template == master_for

    # 3. Static {% if tone %} referencing ONLY factor variable folds cleanly with zero warning
    master_factor_only = "{% if tone %}POLITE{% else %}PLAIN{% endif %}: {{ query }}"
    tmpl_ok = PromptTemplate(master_template=master_factor_only)
    exp_ok = Experiment(factors=factors, template=tmpl_ok)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mat_ok = exp_ok._materialize_static_template({"A": 1})
    assert not caught
    assert mat_ok.master_template == "POLITE: {{ query }}"
