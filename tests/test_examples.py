"""
End-to-end verification tests for all PromptPrism example scripts.

Verifies that all 5 examples compile, execute cleanly offline with zero
RuntimeWarnings, produce genuine non-zero factor variance and item-specific
responses, render real interpolated context, handle missing optional extras
gracefully, and leave zero artifacts (PNGs / SQLite DBs) in CWD.
"""

from __future__ import annotations

import importlib.util
import py_compile
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import pytest

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def _strip_provider_keys(monkeypatch) -> None:
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def _flatten_prompt(prompt: Union[str, Sequence[Dict[str, Any]]]) -> str:
    if isinstance(prompt, str):
        return prompt
    return "\n".join(str(m.get("content", "")) for m in prompt)


def _run_without_runtime_warnings(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        result = fn(*args, **kwargs)
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, "Unexpected RuntimeWarning(s): " + "; ".join(
        str(w.message) for w in runtime_warnings
    )
    return result


def test_examples_py_compile():
    examples_dir = Path(__file__).parent.parent / "examples"
    py_files = sorted(examples_dir.glob("*.py"))
    names = {p.name for p in py_files}
    assert {
        "v2_1_clause_attribution_and_pruning.py",
        "rag_prompt_optimization.py",
        "deepeval_golden_dataset_optimization.py",
        "prompt_optimization_tutorial.py",
        "napkin_math_demo.py",
    }.issubset(names)

    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)


@pytest.mark.viz
def test_v2_1_clause_attribution_and_pruning_runs(tmp_path, monkeypatch):
    _strip_provider_keys(monkeypatch)
    repo_root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)

    from examples import v2_1_clause_attribution_and_pruning

    out = _run_without_runtime_warnings(v2_1_clause_attribution_and_pruning.main)
    audit = out["audit"]
    exp = out["experiment"]
    pruned_template = out["pruned_template"]
    cert = out["certificate"]
    val_ok = out["validation_ok"]
    val_drifted = out["validation_drifted"]

    assert audit.n_items >= 24
    verdicts = {f.factor_name: f.pruning_verdict for f in audit.factors}
    assert all(f.factor_name for f in audit.factors)
    assert verdicts["schema_contract"] == "KEEP"
    assert verdicts["demo_1"] == "KEEP"
    assert verdicts["strict_refusal_boilerplate"] == "REMOVE_HARMFUL"
    assert verdicts["pii_redaction_guardrail"] == "KEEP_TARGETED"
    assert verdicts["courtesy_preamble"] == "SAFE_TO_PRUNE"
    assert (audit.estimated_prunable_tokens or 0) > 0

    pii_diag = next(
        f for f in audit.factors if f.factor_name == "pii_redaction_guardrail"
    )
    assert (pii_diag.n_targeted or 0) >= 20
    assert (pii_diag.delta_targeted or 0.0) > 0.3

    # Non-mutation of original experiment template and proper static materialization
    assert exp.template.template_sha256() == out["original_template_sha"]
    assert all(sec.factor_id is None for sec in pruned_template.sections)
    pruned_text = "\n".join(sec.content for sec in pruned_template.sections)
    assert "Output Contract:" in pruned_text
    assert "Privacy Guardrail:" in pruned_text
    assert "Caution Policy:" not in pruned_text
    assert "Service Ethos Preamble:" not in pruned_text
    assert any(sec.role == "assistant" for sec in pruned_template.sections)

    # Stability certificate passes on matching envelope and fails closed on prompt drift
    assert cert.status == "PASS"
    assert cert.envelope.prompt_sha256 == pruned_template.template_sha256()
    assert val_ok.valid is True
    assert val_ok.evidence_state == "stability-certified"
    assert val_ok.can_display_passing_stability_badge is True
    assert val_drifted.valid is False
    assert "prompt_sha256_mismatch" in val_drifted.mismatch_reasons

    # Zero artifacts written into CWD
    assert list(tmp_path.iterdir()) == []


@pytest.mark.legacy
def test_rag_prompt_optimization_runs(tmp_path, monkeypatch):
    _strip_provider_keys(monkeypatch)
    repo_root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)

    from examples import rag_prompt_optimization

    out = _run_without_runtime_warnings(rag_prompt_optimization.main)
    audit = out["audit"]
    results = out["results"]

    assert audit.n_items >= 16
    assert any(
        abs(f.effect_delta) > 0.05 and f.se_item_clustered > 0.0 for f in audit.factors
    )
    verdicts = {f.factor_name: f.pruning_verdict for f in audit.factors}
    assert verdicts["citation_rule"] == "KEEP"
    assert verdicts["xml_framing"] == "KEEP"
    assert verdicts["reasoning_cot"] == "REMOVE_HARMFUL"

    # Every rendered prompt must contain actual retrieved document text (zero literal placeholders)
    assert len(results.trials) > 0
    for trial in results.trials:
        rendered = _flatten_prompt(trial.prompt)
        assert "{context}" not in rendered
        assert "{{ context }}" not in rendered
        assert "{question}" not in rendered
        assert "{{ question }}" not in rendered
        assert "Doc 1:" in rendered

    # Zero artifacts written into CWD
    assert list(tmp_path.iterdir()) == []


@pytest.mark.deepeval
def test_deepeval_golden_dataset_optimization_runs(tmp_path, monkeypatch):
    _strip_provider_keys(monkeypatch)
    repo_root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)

    from examples import deepeval_golden_dataset_optimization

    out = _run_without_runtime_warnings(deepeval_golden_dataset_optimization.main)
    audit = out["audit"]
    df = out["results"].to_dataframe()

    assert audit.n_items >= 16
    assert df["factual_accuracy_geval"].nunique() > 1
    assert any(
        abs(f.effect_delta) > 0.10 and f.se_item_clustered > 0.0 for f in audit.factors
    )
    verdicts = {f.factor_name: f.pruning_verdict for f in audit.factors}
    assert verdicts["expert_persona"] == "KEEP"
    assert verdicts["hallucination_guardrail"] == "KEEP"
    assert verdicts["reasoning_cot"] == "REMOVE_HARMFUL"
    assert verdicts["conciseness_constraint"] == "SAFE_TO_PRUNE"

    # Zero SQLite DBs or PNGs written into CWD
    assert list(tmp_path.iterdir()) == []


@pytest.mark.deepeval
def test_deepeval_golden_dataset_optimization_without_deepeval(tmp_path, monkeypatch):
    _strip_provider_keys(monkeypatch)
    repo_root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)

    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, package=None):
        if name == "deepeval" or name.startswith("deepeval."):
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    monkeypatch.setitem(sys.modules, "deepeval", None)
    for mod_name in list(sys.modules):
        if mod_name.startswith("deepeval."):
            monkeypatch.setitem(sys.modules, mod_name, None)

    from examples import deepeval_golden_dataset_optimization

    out = _run_without_runtime_warnings(deepeval_golden_dataset_optimization.main)
    audit = out["audit"]
    df = out["results"].to_dataframe()

    assert out["deepeval_installed"] is False
    assert audit.n_items >= 16
    assert df["factual_accuracy_geval"].nunique() > 1
    assert any(
        abs(f.effect_delta) > 0.10 and f.se_item_clustered > 0.0 for f in audit.factors
    )
    verdicts = {f.factor_name: f.pruning_verdict for f in audit.factors}
    assert verdicts["expert_persona"] == "KEEP"
    assert verdicts["reasoning_cot"] == "REMOVE_HARMFUL"

    # Zero artifacts written into CWD
    assert list(tmp_path.iterdir()) == []


@pytest.mark.deepeval
def test_deepeval_live_geval_metric_builder_valid_args(monkeypatch):
    repo_root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(repo_root))

    from examples import deepeval_golden_dataset_optimization

    metrics: List[Any] = (
        deepeval_golden_dataset_optimization.build_live_deepeval_metrics(
            judge_cache=None
        )
    )
    assert len(metrics) == 2
    geval_metric = metrics[0]
    assert geval_metric.name == "factual_accuracy_geval"
    assert geval_metric.config_metadata.get("criteria") is None
    assert geval_metric.config_metadata.get("evaluation_steps")
    assert "EXPECTED_OUTPUT" in geval_metric.config_metadata.get(
        "evaluation_params", []
    )


@pytest.mark.viz
@pytest.mark.legacy
def test_prompt_optimization_tutorial_runs(tmp_path, monkeypatch):
    _strip_provider_keys(monkeypatch)
    repo_root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)

    from examples import prompt_optimization_tutorial

    out = _run_without_runtime_warnings(prompt_optimization_tutorial.main)
    audit = out["audit"]
    results = out["results"]

    assert audit.n_items >= 16
    assert any(
        abs(f.effect_delta) > 0.08 and f.se_item_clustered > 0.0 for f in audit.factors
    )
    verdicts = {f.factor_name: f.pruning_verdict for f in audit.factors}
    assert verdicts["strict_json_format"] == "KEEP"
    assert verdicts["few_shot_examples"] == "KEEP"
    assert verdicts["negative_constraints"] == "KEEP"
    assert verdicts["chain_of_thought"] == "REMOVE_HARMFUL"
    assert verdicts["persona"] == "SAFE_TO_PRUNE"

    # Verify realistic per-item responses (never hardcoded Lenovo JSON for sneakers or TVs)
    nike_trials = [t for t in results.trials if t.sample_id == 2]
    tv_trials = [t for t in results.trials if t.sample_id == 3]
    assert len(nike_trials) > 0 and len(tv_trials) > 0
    for t in nike_trials:
        resp = str(t.raw_response)
        assert "Nike" in resp
        assert "Lenovo" not in resp
    for t in tv_trials:
        resp = str(t.raw_response)
        assert "Samsung" in resp
        assert "Lenovo" not in resp

    # Zero PNG artifacts left in CWD
    assert list(tmp_path.glob("*.png")) == []
    assert list(tmp_path.iterdir()) == []

    # Explicit output_dir writes plots only to that directory, keeping CWD clean
    explicit_out = tmp_path / "plots_out"
    _run_without_runtime_warnings(
        prompt_optimization_tutorial.main, output_dir=str(explicit_out)
    )
    assert list(tmp_path.glob("*.png")) == []
    if HAS_MATPLOTLIB:
        assert (explicit_out / "main_effects_plot.png").is_file()
        assert (explicit_out / "pareto_effects_plot.png").is_file()


@pytest.mark.legacy
def test_napkin_math_demo_runs(tmp_path, monkeypatch, capsys):
    _strip_provider_keys(monkeypatch)
    repo_root = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)

    from examples import napkin_math_demo

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        napkin_math_demo.main()

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, "Unexpected RuntimeWarning(s): " + "; ".join(
        str(w.message) for w in runtime_warnings
    )
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any("ANOVAEngine" in str(w.message) for w in dep_warnings)

    stdout = capsys.readouterr().out
    assert "Napkin Math Demo" in stdout
    assert "WITH RCBD blocking on sample_id" in stdout
    assert "WITHOUT blocking" in stdout
    assert "Napkin arithmetic: marginal contrasts" in stdout

    # Zero artifacts written into CWD
    assert list(tmp_path.iterdir()) == []
