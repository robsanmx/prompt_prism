"""PEP 561 typing exports parity and static-analysis config verification tests."""

from __future__ import annotations

import ast
import importlib.util
import tomllib
from pathlib import Path

import prompt_prism
import prompt_prism.agent as agent_pkg

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_type_checking_names(module_path: Path) -> set[str]:
    """Return every symbol imported inside top-level ``if TYPE_CHECKING:`` blocks."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        names.add(alias.asname or alias.name)
                elif isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        names.add(alias.asname or alias.name)
    return names


def test_root_package_all_lazy_exports_and_type_checking_parity():
    init_path = REPO_ROOT / "prompt_prism" / "__init__.py"
    tc_names = _extract_type_checking_names(init_path)
    all_set = set(prompt_prism.__all__)
    lazy_set = set(prompt_prism._LAZY_EXPORTS.keys())

    # _DEPRECATED_EXPORTS has been retired
    assert not hasattr(prompt_prism, "_DEPRECATED_EXPORTS")

    # Every lazy export must appear in __all__ and in TYPE_CHECKING
    assert lazy_set.issubset(all_set), f"Missing from __all__: {lazy_set - all_set}"
    assert lazy_set.issubset(
        tc_names
    ), f"Missing from TYPE_CHECKING: {lazy_set - tc_names}"

    # Every public __all__ name except __version__ (imported directly) must appear in TYPE_CHECKING
    expected_tc = all_set - {"__version__"}
    assert expected_tc == tc_names, (
        f"TYPE_CHECKING mismatch: extra={tc_names - expected_tc}, "
        f"missing={expected_tc - tc_names}"
    )

    # Resolve all non-optional exports via getattr
    optional_guarded = set()
    if importlib.util.find_spec("matplotlib") is None:
        optional_guarded.update(
            {
                "plot_main_effects",
                "plot_pareto_effects",
                "generate_ascii_pareto",
            }
        )
    for name in sorted(all_set - optional_guarded):
        assert hasattr(prompt_prism, name), f"prompt_prism missing exported {name!r}"


def test_agent_package_all_lazy_exports_and_type_checking_parity():
    agent_init = REPO_ROOT / "prompt_prism" / "agent" / "__init__.py"
    tc_names = _extract_type_checking_names(agent_init)
    all_set = set(agent_pkg.__all__)
    lazy_set = set(agent_pkg._LAZY_EXPORTS.keys())

    assert lazy_set.issubset(
        all_set
    ), f"Missing from agent.__all__: {lazy_set - all_set}"
    assert (
        lazy_set == tc_names
    ), f"agent TYPE_CHECKING drift: extra={tc_names - lazy_set}, missing={lazy_set - tc_names}"

    # Verify key v2.3.0 / v3.0.0 public symbols are exported and resolvable
    import prompt_prism.core as core_pkg

    assert prompt_prism.ExitCode is core_pkg.ExitCode
    assert agent_pkg.ExitCode is core_pkg.ExitCode
    assert prompt_prism.PruningVerdict is core_pkg.PruningVerdict
    assert agent_pkg.FactorDecision is core_pkg.PruningVerdict
    assert prompt_prism.PRUNING_VERDICTS is core_pkg.PRUNING_VERDICTS
    assert prompt_prism.normalize_verdict is core_pkg.normalize_verdict

    expected_v230_symbols = {
        "SpendTracker",
        "make_default_payload_builder",
        "build_agent_coverage_map",
        "build_verdict_stability_envelope",
        "AgentAudit",
        "AgentPlanResult",
        "AgentScreenResult",
        "AgentVerifyResult",
        "import_otel_genai",
        "export_promptfoo",
        "RubricRuleSpec",
        "RubricRuleSet",
        "load_rubric_rules",
        "apply_rubric_rules",
    }
    assert expected_v230_symbols.issubset(all_set)
    for name in sorted(all_set):
        assert hasattr(agent_pkg, name), f"prompt_prism.agent missing {name!r}"
    assert set(dir(agent_pkg)) >= all_set


def test_mypy_and_bandit_configuration_present_in_pyproject():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    mypy_cfg = pyproject["tool"]["mypy"]
    assert mypy_cfg["python_version"] == "3.11"
    assert mypy_cfg["files"] == ["prompt_prism"]
    assert mypy_cfg["warn_unused_ignores"] is True
    assert mypy_cfg["warn_redundant_casts"] is True
    assert mypy_cfg["no_implicit_optional"] is True
    assert mypy_cfg["check_untyped_defs"] is True

    overrides = mypy_cfg["overrides"]
    strict_override = next(
        ov
        for ov in overrides
        if set(ov.get("module", [])) == {"prompt_prism.agent.*", "prompt_prism.core.*"}
    )
    assert strict_override["strict"] is True
    assert strict_override["disallow_untyped_defs"] is True

    bandit_cfg = pyproject["tool"]["bandit"]
    assert bandit_cfg["targets"] == ["prompt_prism"]


def test_subpackage_lazy_getattr_and_dir_contracts():
    import pytest

    import prompt_prism.analysis as analysis_pkg
    import prompt_prism.cli as cli_pkg
    import prompt_prism.evaluation as eval_pkg

    # Root __dir__, lazy agent attribute, and retired legacy exports raise AttributeError
    assert set(prompt_prism.__all__).issubset(set(dir(prompt_prism)))
    assert prompt_prism.agent is agent_pkg
    for retired in (
        "ANOVAEngine",
        "ANOVAResult",
        "ANOVARow",
        "EffectAnalyzer",
        "FactorEffect",
        "InteractionEffect",
        "OptimalPromptFinder",
        "OptimalPromptRecommendation",
        "ExperimentalTwoStageSelector",
        "build_selection_report_from_recommendation",
        "AnalysisReport",
        "PromptSelectionReport",
        "PROMOTED_TO_DEFAULT_PUBLIC_API",
        "REAL_V4_REGISTERED_VERDICT",
        "plot_interaction_effects",
    ):
        with pytest.raises(AttributeError):
            _ = getattr(prompt_prism, retired)
    with pytest.raises(AttributeError):
        _ = getattr(prompt_prism, "_definitely_missing_export_")
    with pytest.raises(AttributeError):
        _ = getattr(agent_pkg, "_definitely_missing_agent_export_")

    # Lazy subpackage __getattr__ / __dir__ parity
    assert analysis_pkg.run_calibrated_attribution_audit is not None
    assert analysis_pkg.evaluate_simultaneous_perturbation_certificate is not None
    assert "run_calibrated_attribution_audit" in dir(analysis_pkg)
    with pytest.raises(AttributeError):
        _ = getattr(analysis_pkg, "_missing_analysis_attr_")

    assert eval_pkg.DeepEvalMetric is not None
    assert eval_pkg.deepeval_metric is not None
    assert eval_pkg.JudgeCache is not None
    with pytest.raises(AttributeError):
        _ = getattr(eval_pkg, "_missing_eval_attr_")

    assert callable(cli_pkg.__getattr__("main"))
    with pytest.raises(AttributeError):
        _ = getattr(cli_pkg, "_missing_cli_attr_")
