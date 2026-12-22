"""PEP 561 typing exports parity and static-analysis config verification tests."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import prompt_prism
import prompt_prism.agent as agent_pkg

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = Path(prompt_prism.__file__).resolve().parent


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
        "BusinessImpactReport",
        "ClauseBusinessImpact",
        "CostProjection",
        "RiskProtectionSummary",
        "PortfolioBusinessImpact",
        "analyze_business_impact",
        "analyze_business_portfolio",
        "render_business_markdown",
        "render_business_text",
    }
    assert expected_v230_symbols.issubset(all_set)
    for biz_sym in (
        "BusinessImpactReport",
        "ClauseBusinessImpact",
        "CostProjection",
        "RiskProtectionSummary",
        "PortfolioBusinessImpact",
        "analyze_business_impact",
        "analyze_business_portfolio",
        "render_business_markdown",
        "render_business_text",
    ):
        assert getattr(prompt_prism, biz_sym) is getattr(agent_pkg, biz_sym)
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
    assert mypy_cfg["strict"] is True
    assert mypy_cfg["disallow_untyped_defs"] is True
    assert mypy_cfg["warn_return_any"] is True
    assert mypy_cfg["warn_unused_ignores"] is True
    assert mypy_cfg["warn_redundant_casts"] is True
    assert mypy_cfg["no_implicit_optional"] is True
    assert "overrides" not in mypy_cfg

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


def _is_not_type_checking_guard(node: ast.AST) -> bool:
    """Return True if ``node`` is ``if not TYPE_CHECKING:``."""
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Name)
        and node.test.operand.id == "TYPE_CHECKING"
    )


def _extract_static_bound_names(module_path: Path) -> set[str]:
    """Return names bound at module top level or inside ``if TYPE_CHECKING:``."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    names: set[str] = set()

    def _collect(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    names.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    names.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                names.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                names.add(stmt.target.id)

    _collect(tree.body)
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            _collect(node.body)
    return names


def test_pep562_getattr_is_guarded_by_not_type_checking_and_exports_typed():
    """Every module-level PEP 562 ``__getattr__`` must sit inside ``if not TYPE_CHECKING:``.

    An unguarded ``def __getattr__(name: str) -> Any:`` causes ``mypy --strict``
    to treat arbitrary missing or retired imports (e.g. ``ANOVAEngine``) as ``Any``.
    """
    unguarded: list[tuple[str, int]] = []
    guarded_modules: list[str] = []

    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        rel = py_file.relative_to(PKG_ROOT.parent).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == "__getattr__":
                    unguarded.append((rel, node.lineno))
            elif _is_not_type_checking_guard(node):
                if any(
                    isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__"
                    for stmt in node.body
                ):
                    guarded_modules.append(rel)
            elif isinstance(node, ast.If):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.FunctionDef) and sub.name == "__getattr__":
                        unguarded.append((rel, sub.lineno))

    assert not unguarded, (
        "Found unguarded PEP 562 module __getattr__ outside `if not TYPE_CHECKING:` "
        f"(would silently bypass downstream mypy --strict): {unguarded}"
    )

    expected_lazy_inits = {
        "prompt_prism/__init__.py",
        "prompt_prism/agent/__init__.py",
        "prompt_prism/analysis/__init__.py",
        "prompt_prism/cli/__init__.py",
        "prompt_prism/evaluation/__init__.py",
    }
    assert expected_lazy_inits.issubset(set(guarded_modules))

    import prompt_prism.analysis as analysis_pkg
    import prompt_prism.cli as cli_pkg
    import prompt_prism.evaluation as eval_pkg

    for pkg, rel_path in (
        (prompt_prism, "prompt_prism/__init__.py"),
        (agent_pkg, "prompt_prism/agent/__init__.py"),
        (analysis_pkg, "prompt_prism/analysis/__init__.py"),
        (cli_pkg, "prompt_prism/cli/__init__.py"),
        (eval_pkg, "prompt_prism/evaluation/__init__.py"),
    ):
        bound = _extract_static_bound_names(PKG_ROOT.parent / rel_path)
        missing = set(pkg.__all__) - bound
        assert not missing, (
            f"{rel_path} exports symbols in __all__ missing from static/TYPE_CHECKING "
            f"imports: {sorted(missing)}"
        )


def test_consumer_mypy_strict_accepts_public_exports_and_rejects_retired_symbols(
    tmp_path: Path,
):
    """Downstream ``mypy --strict`` must accept every public export and reject missing/retired ones."""
    if importlib.util.find_spec("mypy") is None:
        pytest.skip("mypy is not installed in this environment")

    import prompt_prism.analysis as analysis_pkg
    import prompt_prism.cli as cli_pkg
    import prompt_prism.evaluation as eval_pkg

    consumer_ini = tmp_path / "consumer_mypy.ini"
    consumer_ini.write_text("[mypy]\n", encoding="utf-8")
    cache_dir = tmp_path / ".mypy_cache"
    env = {**os.environ, "MYPYPATH": str(PKG_ROOT.parent)}

    def _run_mypy(target: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--strict",
                "--ignore-missing-imports",
                "--config-file",
                str(consumer_ini),
                "--cache-dir",
                str(cache_dir),
                str(target),
            ],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    pos_lines = ["from __future__ import annotations", ""]
    for mod_name, all_names in (
        ("prompt_prism", list(prompt_prism.__all__)),
        ("prompt_prism.agent", list(agent_pkg.__all__)),
        ("prompt_prism.analysis", list(analysis_pkg.__all__)),
        ("prompt_prism.cli", list(cli_pkg.__all__)),
        ("prompt_prism.evaluation", list(eval_pkg.__all__)),
    ):
        imports = ", ".join(
            f"{name} as _{mod_name.replace('.', '_')}_{name}" for name in all_names
        )
        pos_lines.append(f"from {mod_name} import {imports}")

    pos_file = tmp_path / "consumer_positive.py"
    pos_file.write_text("\n".join(pos_lines) + "\n", encoding="utf-8")
    pos_proc = _run_mypy(pos_file)
    assert (
        pos_proc.returncode == 0
    ), f"Positive consumer mypy --strict failed:\n{pos_proc.stdout}\n{pos_proc.stderr}"

    neg_file = tmp_path / "consumer_negative.py"
    neg_file.write_text(
        "\n".join(
            [
                "from prompt_prism import ANOVAEngine, TotallyFakeSymbol",
                "from prompt_prism.agent import NonExistentAgentSymbol",
                "from prompt_prism.analysis import NonExistentAnalysisSymbol",
                "from prompt_prism.cli import NonExistentCliSymbol",
                "from prompt_prism.evaluation import NonExistentEvalSymbol",
                "",
                "_ = (",
                "    ANOVAEngine,",
                "    TotallyFakeSymbol,",
                "    NonExistentAgentSymbol,",
                "    NonExistentAnalysisSymbol,",
                "    NonExistentCliSymbol,",
                "    NonExistentEvalSymbol,",
                ")",
                "",
            ]
        ),
        encoding="utf-8",
    )
    neg_proc = _run_mypy(neg_file)
    combined = neg_proc.stdout + "\n" + neg_proc.stderr
    assert neg_proc.returncode != 0, (
        "Negative consumer mypy --strict unexpectedly succeeded (PEP 562 __getattr__ bypass?):\n"
        f"{combined}"
    )
    for symbol in (
        "ANOVAEngine",
        "TotallyFakeSymbol",
        "NonExistentAgentSymbol",
        "NonExistentAnalysisSymbol",
        "NonExistentCliSymbol",
        "NonExistentEvalSymbol",
    ):
        assert (
            symbol in combined
        ), f"Expected mypy error for {symbol!r}, got:\n{combined}"
    assert "attr-defined" in combined, f"Expected attr-defined error, got:\n{combined}"
