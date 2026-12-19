"""
prompt_prism 2.1: Calibrated Prompt Diagnostics, Coverage-Aware Safe Token Pruning,
Frozen Test Set Generation, and Fail-Closed Operating-Envelope Stability Certification.

Applies Fractional Factorial (2^(k-p)), Plackett-Burman, and Full Factorial designs,
contrast-specific item-clustered inference with Benjamini-Hochberg FDR, TOST practical
equivalence + targeted non-inferiority pruning gates, and fail-closed perturbation
stability certificates.
"""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

from ._version import __version__

if TYPE_CHECKING:
    from .analysis.diagnostics import (
        CalibratedAttributionAudit,
        run_calibrated_attribution_audit,
    )
    from .analysis.selection import evaluate_simultaneous_perturbation_certificate
    from .core.factors import Factor, FactorSet, Level
    from .core.llm import CallableLLM
    from .core.models import (
        OperatingEnvelopeSpec,
        PromptStabilityCertificate,
    )
    from .core.schema import CoverageSpec
    from .design.recommender import recommend_design
    from .evaluation.check_suite import CheckSuiteMetric
    from .evaluation.checks import CheckSpec
    from .evaluation.evaluator import Evaluator
    from .evaluation.metrics import (
        CustomMetric,
        ExactMatch,
        F1Score,
        ForbiddenToolGuard,
        JSONValidation,
        SkillTriggered,
        ToolArgsSchemaValid,
        ToolSelectionMatch,
    )
    from .experiment import Experiment
    from .runner.cache import ResponseCache
    from .runner.client import MockLLM
    from .template.composer import PromptComposer, PromptTemplate
    from .testgen.generator import TestSetGenerator
    from .testgen.models import TestCase, TestSet
    from .visualization.plots import (
        generate_ascii_pareto,
        plot_main_effects,
        plot_pareto_effects,
    )

__all__ = [
    "__version__",
    # Core & v2.1 Contracts
    "Factor",
    "Level",
    "FactorSet",
    "CoverageSpec",
    "OperatingEnvelopeSpec",
    "PromptStabilityCertificate",
    # Experiment Orchestrator & Design
    "Experiment",
    "recommend_design",
    # Templating
    "PromptTemplate",
    "PromptComposer",
    # Runner & LLM
    "CallableLLM",
    "MockLLM",
    "ResponseCache",
    # Evaluation
    "CheckSuiteMetric",
    "ExactMatch",
    "F1Score",
    "JSONValidation",
    "CustomMetric",
    "ToolSelectionMatch",
    "ToolArgsSchemaValid",
    "ForbiddenToolGuard",
    "SkillTriggered",
    "Evaluator",
    # Calibrated Attribution & Stability Certification
    "CalibratedAttributionAudit",
    "run_calibrated_attribution_audit",
    "evaluate_simultaneous_perturbation_certificate",
    # Test Set Schema & Generator
    "CheckSpec",
    "TestCase",
    "TestSet",
    "TestSetGenerator",
    # Visualization
    "plot_main_effects",
    "plot_pareto_effects",
    "generate_ascii_pareto",
]

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Core & Contracts
    "Factor": (".core.factors", "Factor"),
    "Level": (".core.factors", "Level"),
    "FactorType": (".core.factors", "FactorType"),
    "FactorSet": (".core.factors", "FactorSet"),
    "LLMClient": (".core.llm", "LLMClient"),
    "CallableLLM": (".core.llm", "CallableLLM"),
    "LLMResponse": (".core.llm", "LLMResponse"),
    "DesignMatrix": (".core.models", "DesignMatrix"),
    "RunConfig": (".core.models", "RunConfig"),
    "Trial": (".core.models", "Trial"),
    "ExperimentResults": (".core.models", "ExperimentResults"),
    "PromptEvidenceState": (".core.models", "PromptEvidenceState"),
    "OperatingEnvelopeSpec": (".core.models", "OperatingEnvelopeSpec"),
    "EnvelopeValidationResult": (".core.models", "EnvelopeValidationResult"),
    "PromptStabilityCertificate": (".core.models", "PromptStabilityCertificate"),
    "PromptSelectionReport": (".core.models", "PromptSelectionReport"),
    "CoverageSpec": (".core.schema", "CoverageSpec"),
    # Experiment Orchestrator
    "Experiment": (".experiment", "Experiment"),
    # Design of Experiments
    "FractionalFactorialGenerator": (
        ".design.generators",
        "FractionalFactorialGenerator",
    ),
    "PlackettBurmanGenerator": (".design.generators", "PlackettBurmanGenerator"),
    "FullFactorialGenerator": (".design.generators", "FullFactorialGenerator"),
    "AliasStructure": (".design.aliasing", "AliasStructure"),
    "recommend_design": (".design.recommender", "recommend_design"),
    "CATALOG_DESIGNS": (".design.catalog", "CATALOG_DESIGNS"),
    "get_catalog_entry": (".design.catalog", "get_catalog_entry"),
    "list_available_plans": (".design.catalog", "list_available_plans"),
    # Templating
    "PromptSection": (".template.composer", "PromptSection"),
    "PromptTemplate": (".template.composer", "PromptTemplate"),
    "PromptComposer": (".template.composer", "PromptComposer"),
    # Runner & LLM
    "MockLLM": (".runner.client", "MockLLM"),
    "LiteLLMClient": (".runner.client", "LiteLLMClient"),
    "ResponseCache": (".runner.cache", "ResponseCache"),
    "ExperimentRunner": (".runner.runner", "ExperimentRunner"),
    # Evaluation
    "Metric": (".evaluation.metrics", "Metric"),
    "ExactMatch": (".evaluation.metrics", "ExactMatch"),
    "F1Score": (".evaluation.metrics", "F1Score"),
    "JSONValidation": (".evaluation.metrics", "JSONValidation"),
    "KeyValuesExtractionOverlap": (
        ".evaluation.metrics",
        "KeyValuesExtractionOverlap",
    ),
    "LevenshteinSimilarity": (".evaluation.metrics", "LevenshteinSimilarity"),
    "RegexMatch": (".evaluation.metrics", "RegexMatch"),
    "CustomMetric": (".evaluation.metrics", "CustomMetric"),
    "ToolSelectionMatch": (".evaluation.metrics", "ToolSelectionMatch"),
    "ToolArgsSchemaValid": (".evaluation.metrics", "ToolArgsSchemaValid"),
    "ForbiddenToolGuard": (".evaluation.metrics", "ForbiddenToolGuard"),
    "SkillTriggered": (".evaluation.metrics", "SkillTriggered"),
    "Evaluator": (".evaluation.evaluator", "Evaluator"),
    "CheckSuiteMetric": (".evaluation.check_suite", "CheckSuiteMetric"),
    "CheckSpec": (".evaluation.checks", "CheckSpec"),
    "RESERVED_TEST_CASE_KEYS": (".evaluation.checks", "RESERVED_TEST_CASE_KEYS"),
    "DeepEvalMetric": (".evaluation.deepeval_metrics", "DeepEvalMetric"),
    "deepeval_metric": (".evaluation.deepeval_metrics", "deepeval_metric"),
    "JudgeCache": (".evaluation.judge_cache", "JudgeCache"),
    # Calibrated Attribution & Stability Certification
    "CalibratedAttributionAudit": (
        ".analysis.diagnostics",
        "CalibratedAttributionAudit",
    ),
    "CalibratedFactorDiagnostic": (
        ".analysis.diagnostics",
        "CalibratedFactorDiagnostic",
    ),
    "NoiseFloorSummary": (".analysis.diagnostics", "NoiseFloorSummary"),
    "PRUNING_VERDICTS": (".analysis.diagnostics", "PRUNING_VERDICTS"),
    "run_calibrated_attribution_audit": (
        ".analysis.diagnostics",
        "run_calibrated_attribution_audit",
    ),
    "evaluate_simultaneous_perturbation_certificate": (
        ".analysis.selection",
        "evaluate_simultaneous_perturbation_certificate",
    ),
    # Legacy v1.x & Deprecated Selection (kept lazily for backward compatibility)
    "ANOVAEngine": (".analysis.anova", "ANOVAEngine"),
    "ANOVAResult": (".analysis.anova", "ANOVAResult"),
    "ANOVARow": (".analysis.anova", "ANOVARow"),
    "EffectAnalyzer": (".analysis.effects", "EffectAnalyzer"),
    "FactorEffect": (".analysis.effects", "FactorEffect"),
    "InteractionEffect": (".analysis.effects", "InteractionEffect"),
    "OptimalPromptFinder": (".analysis.optimizer", "OptimalPromptFinder"),
    "OptimalPromptRecommendation": (
        ".analysis.optimizer",
        "OptimalPromptRecommendation",
    ),
    "ExperimentalTwoStageSelector": (
        ".analysis.selection",
        "ExperimentalTwoStageSelector",
    ),
    "build_selection_report_from_recommendation": (
        ".analysis.selection",
        "build_selection_report_from_recommendation",
    ),
    "AnalysisReport": (".reporting.reporter", "AnalysisReport"),
    # Test Set Schema, Generator & Freezing
    "TestCase": (".testgen.models", "TestCase"),
    "TestSet": (".testgen.models", "TestSet"),
    "TestSetManifest": (".testgen.models", "TestSetManifest"),
    "TestSetGenerator": (".testgen.generator", "TestSetGenerator"),
    # Visualization
    "plot_main_effects": (".visualization.plots", "plot_main_effects"),
    "plot_pareto_effects": (".visualization.plots", "plot_pareto_effects"),
    "plot_interaction_effects": (".visualization.plots", "plot_interaction_effects"),
    "generate_ascii_pareto": (".visualization.plots", "generate_ascii_pareto"),
}

_DEPRECATED_EXPORTS: Dict[str, Tuple[str, str]] = {
    "PROMOTED_TO_DEFAULT_PUBLIC_API": (
        ".analysis.selection",
        "PROMOTED_TO_DEFAULT_PUBLIC_API",
    ),
    "REAL_V4_REGISTERED_VERDICT": (
        ".analysis.selection",
        "REAL_V4_REGISTERED_VERDICT",
    ),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _DEPRECATED_EXPORTS:
        warnings.warn(
            f"prompt_prism.{name} is deprecated and removed from prompt_prism.__all__; "
            "it is scheduled for removal in v3.0.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        module_name, attr_name = _DEPRECATED_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))
