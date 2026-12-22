"""
prompt_prism 3.0.0: Agent Context-Rot Auditing, Calibrated Prompt Diagnostics,
Coverage-Aware Safe Token Pruning, Frozen Test Set Generation, and Fail-Closed
Operating-Envelope Stability Certification.

Applies Fractional Factorial (2^(k-p)), Plackett-Burman, and Full Factorial designs,
contrast-specific item-clustered inference with Benjamini-Hochberg FDR, exact bounded
TOST / targeted non-inferiority pruning gates, fail-closed perturbation stability
certificates, and out-of-band agent context auditing (SKILL.md, CLAUDE.md/AGENTS.md,
MCP tools.json).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

from ._version import __version__

if TYPE_CHECKING:
    from . import agent as agent
    from .agent.audit import AgentAudit
    from .agent.business_impact import (
        BusinessImpactReport,
        ClauseBusinessImpact,
        CostProjection,
        PortfolioBusinessImpact,
        RiskProtectionSummary,
        analyze_business_impact,
        analyze_business_portfolio,
        render_business_markdown,
        render_business_text,
    )
    from .analysis.diagnostics import (
        CalibratedAttributionAudit,
        CalibratedFactorDiagnostic,
        NoiseFloorSummary,
        run_calibrated_attribution_audit,
    )
    from .analysis.selection import evaluate_simultaneous_perturbation_certificate
    from .core.exit_codes import ExitCode
    from .core.factors import Factor, FactorSet, FactorType, Level
    from .core.llm import CallableLLM, LLMClient, LLMResponse
    from .core.models import (
        DesignMatrix,
        EnvelopeValidationResult,
        ExperimentResults,
        OperatingEnvelopeSpec,
        PromptEvidenceState,
        PromptStabilityCertificate,
        RunConfig,
        Trial,
    )
    from .core.schema import CoverageSpec
    from .core.verdicts import PRUNING_VERDICTS, PruningVerdict, normalize_verdict
    from .design.aliasing import AliasStructure
    from .design.catalog import (
        CATALOG_DESIGNS,
        get_catalog_entry,
        list_available_plans,
    )
    from .design.generators import (
        FractionalFactorialGenerator,
        FullFactorialGenerator,
        PlackettBurmanGenerator,
    )
    from .design.recommender import recommend_design
    from .evaluation.check_suite import CheckSuiteMetric
    from .evaluation.checks import RESERVED_TEST_CASE_KEYS, CheckSpec
    from .evaluation.deepeval_metrics import DeepEvalMetric, deepeval_metric
    from .evaluation.evaluator import Evaluator
    from .evaluation.judge_cache import JudgeCache
    from .evaluation.metrics import (
        CustomMetric,
        ExactMatch,
        F1Score,
        ForbiddenToolGuard,
        JSONValidation,
        KeyValuesExtractionOverlap,
        LevenshteinSimilarity,
        Metric,
        RegexMatch,
        SkillTriggered,
        ToolArgsSchemaValid,
        ToolSelectionMatch,
    )
    from .experiment import Experiment
    from .runner.cache import ResponseCache
    from .runner.client import LiteLLMClient, MockLLM
    from .runner.runner import ExperimentRunner
    from .template.composer import PromptComposer, PromptSection, PromptTemplate
    from .testgen.generator import TestSetGenerator
    from .testgen.models import TestCase, TestSet, TestSetManifest
    from .visualization.plots import (
        generate_ascii_pareto,
        plot_main_effects,
        plot_pareto_effects,
    )

__all__ = [
    "__version__",
    "agent",
    "AgentAudit",
    "BusinessImpactReport",
    "ClauseBusinessImpact",
    "CostProjection",
    "RiskProtectionSummary",
    "PortfolioBusinessImpact",
    "analyze_business_impact",
    "analyze_business_portfolio",
    "render_business_markdown",
    "render_business_text",
    # Core & Contracts
    "ExitCode",
    "PruningVerdict",
    "normalize_verdict",
    "Factor",
    "Level",
    "FactorType",
    "FactorSet",
    "LLMClient",
    "CallableLLM",
    "LLMResponse",
    "DesignMatrix",
    "RunConfig",
    "Trial",
    "ExperimentResults",
    "PromptEvidenceState",
    "OperatingEnvelopeSpec",
    "EnvelopeValidationResult",
    "PromptStabilityCertificate",
    "CoverageSpec",
    # Experiment Orchestrator & Design
    "Experiment",
    "FractionalFactorialGenerator",
    "PlackettBurmanGenerator",
    "FullFactorialGenerator",
    "AliasStructure",
    "recommend_design",
    "CATALOG_DESIGNS",
    "get_catalog_entry",
    "list_available_plans",
    # Templating
    "PromptSection",
    "PromptTemplate",
    "PromptComposer",
    # Runner & LLM
    "MockLLM",
    "LiteLLMClient",
    "ResponseCache",
    "ExperimentRunner",
    # Evaluation
    "Metric",
    "ExactMatch",
    "F1Score",
    "JSONValidation",
    "KeyValuesExtractionOverlap",
    "LevenshteinSimilarity",
    "RegexMatch",
    "CustomMetric",
    "ToolSelectionMatch",
    "ToolArgsSchemaValid",
    "ForbiddenToolGuard",
    "SkillTriggered",
    "Evaluator",
    "CheckSuiteMetric",
    "CheckSpec",
    "RESERVED_TEST_CASE_KEYS",
    "DeepEvalMetric",
    "deepeval_metric",
    "JudgeCache",
    # Calibrated Attribution & Stability Certification
    "CalibratedAttributionAudit",
    "CalibratedFactorDiagnostic",
    "NoiseFloorSummary",
    "PRUNING_VERDICTS",
    "run_calibrated_attribution_audit",
    "evaluate_simultaneous_perturbation_certificate",
    # Test Set Schema, Generator & Freezing
    "TestCase",
    "TestSet",
    "TestSetManifest",
    "TestSetGenerator",
    # Visualization
    "plot_main_effects",
    "plot_pareto_effects",
    "generate_ascii_pareto",
]

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Agent Audit Orchestrator & Business Impact Translator
    "AgentAudit": (".agent.audit", "AgentAudit"),
    "BusinessImpactReport": (".agent.business_impact", "BusinessImpactReport"),
    "ClauseBusinessImpact": (".agent.business_impact", "ClauseBusinessImpact"),
    "CostProjection": (".agent.business_impact", "CostProjection"),
    "RiskProtectionSummary": (".agent.business_impact", "RiskProtectionSummary"),
    "PortfolioBusinessImpact": (".agent.business_impact", "PortfolioBusinessImpact"),
    "analyze_business_impact": (".agent.business_impact", "analyze_business_impact"),
    "analyze_business_portfolio": (
        ".agent.business_impact",
        "analyze_business_portfolio",
    ),
    "render_business_markdown": (".agent.business_impact", "render_business_markdown"),
    "render_business_text": (".agent.business_impact", "render_business_text"),
    # Core & Contracts
    "ExitCode": (".core.exit_codes", "ExitCode"),
    "PruningVerdict": (".core.verdicts", "PruningVerdict"),
    "normalize_verdict": (".core.verdicts", "normalize_verdict"),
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
    "PRUNING_VERDICTS": (".core.verdicts", "PRUNING_VERDICTS"),
    "run_calibrated_attribution_audit": (
        ".analysis.diagnostics",
        "run_calibrated_attribution_audit",
    ),
    "evaluate_simultaneous_perturbation_certificate": (
        ".analysis.selection",
        "evaluate_simultaneous_perturbation_certificate",
    ),
    # Test Set Schema, Generator & Freezing
    "TestCase": (".testgen.models", "TestCase"),
    "TestSet": (".testgen.models", "TestSet"),
    "TestSetManifest": (".testgen.models", "TestSetManifest"),
    "TestSetGenerator": (".testgen.generator", "TestSetGenerator"),
    # Visualization
    "plot_main_effects": (".visualization.plots", "plot_main_effects"),
    "plot_pareto_effects": (".visualization.plots", "plot_pareto_effects"),
    "generate_ascii_pareto": (".visualization.plots", "generate_ascii_pareto"),
}


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name == "agent":
            module = importlib.import_module(".agent", __name__)
            globals()[name] = module
            return module
        if name in _LAZY_EXPORTS:
            module_name, attr_name = _LAZY_EXPORTS[name]
            module = importlib.import_module(module_name, __name__)
            value = getattr(module, attr_name)
            globals()[name] = value
            return value
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))
