"""
Core module for Prompt Design of Experiments.
"""

from .factors import Factor, FactorSet, FactorType, Level
from .llm import CallableLLM, LLMClient, LLMResponse
from .models import (
    DesignMatrix,
    EnvelopeValidationResult,
    ExperimentResults,
    OperatingEnvelopeSpec,
    PromptEvidenceState,
    PromptSelectionReport,
    PromptStabilityCertificate,
    RunConfig,
    Trial,
)
from .schema import CoverageSpec, canonical_json_sha256, validate_schema_version

__all__ = [
    "Factor",
    "FactorSet",
    "FactorType",
    "Level",
    "LLMResponse",
    "LLMClient",
    "CallableLLM",
    "CoverageSpec",
    "canonical_json_sha256",
    "validate_schema_version",
    "DesignMatrix",
    "RunConfig",
    "Trial",
    "ExperimentResults",
    "PromptEvidenceState",
    "OperatingEnvelopeSpec",
    "EnvelopeValidationResult",
    "PromptStabilityCertificate",
    "PromptSelectionReport",
]
