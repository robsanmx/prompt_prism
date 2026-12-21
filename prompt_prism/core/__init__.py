"""
Core module for Prompt Design of Experiments.
"""

from .exit_codes import ExitCode
from .factors import Factor, FactorSet, FactorType, Level
from .llm import CallableLLM, LLMClient, LLMResponse
from .models import (
    DesignMatrix,
    EnvelopeValidationResult,
    ExperimentResults,
    OperatingEnvelopeSpec,
    PromptEvidenceState,
    PromptStabilityCertificate,
    RunConfig,
    Trial,
)
from .schema import CoverageSpec, canonical_json_sha256, validate_schema_version
from .verdicts import PRUNING_VERDICTS, PruningVerdict, normalize_verdict

__all__ = [
    "ExitCode",
    "PruningVerdict",
    "PRUNING_VERDICTS",
    "normalize_verdict",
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
]
