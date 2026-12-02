"""
Statistical Analysis, Calibrated Attribution, Stability Certification, and Legacy ANOVA modules.
"""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

if TYPE_CHECKING:
    from .diagnostics import (
        PRUNING_VERDICTS,
        CalibratedAttributionAudit,
        CalibratedFactorDiagnostic,
        NoiseFloorSummary,
        run_calibrated_attribution_audit,
    )
    from .selection import evaluate_simultaneous_perturbation_certificate

__all__ = [
    "CalibratedAttributionAudit",
    "CalibratedFactorDiagnostic",
    "NoiseFloorSummary",
    "PRUNING_VERDICTS",
    "run_calibrated_attribution_audit",
    "evaluate_simultaneous_perturbation_certificate",
]

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Primary v2.1 calibrated diagnostics & stability certification
    "CalibratedAttributionAudit": (".diagnostics", "CalibratedAttributionAudit"),
    "CalibratedFactorDiagnostic": (".diagnostics", "CalibratedFactorDiagnostic"),
    "NoiseFloorSummary": (".diagnostics", "NoiseFloorSummary"),
    "PRUNING_VERDICTS": (".diagnostics", "PRUNING_VERDICTS"),
    "run_calibrated_attribution_audit": (
        ".diagnostics",
        "run_calibrated_attribution_audit",
    ),
    "evaluate_simultaneous_perturbation_certificate": (
        ".selection",
        "evaluate_simultaneous_perturbation_certificate",
    ),
    # Legacy v1.x / deprecated experimental exports (kept lazily for backward compat)
    "ANOVAEngine": (".anova", "ANOVAEngine"),
    "ANOVAResult": (".anova", "ANOVAResult"),
    "ANOVARow": (".anova", "ANOVARow"),
    "EffectAnalyzer": (".effects", "EffectAnalyzer"),
    "FactorEffect": (".effects", "FactorEffect"),
    "InteractionEffect": (".effects", "InteractionEffect"),
    "OptimalPromptFinder": (".optimizer", "OptimalPromptFinder"),
    "OptimalPromptRecommendation": (".optimizer", "OptimalPromptRecommendation"),
    "ExperimentalTwoStageSelector": (".selection", "ExperimentalTwoStageSelector"),
    "build_selection_report_from_recommendation": (
        ".selection",
        "build_selection_report_from_recommendation",
    ),
}

_DEPRECATED_EXPORTS: Dict[str, Tuple[str, str]] = {
    "PROMOTED_TO_DEFAULT_PUBLIC_API": (".selection", "PROMOTED_TO_DEFAULT_PUBLIC_API"),
    "REAL_V4_REGISTERED_VERDICT": (".selection", "REAL_V4_REGISTERED_VERDICT"),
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
            f"prompt_prism.analysis.{name} is deprecated and scheduled for removal in v3.0.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        module_name, attr_name = _DEPRECATED_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))
