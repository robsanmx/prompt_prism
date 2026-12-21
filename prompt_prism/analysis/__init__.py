"""
Statistical Analysis, Calibrated Attribution, and Stability Certification modules.
"""

from __future__ import annotations

import importlib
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
}


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name in _LAZY_EXPORTS:
            module_name, attr_name = _LAZY_EXPORTS[name]
            module = importlib.import_module(module_name, __name__)
            value = getattr(module, attr_name)
            globals()[name] = value
            return value
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))
