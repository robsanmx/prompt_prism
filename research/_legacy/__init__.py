"""Archival Paper-1 RCBD ANOVA and OptimalPromptFinder modules for research reproducibility.

These modules were retired from the public ``prompt_prism`` package in v3.0.0 and
preserved here strictly so archival Paper-1 replay scripts under ``research/`` and
``tests/research/`` remain 100% reproducible.
"""

from .anova import (
    ANOVAEngine,
    ANOVAResult,
    ANOVARow,
    ConfoundedModelError,
    EffectAnalyzer,
    FactorEffect,
    InteractionEffect,
)
from .optimizer import OptimalPromptFinder, OptimalPromptRecommendation

__all__ = [
    "ANOVAEngine",
    "ANOVAResult",
    "ANOVARow",
    "ConfoundedModelError",
    "EffectAnalyzer",
    "FactorEffect",
    "InteractionEffect",
    "OptimalPromptFinder",
    "OptimalPromptRecommendation",
]
