"""
Evaluation metrics and LLM judge modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .check_suite import CheckSuiteMetric
from .checks import RESERVED_TEST_CASE_KEYS, CheckKind, CheckSpec
from .evaluator import Evaluator
from .metrics import (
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

if TYPE_CHECKING:
    from .deepeval_metrics import DeepEvalMetric as DeepEvalMetric
    from .deepeval_metrics import deepeval_metric as deepeval_metric
    from .judge_cache import JudgeCache as JudgeCache

__all__ = [
    "RESERVED_TEST_CASE_KEYS",
    "CheckKind",
    "CheckSpec",
    "Metric",
    "CheckSuiteMetric",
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
    "DeepEvalMetric",
    "deepeval_metric",
    "JudgeCache",
]


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name in {"DeepEvalMetric", "deepeval_metric"}:
            from .deepeval_metrics import DeepEvalMetric, deepeval_metric

            if name == "DeepEvalMetric":
                return DeepEvalMetric
            return deepeval_metric
        if name == "JudgeCache":
            from .judge_cache import JudgeCache

            return JudgeCache
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
