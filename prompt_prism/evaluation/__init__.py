"""
Evaluation metrics and LLM judge modules.
"""

from typing import Any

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
