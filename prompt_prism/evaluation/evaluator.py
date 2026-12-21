"""
Evaluator orchestrator for computing multiple metrics across experiment trials.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import pandas as pd

from ..core.llm import LLMResponse
from .metrics import _EVALUATOR_ON_ERROR, CustomMetric, ExactMatch, F1Score, Metric

_VALID_ON_ERROR_MODES = frozenset({"nan", "zero", "raise"})


class Evaluator:
    """
    Manages a suite of metrics and calculates evaluation scores for trials.

    Attributes:
        metrics: Registered list of metric instances.
        on_error: Error handling mode ("nan", "zero", "raise", or None for auto-detection).
        last_errors: Map of metric name to exception message from the most recent evaluation
            on the calling thread (thread-safe via thread-local storage).
        last_reasons: Map of metric name to judge explanation from the most recent
            evaluation on the calling thread (same thread-local mechanism).
    """

    def __init__(
        self,
        metrics: Optional[Sequence[Union[Metric, Callable[..., float]]]] = None,
        on_error: Optional[str] = None,
    ):
        if on_error is not None and (
            not isinstance(on_error, str) or on_error not in _VALID_ON_ERROR_MODES
        ):
            raise ValueError(
                f"Invalid on_error mode {on_error!r}. "
                "Expected None or one of: 'nan', 'zero', 'raise'."
            )
        self.metrics: List[Metric] = []
        self.on_error = on_error
        self._local = threading.local()

        if metrics:
            for m in metrics:
                self.add_metric(m)
        else:
            # Default to ExactMatch and F1
            self.add_metric(ExactMatch())
            self.add_metric(F1Score())

    @property
    def last_reasons(self) -> Dict[str, str]:
        """Thread-local map of metric name to judge explanation from the last evaluation."""
        return getattr(self._local, "reasons", {})

    @property
    def last_errors(self) -> Dict[str, str]:
        """Thread-local map of metric name to exception message from the last evaluation on this thread."""
        return getattr(self._local, "errors", {})

    @last_errors.setter
    def last_errors(self, val: Dict[str, str]) -> None:
        self._local.errors = val

    def add_metric(
        self, metric: Union[Metric, Callable[..., float]], name: Optional[str] = None
    ) -> Metric:
        """Add a metric to the suite. Raises ValueError on duplicate names."""
        if isinstance(metric, Metric):
            m_obj = metric
            target_name = name if name else m_obj.name
        elif callable(metric):
            m_obj = CustomMetric(metric, name=name)
            target_name = m_obj.name
        else:
            raise TypeError(f"Expected Metric instance or callable, got {type(metric)}")

        if any(existing.name == target_name for existing in self.metrics):
            raise ValueError(
                f"Duplicate metric name '{target_name}' already registered in Evaluator."
            )

        if isinstance(metric, Metric) and name:
            m_obj.name = name

        self.metrics.append(m_obj)
        return m_obj

    def evaluate(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """
        Compute all configured metrics for a single prediction.

        Accepts either plain text predictions or structured ``LLMResponse`` objects
        (passed directly as ``prediction`` or via ``context["__llm_response__"]``).
        Metrics declaring ``accepts_llm_response = True`` receive the ``LLMResponse``
        directly; string-oriented metrics receive ``prediction.content`` cleanly while
        still having ``__llm_response__`` available in ``input_data``/``context``.

        If a metric fails:
        - If on_error="raise", raises the exception.
        - If on_error="nan" (or metric.is_llm_judge=True and on_error is None), assigns float("nan").
        - If on_error="zero", assigns 0.0.
        """
        ctx = context if context is not None else input_data
        llm_response: Optional[LLMResponse] = None
        if isinstance(prediction, LLMResponse):
            llm_response = prediction
        elif isinstance(ctx, dict) and isinstance(
            ctx.get("__llm_response__"), LLMResponse
        ):
            llm_response = ctx["__llm_response__"]

        eval_ctx: Optional[Dict[str, Any]]
        if llm_response is not None:
            if ctx is None:
                eval_ctx = {"__llm_response__": llm_response}
            elif isinstance(ctx, dict):
                eval_ctx = (
                    ctx
                    if ctx.get("__llm_response__") is llm_response
                    else {**ctx, "__llm_response__": llm_response}
                )
            else:
                eval_ctx = ctx
        else:
            eval_ctx = ctx

        scores: Dict[str, float] = {}
        local_errors: Dict[str, str] = {}
        local_reasons: Dict[str, str] = {}
        # Clear stale thread-local state up front so no prior call's errors/reasons can leak.
        self._local.errors = {}
        self._local.reasons = {}

        token = _EVALUATOR_ON_ERROR.set(self.on_error)
        try:
            for m in self.metrics:
                try:
                    if getattr(m, "accepts_llm_response", False) and (
                        llm_response is not None
                    ):
                        metric_prediction: Any = llm_response
                    elif isinstance(prediction, LLMResponse):
                        metric_prediction = prediction.content
                    else:
                        metric_prediction = prediction

                    score = m.compute(
                        prediction=metric_prediction, target=target, input_data=eval_ctx
                    )
                    scores[m.name] = float(score)
                    reason = m.pop_reason()
                    if reason:
                        local_reasons[m.name] = reason
                except (PermissionError, ImportError) as e:
                    # Never swallow security refusals or missing optional-dependency errors into 0.0/NaN.
                    local_errors[m.name] = str(e)
                    self._local.errors = dict(local_errors)
                    self._local.reasons = dict(local_reasons)
                    raise
                except Exception as e:
                    local_errors[m.name] = str(e)
                    mode = self.on_error
                    if mode is None:
                        mode = "nan" if getattr(m, "is_llm_judge", False) else "zero"

                    if mode == "raise":
                        self._local.errors = dict(local_errors)
                        self._local.reasons = dict(local_reasons)
                        raise
                    elif mode == "nan":
                        scores[m.name] = float("nan")
                    else:
                        scores[m.name] = 0.0
        finally:
            _EVALUATOR_ON_ERROR.reset(token)

        self._local.errors = dict(local_errors)
        self._local.reasons = dict(local_reasons)
        return scores

    def evaluate_dataframe(
        self,
        df: pd.DataFrame,
        pred_col: str = "prediction",
        target_col: str = "target",
    ) -> pd.DataFrame:
        """Compute all metrics across rows in a DataFrame."""
        out = df.reset_index(drop=True).copy()
        metric_names = [m.name for m in self.metrics]

        if out.empty:
            for m_name in metric_names:
                out[m_name] = pd.Series(dtype=float)
            return out

        results = []
        for _, row in out.iterrows():
            pred = row.get(pred_col)
            target = row.get(target_col)
            row_dict: Dict[str, Any] = {str(k): v for k, v in row.to_dict().items()}
            scores = self.evaluate(prediction=pred, target=target, input_data=row_dict)
            results.append(scores)

        scores_df = pd.DataFrame(results, columns=metric_names)
        for col in metric_names:
            out[col] = scores_df[col].to_numpy()
        return out
