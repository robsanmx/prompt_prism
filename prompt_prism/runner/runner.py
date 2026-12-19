"""
Multi-threaded Experiment Runner with caching, parallel execution, and automated metrics collection.
"""

from __future__ import annotations

import concurrent.futures
import copy
import math
import sqlite3
import threading
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from jinja2.sandbox import SecurityError

from ..core.llm import CallableLLM, LLMClient, LLMResponse
from ..core.models import DesignMatrix, ExperimentResults, RunConfig, Trial
from ..core.retry import PERMANENT_HTTP_STATUS_CODES, call_with_retry
from ..evaluation.evaluator import Evaluator
from ..evaluation.metrics import Metric
from ..template.composer import PromptComposer
from .cache import ResponseCache

DEFAULT_PASSTHROUGH_COLS: Tuple[str, ...] = ("env_id", "group_id", "kind", "split")


class _FatalEvaluationError(Exception):
    """Internal wrapper propagating exceptions raised under Evaluator(on_error='raise')."""

    def __init__(self, original: Exception):
        super().__init__(str(original))
        self.original = original


def _trial_sort_key(trial: Trial) -> Tuple[int, int, Any]:
    """Sort trials by (run_id, numeric sample_id before lexical sample_id)."""
    sid = trial.sample_id
    if isinstance(sid, int) and not isinstance(sid, bool):
        return (trial.run_id, 0, sid)
    return (trial.run_id, 1, str(sid))


def _is_retryable_response(response: LLMResponse) -> bool:
    """Return True when an LLMResponse indicates a retryable transient failure."""
    if not response.error:
        return False
    status_code = response.metadata.get("status_code")
    if isinstance(status_code, int) and status_code in PERMANENT_HTTP_STATUS_CODES:
        return False
    return True


class ExperimentRunner:
    """
    Executes factorial prompt experiments over a benchmark dataset with parallel execution and caching.
    """

    def __init__(
        self,
        composer: PromptComposer,
        client: Union[LLMClient, Callable[..., Any]],
        evaluator: Union[Evaluator, Sequence[Union[Metric, Callable[..., float]]]],
        cache: Optional[ResponseCache] = None,
        max_workers: int = 4,
        target_col: str = "target",
        id_col: str = "id",
        retry_limit: int = 2,
        *,
        retry_base_delay: float = 0.1,
        retry_max_delay: float = 60.0,
        retry_jitter: bool = True,
        passthrough_cols: Optional[Sequence[str]] = None,
    ):
        """
        Initialize ExperimentRunner.

        Args:
            composer: PromptComposer for rendering prompts.
            client: LLM client or callable.
            evaluator: Evaluator instance or list of metrics.
            cache: Optional ResponseCache.
            max_workers: Thread pool concurrency for trial execution.
            target_col: Column name for ground truth target.
            id_col: Column name for sample identifier.
            retry_limit: Number of additional attempts after the first on failure (default 2 means up to 3 total calls). Note: governs trial execution / client generation only, not inner judge metric calls.
            retry_base_delay: Initial exponential backoff delay in seconds.
            retry_max_delay: Maximum backoff delay cap in seconds.
            retry_jitter: Whether to apply jitter to backoff delays.
            passthrough_cols: Additional dataset item keys to copy into ``Trial.metadata``
                alongside ``env_id``, ``group_id``, ``kind``, ``split``, and ``targets_factors``.
        """
        self.composer = composer
        self.client = client if isinstance(client, LLMClient) else CallableLLM(client)
        self.evaluator = (
            evaluator if isinstance(evaluator, Evaluator) else Evaluator(evaluator)
        )
        self.cache = cache
        self.max_workers = max(1, max_workers)
        self.target_col = target_col
        self.id_col = id_col
        self.retry_limit = max(0, retry_limit)
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self.retry_max_delay = max(0.0, float(retry_max_delay))
        self.retry_jitter = bool(retry_jitter)
        self.passthrough_cols: Tuple[str, ...] = tuple(
            dict.fromkeys((*DEFAULT_PASSTHROUGH_COLS, *(passthrough_cols or ())))
        )

    def _resolve_sample_id(
        self, item: Dict[str, Any], fallback_idx: int
    ) -> Union[str, int]:
        """Resolve a non-null ``sample_id`` from a dataset item, falling back to row index."""
        raw_id = item.get(self.id_col)
        if raw_id is None:
            return fallback_idx
        if isinstance(raw_id, float) and math.isnan(raw_id):
            return fallback_idx
        if isinstance(raw_id, bool):
            return str(raw_id)
        if isinstance(raw_id, (int, np.integer)):
            return int(raw_id)
        return str(raw_id)

    def _cache_get(
        self,
        prompt_content: Union[str, List[Dict[str, Any]]],
        cache_params: Dict[str, Any],
        prompt_format: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Optional[LLMResponse]:
        if self.cache is None:
            return None
        try:
            if isinstance(self.cache, ResponseCache):
                return self.cache.get(
                    prompt_content,
                    params=cache_params,
                    prompt_format=prompt_format,
                    tools=tools,
                    tool_choice=tool_choice,
                )
            return self.cache.get(prompt_content, cache_params)
        except Exception as exc:
            if (
                isinstance(self.cache, ResponseCache)
                and self.cache.raise_on_error
                and isinstance(exc, sqlite3.Error)
            ):
                raise
            warnings.warn(
                f"ResponseCache read failed; proceeding without cache: {exc}",
                UserWarning,
                stacklevel=2,
            )
            return None

    def _cache_set(
        self,
        prompt_content: Union[str, List[Dict[str, Any]]],
        response: LLMResponse,
        cache_params: Dict[str, Any],
        prompt_format: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> None:
        if self.cache is None or response.error:
            return
        try:
            if isinstance(self.cache, ResponseCache):
                self.cache.set(
                    prompt_content,
                    response,
                    params=cache_params,
                    prompt_format=prompt_format,
                    tools=tools,
                    tool_choice=tool_choice,
                )
            else:
                self.cache.set(prompt_content, response, cache_params)
        except Exception as exc:
            if (
                isinstance(self.cache, ResponseCache)
                and self.cache.raise_on_error
                and isinstance(exc, sqlite3.Error)
            ):
                raise
            warnings.warn(
                f"ResponseCache write failed; keeping LLM response: {exc}",
                UserWarning,
                stacklevel=2,
            )

    def run(
        self,
        design: DesignMatrix,
        dataset: Union[pd.DataFrame, Sequence[Dict[str, Any]]],
        experiment_id: str = "exp_01",
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> ExperimentResults:
        """
        Execute all experimental runs across all dataset samples.
        """
        # Normalize dataset to list of dicts
        if isinstance(dataset, pd.DataFrame):
            data_items = dataset.to_dict(orient="records")
        else:
            data_items = list(dataset)

        trials: List[Trial] = []
        total_tasks = len(design.runs) * len(data_items)
        completed_tasks = 0

        # Build execution queue
        trial_tasks: List[Tuple[RunConfig, int, Dict[str, Any]]] = []
        for run in design.runs:
            for s_idx, item in enumerate(data_items):
                trial_tasks.append((run, s_idx, item))

        client_model_id = (
            getattr(self.client, "model_id", None) or type(self.client).__name__
        )
        prompt_format = self.composer.template.resolved_mode
        cancel_event = threading.Event()

        def execute_single_trial(
            task: Tuple[RunConfig, int, Dict[str, Any]],
        ) -> Optional[Trial]:
            if cancel_event.is_set():
                return None

            run, s_idx, item = task
            sample_id = self._resolve_sample_id(item, s_idx)
            target_value = item.get(self.target_col, None)

            # Compose prompt according to explicit PromptTemplate.mode / resolved_mode
            if prompt_format == "chat":
                prompt_content: Union[str, List[Dict[str, Any]]] = (
                    self.composer.compose_messages(run_config=run, data=item)
                )
                prompt_text_repr = str(prompt_content)
            else:
                prompt_content = self.composer.compose_text(run_config=run, data=item)
                prompt_text_repr = prompt_content

            run_params_clean = dict(run.params)
            eff_tools = (
                run_params_clean.pop("tools")
                if "tools" in run_params_clean
                else self.composer.compose_tools(run_config=run, data=item)
            )
            eff_tool_choice = (
                run_params_clean.pop("tool_choice")
                if "tool_choice" in run_params_clean
                else self.composer.compose_tool_choice(run_config=run, data=item)
            )

            cache_params: Dict[str, Any] = {
                "model_id": str(client_model_id),
                "run_params": run_params_clean,
            }

            # Check cache (guarded unless cache.raise_on_error=True)
            cached_resp = self._cache_get(
                prompt_content,
                cache_params,
                prompt_format,
                tools=eff_tools,
                tool_choice=eff_tool_choice,
            )
            if cached_resp is not None:
                llm_response = cached_resp
            else:
                if cancel_event.is_set():
                    return None

                call_kwargs = dict(run_params_clean)
                if eff_tools is not None:
                    call_kwargs["tools"] = eff_tools
                if eff_tool_choice is not None:
                    call_kwargs["tool_choice"] = eff_tool_choice

                def _call_client() -> LLMResponse:
                    if call_kwargs:
                        resp = self.client.generate(prompt_content, **call_kwargs)
                    else:
                        resp = self.client.generate(prompt_content)
                    if not isinstance(resp, LLMResponse):
                        return LLMResponse(
                            content="" if resp is None else str(resp),
                            raw=resp,
                        )
                    return resp

                try:
                    llm_response = call_with_retry(
                        _call_client,
                        max_retries=self.retry_limit,
                        base_delay=self.retry_base_delay,
                        max_delay=self.retry_max_delay,
                        jitter=self.retry_jitter,
                        retry_if_result=_is_retryable_response,
                    )
                except (PermissionError, ImportError):
                    raise
                except Exception as exc:
                    llm_response = LLMResponse(content="", error=str(exc))

                # Persist OUTSIDE the retry loop so cache failures never retry or discard paid responses
                if not llm_response.error:
                    self._cache_set(
                        prompt_content,
                        llm_response,
                        cache_params,
                        prompt_format,
                        tools=eff_tools,
                        tool_choice=eff_tool_choice,
                    )

            # Evaluate metrics with rich context (including prompt, IDs, and structured LLMResponse)
            scores: Dict[str, float] = {}
            judge_reasons: Dict[str, str] = {}
            eval_context = {
                **item,
                "__prompt__": prompt_text_repr,
                "__run_id__": run.run_id,
                "__sample_id__": sample_id,
                "__llm_response__": llm_response,
            }
            if not llm_response.error:
                try:
                    scores = self.evaluator.evaluate(
                        prediction=llm_response.content,
                        target=target_value,
                        context=eval_context,
                    )
                except (PermissionError, ImportError):
                    raise
                except Exception as eval_exc:
                    if self.evaluator.on_error == "raise":
                        raise _FatalEvaluationError(eval_exc) from eval_exc
                    raise
                # last_reasons is thread-local, so this reads only this trial's judges.
                judge_reasons = dict(self.evaluator.last_reasons)

            trial_metadata: Dict[str, Any] = {"combination": run.combination_string}
            if llm_response.returned_model_version is not None:
                trial_metadata["returned_model_version"] = (
                    llm_response.returned_model_version
                )
            if llm_response.tool_calls:
                trial_metadata["tool_calls"] = copy.deepcopy(llm_response.tool_calls)
            for m_name, reason in judge_reasons.items():
                trial_metadata[f"judge_reasons.{m_name}"] = reason
            if "targets_factors" in item:
                tf = item["targets_factors"]
                trial_metadata["targets_factors"] = (
                    list(tf) if isinstance(tf, (list, tuple, set)) else tf
                )
            for passthrough_key in self.passthrough_cols:
                if (
                    passthrough_key in item
                    and item[passthrough_key] is not None
                    and passthrough_key not in trial_metadata
                ):
                    val = item[passthrough_key]
                    trial_metadata[passthrough_key] = (
                        list(val) if isinstance(val, (list, tuple, set)) else val
                    )

            return Trial(
                run_id=run.run_id,
                sample_id=sample_id,
                factor_levels=run.factor_levels,
                prompt=prompt_content,
                raw_response=llm_response.content,
                parsed_response=(
                    copy.deepcopy(llm_response.tool_calls)
                    if llm_response.tool_calls
                    else None
                ),
                tool_calls=copy.deepcopy(llm_response.tool_calls),
                returned_model_version=llm_response.returned_model_version,
                metrics=scores,
                latency_ms=llm_response.latency_ms,
                token_usage=llm_response.token_usage,
                error=llm_response.error,
                metadata=trial_metadata,
            )

        # Threaded parallel execution with fail-fast cancellation on fatal errors
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers)
        fatal_exc: Optional[BaseException] = None
        try:
            future_to_task = {
                executor.submit(execute_single_trial, task): task
                for task in trial_tasks
            }
            for future in concurrent.futures.as_completed(future_to_task):
                try:
                    trial = future.result()
                    if trial is not None:
                        trials.append(trial)
                except (PermissionError, ImportError, SecurityError) as fatal:
                    fatal_exc = fatal
                    cancel_event.set()
                    for pending in future_to_task:
                        pending.cancel()
                    break
                except sqlite3.Error as db_err:
                    if (
                        isinstance(self.cache, ResponseCache)
                        and self.cache.raise_on_error
                    ):
                        fatal_exc = db_err
                        cancel_event.set()
                        for pending in future_to_task:
                            pending.cancel()
                        break
                    task = future_to_task[future]
                    run, s_idx, item = task
                    trials.append(
                        Trial(
                            run_id=run.run_id,
                            sample_id=self._resolve_sample_id(item, s_idx),
                            factor_levels=run.factor_levels,
                            prompt="",
                            raw_response="",
                            metrics={},
                            error=str(db_err),
                        )
                    )
                except _FatalEvaluationError as wrapped:
                    fatal_exc = wrapped.original
                    cancel_event.set()
                    for pending in future_to_task:
                        pending.cancel()
                    break
                except Exception as e:
                    task = future_to_task[future]
                    run, s_idx, item = task
                    trials.append(
                        Trial(
                            run_id=run.run_id,
                            sample_id=self._resolve_sample_id(item, s_idx),
                            factor_levels=run.factor_levels,
                            prompt="",
                            raw_response="",
                            metrics={},
                            error=str(e),
                        )
                    )

                completed_tasks += 1
                if progress_callback:
                    progress_callback(completed_tasks, total_tasks)
        finally:
            executor.shutdown(wait=True, cancel_futures=fatal_exc is not None)

        if fatal_exc is not None:
            raise fatal_exc

        # Sort trials consistently (numeric order for integer sample IDs)
        trials.sort(key=_trial_sort_key)

        res_metadata: Dict[str, Any] = {
            "num_runs": len(design.runs),
            "num_samples": len(data_items),
            "total_trials": len(trials),
        }
        explicit_model_id = getattr(self.client, "model_id", None)
        if explicit_model_id:
            res_metadata["model_id"] = str(explicit_model_id)

        return ExperimentResults(
            experiment_id=experiment_id,
            design=design,
            trials=trials,
            metadata=res_metadata,
        )
