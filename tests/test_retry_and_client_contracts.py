"""Contract tests for retry policy, fail-fast exceptions, and Retry-After handling."""

from __future__ import annotations

import ast
import concurrent.futures
import email.utils
import sys
import threading
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, List

import pytest

from prompt_prism.core.factors import Factor, FactorSet
from prompt_prism.core.llm import CallableLLM, LLMResponse
from prompt_prism.core.models import DesignMatrix, RunConfig
from prompt_prism.core.retry import (
    PERMANENT_HTTP_STATUS_CODES,
    RATE_LIMIT_HTTP_STATUS_CODES,
    RateLimitCoordinator,
    _extract_retry_after,
    _extract_status_code,
    call_with_retry,
    extract_response_retry_after,
    is_retryable_response,
)
from prompt_prism.evaluation.check_suite import CheckSuiteMetric
from prompt_prism.evaluation.metrics import ExactMatch
from prompt_prism.runner.client import LiteLLMClient
from prompt_prism.runner.runner import ExperimentRunner
from prompt_prism.template.composer import PromptComposer, PromptTemplate
from prompt_prism.testgen.generator import TestSetGenerator


@pytest.mark.parametrize("exc_cls", [PermissionError, ImportError])
def test_callable_llm_propagates_fatal_errors_without_retry(exc_cls):
    calls = 0

    def _boom(_prompt: Any) -> str:
        nonlocal calls
        calls += 1
        raise exc_cls("fatal error")

    # 1. Direct CallableLLM propagation
    client = CallableLLM(_boom)
    with pytest.raises(exc_cls, match="fatal error"):
        client.generate("hello")
    assert calls == 1

    # 2. ExperimentRunner fails fast on attempt 1 (no retries)
    calls = 0
    f1 = Factor.binary("A", level_1_content="Be concise.")
    f_set = FactorSet([f1])
    tmpl = PromptTemplate.from_factors(f_set, data_template="Q: {{ text }}")
    runner = ExperimentRunner(
        composer=PromptComposer(tmpl, f_set),
        client=_boom,
        evaluator=[ExactMatch()],
        retry_limit=3,
        retry_base_delay=0.0,
    )
    design = DesignMatrix(
        plan_id="p1",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 0})],
    )
    with pytest.raises(exc_cls, match="fatal error"):
        runner.run(design=design, dataset=[{"id": 1, "text": "hi"}])
    assert calls == 1

    # 3. CheckSuiteMetric judge_client fails fast on attempt 1 (no retries)
    calls = 0
    metric = CheckSuiteMetric(judge_client=_boom)
    with pytest.raises(exc_cls, match="fatal error"):
        metric.compute(
            "answer",
            input_data={
                "query": "hi",
                "checks": [{"kind": "llm_judge", "value": "Is it helpful?"}],
            },
        )
    assert calls == 1


def test_callable_llm_marks_value_error_non_retryable():
    calls = 0

    def _bad_val(_prompt: Any) -> str:
        nonlocal calls
        calls += 1
        raise ValueError("invalid argument")

    client = CallableLLM(_bad_val)
    resp = client.generate("hello")
    assert resp.error == "invalid argument"
    assert resp.metadata["exception_type"] == "ValueError"
    assert resp.metadata["retryable"] is False
    assert is_retryable_response(resp) is False

    # call_with_retry with is_retryable_response makes exactly 1 call
    calls = 0
    res = call_with_retry(
        lambda: client.generate("hello"),
        max_retries=3,
        base_delay=0.0,
        retry_if_result=is_retryable_response,
    )
    assert calls == 1
    assert res.error == "invalid argument"

    # CheckSuiteMetric makes 1 call (0 retries) on ValueError from judge_client
    calls = 0
    metric = CheckSuiteMetric(judge_client=_bad_val)
    score = metric.compute(
        "ans",
        input_data={
            "query": "q",
            "checks": [{"kind": "llm_judge", "value": "Rubric"}],
        },
    )
    assert calls == 1
    assert score != score  # NaN

    # TestSetGenerator batch loop stops immediately on non-retryable ValueError
    calls = 0
    f_set = FactorSet([Factor.binary("rule", level_1_content="Always greet.")])
    tmpl = PromptTemplate.from_factors(f_set, data_template="Input: {{ query }}")
    gen = TestSetGenerator(
        client=_bad_val,
        tagger_client=lambda _p: '{"tags": {}}',
        n_baseline_discovery=2,
        n_baseline_confirmation=0,
        n_per_factor_discovery=0,
        n_per_factor_confirmation=0,
        max_retries=3,
        retry_base_delay=0.0,
    )
    with pytest.warns(UserWarning, match="fell short"):
        gen.generate(
            template=tmpl,
            factors=f_set,
            factor_roles={"A": "global_scaffold"},
            freeze=False,
        )
    assert calls == 1


def test_litellm_preserves_retry_after_and_fails_fast_on_422(monkeypatch):
    class _FakeHTTPExc(Exception):
        def __init__(
            self, msg: str, *, status_code=None, response=None, retry_after=None
        ):
            super().__init__(msg)
            if status_code is not None:
                self.status_code = status_code
            if response is not None:
                self.response = response
            if retry_after is not None:
                self.retry_after = retry_after

    behavior = {"fn": None}

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = lambda **kw: behavior["fn"](**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    client = LiteLLMClient("gpt-4o-mini")

    # 1. PermissionError & ImportError propagate immediately
    for exc_cls in (PermissionError, ImportError):
        behavior["fn"] = lambda **_kw: (_ for _ in ()).throw(exc_cls("blocked"))
        with pytest.raises(exc_cls, match="blocked"):
            client.generate("hi")

    # 2. HTTP 422 fails fast (both direct status_code and nested response.status_code)
    calls = 0

    def _raise_422(**_kw):
        nonlocal calls
        calls += 1
        resp_obj = types.SimpleNamespace(status_code=422, headers={})
        raise _FakeHTTPExc("Unprocessable Entity", response=resp_obj)

    behavior["fn"] = _raise_422
    sleeps: List[float] = []
    resp_422 = call_with_retry(
        lambda: client.generate("hi"),
        max_retries=3,
        base_delay=1.0,
        retry_if_result=is_retryable_response,
        sleep_fn=sleeps.append,
    )
    assert calls == 1
    assert sleeps == []
    assert resp_422.metadata["status_code"] == 422
    assert resp_422.metadata["retryable"] is False
    assert resp_422.metadata["exception_type"].endswith("_FakeHTTPExc")

    # 3. HTTP 429 with numeric Retry-After header honored by call_with_retry
    attempt = 0

    def _rate_limit_numeric(**_kw):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            resp_obj = types.SimpleNamespace(
                status_code=429, headers={"Retry-After": "7"}
            )
            raise _FakeHTTPExc("Too Many Requests", status_code=429, response=resp_obj)
        return {"choices": [{"message": {"content": "ok-numeric"}}]}

    behavior["fn"] = _rate_limit_numeric
    sleeps.clear()
    resp_ok = call_with_retry(
        lambda: client.generate("hi"),
        max_retries=2,
        base_delay=0.1,
        max_delay=30.0,
        jitter=False,
        retry_if_result=is_retryable_response,
        sleep_fn=sleeps.append,
    )
    assert resp_ok.content == "ok-numeric"
    assert attempt == 2
    assert sleeps == [7.0]

    # 4. HTTP 429 with HTTP-date Retry-After header honored by call_with_retry
    attempt = 0
    future_dt = datetime.now(timezone.utc) + timedelta(seconds=12)
    http_date = email.utils.format_datetime(future_dt, usegmt=True)

    def _rate_limit_date(**_kw):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            resp_obj = types.SimpleNamespace(
                status_code=429, headers={"retry-after": http_date}
            )
            raise _FakeHTTPExc("Rate limited", status_code=429, response=resp_obj)
        return {"choices": [{"message": {"content": "ok-date"}}]}

    behavior["fn"] = _rate_limit_date
    sleeps.clear()
    resp_date = call_with_retry(
        lambda: client.generate("hi"),
        max_retries=2,
        base_delay=0.1,
        max_delay=30.0,
        jitter=False,
        retry_if_result=is_retryable_response,
        sleep_fn=sleeps.append,
    )
    assert resp_date.content == "ok-date"
    assert attempt == 2
    assert len(sleeps) == 1
    assert 5.0 <= sleeps[0] <= 15.0


def test_core_retry_helpers_status_code_and_retry_after():
    assert 422 in PERMANENT_HTTP_STATUS_CODES
    assert {400, 401, 403, 404, 422}.issubset(PERMANENT_HTTP_STATUS_CODES)

    # _extract_status_code across attribute shapes (ignoring bools)
    exc_resp = RuntimeError("fail")
    exc_resp.response = types.SimpleNamespace(status_code=422)  # type: ignore[attr-defined]
    assert _extract_status_code(exc_resp) == 422

    exc_bool = RuntimeError("fail")
    exc_bool.status_code = True  # type: ignore[attr-defined]
    exc_bool.response = types.SimpleNamespace(status=503)  # type: ignore[attr-defined]
    assert _extract_status_code(exc_bool) == 503

    # _extract_retry_after numeric, header mapping, header .get(), HTTP-date, invalid
    exc_num = RuntimeError("rl")
    exc_num.retry_after = "3.5"  # type: ignore[attr-defined]
    assert _extract_retry_after(exc_num) == pytest.approx(3.5)

    class _HeaderObj:
        def get(self, key: str):
            return "4" if key.lower() == "retry-after" else None

    exc_hdr_obj = RuntimeError("rl")
    exc_hdr_obj.response = types.SimpleNamespace(headers=_HeaderObj())  # type: ignore[attr-defined]
    assert _extract_retry_after(exc_hdr_obj) == pytest.approx(4.0)

    past_dt = datetime.now(timezone.utc) - timedelta(seconds=60)
    exc_past = RuntimeError("rl")
    exc_past.retry_after = email.utils.format_datetime(past_dt, usegmt=True)  # type: ignore[attr-defined]
    assert _extract_retry_after(exc_past) == 0.0

    exc_naive_date = RuntimeError("rl")
    exc_naive_date.retry_after = "Wed, 21 Oct 2015 07:28:00"  # type: ignore[attr-defined]
    assert _extract_retry_after(exc_naive_date) == 0.0

    exc_bad = RuntimeError("rl")
    exc_bad.retry_after = "not-a-date"  # type: ignore[attr-defined]
    assert _extract_retry_after(exc_bad) is None

    # extract_response_retry_after & max_delay cap in call_with_retry
    resp_rl = LLMResponse(
        error="429", metadata={"retry_after": 99.0, "status_code": 429}
    )
    assert extract_response_retry_after(resp_rl) == pytest.approx(99.0)
    assert is_retryable_response(resp_rl) is True
    assert is_retryable_response(LLMResponse(content="ok")) is False

    sleeps: List[float] = []
    n = 0

    def _flaky():
        nonlocal n
        n += 1
        return resp_rl if n == 1 else LLMResponse(content="done")

    out = call_with_retry(
        _flaky,
        max_retries=2,
        base_delay=0.1,
        max_delay=5.0,
        retry_if_result=is_retryable_response,
        sleep_fn=sleeps.append,
    )
    assert out.content == "done"
    assert sleeps == [5.0]


def test_rate_limit_coordinator_8_thread_429_backoff_no_thundering_herd():
    assert 429 in RATE_LIMIT_HTTP_STATUS_CODES
    assert 503 in RATE_LIMIT_HTTP_STATUS_CODES

    coord = RateLimitCoordinator(max_cooldown=5.0)
    state_lock = threading.Lock()
    first_429_ts: List[float] = []
    post_429_attempt_ts: List[float] = []
    fired_429 = False
    start_barrier = threading.Barrier(8)

    def _worker(worker_id: int) -> LLMResponse:
        # Worker 0 fires immediately to trip HTTP 429 + Retry-After: 0.2s;
        # sibling workers 1..7 arrive shortly after while cooldown is active.
        start_barrier.wait()
        if worker_id > 0:
            time.sleep(0.03)

        def _call() -> LLMResponse:
            nonlocal fired_429
            now = time.monotonic()
            with state_lock:
                if not fired_429:
                    fired_429 = True
                    first_429_ts.append(now)
                    return LLMResponse(
                        error="429 Too Many Requests",
                        metadata={"status_code": 429, "retry_after": 0.2},
                    )
                post_429_attempt_ts.append(now)
            return LLMResponse(content=f"ok-{worker_id}")

        return call_with_retry(
            _call,
            max_retries=2,
            base_delay=0.01,
            jitter=False,
            retry_if_result=is_retryable_response,
            rate_limiter=coord,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    assert len(first_429_ts) == 1
    assert [r.content for r in results] == [f"ok-{i}" for i in range(8)]
    assert len(post_429_attempt_ts) == 8
    t_429 = first_429_ts[0]
    # Every sibling and retrying worker waited for the shared 0.2s cooldown
    assert all(
        ts >= t_429 + 0.15 for ts in post_429_attempt_ts
    ), f"Thundering herd detected: t_429={t_429}, attempts={post_429_attempt_ts}"


def test_rate_limit_coordinator_rpm_pacing_clamping_and_runner_wiring():
    now_box = [100.0]
    sleeps: List[float] = []

    def _fake_mono() -> float:
        return now_box[0]

    def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now_box[0] += sec

    coord = RateLimitCoordinator(
        requests_per_minute=120.0,  # 0.5s interval
        max_cooldown=2.0,
        monotonic_fn=_fake_mono,
        sleep_fn=_fake_sleep,
    )
    assert coord.acquire() == 0.0
    assert coord.acquire() == pytest.approx(0.5)
    assert coord.acquire() == pytest.approx(0.5)
    assert sleeps == pytest.approx([0.5, 0.5])

    # Cooldown clamped to max_cooldown and pushes RPM pacing slot cleanly
    applied = coord.record_backoff(10.0)
    assert applied == pytest.approx(2.0)
    assert coord.cooldown_remaining() == pytest.approx(2.0)
    assert coord.record_backoff(0.0) == 0.0
    assert coord.record_backoff(-1.0) == 0.0
    assert coord.record_backoff(float("nan")) == 0.0
    assert coord.acquire() == pytest.approx(2.0)

    for bad_rpm in (0.0, -5.0, float("inf"), True):
        with pytest.raises(ValueError, match="requests_per_minute"):
            RateLimitCoordinator(requests_per_minute=bad_rpm)  # type: ignore[arg-type]
    for bad_cd in (-0.1, float("nan"), False):
        with pytest.raises(ValueError, match="max_cooldown"):
            RateLimitCoordinator(max_cooldown=bad_cd)  # type: ignore[arg-type]

    # ExperimentRunner forwards rate_limiter into call_with_retry
    runner_coord = RateLimitCoordinator(max_cooldown=5.0)
    attempts = 0

    def _flaky_503(_prompt: Any) -> LLMResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return LLMResponse(
                error="503 Service Unavailable",
                metadata={"status_code": 503, "retry_after": 0.02},
            )
        return LLMResponse(content="recovered")

    fset = FactorSet([Factor.binary("rule", level_1_content="Be brief.")])
    tmpl = PromptTemplate.from_factors(fset, data_template="{{ q }}")
    runner = ExperimentRunner(
        composer=PromptComposer(tmpl, fset),
        client=_flaky_503,
        evaluator=[ExactMatch()],
        retry_limit=2,
        retry_base_delay=0.0,
        rate_limiter=runner_coord,
    )
    design = DesignMatrix(
        plan_id="p_rl",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 1})],
    )
    res = runner.run(
        design=design, dataset=[{"id": 1, "q": "hi", "target": "recovered"}]
    )
    assert attempts == 2
    assert res.trials[0].raw_response == "recovered"
    assert res.trials[0].error is None


def test_no_duplicate_is_retryable_helpers_outside_core_retry():
    repo_root = Path(__file__).resolve().parent.parent
    pkg_root = repo_root / "prompt_prism"
    allowed = {
        (pkg_root / "core" / "retry.py").resolve(),
        (pkg_root / "agent" / "runner.py").resolve(),
    }
    offenders: List[str] = []
    for py_path in sorted(pkg_root.rglob("*.py")):
        if py_path.resolve() in allowed:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith(
                "_is_retryable"
            ):
                offenders.append(
                    f"{py_path.relative_to(repo_root)}:{node.lineno}:{node.name}"
                )
    assert offenders == [], f"Found duplicate _is_retryable helpers: {offenders}"
