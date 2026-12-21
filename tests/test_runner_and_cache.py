"""
Tests for Runner, Cache, and Client modules.
"""

import re

import pytest

from prompt_prism.core.factors import Factor, FactorSet
from prompt_prism.core.models import DesignMatrix, RunConfig
from prompt_prism.design.generators import FractionalFactorialGenerator
from prompt_prism.evaluation.metrics import ExactMatch
from prompt_prism.runner.cache import ResponseCache
from prompt_prism.runner.client import CallableLLM, LLMResponse
from prompt_prism.runner.runner import ExperimentRunner
from prompt_prism.template.composer import PromptComposer, PromptTemplate


def test_response_cache_memory():
    cache = ResponseCache(enabled=True)
    res = LLMResponse(content="Cached output", latency_ms=50.0)

    assert cache.get("test prompt") is None
    cache.set("test prompt", res)
    cached_res = cache.get("test prompt")
    assert cached_res is not None
    assert cached_res.content == "Cached output"


def test_response_cache_sqlite(tmp_path):
    db_path = tmp_path / "cache.db"
    cache = ResponseCache(db_path=db_path, enabled=True)
    res = LLMResponse(
        content="SQLite output", latency_ms=30.0, token_usage={"tokens": 10}
    )

    cache.set("prompt 1", res, params={"temp": 0.2})

    # Reload new cache instance from same db
    cache2 = ResponseCache(db_path=db_path, enabled=True)
    retrieved = cache2.get("prompt 1", params={"temp": 0.2})
    assert retrieved is not None
    assert retrieved.content == "SQLite output"
    assert retrieved.token_usage.get("tokens") == 10


def test_callable_llm_and_error_handling():
    def good_fn(prompt):
        return f"Response to: {prompt}"

    def error_fn(prompt):
        raise ValueError("API quota exceeded")

    client_good = CallableLLM(good_fn)
    resp = client_good.generate("hello")
    assert resp.content == "Response to: hello"
    assert resp.error is None

    client_err = CallableLLM(error_fn)
    resp_err = client_err.generate("hello")
    assert resp_err.error == "API quota exceeded"
    assert resp_err.content == ""


def test_experiment_runner_multithreaded():
    f1 = Factor.binary("f1", level_1_content="Feature 1")
    f_set = FactorSet([f1])
    tmpl = PromptTemplate.from_factors(f_set, data_template="Q: {{ q }}")
    composer = PromptComposer(tmpl, f_set)

    def simple_llm(p):
        return "42"

    runner = ExperimentRunner(
        composer=composer,
        client=simple_llm,
        evaluator=[ExactMatch()],
        max_workers=4,
    )

    design = DesignMatrix(
        plan_id="test_plan",
        factor_ids=["A"],
        runs=[
            RunConfig(run_id=1, factor_levels={"A": 0}),
            RunConfig(run_id=2, factor_levels={"A": 1}),
        ],
    )

    dataset = [
        {"id": 1, "q": "what is 6x7?", "target": "42"},
        {"id": 2, "q": "what is 21x2?", "target": "42"},
    ]
    results = runner.run(design=design, dataset=dataset)

    assert len(results.trials) == 4
    df = results.to_dataframe()
    assert len(df) == 4
    assert (df["exact_match"] == 1.0).all()


def test_runner_prompt_format_selection():
    # 1. Plain text template (no explicit roles)
    received_payloads = []

    def recording_client(p):
        received_payloads.append(p)
        return "OK"

    f1 = Factor.binary("f1", level_0_content="A", level_1_content="B")
    f_set = FactorSet([f1])
    tmpl_text = PromptTemplate.from_factors(f_set, data_template="Payload: {{ text }}")
    composer_text = PromptComposer(tmpl_text, f_set)

    runner_text = ExperimentRunner(
        composer=composer_text,
        client=recording_client,
        evaluator=[ExactMatch()],
    )
    design = DesignMatrix(
        plan_id="p1",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 0})],
    )
    res_text = runner_text.run(design=design, dataset=[{"id": 1, "text": "hello"}])

    assert len(received_payloads) == 1
    assert isinstance(received_payloads[0], str)
    assert isinstance(res_text.trials[0].prompt, str)
    assert "Payload: hello" in res_text.trials[0].prompt

    # 2. Chat messages template (explicit roles)
    received_chat_payloads = []

    def chat_recording_client(p):
        received_chat_payloads.append(p)
        return "OK"

    tmpl_chat = PromptTemplate()
    tmpl_chat.add_section(id="sys", content="System prompt", role="system")
    tmpl_chat.add_section(
        id="usr", content="User prompt: {{ text }}", role="user", interpolate=True
    )
    composer_chat = PromptComposer(tmpl_chat)

    runner_chat = ExperimentRunner(
        composer=composer_chat,
        client=chat_recording_client,
        evaluator=[ExactMatch()],
    )
    res_chat = runner_chat.run(design=design, dataset=[{"id": 1, "text": "chat"}])

    assert len(res_chat.trials) == 1
    assert len(received_chat_payloads) == 1
    assert isinstance(received_chat_payloads[0], list)
    assert received_chat_payloads[0][0]["role"] == "system"
    assert isinstance(res_chat.trials[0].prompt, list)
    assert res_chat.trials[0].prompt[1]["content"] == "User prompt: chat"


def test_runner_retry_limit_behavior():
    # 1. Soft failure (LLMResponse.error) that succeeds on retry
    calls = 0

    def flaky_soft_client(p):
        nonlocal calls
        calls += 1
        if calls == 1:
            return LLMResponse(content="", error="Rate limit exceeded")
        return LLMResponse(content="Success output")

    tmpl = PromptTemplate.from_factors([Factor.binary("A")])
    f_set = FactorSet([Factor.binary("A")])
    composer = PromptComposer(tmpl, f_set)

    runner = ExperimentRunner(
        composer=composer,
        client=flaky_soft_client,
        evaluator=[ExactMatch()],
        retry_limit=2,
    )
    design = DesignMatrix(
        plan_id="p1",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 0})],
    )
    res = runner.run(design=design, dataset=[{"id": 1, "text": "test"}])

    assert len(res.trials) == 1
    assert res.trials[0].error is None
    assert res.trials[0].raw_response == "Success output"
    assert calls == 2

    # 2. Hard failure (Exception raised) that succeeds on retry
    hard_calls = 0

    def flaky_hard_client(p):
        nonlocal hard_calls
        hard_calls += 1
        if hard_calls == 1:
            raise ConnectionError("Network reset")
        return "Recovered"

    runner_hard = ExperimentRunner(
        composer=composer,
        client=flaky_hard_client,
        evaluator=[ExactMatch()],
        retry_limit=2,
    )
    res_hard = runner_hard.run(design=design, dataset=[{"id": 1, "text": "test"}])
    assert len(res_hard.trials) == 1
    assert res_hard.trials[0].error is None
    assert res_hard.trials[0].raw_response == "Recovered"
    assert hard_calls == 2

    # 3. Persistent transient failure exhausts retries
    fail_calls = 0

    def always_fail_transient_client(p):
        nonlocal fail_calls
        fail_calls += 1
        raise ConnectionError("Transient outage")

    runner_fail = ExperimentRunner(
        composer=composer,
        client=always_fail_transient_client,
        evaluator=[ExactMatch()],
        retry_limit=2,
        retry_base_delay=0.0,
    )
    res_fail = runner_fail.run(design=design, dataset=[{"id": 1, "text": "test"}])
    assert len(res_fail.trials) == 1
    assert res_fail.trials[0].error == "Transient outage"
    assert fail_calls == 3  # 1 initial + 2 retries

    # 4. Permanent non-retryable ValueError fails fast without retrying
    perm_calls = 0

    def permanent_value_error_client(p):
        nonlocal perm_calls
        perm_calls += 1
        raise ValueError("Permanent failure")

    runner_perm = ExperimentRunner(
        composer=composer,
        client=permanent_value_error_client,
        evaluator=[ExactMatch()],
        retry_limit=2,
        retry_base_delay=0.0,
    )
    res_perm = runner_perm.run(design=design, dataset=[{"id": 1, "text": "test"}])
    assert len(res_perm.trials) == 1
    assert res_perm.trials[0].error == "Permanent failure"
    assert perm_calls == 1


@pytest.mark.legacy
def test_to_dataframe_surfaces_metadata():
    # R20: Trial.metadata is flattened into DataFrame columns without breaking ANOVA
    from prompt_prism.analysis.anova import ANOVAEngine
    from prompt_prism.core.models import ExperimentResults, Trial

    design = FractionalFactorialGenerator.from_plan_id("2(3-1)III")
    trials = []
    for run in design.runs:
        for s_id in range(4):
            trials.append(
                Trial(
                    trial_id=f"t_{run.run_id}_{s_id}",
                    run_id=run.run_id,
                    sample_id=s_id,
                    factor_levels=dict(run.factor_levels),
                    metrics={
                        "exact_match": (
                            1.0 if run.factor_levels.get("A", 0) == 1 else 0.0
                        )
                    },
                    metadata={
                        "combination": f"comb_{run.run_id}",
                        "judge_reasons.exact_match": (
                            "Matched exactly."
                            if run.factor_levels.get("A", 0) == 1
                            else "Mismatch"
                        ),
                    },
                )
            )
    exp_res = ExperimentResults(experiment_id="test_meta", design=design, trials=trials)
    df = exp_res.to_dataframe()

    assert "combination" in df.columns
    assert "judge_reasons.exact_match" in df.columns
    assert df["combination"].iloc[0] == "comb_1"

    # ANOVA should still fit cleanly on the resulting frame even with string metadata columns present
    with pytest.warns(DeprecationWarning, match="ANOVAEngine.run_anova"):
        anova_res = ANOVAEngine.run_anova(
            data=df,
            factor_cols=design.factor_ids,
            target_col="exact_match",
        )
    assert anova_res.r_squared > 0.9


def test_callable_llm_single_invoke_on_internal_typeerror_and_none_return():
    from prompt_prism.core.llm import CallableLLM as CoreCallableLLM
    from prompt_prism.core.llm import LLMClient as CoreLLMClient
    from prompt_prism.core.llm import LLMResponse as CoreLLMResponse
    from prompt_prism.runner.client import CallableLLM as RunnerCallableLLM
    from prompt_prism.runner.client import LLMClient as RunnerLLMClient
    from prompt_prism.runner.client import LLMResponse as RunnerLLMResponse

    assert CoreCallableLLM is RunnerCallableLLM
    assert CoreLLMClient is RunnerLLMClient
    assert CoreLLMResponse is RunnerLLMResponse
    assert not hasattr(CoreLLMClient, "agenerate")

    # Internal TypeError must NOT cause a duplicate invocation
    calls = 0

    def buggy_fn(prompt, temperature=0.0):
        nonlocal calls
        calls += 1
        return None + 1  # type: ignore[operator]

    client_buggy = CoreCallableLLM(buggy_fn)
    resp_buggy = client_buggy.generate("hello", temperature=0.5, ignored_kwarg=123)
    assert calls == 1
    assert resp_buggy.error is not None
    assert resp_buggy.content == ""

    # Filtered kwargs forwarded cleanly when accepted
    seen = {}

    def kw_fn(prompt, temperature=0.0):
        seen["prompt"] = prompt
        seen["temperature"] = temperature
        return "ok"

    resp_kw = CoreCallableLLM(kw_fn).generate("hi", temperature=0.3, extra="drop")
    assert resp_kw.content == "ok"
    assert seen == {"prompt": "hi", "temperature": 0.3}

    # None return handled cleanly as empty string (never "None")
    resp_none = CoreCallableLLM(lambda p: None).generate("hi")
    assert resp_none.error is None
    assert resp_none.content == ""
    assert resp_none.raw is None
    assert resp_none.token_usage["estimated_tokens"] == 0


def test_litellm_client_in_runner_with_default_timeout(monkeypatch):
    import sys
    import types

    import pytest

    from prompt_prism.runner import LiteLLMClient as RunnerPkgLiteLLM
    from prompt_prism.runner.client import LiteLLMClient
    from prompt_prism.testgen.loaders import LiteLLMClient as LoadersLiteLLM

    assert LiteLLMClient is RunnerPkgLiteLLM
    assert LiteLLMClient is LoadersLiteLLM

    captured = {}

    def _fake_completion(**kwargs):
        captured.update(kwargs)
        return {
            "choices": [{"message": {"content": "hello world"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = _fake_completion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    client = LiteLLMClient("gpt-4o-mini")
    assert client.timeout == 60.0
    resp = client.generate("Say hi")
    assert resp.error is None
    assert resp.content == "hello world"
    assert resp.token_usage == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }
    assert captured["model"] == "gpt-4o-mini"
    assert captured["timeout"] == 60.0
    assert captured["messages"] == [{"role": "user", "content": "Say hi"}]

    with pytest.raises(ValueError, match="timeout"):
        LiteLLMClient("gpt-4o-mini", timeout=0.0)


def test_version_module_and_lazy_evaluation_imports():
    import subprocess
    import sys

    from prompt_prism import __version__ as root_version
    from prompt_prism._version import __version__ as leaf_version

    assert root_version == leaf_version
    assert re.match(r"^\d+\.\d+\.\d+(?:[A-Za-z0-9.+-]*)?$", root_version)

    script = (
        "import sys, prompt_prism, prompt_prism.evaluation; "
        "assert 'prompt_prism.evaluation.deepeval_metrics' not in sys.modules; "
        "assert 'prompt_prism.evaluation.judge_cache' not in sys.modules; "
        "from prompt_prism.evaluation import CheckSpec, RESERVED_TEST_CASE_KEYS; "
        "assert 'checks' in RESERVED_TEST_CASE_KEYS"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_response_cache_metadata_format_isolation_wal_and_lifecycle(tmp_path):
    db_path = tmp_path / "resp_meta.db"
    chat_prompt = [{"role": "user", "content": "hello"}]
    text_prompt = str(chat_prompt)

    with ResponseCache(db_path=db_path, enabled=True) as cache:
        assert not hasattr(cache, "_memory_cache")
        assert cache._store is not None and cache._store._conn is not None
        mode = cache._store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        resp_chat = LLMResponse(
            content="chat-answer",
            raw={"id": "r1"},
            latency_ms=12.5,
            token_usage={"prompt_tokens": 3, "completion_tokens": 4},
            metadata={"provider": "test-chat", "finish_reason": "stop"},
        )
        resp_text = LLMResponse(
            content="text-answer",
            metadata={"provider": "test-text"},
        )
        cache.set(chat_prompt, resp_chat, params={"model_id": "m1"})
        cache.set(text_prompt, resp_text, params={"model_id": "m1"})

    assert cache._store._conn is None

    with ResponseCache(db_path=db_path, enabled=True) as cache2:
        got_chat = cache2.get(chat_prompt, params={"model_id": "m1"})
        got_text = cache2.get(text_prompt, params={"model_id": "m1"})
        assert got_chat is not None and got_text is not None
        assert got_chat.content == "chat-answer"
        assert got_chat.metadata == {"provider": "test-chat", "finish_reason": "stop"}
        assert got_text.content == "text-answer"
        assert got_text.metadata == {"provider": "test-text"}


def test_response_cache_8_worker_sqlite_concurrency_stress(tmp_path):
    import concurrent.futures

    db_path = tmp_path / "stress.db"
    with ResponseCache(db_path=db_path, enabled=True) as cache:

        def worker(tid: int) -> None:
            for i in range(30):
                prompt = [{"role": "user", "content": f"thread-{tid}-item-{i}"}]
                params = {"model_id": f"m-{tid % 2}", "run_params": {"temp": 0.0}}
                resp = LLMResponse(
                    content=f"out-{tid}-{i}",
                    latency_ms=float(i),
                    token_usage={"total_tokens": i + 1},
                    metadata={"tid": tid, "idx": i},
                )
                cache.set(prompt, resp, params=params, prompt_format="chat")
                got = cache.get(prompt, params=params, prompt_format="chat")
                assert got is not None
                assert got.content == f"out-{tid}-{i}"
                assert got.metadata == {"tid": tid, "idx": i}

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(worker, t) for t in range(8)]
            for f in futs:
                f.result()


def test_call_with_retry_backoff_retry_after_and_fast_fail():
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    import pytest

    from prompt_prism.core.retry import call_with_retry

    # 1. Transient error retries with exponential backoff and jitter
    sleeps = []
    attempts = 0

    def transient_fn():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError("reset")
        return "ok"

    res = call_with_retry(
        transient_fn,
        max_retries=3,
        base_delay=1.0,
        max_delay=10.0,
        jitter=True,
        sleep_fn=sleeps.append,
    )
    assert res == "ok"
    assert attempts == 3
    assert len(sleeps) == 2
    assert 0.5 <= sleeps[0] <= 1.0
    assert 1.0 <= sleeps[1] <= 2.0

    # 2. Retry-After numeric header and HTTP-date header (capped by max_delay)
    class RateLimitError(RuntimeError):
        def __init__(self, status_code, headers):
            super().__init__("rate limited")
            self.status_code = status_code
            self.response = type(
                "Resp", (), {"status_code": status_code, "headers": headers}
            )()

    ra_sleeps = []
    ra_calls = 0
    future_date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120))

    def ra_fn():
        nonlocal ra_calls
        ra_calls += 1
        if ra_calls == 1:
            raise RateLimitError(429, {"Retry-After": "2.5"})
        if ra_calls == 2:
            raise RateLimitError(429, {"retry-after": future_date})
        return "done"

    assert (
        call_with_retry(
            ra_fn,
            max_retries=3,
            base_delay=0.1,
            max_delay=5.0,
            jitter=False,
            sleep_fn=ra_sleeps.append,
        )
        == "done"
    )
    assert ra_sleeps == [2.5, 5.0]

    # 3. Fast-fail on permanent 4xx status codes (400, 401, 403, 404)
    for code in (400, 401, 403, 404):
        seen = 0

        def perm_http():
            nonlocal seen
            seen += 1
            raise RateLimitError(code, {})

        with pytest.raises(RateLimitError):
            call_with_retry(perm_http, max_retries=3, sleep_fn=lambda _: None)
        assert seen == 1

    # 4. Fast-fail on permanent Python exceptions
    for exc_cls in (PermissionError, ImportError, ValueError, TypeError):
        seen = 0

        def perm_exc():
            nonlocal seen
            seen += 1
            raise exc_cls("fatal")

        with pytest.raises(exc_cls):
            call_with_retry(perm_exc, max_retries=3, sleep_fn=lambda _: None)
        assert seen == 1


def test_runner_cross_model_and_run_params_cache_isolation(tmp_path):
    from prompt_prism.core.llm import LLMClient

    class RecordingClient(LLMClient):
        def __init__(self, model_id: str):
            self.model_id = model_id
            self.calls = []

        def generate(self, prompt, **kwargs):
            self.calls.append((prompt, dict(kwargs)))
            temp = kwargs.get("temperature", "default")
            return LLMResponse(content=f"{self.model_id}:t={temp}")

    fset = FactorSet([Factor.binary("a", level_1_content="Rule A")])
    tmpl = PromptTemplate.from_factors(fset, data_template="Q: {{ q }}")
    composer = PromptComposer(tmpl, fset)
    design = DesignMatrix(
        plan_id="p",
        factor_ids=["A"],
        runs=[
            RunConfig(run_id=1, factor_levels={"A": 1}, params={"temperature": 0.0}),
            RunConfig(run_id=2, factor_levels={"A": 1}, params={"temperature": 0.7}),
        ],
    )
    dataset = [{"id": 1, "q": "hello", "target": "ok"}]

    with ResponseCache(db_path=tmp_path / "shared.db") as cache:
        c_a = RecordingClient("model-a")
        c_b = RecordingClient("model-b")

        res_a = ExperimentRunner(
            composer=composer, client=c_a, evaluator=[ExactMatch()], cache=cache
        ).run(design=design, dataset=dataset)
        res_b = ExperimentRunner(
            composer=composer, client=c_b, evaluator=[ExactMatch()], cache=cache
        ).run(design=design, dataset=dataset)
        # Re-run model-a -> should hit cache (0 new calls)
        res_a_cached = ExperimentRunner(
            composer=composer, client=c_a, evaluator=[ExactMatch()], cache=cache
        ).run(design=design, dataset=dataset)

    assert [t.raw_response for t in res_a.trials] == [
        "model-a:t=0.0",
        "model-a:t=0.7",
    ]
    assert [t.raw_response for t in res_b.trials] == [
        "model-b:t=0.0",
        "model-b:t=0.7",
    ]
    assert [t.raw_response for t in res_a_cached.trials] == [
        "model-a:t=0.0",
        "model-a:t=0.7",
    ]
    assert len(c_a.calls) == 2
    assert len(c_b.calls) == 2
    assert c_a.calls[0][1] == {"temperature": 0.0}
    assert c_a.calls[1][1] == {"temperature": 0.7}


def test_runner_cache_errors_do_not_discard_or_retry_llm_responses():
    import sqlite3
    import warnings

    class BrokenCache:
        def get(self, prompt, params=None):
            raise sqlite3.OperationalError("database is locked (read)")

        def set(self, prompt, response, params=None):
            raise sqlite3.OperationalError("database is locked (write)")

    llm_calls = 0

    def paid_llm(prompt):
        nonlocal llm_calls
        llm_calls += 1
        return "expensive-valid-answer"

    fset = FactorSet([Factor.binary("a", level_1_content="Rule")])
    tmpl = PromptTemplate.from_factors(fset, data_template="{{ q }}")
    design = DesignMatrix(
        plan_id="p",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 1})],
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = ExperimentRunner(
            composer=PromptComposer(tmpl, fset),
            client=paid_llm,
            evaluator=[ExactMatch()],
            cache=BrokenCache(),  # type: ignore[arg-type]
            retry_limit=2,
            retry_base_delay=0.0,
        ).run(
            design=design,
            dataset=[{"id": 1, "q": "hi", "target": "expensive-valid-answer"}],
        )

    assert llm_calls == 1
    assert res.trials[0].error is None
    assert res.trials[0].raw_response == "expensive-valid-answer"
    assert res.trials[0].metrics["exact_match"] == 1.0
    assert len([w for w in caught if issubclass(w.category, UserWarning)]) >= 2


def test_runner_mode_override_sample_id_guard_numeric_sort_and_passthrough():
    received = []

    def text_only_llm(prompt):
        received.append(prompt)
        return "42"

    fset = FactorSet([Factor.binary("a", level_1_content="Rule")])
    # Explicit mode="text" overrides system_prompt role="system"
    tmpl = PromptTemplate.from_factors(
        fset, system_prompt="System header", data_template="Q: {{ q }}", mode="text"
    )
    design = DesignMatrix(
        plan_id="p",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 1})],
    )
    dataset = [
        {"id": 10, "q": "ten", "target": "42", "env_id": "ref", "custom_tag": "x10"},
        {"id": 2, "q": "two", "target": "42", "env_id": "fmt_ws", "group_id": "g2"},
        {"id": None, "q": "none_id", "target": "42", "env_id": "ref"},
        {"id": float("nan"), "q": "nan_id", "target": "42", "env_id": "ref"},
        {"id": 1, "q": "one", "target": "42", "env_id": "ref"},
    ]

    res = ExperimentRunner(
        composer=PromptComposer(tmpl, fset),
        client=text_only_llm,
        evaluator=[ExactMatch()],
        max_workers=2,
        passthrough_cols=["custom_tag"],
    ).run(design=design, dataset=dataset)

    assert all(isinstance(p, str) for p in received)
    assert all(isinstance(t.prompt, str) for t in res.trials)
    # None -> fallback idx 2, NaN -> fallback idx 3, sorted numerically: [1, 2, 2, 3, 10]
    assert [t.sample_id for t in res.trials] == [1, 2, 2, 3, 10]
    by_q = {t.prompt.split("Q: ")[-1]: t for t in res.trials}
    assert by_q["ten"].metadata["env_id"] == "ref"
    assert by_q["ten"].metadata["custom_tag"] == "x10"
    assert by_q["two"].metadata["env_id"] == "fmt_ws"
    assert by_q["two"].metadata["group_id"] == "g2"


def test_experiment_run_to_diagnose_with_env_col_end_to_end():
    from prompt_prism.experiment import Experiment

    factors = [
        Factor.binary("stabilizer", level_0_content="", level_1_content="STAB_RULE"),
        Factor.binary("dead_clause", level_0_content="", level_1_content="DEAD_RULE"),
    ]
    exp = Experiment.from_factors(
        factors=factors,
        system_prompt="Answer concisely.",
        data_template="Item: {{ text }}",
        metrics=[ExactMatch()],
        target_metric="exact_match",
    )

    dataset = []
    for i in range(12):
        dataset.append(
            {
                "id": f"s{i}",
                "text": f"clean_{i}",
                "target": "ok",
                "env_id": "ref",
            }
        )
        dataset.append(
            {
                "id": f"s{i}",
                "text": f"pert_{i}",
                "target": "ok",
                "env_id": "fmt_delimiter",
            }
        )

    def mock_client(prompt):
        p = str(prompt)
        if "pert_" in p and "STAB_RULE" not in p:
            return "wrong"
        return "ok"

    results = exp.run(dataset=dataset, client=mock_client, max_workers=2)
    df = results.to_dataframe()
    assert "env_id" in df.columns
    assert set(df["env_id"].unique()) == {"ref", "fmt_delimiter"}

    audit = exp.diagnose(env_col="env_id", ref_env="ref")
    assert len(audit.factors) == 2
    by_id = {f.factor_id: f for f in audit.factors}
    assert by_id["A"].stability_verdict == "STABILIZING"


def test_runner_fatal_errors_propagate_and_cancel_pending_futures():
    import pytest

    from prompt_prism.core.llm import LLMClient
    from prompt_prism.evaluation.evaluator import Evaluator
    from prompt_prism.evaluation.metrics import CustomMetric

    fset = FactorSet([Factor.binary("a", level_1_content="Rule")])
    tmpl = PromptTemplate.from_factors(fset, data_template="{{ q }}")
    composer = PromptComposer(tmpl, fset)
    design = DesignMatrix(
        plan_id="p",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 1})],
    )
    dataset = [{"id": i, "q": f"item_{i}", "target": "ok"} for i in range(10)]

    # 1. PermissionError from client propagates immediately and cancels remaining trials
    for fatal_cls in (PermissionError, ImportError):
        calls = 0

        class FatalClient(LLMClient):
            def generate(self, prompt, **kwargs):
                nonlocal calls
                calls += 1
                raise fatal_cls("hard stop")

        runner = ExperimentRunner(
            composer=composer,
            client=FatalClient(),
            evaluator=[ExactMatch()],
            max_workers=1,
            retry_limit=2,
            retry_base_delay=0.0,
        )
        with pytest.raises(fatal_cls, match="hard stop"):
            runner.run(design=design, dataset=dataset)
        assert calls == 1

    # 2. Evaluator(on_error="raise") propagates metric exception and cancels remaining trials
    eval_calls = 0

    def exploding_metric(pred, target=None, **kw):
        nonlocal eval_calls
        eval_calls += 1
        raise RuntimeError("judge crashed")

    runner_eval = ExperimentRunner(
        composer=composer,
        client=lambda p: "ok",
        evaluator=Evaluator(
            [CustomMetric(exploding_metric, name="boom")], on_error="raise"
        ),
        max_workers=1,
    )
    with pytest.raises(RuntimeError, match="judge crashed"):
        runner_eval.run(design=design, dataset=dataset)
    assert eval_calls == 1

    # 3. SSTI SecurityError during prompt composition propagates immediately
    from jinja2.sandbox import SecurityError

    ssti_tmpl = PromptTemplate.from_factors(
        fset, data_template="{{ ''.__class__.__mro__[1].__subclasses__() }}"
    )
    runner_ssti = ExperimentRunner(
        composer=PromptComposer(ssti_tmpl, fset),
        client=lambda p: "ok",
        evaluator=[ExactMatch()],
        max_workers=1,
    )
    with pytest.raises(SecurityError):
        runner_ssti.run(design=design, dataset=dataset)


def test_sqlite_kv_cache_raise_on_error_init_get_set_close_and_compat(tmp_path):
    import os
    import sqlite3
    import warnings

    import pytest

    from prompt_prism.core.sqlite_kv import SQLiteKVCache

    # 1. Corrupt DB file on init: raises sqlite3.Error when raise_on_error=True, warns when False
    corrupt_path = tmp_path / "corrupt.db"
    corrupt_path.write_bytes(b"definitely-not-a-valid-sqlite-database-header!!!")

    with pytest.raises(sqlite3.Error):
        SQLiteKVCache(db_path=corrupt_path, raise_on_error=True)

    with warnings.catch_warnings(record=True) as caught_init:
        warnings.simplefilter("always")
        lenient_corrupt = SQLiteKVCache(db_path=corrupt_path, raise_on_error=False)
        assert lenient_corrupt.get_json("k1") is None
        lenient_corrupt.set_json("k1", {"a": 1})
        lenient_corrupt.close()
    assert any(issubclass(w.category, UserWarning) for w in caught_init)

    # 2. Unwritable / read-only parent directory on init (skip chmod check only if running as root)
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        ro_dir = tmp_path / "ro_dir"
        ro_dir.mkdir()
        os.chmod(ro_dir, 0o555)
        try:
            with pytest.raises(sqlite3.Error):
                SQLiteKVCache(
                    db_path=ro_dir / "nested" / "cache.db", raise_on_error=True
                )
            with warnings.catch_warnings(record=True) as caught_ro_init:
                warnings.simplefilter("always")
                c_ro = SQLiteKVCache(
                    db_path=ro_dir / "nested" / "cache.db", raise_on_error=False
                )
                assert c_ro.get_json("k") is None
                c_ro.close()
            assert any(issubclass(w.category, UserWarning) for w in caught_ro_init)
        finally:
            os.chmod(ro_dir, 0o755)

    # 3. Read-only connection write failure (PRAGMA query_only = ON works regardless of UID)
    ro_db = tmp_path / "readonly_query_only.db"
    strict_ro = SQLiteKVCache(db_path=ro_db, raise_on_error=True)
    strict_ro.set_json("seed", {"ok": True})
    assert strict_ro._conn is not None
    strict_ro._conn.execute("PRAGMA query_only = ON;")
    with pytest.raises(sqlite3.OperationalError):
        strict_ro.set_json("blocked", {"ok": False})
    # Reads still succeed on query_only connection
    assert strict_ro.get_json("seed") == {"ok": True}
    strict_ro.close()

    lenient_ro = SQLiteKVCache(db_path=ro_db, raise_on_error=False)
    assert lenient_ro._conn is not None
    lenient_ro._conn.execute("PRAGMA query_only = ON;")
    with warnings.catch_warnings(record=True) as caught_ro_write:
        warnings.simplefilter("always")
        lenient_ro.set_json("blocked2", {"ok": False})
    assert len([w for w in caught_ro_write if issubclass(w.category, UserWarning)]) == 1
    lenient_ro.close()

    # 4. Dropped table: get/set/query_one raise sqlite3.Error when raise_on_error=True
    drop_db = tmp_path / "dropped.db"
    strict_drop = SQLiteKVCache(db_path=drop_db, raise_on_error=True)
    assert strict_drop._conn is not None
    strict_drop._conn.execute("DROP TABLE kv_cache")
    strict_drop._conn.commit()
    with pytest.raises(sqlite3.OperationalError):
        strict_drop.get_json("k")
    with pytest.raises(sqlite3.OperationalError):
        strict_drop.set_json("k", {"v": 1})
    with pytest.raises(sqlite3.OperationalError):
        strict_drop.query_one(
            "SELECT value_json FROM kv_cache WHERE cache_key = ?", ("k",)
        )
    strict_drop.close()

    # 5. Corrupt JSON row raises sqlite3.DataError (subclass of sqlite3.Error) when raise_on_error=True
    bad_json_db = tmp_path / "bad_json.db"
    strict_bad = SQLiteKVCache(db_path=bad_json_db, raise_on_error=True)
    assert strict_bad._conn is not None
    strict_bad._conn.execute(
        "INSERT INTO kv_cache (cache_key, value_json) VALUES (?, ?)",
        ("corrupt_key", "{not-valid-json"),
    )
    strict_bad._conn.commit()
    with pytest.raises(sqlite3.Error):
        strict_bad.get_json("corrupt_key")
    strict_bad.close()

    lenient_bad = SQLiteKVCache(db_path=bad_json_db, raise_on_error=False)
    assert lenient_bad.get_json("corrupt_key") is None
    lenient_bad.close()

    # 6. close() failure raises sqlite3.Error when raise_on_error=True, swallowed when False
    class _FailingCloseConn:
        def close(self) -> None:
            raise sqlite3.OperationalError(
                "unable to close due to unfinalized statements"
            )

    strict_close = SQLiteKVCache(
        db_path=tmp_path / "close_strict.db", raise_on_error=True
    )
    real_conn = strict_close._conn
    assert real_conn is not None
    real_conn.close()
    strict_close._conn = _FailingCloseConn()  # type: ignore[assignment]
    with pytest.raises(sqlite3.OperationalError, match="unfinalized"):
        strict_close.close()
    assert strict_close._conn is None

    # Operating after close() raises sqlite3.ProgrammingError when raise_on_error=True
    with pytest.raises(sqlite3.ProgrammingError):
        strict_close.get_json("after_close")
    with pytest.raises(sqlite3.ProgrammingError):
        strict_close.set_json("after_close", {"v": 1})
    with pytest.raises(sqlite3.ProgrammingError):
        strict_close.table_exists("kv_cache")
    with pytest.raises(sqlite3.ProgrammingError):
        strict_close.query_one("SELECT 1")

    lenient_close = SQLiteKVCache(
        db_path=tmp_path / "close_lenient.db", raise_on_error=False
    )
    real_conn2 = lenient_close._conn
    assert real_conn2 is not None
    real_conn2.close()
    lenient_close._conn = _FailingCloseConn()  # type: ignore[assignment]
    lenient_close.close()  # Must not raise
    assert lenient_close._conn is None
    assert lenient_close.get_json("after_close") is None
    lenient_close.set_json("after_close", {"v": 1})


def test_response_cache_raise_on_error_and_runner_propagation(tmp_path):
    import sqlite3
    import warnings

    import pytest

    # 1. Corrupt DB raises on ResponseCache(..., raise_on_error=True), warns when False
    corrupt_db = tmp_path / "corrupt_resp.db"
    corrupt_db.write_bytes(b"not-a-sqlite-file")

    with pytest.raises(sqlite3.Error):
        ResponseCache(db_path=corrupt_db, enabled=True, raise_on_error=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lenient = ResponseCache(db_path=corrupt_db, enabled=True, raise_on_error=False)
        assert lenient.get("hello") is None
        lenient.set("hello", LLMResponse(content="world"))
        lenient.close()
    assert any(issubclass(w.category, UserWarning) for w in caught)

    # 2. Disabled cache does not touch disk even with raise_on_error=True
    disabled = ResponseCache(db_path=corrupt_db, enabled=False, raise_on_error=True)
    assert disabled.get("hello") is None
    disabled.set("hello", LLMResponse(content="world"))
    disabled.close()

    # 3. Read-only write & dropped-table read raise sqlite3.Error on ResponseCache(raise_on_error=True)
    db_path = tmp_path / "strict_resp.db"
    cache = ResponseCache(db_path=db_path, enabled=True, raise_on_error=True)
    assert cache.raise_on_error is True
    assert cache._store is not None and cache._store._conn is not None
    cache._store._conn.execute("PRAGMA query_only = ON;")
    with pytest.raises(sqlite3.OperationalError):
        cache.set("p1", LLMResponse(content="ans"))
    cache._store._conn.execute("PRAGMA query_only = OFF;")
    cache._store._conn.execute("DROP TABLE response_kv")
    cache._store._conn.commit()
    with pytest.raises(sqlite3.OperationalError):
        cache.get("p1")

    # 4. ExperimentRunner propagates sqlite3.Error when cache.raise_on_error=True
    fset = FactorSet([Factor.binary("a", level_1_content="Rule")])
    tmpl = PromptTemplate.from_factors(fset, data_template="{{ q }}")
    design = DesignMatrix(
        plan_id="p",
        factor_ids=["A"],
        runs=[RunConfig(run_id=1, factor_levels={"A": 1})],
    )
    runner = ExperimentRunner(
        composer=PromptComposer(tmpl, fset),
        client=lambda p: "ok",
        evaluator=[ExactMatch()],
        cache=cache,
        max_workers=1,
    )
    with pytest.raises(sqlite3.OperationalError):
        runner.run(design=design, dataset=[{"id": 1, "q": "hi", "target": "ok"}])
    cache.close()


def test_sqlite_kv_cache_degrades_to_working_lru_and_enforces_readonly_query_one(
    tmp_path,
):
    import os
    import sqlite3
    import warnings

    from prompt_prism.core.sqlite_kv import SQLiteKVCache

    # 1. Corrupt or unwritable db_path with raise_on_error=False degrades to bounded in-memory LRU
    corrupt_path = tmp_path / "corrupt_lru.db"
    corrupt_path.write_bytes(b"not-a-sqlite-database")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        degraded = SQLiteKVCache(
            db_path=corrupt_path, max_memory_entries=2, raise_on_error=False
        )
    assert any(
        issubclass(w.category, UserWarning) and "in-memory LRU" in str(w.message)
        for w in caught
    )
    degraded.set_json("k1", {"v": 1})
    degraded.set_json("k2", {"v": 2})
    assert degraded.get_json("k1") == {"v": 1}  # promotes k1 to MRU
    degraded.set_json("k3", {"v": 3})  # evicts k2
    assert degraded.get_json("k2") is None
    assert degraded.get_json("k1") == {"v": 1}
    assert degraded.get_json("k3") == {"v": 3}
    degraded.close()
    assert degraded.get_json("k1") is None
    degraded.set_json("k4", {"v": 4})
    assert degraded.get_json("k4") is None

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        ro_dir = tmp_path / "ro_lru_dir"
        ro_dir.mkdir()
        os.chmod(ro_dir, 0o555)
        try:
            with warnings.catch_warnings(record=True) as caught_ro:
                warnings.simplefilter("always")
                ro_cache = SQLiteKVCache(
                    db_path=ro_dir / "nested" / "cache.db",
                    max_memory_entries=3,
                    raise_on_error=False,
                )
            assert any(
                issubclass(w.category, UserWarning)
                and "in-memory LRU" in str(w.message)
                for w in caught_ro
            )
            ro_cache.set_json("alpha", {"ok": True})
            assert ro_cache.get_json("alpha") == {"ok": True}
            ro_cache.close()
        finally:
            os.chmod(ro_dir, 0o755)

    # 2. In-memory cache post-close raises ProgrammingError when raise_on_error=True
    strict_mem = SQLiteKVCache(db_path=None, raise_on_error=True)
    strict_mem.set_json("a", {"x": 1})
    assert strict_mem.get_json("a") == {"x": 1}
    strict_mem.close()
    with pytest.raises(sqlite3.ProgrammingError):
        strict_mem.get_json("a")
    with pytest.raises(sqlite3.ProgrammingError):
        strict_mem.set_json("a", {"x": 2})

    # 3. query_one() rejects non-SELECT or multi-statement SQL with ValueError and runs query_only
    db_path = tmp_path / "readonly_guard.db"
    with SQLiteKVCache(db_path=db_path, raise_on_error=True) as kv:
        kv.set_json("seed", {"n": 42})
        for bad_sql in (
            "DELETE FROM kv_cache",
            "UPDATE kv_cache SET value_json = '{}'",
            "INSERT INTO kv_cache (cache_key, value_json) VALUES ('x', '{}')",
            "DROP TABLE kv_cache",
            "PRAGMA journal_mode=DELETE",
            "SELECT 1; DELETE FROM kv_cache",
            "SELECTIVE 1",
            "",
        ):
            with pytest.raises(ValueError, match="SELECT"):
                kv.query_one(bad_sql)

        row = kv.query_one(
            "  select value_json FROM kv_cache WHERE cache_key = ?", ("seed",)
        )
        assert row is not None and row[0] == '{"n": 42}'
        # PRAGMA query_only is restored to OFF after query_one so subsequent writes succeed
        kv.set_json("after_select", {"n": 43})
        assert kv.get_json("after_select") == {"n": 43}


def test_cli_client_loader_layering_and_runner_loader_contract(monkeypatch):
    import ast
    import sys
    import types
    import warnings
    from pathlib import Path

    from prompt_prism.cli.client_loader import load_client_from_spec as cli_load
    from prompt_prism.cli.client_loader import resolve_cli_client as cli_resolve
    from prompt_prism.runner.client import LiteLLMClient
    from prompt_prism.runner.loader import load_client_from_spec as runner_load
    from prompt_prism.runner.loader import resolve_cli_client as runner_resolve
    from prompt_prism.testgen.loaders import load_client_from_spec as deprecated_load
    from prompt_prism.testgen.loaders import resolve_cli_client as deprecated_resolve

    # 1. AST check: cli/client_loader.py must NOT import testgen anywhere
    repo_root = Path(__file__).resolve().parent.parent
    cli_loader_path = repo_root / "prompt_prism" / "cli" / "client_loader.py"
    tree = ast.parse(
        cli_loader_path.read_text(encoding="utf-8"), filename=str(cli_loader_path)
    )
    imported_modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    assert not any(
        "testgen" in mod for mod in imported_modules
    ), f"Layering inversion found in cli/client_loader.py: {imported_modules}"
    assert any("runner.loader" in mod for mod in imported_modules)

    # 2. Single canonical resolve_cli_client(..., temperature=0.2) path
    fake_litellm = types.SimpleNamespace(
        completion=lambda **kw: {"choices": [{"message": {"content": "ok"}}]}
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    c_runner = runner_resolve(model="gpt-4o-mini", temperature=0.2)
    c_cli = cli_resolve(model="gpt-4o-mini", temperature=0.2)
    assert isinstance(
        c_runner, LiteLLMClient
    ) and c_runner.temperature == pytest.approx(0.2)
    assert isinstance(c_cli, LiteLLMClient) and c_cli.temperature == pytest.approx(0.2)

    for bad_temp in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="temperature"):
            runner_resolve(model="gpt-4o-mini", temperature=bad_temp)  # type: ignore[arg-type]

    # 3. testgen.loaders shims emit DeprecationWarning and delegate cleanly
    with warnings.catch_warnings(record=True) as w_resolve:
        warnings.simplefilter("always")
        c_dep = deprecated_resolve(model="gpt-4o-mini", temperature=0.3)
    assert isinstance(c_dep, LiteLLMClient) and c_dep.temperature == pytest.approx(0.3)
    assert any(issubclass(w.category, DeprecationWarning) for w in w_resolve)

    with warnings.catch_warnings(record=True) as w_load:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="module.path:callable"):
            deprecated_load("missing_colon")
    assert any(issubclass(w.category, DeprecationWarning) for w in w_load)
    with pytest.raises(ValueError, match="module.path:callable"):
        runner_load("missing_colon")
    with pytest.raises(ValueError, match="module.path:callable"):
        cli_load("missing_colon")


def test_factor_position_none_default_and_required_data_variables_skips_literal():
    f1 = Factor.binary("first", level_1_content="Rule 1")
    f2 = Factor.binary("second", level_1_content="Rule 2")
    f3 = Factor.demo("demo_1", user_content="u", assistant_content="a")
    f_explicit = Factor.binary("pinned", level_1_content="Pinned", position=0)

    assert f1.position is None
    assert f2.position is None
    assert f3.position is None
    assert f_explicit.position == 0

    tmpl = PromptTemplate.from_factors(
        [f1, f2],
        system_prompt="System header with literal $100 and {{ json_literal }}",
        data_template="Query: {{ user_query }}",
    )
    assert [(s.id, s.position) for s in tmpl.sections] == [
        ("system_static", 0),
        ("first", 1),
        ("second", 2),
        ("data_payload", 3),
    ]

    # Literal sections (interpolate=False) must NOT produce false-positive required vars
    tmpl.add_section(
        id="literal_pricing",
        content="Price is $100 or $USD_AMOUNT; return {{ json_example }}",
        interpolate=False,
    )
    assert tmpl.required_data_variables([f1, f2]) == {"user_query"}
    assert tmpl.required_data_variables([f1, f2], include_literal=True) == {
        "user_query",
        "json_literal",
        "json_example",
    }
