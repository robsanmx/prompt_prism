import math

from prompt_prism.evaluation.evaluator import Evaluator
from prompt_prism.evaluation.metrics import (
    CustomMetric,
    ExactMatch,
    F1Score,
    JSONValidation,
    KeyValuesExtractionOverlap,
    LevenshteinSimilarity,
    RegexMatch,
)


def test_exact_match():
    em = ExactMatch(case_sensitive=False, strip=True)
    assert em.compute("Paris", "paris") == 1.0
    assert em.compute("Paris ", "paris") == 1.0
    assert em.compute("London", "paris") == 0.0


def test_f1_score():
    f1 = F1Score()
    assert f1.compute("the quick brown fox", "the fast brown fox") > 0.6
    assert f1.compute("exact same text", "exact same text") == 1.0
    assert f1.compute("completely different", "apples oranges") == 0.0


def test_json_validation():
    jv = JSONValidation(required_keys=["brand", "color"])
    assert jv.compute('{"brand": "Nike", "color": "red"}') == 1.0
    assert jv.compute('```json\n{"brand": "Nike", "color": "red"}\n```') == 1.0
    assert jv.compute('{"brand": "Nike"}') == 0.5
    assert jv.compute("Not json") == 0.0


def test_extraction_overlap():
    overlap = KeyValuesExtractionOverlap()
    pred = {"brand": "Nike", "model": "Air Max", "extra": "123"}
    target = {"brand": "Nike", "model": "Air Max", "size": "42"}

    score = overlap.compute(pred, target)
    assert 0.65 < score < 0.75  # P = 2/3, R = 2/3, F1 = 2/3 ≈ 0.667


def test_levenshtein_similarity():
    lev = LevenshteinSimilarity()
    assert lev.compute("kitten", "sitting") > 0.5
    assert lev.compute("same", "same") == 1.0
    assert lev.compute("", "") == 1.0
    assert lev.compute("abc", "") == 0.0
    assert lev.compute("", "abc") == 0.0
    assert lev.compute("disjoint", "xyz") == 0.0
    assert lev.compute("café", "cafe") == 0.75

    # Test long strings in O(min(N, M)) linear space without multi-second overhead
    import tracemalloc

    s1 = "a" * 500
    s2 = "a" * 499 + "b"
    tracemalloc.start()
    try:
        score_long = lev.compute(s1, s2)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert score_long == 499 / 500
    assert peak_bytes < 128 * 1024


def test_json_validation_dict_and_embedded():
    jv = JSONValidation(required_keys=["brand", "color"])
    # Dict input without str() round-trip failure
    assert jv.compute({"brand": "Nike", "color": "red"}) == 1.0
    assert jv.compute({"brand": "Nike"}) == 0.5

    # List input
    jv_no_keys = JSONValidation()
    assert jv_no_keys.compute([1, 2, 3]) == 1.0
    assert jv_no_keys.compute("[1, 2, 3]") == 1.0

    # JSON embedded in prose
    prose_json = 'Here is the extracted data: {"brand": "Nike", "color": "red"} and additional notes.'
    assert jv.compute(prose_json) == 1.0


def test_metric_modes_and_validation():
    import pytest

    with pytest.raises(ValueError, match="Unknown mode"):
        F1Score(mode="invalid_mode")

    with pytest.raises(ValueError, match="Unknown mode"):
        KeyValuesExtractionOverlap(mode="invalid_mode")

    overlap = KeyValuesExtractionOverlap(mode="precision")
    pred = {"brand": "Nike", "model": "Air Max", "extra": "123"}
    target = {"brand": "Nike", "model": "Air Max", "size": "42"}
    assert overlap.compute(pred, target) == 2 / 3


def test_custom_metric_introspection_and_errors():
    import pytest

    # score_fn deprecated alias
    with pytest.deprecated_call():
        cm_dep = CustomMetric(score_fn=lambda p: 1.0)
        assert cm_dep.compute("test") == 1.0

    # Missing callable raises TypeError
    with pytest.raises(TypeError, match="missing required argument"):
        CustomMetric()

    # User TypeError inside fn propagates without double-invocation
    call_count = 0

    def failing_fn(pred, target=None):
        nonlocal call_count
        call_count += 1
        raise TypeError("Custom user error inside metric function")

    cm_fail = CustomMetric(failing_fn)
    with pytest.raises(TypeError, match="Custom user error inside metric function"):
        cm_fail.compute("p", "t")
    assert call_count == 1

    # Context passing with various signatures
    seen = {}

    def sig1(pred, context=None):
        seen["sig1"] = context
        return 1.0

    CustomMetric(sig1).compute("p", input_data={"key": "val1"})
    assert seen["sig1"] == {"key": "val1"}

    def sig2(pred, target, input_data=None):
        seen["sig2"] = input_data
        return 1.0

    CustomMetric(sig2).compute("p", "t", input_data={"key": "val2"})
    assert seen["sig2"] == {"key": "val2"}

    def sig3(pred, target=None, **kwargs):
        seen["sig3"] = kwargs.get("input_data")
        return 1.0

    CustomMetric(sig3).compute("p", "t", input_data={"key": "val3"})
    assert seen["sig3"] == {"key": "val3"}

    # Keyword-only signature
    def sig_kw(pred, *, target=None, input_data=None):
        seen["sig_kw"] = (pred, target, input_data)
        return 0.88

    res_kw = CustomMetric(sig_kw).compute("p", "t", input_data={"k": "v"})
    assert res_kw == 0.88
    assert seen["sig_kw"] == ("p", "t", {"k": "v"})

    # Positional-only signature
    def sig_pos(pred, target, /):
        seen["sig_pos"] = (pred, target)
        return 0.77

    res_pos = CustomMetric(sig_pos).compute("p", "t", input_data={"k": "v"})
    assert res_pos == 0.77
    assert seen["sig_pos"] == ("p", "t")


def test_evaluator_suite():
    evaluator = Evaluator(
        [
            ExactMatch(),
            F1Score(),
            JSONValidation(),
            CustomMetric(
                lambda pred, target: len(str(pred)) / 100.0, name="length_ratio"
            ),
        ]
    )

    scores = evaluator.evaluate(
        prediction='{"name": "test"}',
        target='{"name": "test"}',
    )
    assert scores["exact_match"] == 1.0
    assert scores["json_validity"] == 1.0
    assert "length_ratio" in scores


def test_evaluator_concurrent_thread_isolated_errors():
    # R25: Concurrent evaluate calls across threads see only their own thread-local errors
    import concurrent.futures

    def thread_flaky_fn(pred, target=None, input_data=None):
        thread_id = input_data.get("thread_id") if input_data else "unknown"
        raise RuntimeError(f"Error from thread {thread_id}")

    m = CustomMetric(thread_flaky_fn, name="flaky_m", is_llm_judge=True)
    evaluator = Evaluator([m], on_error="nan")

    results = {}

    def worker(tid):
        scores = evaluator.evaluate("pred", "target", input_data={"thread_id": tid})
        err = evaluator.last_errors.get("flaky_m")
        results[tid] = (scores, err)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, i) for i in range(16)]
        concurrent.futures.wait(futures)

    assert len(results) == 16
    for tid, (scores, err) in results.items():
        assert math.isnan(scores["flaky_m"])
        assert f"Error from thread {tid}" in err


def test_falsy_values_not_coerced_to_empty_string():
    em = ExactMatch()
    assert em.compute("0", 0) == 1.0
    assert em.compute("", 0) == 0.0
    assert em.compute(0, "0") == 1.0
    assert em.compute("0.0", 0.0) == 1.0
    assert em.compute("", 0.0) == 0.0
    assert em.compute("false", False) == 1.0
    assert em.compute("", False) == 0.0
    assert em.compute(None, "") == 1.0

    f1 = F1Score()
    assert f1.compute("0", 0) == 1.0
    assert f1.compute("", 0) == 0.0
    assert f1.compute("false", False) == 1.0
    assert f1.compute("", False) == 0.0
    assert f1.compute("0.0", 0.0) == 1.0

    lev = LevenshteinSimilarity()
    assert lev.compute("0", 0) == 1.0
    assert lev.compute("", 0) == 0.0
    assert lev.compute("False", False) == 1.0
    assert lev.compute("", False) == 0.0
    assert lev.compute("0.0", 0.0) == 1.0
    assert lev.compute(None, "") == 1.0

    rm_zero = RegexMatch(r"^0$")
    assert rm_zero.compute(0) == 1.0
    assert rm_zero.compute("") == 0.0
    rm_false = RegexMatch(r"^False$")
    assert rm_false.compute(False) == 1.0
    rm_float = RegexMatch(r"^0\.0$")
    assert rm_float.compute(0.0) == 1.0
    rm_empty = RegexMatch(r"^$")
    assert rm_empty.compute(None) == 1.0
    assert rm_empty.compute(0) == 0.0


def test_json_validation_raw_backticks_and_raw_decode():
    jv = JSONValidation(required_keys=["code", "lang"])
    raw_with_fence = '{"code": "```python\\nprint(1)\\n```", "lang": "python"}'
    assert jv.compute(raw_with_fence) == 1.0

    jv_brand = JSONValidation(required_keys=["brand", "color"])
    # Trailing brace in prose broke greedy regex before raw_decode fix
    prose_trailing_brace = (
        'Result: {"brand": "Nike", "color": "red"} — see {appendix} for notes.'
    )
    assert jv_brand.compute(prose_trailing_brace) == 1.0

    # Leading non-JSON brace skipped cleanly
    prose_leading_brace = (
        'Note {not json} -> payload: {"brand": "Nike", "color": "red"} done.'
    )
    assert jv_brand.compute(prose_leading_brace) == 1.0

    # Multiple fenced blocks: non-JSON fence followed by valid JSON fence
    multi_fence = (
        "```python\nx = 1\n```\n" '```json\n{"brand": "Nike", "color": "red"}\n```'
    )
    assert jv_brand.compute(multi_fence) == 1.0

    assert jv_brand.compute(None) == 0.0


def test_key_values_overlap_fences_and_pair_union_jaccard():
    overlap_f1 = KeyValuesExtractionOverlap(mode="f1")
    fenced_json = '```json\n{"brand": "Nike", "color": "red"}\n```'
    assert overlap_f1.compute(fenced_json, {"brand": "Nike", "color": "red"}) == 1.0

    fenced_kv = "```\nbrand: Nike\ncolor: red\n```"
    assert overlap_f1.compute(fenced_kv, {"brand": "Nike", "color": "red"}) == 1.0

    # Pair-set Jaccard: {("a", "1"), ("b", "2")} vs {("a", "1"), ("b", "999")}
    # Intersection = 1, pair union = 2 + 2 - 1 = 3 -> 1/3 (NOT 1/2 key-union).
    import pytest

    overlap_j = KeyValuesExtractionOverlap(mode="jaccard")
    assert overlap_j.compute(
        {"a": "1", "b": "2"}, {"a": "1", "b": "999"}
    ) == pytest.approx(1.0 / 3.0)
    # Disjoint values on same keys -> 0/4 = 0.0
    assert overlap_j.compute({"a": "1", "b": "2"}, {"a": "x", "b": "y"}) == 0.0
    # Identical pairs -> 2/2 = 1.0
    assert overlap_j.compute({"a": "1", "b": "2"}, {"a": "1", "b": "2"}) == 1.0


def test_custom_metric_does_not_overwrite_optional_defaults():
    seen = {}

    def score_with_normalize(pred, target, normalize=True):
        seen["normalize"] = (pred, target, normalize)
        assert isinstance(normalize, bool) and normalize is True
        return 1.0

    assert (
        CustomMetric(score_with_normalize).compute(
            "pred", "targ", input_data={"k": "v"}
        )
        == 1.0
    )
    assert seen["normalize"] == ("pred", "targ", True)

    def score_with_threshold(pred, threshold=0.5):
        seen["threshold"] = (pred, threshold)
        assert isinstance(threshold, float) and threshold == 0.5
        return 1.0 if len(str(pred)) > threshold else 0.0

    assert (
        CustomMetric(score_with_threshold).compute(
            "hello", "targ", input_data={"k": "v"}
        )
        == 1.0
    )
    assert seen["threshold"] == ("hello", 0.5)

    def score_target_and_flag(pred, target=None, normalize=True):
        seen["target_and_flag"] = (pred, target, normalize)
        return 1.0

    assert (
        CustomMetric(score_target_and_flag).compute("p", "t", input_data={"k": "v"})
        == 1.0
    )
    assert seen["target_and_flag"] == ("p", "t", True)

    def score_flag_before_target(pred, normalize=True, target=None):
        seen["flag_before_target"] = (pred, normalize, target)
        return 1.0

    assert (
        CustomMetric(score_flag_before_target).compute("p", "t", input_data={"k": "v"})
        == 1.0
    )
    assert seen["flag_before_target"] == ("p", True, "t")

    def score_threshold_and_input_data(pred, threshold=0.5, input_data=None):
        seen["thresh_ctx"] = (pred, threshold, input_data)
        return 1.0

    assert (
        CustomMetric(score_threshold_and_input_data).compute(
            "p", "t", input_data={"x": 1}
        )
        == 1.0
    )
    assert seen["thresh_ctx"] == ("p", 0.5, {"x": 1})

    def score_pos_only_opt(pred, threshold=0.5, /):
        seen["pos_only_opt"] = (pred, threshold)
        return 1.0

    assert CustomMetric(score_pos_only_opt).compute("p", "t", input_data={}) == 1.0
    assert seen["pos_only_opt"] == ("p", 0.5)

    def score_varargs(*args):
        seen["varargs"] = args
        return 1.0

    assert CustomMetric(score_varargs).compute("p", "t", input_data={"a": 1}) == 1.0
    assert seen["varargs"] == ("p", "t", {"a": 1})


def test_evaluator_validation_duplicate_no_mutation_stale_errors_and_dataframe():
    import pandas as pd
    import pytest

    # 1. Invalid on_error rejected in __init__
    with pytest.raises(ValueError, match="Invalid on_error mode"):
        Evaluator([ExactMatch()], on_error="ignore")
    with pytest.raises(ValueError, match="Invalid on_error mode"):
        Evaluator([ExactMatch()], on_error="NAN")
    with pytest.raises(ValueError, match="Invalid on_error mode"):
        Evaluator([ExactMatch()], on_error=123)  # type: ignore[arg-type]

    # 2. Duplicate check happens BEFORE mutating m_obj.name
    ev = Evaluator([ExactMatch(name="exact_match")])
    other = ExactMatch(name="original_name")
    with pytest.raises(ValueError, match="Duplicate metric name 'exact_match'"):
        ev.add_metric(other, name="exact_match")
    assert other.name == "original_name"

    # 3. Re-raising PermissionError / ImportError clears stale thread-local errors & reasons
    class _ToggleMetric(ExactMatch):
        def __init__(self):
            super().__init__(name="toggle")
            self.mode = "fail_runtime"

        def compute(self, prediction, target=None, input_data=None):
            if self.mode == "fail_runtime":
                raise RuntimeError("stale runtime boom")
            if self.mode == "fail_perm":
                raise PermissionError("forbidden")
            if self.mode == "fail_import":
                raise ImportError("missing extra")
            return 1.0

    class _ReasonMetric(ExactMatch):
        def __init__(self):
            super().__init__(name="with_reason")
            self._r = None

        def compute(self, prediction, target=None, input_data=None):
            self._r = "prior reason"
            return 1.0

        def pop_reason(self):
            r = self._r
            self._r = None
            return r

    rm = _ReasonMetric()
    tm = _ToggleMetric()
    ev_stale = Evaluator([rm, tm], on_error="zero")
    ev_stale.evaluate("a", "a")
    assert "toggle" in ev_stale.last_errors
    assert ev_stale.last_reasons.get("with_reason") == "prior reason"

    # Put a failing metric first so no reason is recorded before PermissionError
    ev_perm = Evaluator([tm], on_error="zero")
    ev_perm.evaluate("a", "a")
    assert "stale runtime boom" in ev_perm.last_errors["toggle"]
    tm.mode = "fail_perm"
    with pytest.raises(PermissionError, match="forbidden"):
        ev_perm.evaluate("a", "a")
    assert ev_perm.last_errors == {"toggle": "forbidden"}
    assert ev_perm.last_reasons == {}

    tm.mode = "fail_import"
    with pytest.raises(ImportError, match="missing extra"):
        ev_perm.evaluate("a", "a")
    assert ev_perm.last_errors == {"toggle": "missing extra"}
    assert ev_perm.last_reasons == {}

    # 4. evaluate_dataframe on empty DataFrame preserves metric columns
    ev_df = Evaluator([ExactMatch(name="exact_match"), F1Score(name="f1_score")])
    empty_df = pd.DataFrame(columns=["prediction", "target"])
    out_empty = ev_df.evaluate_dataframe(empty_df)
    assert list(out_empty.columns) == [
        "prediction",
        "target",
        "exact_match",
        "f1_score",
    ]
    assert len(out_empty) == 0

    # 5. evaluate_dataframe overwrites existing metric column instead of duplicating
    dup_df = pd.DataFrame(
        {
            "prediction": ["yes", "no"],
            "target": ["yes", "yes"],
            "exact_match": [-1.0, -1.0],
        }
    )
    out_dup = ev_df.evaluate_dataframe(dup_df)
    assert not out_dup.columns.duplicated().any()
    assert list(out_dup["exact_match"]) == [1.0, 0.0]
    assert list(out_dup["f1_score"]) == [1.0, 0.0]


def test_levenshtein_prefix_suffix_trim_and_max_chars_guard():
    import time

    import pytest

    lev = LevenshteinSimilarity()
    assert lev.max_chars == 10_000

    # Prefix & suffix trimming preserves exact similarity while staying fast
    prefix = "HEADER_" * 300
    suffix = "_FOOTER" * 300
    s1 = prefix + "kitten" + suffix
    s2 = prefix + "sitting" + suffix
    expected_sim = 1.0 - (3.0 / max(len(s1), len(s2)))
    t0 = time.perf_counter()
    assert lev.compute(s1, s2) == pytest.approx(expected_sim)
    assert (time.perf_counter() - t0) < 0.2

    # Custom max_chars guard bounds work on completely disjoint huge strings
    lev_cap = LevenshteinSimilarity(max_chars=50)
    assert lev_cap.compute("a" * 50 + "X" * 100, "a" * 50 + "Y" * 100) == 1.0
    assert lev_cap.compute("a" * 50_000, "b" * 50_000) == 0.0

    # Default max_chars=10_000 guards 20k-char strings differing only past cap
    assert lev.compute("x" * 10_000 + "A" * 5_000, "x" * 10_000 + "B" * 5_000) == 1.0

    for bad_cap in (0, -10, True, "100"):
        with pytest.raises(ValueError, match="max_chars"):
            LevenshteinSimilarity(max_chars=bad_cap)  # type: ignore[arg-type]


def test_check_suite_bounded_lru_caches_evict_at_257_entries(monkeypatch):
    import sys
    import types

    import prompt_prism.evaluation.check_suite as cs_mod
    from prompt_prism.evaluation.check_suite import CheckSuiteMetric

    suite = CheckSuiteMetric()
    assert suite._MAX_CACHE_ENTRIES == 256

    # 1. _schema_cache evicts LRU entry at 257 distinct schemas
    schemas = [
        {"type": "object", "properties": {f"f{i}": {"type": "string"}}}
        for i in range(257)
    ]
    v0 = suite._get_schema_validator(schemas[0])
    v1 = suite._get_schema_validator(schemas[1])
    for sc in schemas[2:256]:
        suite._get_schema_validator(sc)
    assert len(suite._schema_cache) == 256

    # Touch schemas[0] so schemas[1] becomes the least-recently-used entry
    assert suite._get_schema_validator(schemas[0]) is v0
    suite._get_schema_validator(schemas[256])
    assert len(suite._schema_cache) == 256
    assert suite._get_schema_validator(schemas[0]) is v0
    # schemas[1] was evicted, so fetching it constructs a fresh validator
    assert suite._get_schema_validator(schemas[1]) is not v1

    # 2. _deepeval_cache evicts LRU entry at 257 distinct rubrics
    fake_params = types.SimpleNamespace(
        INPUT="input", ACTUAL_OUTPUT="actual_output", EXPECTED_OUTPUT="expected_output"
    )
    fake_tc_mod = types.ModuleType("deepeval.test_case")
    fake_tc_mod.SingleTurnParams = fake_params  # type: ignore[attr-defined]
    fake_de_pkg = types.ModuleType("deepeval")
    fake_de_pkg.test_case = fake_tc_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "deepeval", fake_de_pkg)
    monkeypatch.setitem(sys.modules, "deepeval.test_case", fake_tc_mod)
    monkeypatch.setattr(
        cs_mod, "deepeval_metric", lambda *_a, **kw: {"rubric": kw["criteria"]}
    )

    m0 = suite._get_deepeval_judge("rubric_0")
    m1 = suite._get_deepeval_judge("rubric_1")
    for i in range(2, 256):
        suite._get_deepeval_judge(f"rubric_{i}")
    assert len(suite._deepeval_cache) == 256

    assert suite._get_deepeval_judge("rubric_0") is m0
    suite._get_deepeval_judge("rubric_256")
    assert len(suite._deepeval_cache) == 256
    assert suite._get_deepeval_judge("rubric_0") is m0
    assert suite._get_deepeval_judge("rubric_1") is not m1


def test_metric_bounded_unit_interval_annotations():
    from prompt_prism.evaluation.check_suite import CheckSuiteMetric
    from prompt_prism.evaluation.deepeval_metrics import DeepEvalMetric
    from prompt_prism.evaluation.metrics import (
        ForbiddenToolGuard,
        Metric,
        SkillTriggered,
        ToolArgsSchemaValid,
        ToolSelectionMatch,
    )

    assert Metric.bounded_unit_interval is None
    assert CustomMetric(lambda p, t: 1.0).bounded_unit_interval is None
    assert (
        CustomMetric(lambda p, t: 1.0, bounded_unit_interval=True).bounded_unit_interval
        is True
    )
    assert (
        CustomMetric(
            lambda p, t: 42.0, bounded_unit_interval=False
        ).bounded_unit_interval
        is False
    )

    for metric_cls in (
        ExactMatch,
        F1Score,
        JSONValidation,
        KeyValuesExtractionOverlap,
        LevenshteinSimilarity,
        RegexMatch,
        ToolSelectionMatch,
        ToolArgsSchemaValid,
        ForbiddenToolGuard,
        SkillTriggered,
        CheckSuiteMetric,
        DeepEvalMetric,
    ):
        assert (
            metric_cls.bounded_unit_interval is True
        ), f"{metric_cls.__name__}.bounded_unit_interval should be True"
