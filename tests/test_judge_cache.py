"""
Focused unit and concurrency tests for JudgeCache and SQLiteKVCache.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import sqlite3
import warnings

import pytest

from prompt_prism.core.sqlite_kv import SQLiteKVCache
from prompt_prism.evaluation.judge_cache import SCHEMA_VERSION, JudgeCache


def test_judge_cache_canonical_json_key_prevents_delimiter_collisions():
    assert SCHEMA_VERSION == 3

    k1 = JudgeCache._hash_key(
        metric_name="a||b",
        metric_config="c",
        judge_model_id="m",
        input_text="in",
        actual_output="out",
        expected_output="exp",
    )
    k2 = JudgeCache._hash_key(
        metric_name="a",
        metric_config="b||c",
        judge_model_id="m",
        input_text="in",
        actual_output="out",
        expected_output="exp",
    )
    assert k1 != k2

    # context=None must not collide with context=[]
    k_none = JudgeCache._hash_key(
        metric_name="m",
        metric_config="",
        judge_model_id="gpt-4o",
        input_text="in",
        actual_output="out",
        expected_output="exp",
        context=None,
    )
    k_empty = JudgeCache._hash_key(
        metric_name="m",
        metric_config="",
        judge_model_id="gpt-4o",
        input_text="in",
        actual_output="out",
        expected_output="exp",
        context=[],
    )
    assert k_none != k_empty


def test_judge_cache_rejects_non_finite_scores(tmp_path):
    db_file = tmp_path / "judge_nonfinite.db"
    with JudgeCache(db_path=db_file) as cache:
        for bad_score in (float("nan"), float("inf"), float("-inf"), True, False):
            with pytest.raises(ValueError, match="non-finite"):
                cache.set(
                    metric_name="faithfulness",
                    input_text="q",
                    actual_output="a",
                    score=bad_score,  # type: ignore[arg-type]
                )
        assert (
            cache.get(
                metric_name="faithfulness",
                input_text="q",
                actual_output="a",
            )
            is None
        )


def test_judge_cache_reads_legacy_v2_rows_and_handles_corrupt_fields(tmp_path):
    db_file = tmp_path / "legacy_v2_populated.db"

    def _v2_key(metric_name: str, input_text: str) -> str:
        payload = f"v2||{metric_name}||||gpt-4o||{input_text}||ans||exp||||"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    with sqlite3.connect(db_file) as conn:
        conn.execute("""
            CREATE TABLE judge_cache (
                hash_key TEXT PRIMARY KEY,
                metric_name TEXT,
                judge_model TEXT,
                score REAL,
                reason TEXT,
                success INTEGER,
                token_usage TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # 1. Valid legacy v2 row with corrupt token_usage JSON
        conn.execute(
            """
            INSERT INTO judge_cache
            (hash_key, metric_name, judge_model, score, reason, success, token_usage)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _v2_key("faithfulness", "q_corrupt_usage"),
                "faithfulness",
                "gpt-4o",
                0.82,
                "legacy reason",
                1,
                "{not-valid-json",
            ),
        )
        # 2. Legacy v2 row with NULL score (previously caused TypeError on float(None))
        conn.execute(
            """
            INSERT INTO judge_cache
            (hash_key, metric_name, judge_model, score, reason, success, token_usage)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _v2_key("faithfulness", "q_null_score"),
                "faithfulness",
                "gpt-4o",
                None,
                "bad row",
                0,
                "{}",
            ),
        )
        conn.commit()
    conn.close()

    with JudgeCache(db_path=db_file) as cache:
        res_valid = cache.get(
            metric_name="faithfulness",
            judge_model_id="gpt-4o",
            input_text="q_corrupt_usage",
            actual_output="ans",
            expected_output="exp",
        )
        assert res_valid is not None
        assert res_valid.score == pytest.approx(0.82)
        assert res_valid.reason == "legacy reason"
        assert res_valid.token_usage == {}

        res_null = cache.get(
            metric_name="faithfulness",
            judge_model_id="gpt-4o",
            input_text="q_null_score",
            actual_output="ans",
            expected_output="exp",
        )
        assert res_null is None


def test_judge_cache_corrupt_v3_json_and_token_usage_handled_gracefully(tmp_path):
    db_file = tmp_path / "corrupt_v3.db"
    with JudgeCache(db_path=db_file) as cache:
        cache.set(
            metric_name="m1",
            input_text="q1",
            actual_output="a1",
            score=0.75,
            token_usage={"prompt_tokens": 10},
        )
        k1 = JudgeCache._hash_key("m1", "", "default", "q1", "a1", "")
        k2 = JudgeCache._hash_key("m1", "", "default", "q2", "a2", "")
        # Corrupt token_usage field inside valid JSON for k1, and corrupt JSON entirely for k2
        assert cache._store._conn is not None
        cache._store._conn.execute(
            "UPDATE judge_kv SET value_json = ? WHERE cache_key = ?",
            (
                json.dumps({"score": 0.75, "reason": "ok", "token_usage": "{bad"}),
                k1,
            ),
        )
        cache._store._conn.execute(
            "INSERT OR REPLACE INTO judge_kv (cache_key, value_json) VALUES (?, ?)",
            (k2, "{broken json"),
        )
        cache._store._conn.commit()

        got1 = cache.get(metric_name="m1", input_text="q1", actual_output="a1")
        assert got1 is not None
        assert got1.score == pytest.approx(0.75)
        assert got1.token_usage == {}

        got2 = cache.get(metric_name="m1", input_text="q2", actual_output="a2")
        assert got2 is None


def test_judge_cache_sqlite_wal_no_unbounded_memory_and_concurrency(tmp_path):
    db_file = tmp_path / "judge_concurrent.db"
    with JudgeCache(db_path=db_file) as cache:
        assert not hasattr(cache, "_memory_cache")
        assert cache._store._memory is None
        assert cache._store._conn is not None
        mode = cache._store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        def worker(tid: int) -> None:
            for i in range(25):
                inp = f"t{tid}_q{i}"
                expected_score = round(((tid * 25 + i) % 100) / 100.0, 2)
                cache.set(
                    metric_name="faithfulness",
                    judge_model_id="gpt-4o",
                    input_text=inp,
                    actual_output=f"ans_{tid}_{i}",
                    score=expected_score,
                    reason=f"reason_{tid}_{i}",
                    token_usage={"total_tokens": i + 1},
                )
                got = cache.get(
                    metric_name="faithfulness",
                    judge_model_id="gpt-4o",
                    input_text=inp,
                    actual_output=f"ans_{tid}_{i}",
                )
                assert got is not None
                assert got.score == pytest.approx(expected_score)
                assert got.reason == f"reason_{tid}_{i}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, t) for t in range(8)]
            for fut in futures:
                fut.result()

    # Connection is deterministically closed after exiting context manager
    assert cache._store._conn is None


def test_sqlite_kv_single_warning_on_sqlite_errors_and_bounded_memory(tmp_path):
    # 1. Bounded in-memory LRU eviction when db_path=None
    mem = SQLiteKVCache(db_path=None, max_memory_entries=3)
    for i in range(5):
        mem.set_json(f"k{i}", {"v": i})
    assert mem.get_json("k0") is None
    assert mem.get_json("k1") is None
    assert mem.get_json("k2") == {"v": 2}
    assert mem.get_json("k4") == {"v": 4}

    # 2. Single-emission UserWarning on repeated SQLite failures
    db_file = tmp_path / "broken.db"
    cache = JudgeCache(db_path=db_file)
    # Drop the table behind its back to trigger sqlite3.OperationalError on reads/writes
    assert cache._store._conn is not None
    cache._store._conn.execute("DROP TABLE judge_kv")
    cache._store._conn.commit()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i in range(5):
            assert cache.get(metric_name="m", input_text=f"q{i}") is None
            cache.set(metric_name="m", input_text=f"q{i}", score=0.5)
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 1
    cache.close()
