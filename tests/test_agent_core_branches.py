"""Substantive branch-coverage and contract tests for core, evaluation, testgen, and agent modules."""

from __future__ import annotations

import importlib.metadata
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import prompt_prism._version as version_mod
from prompt_prism.agent.audit import (
    _apply_patch_in_temp_dir,
    _git_show_file,
    _infer_levels_from_patched_files,
    _read_patch_bytes,
    _resolve_git_context,
)
from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.importers import (
    _decode_otlp_attrs,
    _decode_otlp_value,
    _iter_otel_spans,
    _maybe_parse_json,
    _normalize_otel_message,
    import_sessions,
)
from prompt_prism.agent.mock import (
    _run_demo_git,
    get_warehouse_query_fixture_dir,
    scaffold_demo_workspace,
)
from prompt_prism.agent.models import CampaignSpecV1, FactorSpec, SurfaceType
from prompt_prism.agent.rubric_rules import (
    RubricRuleSpec,
    _check_schema_regexes,
    _extract_checkpoint_prompt_text,
    _extract_message_text,
    _merge_json_schemas,
    _validate_tool_arg_schema,
)
from prompt_prism.core.schema import CoverageSpec, validate_schema_version
from prompt_prism.core.sqlite_kv import SQLiteKVCache
from prompt_prism.evaluation.check_suite import (
    CheckSuiteMetric,
    _coerce_checks,
    _parse_judge_client_response,
)
from prompt_prism.evaluation.checks import CheckSpec
from prompt_prism.evaluation.metrics import CustomMetric
from prompt_prism.testgen.filters import (
    CaseFilterPipeline,
    check_deterministic_sanity,
)
from prompt_prism.testgen.loaders import (
    _coerce_factor_type,
    _reject_bool_int,
    load_factors_file,
    load_seed_examples_file,
    load_template_file,
)
from prompt_prism.testgen.models import TestCase

# ---------------------------------------------------------------------------
# 1. core/schema.py, core/sqlite_kv.py & _version.py
# ---------------------------------------------------------------------------


def test_core_schema_and_version_branches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # validate_schema_version error & multi-major branches
    with pytest.raises(ValueError, match="non-negative integer"):
        validate_schema_version("1.0.0", True, "test")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        validate_schema_version("1.0.0", -1, "test")
    with pytest.raises(ValueError, match="non-negative integer"):
        validate_schema_version("1.0.0", "1", "test")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integers"):
        validate_schema_version("1.0.0", [1, True], "test")  # type: ignore[list-item]
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_schema_version("1.0.0", [], "test")
    with pytest.raises(ValueError, match="expected major version 1.x.x or 2.x.x"):
        validate_schema_version("3.0.0", (1, 2), "test")

    # CoverageSpec validation branches
    spec_none = CoverageSpec(coverage_map=None)  # type: ignore[arg-type]
    assert spec_none.coverage_map == {}
    with pytest.raises(ValueError, match="must be a dict"):
        CoverageSpec(coverage_map=["A"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="iterable"):
        CoverageSpec(coverage_map={"A": 123})  # type: ignore[dict-item]

    # _version.py fallback branches
    bad_toml = tmp_path / "prompt_prism" / "_version.py"
    bad_toml.parent.mkdir(parents=True)
    bad_toml.write_text("# stub", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("not = [valid toml", encoding="utf-8")
    with monkeypatch.context() as ctx:
        ctx.setattr(version_mod, "__file__", str(bad_toml))
        assert version_mod._version_from_pyproject() is None

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "other-pkg"\nversion = "9.9.9"\n', encoding="utf-8"
    )
    with monkeypatch.context() as ctx:
        ctx.setattr(version_mod, "__file__", str(bad_toml))
        assert version_mod._version_from_pyproject() is None

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "prompt-prism"\nversion = "   "\n', encoding="utf-8"
    )
    with monkeypatch.context() as ctx:
        ctx.setattr(version_mod, "__file__", str(bad_toml))
        assert version_mod._version_from_pyproject() is None

    with monkeypatch.context() as ctx:
        ctx.setattr(version_mod, "_version_from_pyproject", lambda: None)

        def _missing_dist(_name: str) -> Any:
            raise importlib.metadata.PackageNotFoundError("prompt-prism")

        ctx.setattr(importlib.metadata, "distribution", _missing_dist)
        assert version_mod._resolve_version() == version_mod._FALLBACK_VERSION

    class _BrokenDist:
        def locate_file(self, _rel: str) -> Path:
            raise RuntimeError("locate boom")

    with monkeypatch.context() as ctx:
        ctx.setattr(version_mod, "_version_from_pyproject", lambda: None)
        ctx.setattr(importlib.metadata, "distribution", lambda _n: _BrokenDist())
        ctx.setattr(importlib.metadata, "version", lambda _n: "9.9.9")
        assert version_mod._resolve_version() == version_mod._FALLBACK_VERSION


def test_sqlite_kv_cache_error_and_closed_branches(tmp_path: Path):
    db_path = tmp_path / "kv.sqlite"
    with SQLiteKVCache(db_path=str(db_path), table="kv", raise_on_error=True) as kv:
        kv.set_json("k1", {"a": 1})
        assert kv.get_json("k1") == {"a": 1}
        assert kv.table_exists("kv") is True
        row = kv.query_one("SELECT value_json FROM kv WHERE cache_key = ?", ("k1",))
        assert row is not None and json.loads(row[0]) == {"a": 1}
        with pytest.raises(ValueError, match="read-only SELECT"):
            kv.query_one("DELETE FROM kv")
        with pytest.raises(ValueError, match="read-only SELECT"):
            kv.query_one("SELECT 1; DROP TABLE kv")

        # Insert corrupt JSON directly to test raise_on_error=True
        assert kv._conn is not None
        kv._conn.execute(
            "INSERT OR REPLACE INTO kv (cache_key, value_json) VALUES (?, ?)",
            ("bad_json", "{not-json"),
        )
        kv._conn.commit()
        with pytest.raises(sqlite3.DataError, match="Corrupt cached JSON"):
            kv.get_json("bad_json")

    # Closed cache with raise_on_error=True fails closed on every method
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        kv.get_json("k1")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        kv.set_json("k2", {"b": 2})
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        kv.table_exists("kv")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        kv.query_one("SELECT 1")

    # Corrupt JSON with raise_on_error=False returns None cleanly
    kv_lenient = SQLiteKVCache(db_path=str(db_path), table="kv", raise_on_error=False)
    assert kv_lenient.get_json("bad_json") is None
    kv_lenient.close()
    assert kv_lenient.get_json("k1") is None
    kv_lenient.set_json("k3", {"c": 3})
    assert kv_lenient.table_exists("kv") is False
    assert kv_lenient.query_one("SELECT 1") is None


# ---------------------------------------------------------------------------
# 2. evaluation/check_suite.py & evaluation/metrics.py
# ---------------------------------------------------------------------------


def test_check_suite_parsers_and_custom_metric_callers():
    # _parse_judge_client_response across fenced/embedded/pass/passed/tokens/errors
    with pytest.raises(RuntimeError, match="Empty response"):
        _parse_judge_client_response("   ")
    assert _parse_judge_client_response(
        '```json\n{"score": 0.75, "reason": "ok"}\n```'
    ) == (0.75, "ok")
    assert _parse_judge_client_response(
        '```json\nNote: {"passed": true, "reason": "yes"}\n```'
    ) == (1.0, "yes")
    assert _parse_judge_client_response(
        'prefix {"pass": false, "reason": "nope"} suffix'
    ) == (0.0, "nope")
    assert _parse_judge_client_response("PASS") == (1.0, "")
    assert _parse_judge_client_response("FAIL") == (0.0, "")
    assert _parse_judge_client_response("0.42") == (0.42, "")
    with pytest.raises(RuntimeError, match="Unable to parse"):
        _parse_judge_client_response("gibberish without numbers")

    # _coerce_checks edge branches
    assert _coerce_checks(None) == []
    assert _coerce_checks("   ") == []
    parsed_str = _coerce_checks('[{"kind": "contains", "value": "hi"}]')
    assert len(parsed_str) == 1 and parsed_str[0].kind == "contains"
    c_obj = CheckSpec(kind="exact", value="ok")
    assert _coerce_checks([c_obj]) == [c_obj]
    with pytest.raises(TypeError, match="Expected sequence"):
        _coerce_checks(123)
    with pytest.raises(TypeError, match="Each check must be"):
        _coerce_checks([123])

    # estimate_judge_calls across DataFrame, malformed checks string, and TestSet-like object
    metric = CheckSuiteMetric()
    df_checks = pd.DataFrame(
        {
            "checks": [
                '[{"kind": "llm_judge", "value": "good"}]',
                "{malformed-json",
                None,
                [CheckSpec(kind="llm_judge", value="r2")],
            ]
        }
    )
    assert metric.estimate_judge_calls(df_checks) == 2

    class _FakeTS:
        def to_dataset(self) -> list[dict[str, Any]]:
            return [{"checks": [{"kind": "llm_judge", "value": "r3"}]}]

    assert metric.estimate_judge_calls(_FakeTS()) == 1

    # CustomMetric._compile_caller signature variations
    def _pos_only(pred: Any, target: Any = None, input_data: Any = None, /) -> float:
        return 1.0 if pred == target and isinstance(input_data, dict) else 0.0

    def _ctx_second(pred: Any, context: Any, target: Any) -> float:
        return 1.0 if context.get("ok") and pred == target else 0.0

    def _kw_only(*, prediction: Any, expected_output: Any, context: Any) -> float:
        return 1.0 if prediction == expected_output and context.get("ok") else 0.0

    def _var_args(*args: Any) -> float:
        return float(len(args) == 3)

    def _var_kw(**kwargs: Any) -> float:
        return 1.0 if kwargs.get("prediction") == kwargs.get("target") else 0.0

    def _optional_first(pred: Any = "x", *, target: Any = None) -> float:
        return 1.0 if pred == target else 0.0

    def _unusual_required(a: Any, b: Any, c: Any, d: Any) -> float:
        return 1.0

    assert CustomMetric(_pos_only, name="m1").compute("a", "a", {"ok": True}) == 1.0
    assert CustomMetric(_ctx_second, name="m2").compute("a", "a", {"ok": True}) == 1.0
    assert CustomMetric(_kw_only, name="m3").compute("a", "a", {"ok": True}) == 1.0
    assert CustomMetric(_var_args, name="m4").compute("a", "a", {}) == 1.0
    assert CustomMetric(_var_kw, name="m5").compute("a", "a", {}) == 1.0
    assert CustomMetric(_optional_first, name="m6").compute("a", "a", {}) == 1.0
    # Four required params fails sig.bind probe -> falls through gracefully on creation
    m_fallback = CustomMetric(_unusual_required, name="m7")
    with pytest.raises(TypeError):
        m_fallback.compute("a", "a", {})


# ---------------------------------------------------------------------------
# 3. testgen/loaders.py & testgen/filters.py
# ---------------------------------------------------------------------------


def test_testgen_loaders_and_filters_edge_branches(tmp_path: Path):
    # _coerce_factor_type & _reject_bool_int
    with pytest.raises(ValueError, match="Invalid factor_type"):
        _coerce_factor_type("nonexistent")
    with pytest.raises(ValueError, match="Invalid factor_type"):
        _coerce_factor_type(123)
    with pytest.raises(ValueError, match="got bool"):
        _reject_bool_int(True, "position")

    # Missing / empty / malformed files
    with pytest.raises(FileNotFoundError):
        load_factors_file(tmp_path / "missing.yaml")
    empty_f = tmp_path / "empty.yaml"
    empty_f.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_factors_file(empty_f)

    scalar_f = tmp_path / "scalar.yaml"
    scalar_f.write_text("just_a_string", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a list"):
        load_factors_file(scalar_f)

    # Factor entry schema validation errors
    bad_factors_cases = [
        [{"id": True, "name": "f", "level_0": "", "level_1": "x"}],
        [{"name": "   ", "level_0": "", "level_1": "x"}],
        [{"name": "f", "levels": ["a", "b"], "level_0": "a"}],
        [{"name": "f", "level_0": "a", "level_0_content": "b", "level_1": "c"}],
        [{"name": "f", "level_0": "a", "level_1": "b", "level_1_content": "c"}],
        [
            {
                "name": "f",
                "level_0": "a",
                "level_1": "b",
                "metadata": {"clause_role": "bogus"},
            }
        ],
    ]
    for idx, payload in enumerate(bad_factors_cases):
        p = tmp_path / f"bad_f_{idx}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_factors_file(p)

    # Full Factor(levels=...) with position, default_level_code, metadata.clause_role
    good_f = tmp_path / "good_f.json"
    good_f.write_text(
        json.dumps(
            [
                {
                    "id": "A",
                    "name": "rule_a",
                    "levels": ["off", "on"],
                    "position": 1,
                    "default_level_code": 1,
                    "metadata": {"clause_role": "conditional_rule"},
                }
            ]
        ),
        encoding="utf-8",
    )
    fset = load_factors_file(good_f)
    assert fset["A"].position == 1 and fset["A"].default_level_code == 1

    # Template file validation errors
    for idx, payload in enumerate(
        [
            ["not_a_dict"],
            {"system_prompt": "s", "master_template": "m"},
            {},
        ]
    ):
        tp = tmp_path / f"bad_t_{idx}.json"
        tp.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_template_file(tp, factors=fset)

    # Seed examples file loaders: missing, bad jsonl, dict with seeds/bad key, scalar, non-dict row
    with pytest.raises(FileNotFoundError):
        load_seed_examples_file(tmp_path / "no_seeds.jsonl")
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse JSONL"):
        load_seed_examples_file(bad_jsonl)

    seeds_dict = tmp_path / "seeds.json"
    seeds_dict.write_text(json.dumps({"seeds": [{"q": "hi"}]}), encoding="utf-8")
    assert load_seed_examples_file(seeds_dict) == [{"q": "hi"}]

    seeds_list = tmp_path / "seeds_list.json"
    seeds_list.write_text(json.dumps([{"q": "hi"}]), encoding="utf-8")
    assert load_seed_examples_file(seeds_list) == [{"q": "hi"}]

    for idx, payload in enumerate([{"other": []}, 42, ["not_a_dict"]]):
        sp = tmp_path / f"bad_s_{idx}.json"
        sp.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_seed_examples_file(sp)

    # testgen/filters.py sanity & pipeline branches
    tc_no_ref = TestCase(
        inputs={"q": "hi"},
        checks=[CheckSpec(kind="contains", value="ok")],
        kind="baseline",
    )
    ok, reason = check_deterministic_sanity(tc_no_ref)
    assert ok is False and "missing reference_pass" in reason

    tc_long_re = TestCase(
        inputs={"q": "hi"},
        checks=[CheckSpec(kind="regex", value=r"^a+$")],
        reference_pass="a" * 50,
        kind="baseline",
    )
    ok_re, reason_re = check_deterministic_sanity(tc_long_re, max_regex_input_length=10)
    assert ok_re is False and "max_input_length" in reason_re

    tc_not_contains_no_fail = TestCase(
        inputs={"q": "hi"},
        checks=[CheckSpec(kind="not_contains", value="bad")],
        reference_pass="good",
        kind="baseline",
    )
    ok_nc, reason_nc = check_deterministic_sanity(tc_not_contains_no_fail)
    assert ok_nc is False and "requires reference_fail" in reason_nc

    tc_passes_empty = TestCase(
        inputs={"q": "hi"},
        checks=[CheckSpec(kind="regex", value=r".*")],
        reference_pass="good",
        reference_fail=None,
        kind="baseline",
    )
    ok_em, reason_em = check_deterministic_sanity(tc_passes_empty)
    assert ok_em is False and "empty string" in reason_em

    tc_echo = TestCase(
        inputs={"q": "hello world"},
        checks=[CheckSpec(kind="contains", value="hello")],
        reference_pass="hello answer",
        reference_fail="nope",
        kind="baseline",
    )
    ok_ec, reason_ec = check_deterministic_sanity(tc_echo)
    assert ok_ec is False and "raw input echo" in reason_ec

    with pytest.raises(ValueError, match="dedup_jaccard_threshold"):
        CaseFilterPipeline(required_vars=["q"], dedup_jaccard_threshold=0.0)
    with pytest.raises(ValueError, match="max_regex_length"):
        CaseFilterPipeline(required_vars=["q"], max_regex_length=0)
    with pytest.raises(ValueError, match="max_regex_input_length"):
        CaseFilterPipeline(required_vars=["q"], max_regex_input_length=0)

    pipe = CaseFilterPipeline(required_vars=["q"], max_regex_input_length=20)
    assert pipe.filter_candidate("not_a_dict", kind="baseline") is None  # type: ignore[arg-type]
    assert pipe.filter_candidate({"inputs": "bad"}, kind="baseline") is None
    assert (
        pipe.filter_candidate(
            {"inputs": {"q": "ok", "target": "reserved"}}, kind="baseline"
        )
        is None
    )
    assert (
        pipe.filter_candidate({"inputs": {"q": "ok"}, "checks": []}, kind="baseline")
        is None
    )
    assert (
        pipe.filter_candidate(
            {"inputs": {"q": "ok"}, "checks": ["bad_chk"]}, kind="baseline"
        )
        is None
    )
    assert (
        pipe.filter_candidate(
            {
                "inputs": {"q": "x" * 25},
                "checks": [{"kind": "regex", "value": "^ok$"}],
                "reference_pass": "ok",
                "reference_fail": "no",
            },
            kind="baseline",
        )
        is None
    )
    assert (
        pipe.filter_candidate(
            {"inputs": {"q": "ok"}, "checks": [{"kind": "unknown_kind"}]},
            kind="baseline",
        )
        is None
    )
    # Valid exact target fallback (raw_checks empty but target present)
    accepted = pipe.filter_candidate(
        {"inputs": {"q": "question"}, "target": "answer", "reference_fail": "wrong"},
        kind="baseline",
    )
    assert accepted is not None and accepted.checks[0].kind == "exact"


# ---------------------------------------------------------------------------
# 4. agent/{rubric_rules,mock,importers,audit}.py
# ---------------------------------------------------------------------------


def test_agent_rubric_rules_mock_importers_and_audit_branches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # rubric_rules.py validation & merge edge branches
    with pytest.raises(ValueError, match="patternProperties"):
        _check_schema_regexes(
            {"type": "object", "patternProperties": {"(a+)+$": {"type": "string"}}},
            tool_name="Bash",
        )
    with pytest.raises(ValueError, match="non-empty string"):
        _validate_tool_arg_schema("   ", {})
    with pytest.raises(ValueError, match="JSON Schema object"):
        _validate_tool_arg_schema("Bash", "not_a_dict")
    with pytest.raises(ValueError, match="Invalid JSON Schema"):
        _validate_tool_arg_schema("Bash", {"type": "not_a_valid_type"})

    s1 = {"type": "object", "required": ["cmd"]}
    assert _merge_json_schemas(s1, s1) == s1
    merged = _merge_json_schemas({"allOf": [s1]}, s1)
    assert merged == s1
    merged2 = _merge_json_schemas(
        {"allOf": [s1]}, {"properties": {"cmd": {"type": "string"}}}
    )
    assert "allOf" in merged2 and len(merged2["allOf"]) == 2

    assert (
        _extract_message_text(
            [{"type": "input_text", "text": "a"}, {"type": "text", "text": "b"}]
        )
        == "a\nb"
    )
    assert _extract_message_text(None) == ""
    assert _extract_message_text({"k": 1}) == '{"k": 1}'
    assert (
        _extract_checkpoint_prompt_text([{"role": "system", "content": "sys"}]) == "sys"
    )
    assert _extract_checkpoint_prompt_text([]) == ""

    with pytest.raises(ValueError, match="rule_id"):
        RubricRuleSpec(rule_id="   ")
    with pytest.raises(ValueError, match="slice_id"):
        RubricRuleSpec(rule_id="r1", slice_id="   ")
    with pytest.raises(ValueError, match="entries must be non-empty"):
        RubricRuleSpec(rule_id="r1", forbidden_tools=["  "])
    r_none = RubricRuleSpec(
        rule_id="r2", slice_id=None, prompt_regex=None, expected_tools=None
    )
    assert r_none.slice_id is None and r_none.expected_tools is None

    # agent/mock.py branches
    assert get_warehouse_query_fixture_dir().is_dir()
    file_not_dir = tmp_path / "file.txt"
    file_not_dir.write_text("x", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_dir:
        scaffold_demo_workspace(file_not_dir)
    assert exc_dir.value.code == ErrorCode.INVALID_SCHEMA

    with monkeypatch.context() as ctx:

        def _raise_fnf(*_a: Any, **_kw: Any) -> Any:
            raise FileNotFoundError("git")

        ctx.setattr(subprocess, "run", _raise_fnf)
        with pytest.raises(AgentHarnessError) as exc_git:
            _run_demo_git(tmp_path, ["status"])
        assert exc_git.value.code == ErrorCode.PROVIDER_ERROR

    with monkeypatch.context() as ctx:

        def _raise_timeout(*_a: Any, **_kw: Any) -> Any:
            raise subprocess.TimeoutExpired(cmd=["git"], timeout=30.0)

        ctx.setattr(subprocess, "run", _raise_timeout)
        with pytest.raises(AgentHarnessError) as exc_to:
            _run_demo_git(tmp_path, ["status"])
        assert exc_to.value.code == ErrorCode.PROVIDER_ERROR

    # agent/importers.py OTLP decoding, span iteration, and message normalization
    assert _decode_otlp_value({"intValue": "42"}) == 42
    assert _decode_otlp_value({"intValue": "bad"}) == "bad"
    assert _decode_otlp_value({"doubleValue": "3.5"}) == 3.5
    assert _decode_otlp_value({"doubleValue": "bad"}) == "bad"
    assert _decode_otlp_value({"boolValue": True}) is True
    assert _decode_otlp_value({"bytesValue": "YWJj"}) == "YWJj"
    assert _decode_otlp_value(
        {"arrayValue": {"values": [{"intValue": 1}, {"stringValue": "x"}]}}
    ) == [1, "x"]
    assert _decode_otlp_value(
        {"kvlistValue": {"values": [{"key": "a", "value": {"stringValue": "b"}}]}}
    ) == {"a": "b"}
    assert _decode_otlp_attrs("not_list_or_map") == {}
    assert _maybe_parse_json("{invalid") == "{invalid"

    assert len(_iter_otel_spans({"scopeSpans": [{"spans": [{"name": "s1"}]}]})) == 1
    assert len(_iter_otel_spans({"spans": [{"name": "s2"}]})) == 1
    assert (
        len(
            _iter_otel_spans(
                {
                    "resourceSpans": [
                        "skip",
                        {"scopeSpans": ["skip", {"spans": [{"name": "s3"}]}]},
                    ]
                }
            )
        )
        == 1
    )

    assert _normalize_otel_message({"role": ""}, 0) == (None, [])
    msg_norm, tcs_norm = _normalize_otel_message(
        {
            "role": "assistant",
            "parts": [
                "skip",
                {"type": "text", "text": "calling tool"},
                {
                    "type": "tool_call",
                    "name": "describe_table",
                    "arguments": {"table": "orders"},
                },
                {"type": "tool_result", "call_id": "c1", "result": "ok"},
            ],
            "function_call": {"name": "ping", "arguments": "{}"},
        },
        0,
    )
    assert msg_norm is not None and len(tcs_norm) == 2

    empty_dir = tmp_path / "empty_traces"
    empty_dir.mkdir()
    with pytest.raises(AgentHarnessError) as exc_imp:
        import_sessions(empty_dir)
    assert exc_imp.value.code == ErrorCode.IMPORT_ERROR

    # agent/audit.py git & patch helper branches
    with pytest.raises(AgentHarnessError) as exc_nodir:
        _resolve_git_context(tmp_path / "does_not_exist", "HEAD")
    assert exc_nodir.value.code == ErrorCode.STALE_BASE_REF

    with pytest.raises(AgentHarnessError) as exc_sha:
        _git_show_file(tmp_path, "not_a_sha", "SKILL.md")
    assert exc_sha.value.code == ErrorCode.STALE_BASE_REF

    with pytest.raises(AgentHarnessError) as exc_rel:
        _git_show_file(tmp_path, "a" * 40, "../escape.md")
    assert exc_rel.value.code == ErrorCode.STALE_BASE_REF

    with pytest.raises(AgentHarnessError) as exc_bp:
        _apply_patch_in_temp_dir({"../escape.md": "x"}, b"")
    assert exc_bp.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    assert _apply_patch_in_temp_dir({"SKILL.md": "hello\n"}, b"   ") == {
        "SKILL.md": "hello\n"
    }

    with pytest.raises(AgentHarnessError) as exc_mp:
        _read_patch_bytes(tmp_path / "missing.patch")
    assert exc_mp.value.code == ErrorCode.SPAN_NOT_FOUND

    # _infer_levels_from_patched_files for MCP JSON list, {"tools": [...]}, and malformed JSON
    mcp_factor = FactorSpec(
        factor_id="f_tool",
        file_path="tools.json",
        surface_type=SurfaceType.MCP_TOOLS,
        tool_name="search",
        verbatim_text="Search docs.",
    )
    camp_mcp = CampaignSpecV1(
        campaign_id="mcp_test",
        artifact_paths=["tools.json"],
        surface_type=SurfaceType.MCP_TOOLS,
        model_id="mock",
        factors=[mcp_factor],
    )
    lv_list = _infer_levels_from_patched_files(
        camp_mcp,
        {"tools.json": json.dumps([{"name": "search", "description": "Search docs."}])},
    )
    assert lv_list == {"f_tool": 1}
    lv_dict = _infer_levels_from_patched_files(
        camp_mcp,
        {
            "tools.json": json.dumps(
                {"tools": [{"function": {"name": "search", "description": "Other"}}]}
            )
        },
    )
    assert lv_dict == {"f_tool": 0}
    lv_bad = _infer_levels_from_patched_files(camp_mcp, {"tools.json": "{not-json"})
    assert lv_bad == {"f_tool": 0}
