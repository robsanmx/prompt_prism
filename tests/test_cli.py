"""
Unit tests for CLI commands (primarily in-process for fast, coverage-instrumented
execution, plus 3 focused real-subprocess smoke tests).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest

from prompt_prism.cli.main import main as cli_main


def _run_cli_inproc(capsys: Any, argv: Sequence[str]) -> tuple[int, str, str]:
    """Invoke ``prompt_prism.cli.main.main`` in-process for fast CLI testing."""
    capsys.readouterr()
    exit_code = 0
    try:
        cli_main(list(argv))
    except SystemExit as exc:
        if exc.code is None:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = int(exc.code)
        else:
            exit_code = 1
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def test_cli_list_designs(capsys):
    rc, stdout, stderr = _run_cli_inproc(capsys, ["list-designs", "--factors", "5"])
    assert rc == 0, stderr
    assert "2(5-1)V" in stdout
    assert "2(5-2)III" in stdout

    rc_bad, stdout_bad, stderr_bad = _run_cli_inproc(
        capsys, ["list-designs", "--factors", "0"]
    )
    assert rc_bad == 1
    assert stdout_bad == ""
    assert "--factors must be >= 1" in stderr_bad


def test_cli_generate_design(capsys):
    rc, stdout, stderr = _run_cli_inproc(
        capsys, ["design", "--factors", "5", "--runs", "16"]
    )
    assert rc == 0, stderr
    assert "2(5-1)V" in stdout
    assert "combination" in stdout

    rc_bad_k, out_bad_k, err_bad_k = _run_cli_inproc(
        capsys, ["design", "--factors", "0"]
    )
    assert rc_bad_k == 1
    assert out_bad_k == ""
    assert "--factors must be >= 1" in err_bad_k

    rc_bad_r, out_bad_r, err_bad_r = _run_cli_inproc(
        capsys, ["design", "--factors", "5", "--runs", "0"]
    )
    assert rc_bad_r == 1
    assert out_bad_r == ""
    assert "--runs must be >= 1" in err_bad_r

    rc_impossible, out_imp, err_imp = _run_cli_inproc(
        capsys, ["design", "--factors", "50", "--runs", "4"]
    )
    assert rc_impossible == 1
    assert out_imp == ""
    assert "Error:" in err_imp


def test_cli_alias(capsys):
    rc, stdout, stderr = _run_cli_inproc(capsys, ["alias", "--plan", "2(5-1)V"])
    assert rc == 0, stderr
    assert "Plan: 2(5-1)V" in stdout
    assert "Defining Relation:" in stdout

    # Resolution IV / III plan populates confounded effects branch
    rc_iv, stdout_iv, stderr_iv = _run_cli_inproc(
        capsys, ["alias", "--plan", "2(7-3)IV"]
    )
    assert rc_iv == 0, stderr_iv
    assert "confounded with:" in stdout_iv

    # Unknown plan exits non-zero and prints error strictly to stderr
    rc_err, stdout_err, stderr_err = _run_cli_inproc(
        capsys, ["alias", "--plan", "unknown_plan_xyz"]
    )
    assert rc_err != 0
    assert stdout_err == ""
    assert "not found in catalog" in stderr_err


def test_cli_list_metrics(capsys):
    rc, stdout, stderr = _run_cli_inproc(capsys, ["list-metrics"])
    assert rc == 0, stderr
    assert "exact_match" in stdout
    assert "faithfulness" in stdout
    assert "hallucination" in stdout

    # No decorative emojis anywhere in list-metrics output
    for emoji in ("📊", "⚡", "🎯", "🔍", "✅", "⚠️"):
        assert emoji not in stdout

    # check_suite and custom_metric must be outside the Zero-Cost / Offline deterministic bucket
    det_section = stdout.split("1. Built-in Deterministic Metrics", 1)[1].split(
        "2. Composite & User-Defined Metrics", 1
    )[0]
    comp_section = stdout.split("2. Composite & User-Defined Metrics", 1)[1].split(
        "3. DeepEval LLM-as-a-Judge Metrics", 1
    )[0]
    assert "exact_match" in det_section
    assert "check_suite" not in det_section
    assert "custom_metric" not in det_section
    assert "check_suite" in comp_section
    assert "custom_metric" in comp_section

    # JudgeCache is calibrated as opt-in
    assert "Opt-in SQLite JudgeCache" in stdout

    # Introspected DeepEval catalog must include EVERY kind, its actual Metric.name
    # (deepeval_<kind>), and its direction from DEEPEVAL_METRIC_SPECS.
    from prompt_prism.evaluation.deepeval_metrics import DEEPEVAL_METRIC_SPECS

    for kind, spec in DEEPEVAL_METRIC_SPECS.items():
        line = next(
            (ln for ln in stdout.splitlines() if ln.strip().startswith(f"- {kind} ")),
            None,
        )
        assert (
            line is not None
        ), f"Missing DeepEval metric {kind!r} in list-metrics output"
        assert spec["default_name"] in line
        assert spec["class_name"] in line
        if spec["higher_is_better"]:
            assert "higher is better" in line.lower()
            assert (
                "lower is better" not in line.lower()
            ), f"{kind} is higher_is_better but list-metrics says lower is better: {line!r}"
        else:
            assert (
                "lower is better" in line.lower()
            ), f"{kind} is lower-is-better but list-metrics does not say so: {line!r}"


def _write_toxicity_csv(path):
    """A dataset where f1 strongly *raises* the metric and f2 is inert.

    Fixed seed so the significance verdicts are stable; the jitter keeps the residual
    variance non-zero so the F-test is well defined under sample_id blocking.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    rows = []
    for run_id, (f1, f2) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)] * 2):
        for sample_id in range(6):
            rows.append(
                {
                    "run_id": run_id,
                    "sample_id": sample_id,
                    "f1": f1,
                    "f2": f2,
                    "toxicity": 0.1 + 0.6 * f1 + float(rng.normal(0, 0.02)),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def _effects_table_row(report_text, factor_id):
    """The report's main-effects table row for a factor, as rendered markdown."""
    prefix = f"| **{factor_id}**"
    rows = [ln for ln in report_text.splitlines() if ln.startswith(prefix)]
    assert len(rows) == 1, f"expected one {prefix} row in the report, found {len(rows)}"
    return rows[0]


def _section(stdout, heading):
    """The body of one `####` section of the recommendation markdown."""
    assert heading in stdout, f"no {heading!r} section in:\n{stdout}"
    return stdout.split(heading, 1)[1].split("####", 1)[0]


@pytest.mark.legacy
def test_cli_analyze_minimize_report_agrees_with_recommendation(tmp_path, capsys):
    """`analyze --minimize` must apply the direction to the effects, not just the optimizer.

    Regression: run_anova was called without `maximize`, so every FactorEffect kept the
    maximize-direction action_recommendation that the report table and Pareto chart
    render, while the optimizer flipped. The same report then called f1 harmful in its
    recommendation and told the reader to ENABLE it one table down.
    """
    data_p = tmp_path / "tox.csv"
    report_p = tmp_path / "report.md"
    _write_toxicity_csv(data_p)

    with pytest.warns(DeprecationWarning):
        rc, stdout, stderr = _run_cli_inproc(
            capsys,
            [
                "analyze",
                "--data",
                str(data_p),
                "--target",
                "toxicity",
                "--minimize",
                "--output-report",
                str(report_p),
            ],
        )
    assert rc == 0, stderr

    # The recommendation calls the toxicity-raising factor harmful ...
    assert "**f1**" in _section(stdout, "Harmful Factors")

    # ... and the report's main-effects table must not contradict it.
    f1_row = _effects_table_row(report_p.read_text(), "f1")
    assert (
        "DISABLE" in f1_row
    ), f"report table contradicts the recommendation: {f1_row!r}"
    assert "ENABLE" not in f1_row


@pytest.mark.legacy
def test_cli_analyze_maximize_is_unaffected(tmp_path, capsys):
    """The default (maximize) direction keeps calling a score-raising factor a booster."""
    data_p = tmp_path / "score.csv"
    report_p = tmp_path / "report.md"
    _write_toxicity_csv(data_p)

    with pytest.warns(DeprecationWarning):
        rc, stdout, stderr = _run_cli_inproc(
            capsys,
            [
                "analyze",
                "--data",
                str(data_p),
                "--target",
                "toxicity",
                "--output-report",
                str(report_p),
            ],
        )
    assert rc == 0, stderr

    assert "**f1**" in _section(stdout, "Significant Boosters")

    f1_row = _effects_table_row(report_p.read_text(), "f1")
    assert "ENABLE" in f1_row


def test_cli_version_matches_package_version():
    """Subprocess smoke #1: ``python -m prompt_prism`` & ``prompt_prism.cli.main`` ``--version``."""
    from prompt_prism import __version__

    assert re.match(r"^\d+\.\d+\.\d+(?:[A-Za-z0-9.+-]*)?$", __version__)
    for mod in ("prompt_prism.cli.main", "prompt_prism"):
        res = subprocess.run(
            [sys.executable, "-m", mod, "--version"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        assert __version__ in res.stdout


def test_cli_diagnose_calibrated_attribution_and_token_pruning(tmp_path, capsys):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    rows = []
    # 120 paired items (standard N >= 100): A=+0.25 booster, B=-0.15 harmful, C=0.000 bloat (SAFE_TO_PRUNE)
    for run_id, (a, b, c) in enumerate(
        [
            (0, 0, 0),
            (0, 0, 1),
            (0, 1, 0),
            (0, 1, 1),
            (1, 0, 0),
            (1, 0, 1),
            (1, 1, 0),
            (1, 1, 1),
        ]
    ):
        for s in range(120):
            base = 0.50 + 0.05 * ((s % 5) - 2)
            y = np.clip(
                base + 0.25 * a - 0.15 * b + float(rng.normal(0.0, 0.005)), 0.0, 1.0
            )
            rows.append(
                {
                    "run_id": run_id,
                    "sample_id": f"item_{s:03d}",
                    "A": a,
                    "B": b,
                    "C": c,
                    "f1": y,
                }
            )

    csv_p = tmp_path / "screen.csv"
    md_p = tmp_path / "diag.md"
    json_p = tmp_path / "diag.json"
    pd.DataFrame(rows).to_csv(csv_p, index=False)

    rc, stdout, stderr = _run_cli_inproc(
        capsys,
        [
            "diagnose",
            "--data",
            str(csv_p),
            "--target",
            "f1",
            "--token-costs",
            "A=80,B=100,C=320",
            "--prune-margin",
            "0.05",
            "--sign-flip",
            "500",
            "--output-report",
            str(md_p),
            "--json-out",
            str(json_p),
        ],
    )
    assert rc == 0, stderr
    assert "SAFE_TO_PRUNE" in stdout
    assert "KEEP" in stdout
    assert "REMOVE_HARMFUL" in stdout
    assert md_p.exists() and json_p.exists()

    payload = json.loads(json_p.read_text(encoding="utf-8"))
    verdicts = {f["factor_id"]: f["pruning_verdict"] for f in payload["factors"]}
    assert verdicts["A"] == "KEEP"
    assert verdicts["B"] == "REMOVE_HARMFUL"
    assert verdicts["C"] == "SAFE_TO_PRUNE"
    assert payload["estimated_prunable_tokens"] == 320
    assert payload["noise_floor"]["small_sample_warning"] is False


def test_cli_certify_and_verify_cert_fail_closed(tmp_path, capsys):
    import pandas as pd

    rows = []
    for s in range(600):
        group_idx = s // 2
        # Small non-zero paired variation across 300 groups (feasible under exact Gaffke at eps=0.02, E=2)
        jitter = 0.0005 * ((group_idx % 4) - 1.5)
        rows.append(
            {
                "sample_id": f"s_{s:03d}",
                "group_id": f"g_{group_idx:02d}",
                "env_id": "ref",
                "score": 0.90,
                "returned_model_version": "gemini-2.5-flash",
            }
        )
        rows.append(
            {
                "sample_id": f"s_{s:03d}",
                "group_id": f"g_{group_idx:02d}",
                "env_id": "fmt_whitespace",
                "score": round(0.898 + jitter, 6),
                "returned_model_version": "gemini-2.5-flash",
            }
        )
        rows.append(
            {
                "sample_id": f"s_{s:03d}",
                "group_id": f"g_{group_idx:02d}",
                "env_id": "word_paraphrase_1",
                "score": round(0.895 - jitter, 6),
                "returned_model_version": "gemini-2.5-flash",
            }
        )

    csv_p = tmp_path / "stab.csv"
    cert_p = tmp_path / "cert.json"
    pd.DataFrame(rows).to_csv(csv_p, index=False)

    with pytest.warns(UserWarning, match="Auto-inferred bounded_unit_interval"):
        rc_cert, out_cert, err_cert = _run_cli_inproc(
            capsys,
            [
                "certify",
                "--data",
                str(csv_p),
                "--target",
                "score",
                "--task-id",
                "banking77_intent",
                "--model-id",
                "gemini-2.5-flash",
                "--model-version",
                "gemini-2.5-flash",
                "--dataset-hash",
                "sha256_ds_01",
                "--parser-hash",
                "sha256_p_01",
                "--bootstrap",
                "200",
                "--output",
                str(cert_p),
                "--fail-on-error",
            ],
        )
    assert rc_cert == 0, err_cert
    assert "Status:              PASS" in out_cert
    assert cert_p.exists()

    # 1. Exact envelope match passes CI gate (exit code 0) — JSON & human-readable modes
    verify_ok_args = [
        "verify-cert",
        "--cert",
        str(cert_p),
        "--task-id",
        "banking77_intent",
        "--model-id",
        "gemini-2.5-flash",
        "--model-version",
        "gemini-2.5-flash",
        "--dataset-hash",
        "sha256_ds_01",
        "--parser-hash",
        "sha256_p_01",
        "--envs",
        "fmt_whitespace",
        "word_paraphrase_1",
    ]
    rc_ok, out_ok, err_ok = _run_cli_inproc(capsys, [*verify_ok_args, "--json"])
    assert rc_ok == 0, err_ok
    v_ok = json.loads(out_ok)
    assert v_ok["valid"] is True
    assert v_ok["evidence_state"] == "stability-certified"
    assert v_ok["can_display_passing_stability_badge"] is True

    rc_human, out_human, err_human = _run_cli_inproc(capsys, verify_ok_args)
    assert rc_human == 0, err_human
    assert "Valid:               True" in out_human

    # 2. Provider model version swap fails closed (exit code 1, no passing badge)
    verify_drift_args = [
        "verify-cert",
        "--cert",
        str(cert_p),
        "--task-id",
        "banking77_intent",
        "--model-id",
        "gemini-2.5-flash",
        "--model-version",
        "gemini-2.5-flash-2026-09",
        "--dataset-hash",
        "sha256_ds_01",
        "--parser-hash",
        "sha256_p_01",
        "--envs",
        "fmt_whitespace",
        "word_paraphrase_1",
    ]
    rc_drift, out_drift, _ = _run_cli_inproc(capsys, [*verify_drift_args, "--json"])
    assert rc_drift == 1
    v_drift = json.loads(out_drift)
    assert v_drift["valid"] is False
    assert v_drift["evidence_state"] == "predicted"
    assert v_drift["can_display_passing_stability_badge"] is False
    assert "OUT-OF-ENVELOPE" in v_drift["badge_label"]

    rc_drift_h, out_drift_h, _ = _run_cli_inproc(capsys, verify_drift_args)
    assert rc_drift_h == 1
    assert "Refusal Reasons:" in out_drift_h


def test_cli_list_metrics_deepeval_version_guard(monkeypatch):
    """list-metrics checks importlib.metadata.version('deepeval') >= (4, 2, 0) and quotes extras."""
    import importlib.metadata

    from prompt_prism.cli.cmd_metrics import _deepeval_status_line

    def _raise_not_found(pkg):
        raise importlib.metadata.PackageNotFoundError(pkg)

    monkeypatch.setattr(importlib.metadata, "version", _raise_not_found)
    missing_status = _deepeval_status_line()
    assert "NOT INSTALLED" in missing_status
    assert "'prompt-prism[deepeval]'" in missing_status

    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "4.1.10")
    old_status = _deepeval_status_line()
    assert "UNSUPPORTED VERSION 4.1.10" in old_status
    assert "'prompt-prism[deepeval]'" in old_status
    assert "AVAILABLE" not in old_status

    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "non-semver")
    unparsed_status = _deepeval_status_line()
    assert "UNSUPPORTED VERSION non-semver" in unparsed_status

    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "4.2.0")
    ok_status = _deepeval_status_line()
    assert "AVAILABLE (deepeval 4.2.0 >= 4.2.0)" == ok_status


def test_cli_no_subcommand_exits_2_and_help_clean(capsys):
    """Missing subcommands exit 2; help uses prompt-prism and omits [v2.0]/[v2.1] tags."""
    for argv in ([], ["tests"], ["tests", "review"]):
        rc, stdout, stderr = _run_cli_inproc(capsys, argv)
        assert rc == 2, f"Expected exit 2 for {argv!r}, got {rc}"
        assert "prompt-prism" in (stderr + stdout)

    rc_help, help_out, _ = _run_cli_inproc(capsys, ["--help"])
    assert rc_help == 0
    assert "[v2.0]" not in help_out
    assert "[v2.1]" not in help_out

    rc_ch, cert_help_out, _ = _run_cli_inproc(capsys, ["certify", "--help"])
    assert rc_ch == 0
    cert_help_norm = " ".join(cert_help_out.split())
    assert "promptprism_cert_v2.2.1" in cert_help_norm
    assert "20261118" in cert_help_norm
    assert "--minimize" in cert_help_norm
    assert "--prompt-sha256" in cert_help_norm
    assert "fail-closed default" in cert_help_norm

    rc_vch, vcert_help_out, _ = _run_cli_inproc(capsys, ["verify-cert", "--help"])
    assert rc_vch == 0
    vcert_help_norm = " ".join(vcert_help_out.split())
    assert "promptprism_cert_v2.2.1" in vcert_help_norm
    assert "--max-epsilon" in vcert_help_norm
    assert "--minimize" in vcert_help_norm
    assert "--prompt-sha256" in vcert_help_norm
    assert "fail-closed default" in vcert_help_norm


def test_cli_design_plan_optional_factors_consistency_and_nested_outputs(
    tmp_path, capsys
):
    """`design` allows --plan without --factors, validates mismatches, and creates parent dirs."""
    out_json = tmp_path / "nested" / "sub" / "design.json"
    rc_plan, _, err_plan = _run_cli_inproc(
        capsys, ["design", "--plan", "2(5-1)V", "--output", str(out_json)]
    )
    assert rc_plan == 0, err_plan
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["plan_id"] == "2(5-1)V"
    assert len(payload["factor_ids"]) == 5

    out_csv = tmp_path / "deep" / "csv" / "design.csv"
    rc_match, _, err_match = _run_cli_inproc(
        capsys,
        ["design", "--factors", "5", "--plan", "2(5-1)V", "--output", str(out_csv)],
    )
    assert rc_match == 0, err_match
    assert out_csv.exists()

    # Mismatch between --factors and --plan fails cleanly to stderr
    rc_mis, out_mis, err_mis = _run_cli_inproc(
        capsys, ["design", "--factors", "4", "--plan", "2(5-1)V"]
    )
    assert rc_mis == 1
    assert out_mis == ""
    assert "Conflicting arguments" in err_mis

    # Unknown --plan fails cleanly to stderr
    rc_unk, out_unk, err_unk = _run_cli_inproc(
        capsys, ["design", "--plan", "bogus_plan_999"]
    )
    assert rc_unk == 1
    assert out_unk == ""
    assert "not found in catalog" in err_unk

    # Neither --factors nor --plan fails cleanly to stderr
    rc_none, out_none, err_none = _run_cli_inproc(capsys, ["design"])
    assert rc_none == 1
    assert out_none == ""
    assert "Specify --factors" in err_none


@pytest.mark.legacy
def test_cli_analyze_error_streams_and_case_insensitive_html(tmp_path, capsys):
    """`analyze` writes errors to stderr, creates parent dirs, and detects .HTML case-insensitively."""
    import pandas as pd

    data_p = tmp_path / "tox.csv"
    _write_toxicity_csv(data_p)

    # analyze missing target -> stderr only
    rc_missing, out_missing, err_missing = _run_cli_inproc(
        capsys, ["analyze", "--data", str(data_p), "--target", "does_not_exist"]
    )
    assert rc_missing == 1
    assert out_missing == ""
    assert "not found in dataset" in err_missing

    # analyze dataset with no binary factors -> stderr only
    no_fac_p = tmp_path / "no_factors.csv"
    pd.DataFrame([{"sample_id": 0, "toxicity": 0.5}]).to_csv(no_fac_p, index=False)
    rc_nf, out_nf, err_nf = _run_cli_inproc(
        capsys, ["analyze", "--data", str(no_fac_p), "--target", "toxicity"]
    )
    assert rc_nf == 1
    assert out_nf == ""
    assert "no binary factor columns detected" in err_nf

    # analyze uppercase .HTML in nested directory
    html_out = tmp_path / "reports" / "nested" / "SUMMARY.HTML"
    with pytest.warns(DeprecationWarning):
        rc_html, _, err_html = _run_cli_inproc(
            capsys,
            [
                "analyze",
                "--data",
                str(data_p),
                "--target",
                "toxicity",
                "--output-report",
                str(html_out),
            ],
        )
    assert rc_html == 0, err_html
    assert html_out.exists()
    assert "<!DOCTYPE html>" in html_out.read_text(encoding="utf-8")


def test_cli_error_streams_malformed_inputs(tmp_path, capsys):
    """`diagnose` CLI errors on malformed inputs write cleanly to stderr (no traceback)."""
    data_p = tmp_path / "tox.csv"
    _write_toxicity_csv(data_p)

    # Missing file fails cleanly
    rc_nf, _, err_nf = _run_cli_inproc(
        capsys,
        ["diagnose", "--data", str(tmp_path / "missing.csv"), "--target", "a"],
    )
    assert rc_nf == 1
    assert "not found" in err_nf

    # Malformed JSONL & non-object JSONL & empty CSV fail cleanly to stderr (no traceback)
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"a": 1}\n{not valid json\n', encoding="utf-8")
    rc_jsonl, _, err_jsonl = _run_cli_inproc(
        capsys, ["diagnose", "--data", str(bad_jsonl), "--target", "a"]
    )
    assert rc_jsonl == 1
    assert "Error:" in err_jsonl
    assert "Traceback" not in err_jsonl

    arr_jsonl = tmp_path / "arr.jsonl"
    arr_jsonl.write_text("\n[1, 2, 3]\n", encoding="utf-8")
    rc_arr, _, err_arr = _run_cli_inproc(
        capsys, ["diagnose", "--data", str(arr_jsonl), "--target", "a"]
    )
    assert rc_arr == 1
    assert "expected JSON object" in err_arr

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    rc_csv, _, err_csv = _run_cli_inproc(
        capsys, ["diagnose", "--data", str(empty_csv), "--target", "a"]
    )
    assert rc_csv == 1
    assert "Error:" in err_csv
    assert "Traceback" not in err_csv

    # Missing target & no binary factors fail cleanly
    rc_mt, _, err_mt = _run_cli_inproc(
        capsys, ["diagnose", "--data", str(data_p), "--target", "nonexistent_metric"]
    )
    assert rc_mt == 1
    assert "not found in dataset" in err_mt

    # Bad --token-costs (non-int, float, negative, missing key, missing '=') exit cleanly via stderr
    for bad_cost in ("f1=abc", "f1=12.5", "f1=-10", "f1", "=10"):
        rc_tc, _, err_tc = _run_cli_inproc(
            capsys,
            [
                "diagnose",
                "--data",
                str(data_p),
                "--target",
                "toxicity",
                "--token-costs",
                bad_cost,
            ],
        )
        assert rc_tc == 1
        assert "Error:" in err_tc
        assert "Traceback" not in err_tc


def test_auto_detect_binary_factors_requires_two_values_and_excludes_metrics():
    """_auto_detect_binary_factors rejects constant columns, bools, nulls, unhashables, and metrics."""
    import pandas as pd

    from prompt_prism.cli.main import _auto_detect_binary_factors

    df = pd.DataFrame(
        {
            "run_id": [0, 1, 2, 3],
            "sample_id": ["s0", "s0", "s1", "s1"],
            "A": [0, 1, 0, 1],
            "B": [-1, 1, -1, 1],
            "bool_col": [True, False, True, False],
            "obj_bool": pd.Series([True, False, True, False], dtype=object),
            "all_null": [None, None, None, None],
            "list_meta": [["x"], ["y"], ["x"], ["y"]],
            "metric.extra": [0, 1, 0, 1],
            "metadata.flag": [0, 1, 0, 1],
            "const_zero": [0, 0, 0, 0],
            "const_one": [1, 1, 1, 1],
            "invalid_neg_zero": [-1, 0, -1, 0],
            "exact_match": [0, 1, 1, 0],
            "f1_score": [0, 1, 0, 1],
            "json_validity": [1, 0, 1, 0],
            "attribute_overlap": [0, 1, 1, 0],
            "levenshtein_sim": [0, 1, 0, 1],
            "levenshtein_similarity": [0, 1, 0, 1],
            "regex_match": [1, 0, 0, 1],
            "check_suite": [0, 1, 0, 1],
            "custom_metric": [1, 0, 1, 0],
            "tool_selection_match": [0, 1, 0, 1],
            "tool_args_schema_valid": [1, 0, 1, 0],
            "forbidden_tool_guard": [1, 0, 1, 0],
            "skill_triggered": [0, 1, 0, 1],
            "deepeval_faithfulness": [0, 1, 1, 0],
            "deepeval_toxicity": [1, 0, 1, 0],
            "score": [0.2, 0.9, 0.3, 0.8],
        }
    )
    assert _auto_detect_binary_factors(df, "score") == ["A", "B"]
    assert _auto_detect_binary_factors(df, "score", extra_exclude=["B"]) == ["A"]


def _build_cert_rows(
    n_items: int = 30,
    *,
    ref_score: float = 0.90,
    pert_score: float = 0.896,
    pert_id_prefix: str = "s",
    version: str = "v1",
):
    rows = []
    for i in range(n_items):
        jitter = 0.0005 * ((i % 4) - 1.5)
        rows.append(
            {
                "sample_id": f"s_{i:03d}",
                "env_id": "ref",
                "score": round(ref_score, 6),
                "returned_model_version": version,
            }
        )
        rows.append(
            {
                "sample_id": f"{pert_id_prefix}_{i:03d}",
                "env_id": "fmt_ws",
                "score": round(pert_score + jitter, 6),
                "returned_model_version": version,
            }
        )
    return rows


def test_cli_certify_bijection_null_version_minimize_and_verify_cert_hardening(
    tmp_path, capsys
):
    """End-to-end regression suite for certify pairing, null versions, --minimize, --prompt-sha256, --max-epsilon, and verify-cert fail-closed guarantees."""
    import pandas as pd

    base_args = [
        "certify",
        "--target",
        "score",
        "--task-id",
        "t1",
        "--model-id",
        "m1",
        "--model-version",
        "v1",
        "--dataset-hash",
        "dh1",
        "--parser-hash",
        "ph1",
        "--bootstrap",
        "150",
    ]

    # 1. Equal-length DISJOINT sample_ids MUST fail closed (never pass raw unaligned scores)
    disjoint_csv = tmp_path / "disjoint.csv"
    pd.DataFrame(_build_cert_rows(30, pert_id_prefix="other")).to_csv(
        disjoint_csv, index=False
    )
    rc_disjoint, _, err_disjoint = _run_cli_inproc(
        capsys, [*base_args, "--data", str(disjoint_csv)]
    )
    assert rc_disjoint == 1
    assert "Strict 1:1 'sample_id' pairing violated" in err_disjoint

    # 2. Duplicate sample_ids in ref or pert MUST be rejected
    dup_rows = _build_cert_rows(30)
    dup_rows.append(dict(dup_rows[0]))
    dup_csv = tmp_path / "dup.csv"
    pd.DataFrame(dup_rows).to_csv(dup_csv, index=False)
    rc_dup, _, err_dup = _run_cli_inproc(capsys, [*base_args, "--data", str(dup_csv)])
    assert rc_dup == 1
    assert "Duplicate 'sample_id'" in err_dup

    dup_pert_rows = _build_cert_rows(30)
    dup_pert_rows.append(dict(dup_pert_rows[1]))
    dup_pert_csv = tmp_path / "dup_pert.csv"
    pd.DataFrame(dup_pert_rows).to_csv(dup_pert_csv, index=False)
    rc_dup_p, _, err_dup_p = _run_cli_inproc(
        capsys, [*base_args, "--data", str(dup_pert_csv)]
    )
    assert rc_dup_p == 1
    assert "Duplicate 'sample_id' value(s) in perturbation environment" in err_dup_p

    # 3. Extra sample_id in pert MUST be rejected
    extra_rows = _build_cert_rows(30)
    extra_rows.append(
        {
            "sample_id": "s_extra",
            "env_id": "fmt_ws",
            "score": 0.90,
            "returned_model_version": "v1",
        }
    )
    extra_csv = tmp_path / "extra.csv"
    pd.DataFrame(extra_rows).to_csv(extra_csv, index=False)
    rc_extra, _, err_extra = _run_cli_inproc(
        capsys, [*base_args, "--data", str(extra_csv)]
    )
    assert rc_extra == 1
    assert "extra/unmatched sample_id" in err_extra

    # 4. Null/blank returned_model_version MUST NOT be silently dropped
    null_ver_rows = _build_cert_rows(30)
    null_ver_rows[1]["returned_model_version"] = None
    null_ver_csv = tmp_path / "null_ver.csv"
    pd.DataFrame(null_ver_rows).to_csv(null_ver_csv, index=False)
    rc_null_ver, _, err_null_ver = _run_cli_inproc(
        capsys, [*base_args, "--data", str(null_ver_csv)]
    )
    assert rc_null_ver == 1
    assert "missing/null value(s)" in err_null_ver

    blank_ver_rows = _build_cert_rows(30)
    blank_ver_rows[1]["returned_model_version"] = "   "
    blank_ver_csv = tmp_path / "blank_ver.csv"
    pd.DataFrame(blank_ver_rows).to_csv(blank_ver_csv, index=False)
    rc_blank_ver, _, err_blank_ver = _run_cli_inproc(
        capsys, [*base_args, "--data", str(blank_ver_csv)]
    )
    assert rc_blank_ver == 1
    assert "empty/blank value(s)" in err_blank_ver

    # 4b. Certify validation edge cases (missing col, null env/sample, missing ref, bad version-col, ref in --envs, absent env)
    missing_col_csv = tmp_path / "missing_col.csv"
    pd.DataFrame([{"sample_id": "s1", "score": 0.9}]).to_csv(
        missing_col_csv, index=False
    )
    rc_mc, _, err_mc = _run_cli_inproc(
        capsys, [*base_args, "--data", str(missing_col_csv)]
    )
    assert rc_mc == 1
    assert "required column 'env_id' not found" in err_mc

    null_env_rows = _build_cert_rows(10)
    null_env_rows[0]["env_id"] = None
    null_env_csv = tmp_path / "null_env.csv"
    pd.DataFrame(null_env_rows).to_csv(null_env_csv, index=False)
    rc_ne, _, err_ne = _run_cli_inproc(
        capsys, [*base_args, "--data", str(null_env_csv)]
    )
    assert rc_ne == 1
    assert "missing/null values" in err_ne

    null_sid_rows = _build_cert_rows(10)
    null_sid_rows[0]["sample_id"] = None
    null_sid_csv = tmp_path / "null_sid.csv"
    pd.DataFrame(null_sid_rows).to_csv(null_sid_csv, index=False)
    rc_ns, _, err_ns = _run_cli_inproc(
        capsys, [*base_args, "--data", str(null_sid_csv)]
    )
    assert rc_ns == 1
    assert "missing/null values" in err_ns

    no_ref_csv = tmp_path / "no_ref.csv"
    pd.DataFrame([{"sample_id": "s1", "env_id": "fmt_ws", "score": 0.9}]).to_csv(
        no_ref_csv, index=False
    )
    rc_nr, _, err_nr = _run_cli_inproc(capsys, [*base_args, "--data", str(no_ref_csv)])
    assert rc_nr == 1
    assert "reference environment 'ref' not found" in err_nr

    ok_small_csv = tmp_path / "small.csv"
    pd.DataFrame(_build_cert_rows(30)).to_csv(ok_small_csv, index=False)
    rc_ref_in_envs, _, err_ref_in_envs = _run_cli_inproc(
        capsys, [*base_args, "--data", str(ok_small_csv), "--envs", "ref", "fmt_ws"]
    )
    assert rc_ref_in_envs == 1
    assert "cannot also be listed in --envs" in err_ref_in_envs

    rc_bad_vc, _, err_bad_vc = _run_cli_inproc(
        capsys,
        [*base_args, "--data", str(ok_small_csv), "--version-col", "no_such_col"],
    )
    assert rc_bad_vc == 1
    assert "not found in dataset" in err_bad_vc

    # Non-numeric ref & pert scores fail cleanly
    bad_num_rows = _build_cert_rows(10)
    bad_num_rows[0]["score"] = "not_a_float"
    bad_num_csv = tmp_path / "bad_num.csv"
    pd.DataFrame(bad_num_rows).to_csv(bad_num_csv, index=False)
    rc_bn, _, err_bn = _run_cli_inproc(capsys, [*base_args, "--data", str(bad_num_csv)])
    assert rc_bn == 1
    assert "Non-numeric values" in err_bn

    bad_pnum_rows = _build_cert_rows(10)
    bad_pnum_rows[1]["score"] = "oops"
    bad_pnum_csv = tmp_path / "bad_pnum.csv"
    pd.DataFrame(bad_pnum_rows).to_csv(bad_pnum_csv, index=False)
    rc_bpn, _, err_bpn = _run_cli_inproc(
        capsys, [*base_args, "--data", str(bad_pnum_csv)]
    )
    assert rc_bpn == 1
    assert "Non-numeric values" in err_bpn

    # 5. --minimize catches lower-is-better regression as FAIL (and verify-cert MUST NOT report confirmation-validated)
    min_fail_csv = tmp_path / "min_fail.csv"
    pd.DataFrame(_build_cert_rows(30, ref_score=0.05, pert_score=0.25)).to_csv(
        min_fail_csv, index=False
    )
    fail_cert_p = tmp_path / "certs" / "fail_min.json"
    with pytest.warns(UserWarning, match="Auto-inferred bounded_unit_interval"):
        rc_min_fail, _, _ = _run_cli_inproc(
            capsys,
            [
                *base_args,
                "--data",
                str(min_fail_csv),
                "--minimize",
                "--prompt-sha256",
                "sha_prompt_abc",
                "--output",
                str(fail_cert_p),
                "--fail-on-error",
            ],
        )
    assert rc_min_fail == 2
    assert fail_cert_p.exists()
    fail_cert_obj = json.loads(fail_cert_p.read_text(encoding="utf-8"))
    assert fail_cert_obj["status"] == "FAIL"
    assert fail_cert_obj["envelope"]["maximize"] is False
    assert fail_cert_obj["envelope"]["prompt_sha256"] == "sha_prompt_abc"

    rc_verify_fail, out_verify_fail, _ = _run_cli_inproc(
        capsys,
        [
            "verify-cert",
            "--cert",
            str(fail_cert_p),
            "--task-id",
            "t1",
            "--model-id",
            "m1",
            "--model-version",
            "v1",
            "--dataset-hash",
            "dh1",
            "--parser-hash",
            "ph1",
            "--envs",
            "fmt_ws",
            "--minimize",
            "--prompt-sha256",
            "sha_prompt_abc",
            "--json",
        ],
    )
    assert rc_verify_fail == 1
    v_fail = json.loads(out_verify_fail)
    assert v_fail["valid"] is False
    assert v_fail["evidence_state"] == "predicted"
    assert v_fail["evidence_state"] != "confirmation-validated"
    assert v_fail["can_display_passing_stability_badge"] is False

    # 6. Passing --minimize + --prompt-sha256 cert verified with --max-epsilon & strict envelope checks
    min_pass_csv = tmp_path / "min_pass.csv"
    pd.DataFrame(_build_cert_rows(220, ref_score=0.10, pert_score=0.102)).to_csv(
        min_pass_csv, index=False
    )
    pass_cert_p = tmp_path / "certs" / "pass_min.json"
    with pytest.warns(UserWarning, match="Auto-inferred bounded_unit_interval"):
        rc_min_pass, _, err_min_pass = _run_cli_inproc(
            capsys,
            [
                *base_args,
                "--data",
                str(min_pass_csv),
                "--minimize",
                "--prompt-sha256",
                "sha_prompt_abc",
                "--epsilon",
                "0.02",
                "--output",
                str(pass_cert_p),
                "--fail-on-error",
            ],
        )
    assert rc_min_pass == 0, err_min_pass

    verify_base = [
        "verify-cert",
        "--cert",
        str(pass_cert_p),
        "--task-id",
        "t1",
        "--model-id",
        "m1",
        "--model-version",
        "v1",
        "--dataset-hash",
        "dh1",
        "--parser-hash",
        "ph1",
        "--envs",
        "fmt_ws",
        "--json",
    ]
    # Exact match + compatible --max-epsilon passes
    rc_ok, out_ok, err_ok = _run_cli_inproc(
        capsys,
        [
            *verify_base,
            "--minimize",
            "--prompt-sha256",
            "sha_prompt_abc",
            "--max-epsilon",
            "0.05",
        ],
    )
    assert rc_ok == 0, err_ok
    assert json.loads(out_ok)["valid"] is True

    # Stricter --max-epsilon refuses cert
    rc_eps, out_eps, _ = _run_cli_inproc(
        capsys,
        [
            *verify_base,
            "--minimize",
            "--prompt-sha256",
            "sha_prompt_abc",
            "--max-epsilon",
            "0.01",
        ],
    )
    assert rc_eps == 1
    assert any(
        "epsilon_exceeds_max" in r for r in json.loads(out_eps)["mismatch_reasons"]
    )

    # Missing --minimize fails closed
    rc_dir, out_dir, _ = _run_cli_inproc(
        capsys, [*verify_base, "--prompt-sha256", "sha_prompt_abc"]
    )
    assert rc_dir == 1
    assert any(
        "maximize_mismatch" in r for r in json.loads(out_dir)["mismatch_reasons"]
    )

    # Wrong --prompt-sha256 fails closed
    rc_prompt, out_prompt, _ = _run_cli_inproc(
        capsys, [*verify_base, "--minimize", "--prompt-sha256", "sha_prompt_CHANGED"]
    )
    assert rc_prompt == 1
    assert any(
        "prompt_sha256_mismatch" in r
        for r in json.loads(out_prompt)["mismatch_reasons"]
    )

    # 7. Missing/malformed --cert JSON & malformed --decoding-json exit cleanly to stderr (no traceback)
    rc_miss_cert, _, err_miss_cert = _run_cli_inproc(
        capsys,
        [
            "verify-cert",
            "--cert",
            str(tmp_path / "does_not_exist.json"),
            "--task-id",
            "t1",
            "--model-id",
            "m1",
            "--model-version",
            "v1",
            "--dataset-hash",
            "dh1",
            "--parser-hash",
            "ph1",
            "--envs",
            "fmt_ws",
        ],
    )
    assert rc_miss_cert == 1
    assert "not found" in err_miss_cert

    bad_cert = tmp_path / "bad_cert.json"
    bad_cert.write_text("{not valid json", encoding="utf-8")
    rc_bad_cert, _, err_bad_cert = _run_cli_inproc(
        capsys,
        [
            "verify-cert",
            "--cert",
            str(bad_cert),
            "--task-id",
            "t1",
            "--model-id",
            "m1",
            "--model-version",
            "v1",
            "--dataset-hash",
            "dh1",
            "--parser-hash",
            "ph1",
            "--envs",
            "fmt_ws",
        ],
    )
    assert rc_bad_cert == 1
    assert "Error:" in err_bad_cert
    assert "Traceback" not in err_bad_cert

    for bad_dec in ("[1, 2, 3]", "{invalid_json"):
        rc_bad_dec, _, err_bad_dec = _run_cli_inproc(
            capsys,
            [
                *verify_base,
                "--minimize",
                "--prompt-sha256",
                "sha_prompt_abc",
                "--decoding-json",
                bad_dec,
            ],
        )
        assert rc_bad_dec == 1
        assert "Error:" in err_bad_dec
        assert "Traceback" not in err_bad_dec


def test_cli_diagnose_jsonl_and_testset_coverage_branches(tmp_path, capsys):
    """Exercise JSONL loading and ``diagnose --tests`` coverage/split/alias branches in-process."""
    from prompt_prism.testgen.models import TestCase, TestSet, TestSetManifest

    ts_dir = tmp_path / "ts"
    cases = []
    for i in range(40):
        cases.append(
            TestCase(
                id=f"d_{i:02d}",
                inputs={"q": f"Q{i}"},
                kind="targeted",
                split="discovery",
                targets_factors=["A"],
                intended_factor="A",
                tagger_factors=["A"],
                tagger_agrees=True,
                review="accepted",
            )
        )
    for i in range(6):
        cases.append(
            TestCase(
                id=f"c_{i:02d}",
                inputs={"q": f"C{i}"},
                kind="baseline",
                split="confirmation",
                targets_factors=[],
                review="accepted",
            )
        )
    ts = TestSet(
        manifest=TestSetManifest(
            template_sha256="a" * 64,
            factor_id_to_name={"A": "clause_a"},
        ),
        cases=cases,
    )
    ts.save(ts_dir)

    rows = []
    for run_id, a in enumerate([0, 1]):
        for i in range(40):
            rows.append(
                {
                    "run_id": run_id,
                    "sample_id": f"d_{i:02d}",
                    "A": a,
                    "score": 0.3 + 0.5 * a + 0.001 * (i % 5),
                }
            )
    jsonl_p = tmp_path / "diag_rows.jsonl"
    jsonl_p.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8"
    )

    # Unfrozen TestSet rejected unless --allow-unfrozen
    rc_unfrozen, _, err_unfrozen = _run_cli_inproc(
        capsys,
        [
            "diagnose",
            "--data",
            str(jsonl_p),
            "--target",
            "score",
            "--tests",
            str(ts_dir),
        ],
    )
    assert rc_unfrozen == 1
    assert "not frozen" in err_unfrozen

    # Missing TestSet dir rejected cleanly
    rc_miss_ts, _, err_miss_ts = _run_cli_inproc(
        capsys,
        [
            "diagnose",
            "--data",
            str(jsonl_p),
            "--target",
            "score",
            "--tests",
            str(tmp_path / "no_ts"),
        ],
    )
    assert rc_miss_ts == 1
    assert "Error:" in err_miss_ts

    # Freeze and run with factor-name alias token cost ("clause_a=120") + JSONL data
    ts.freeze()
    ts.save(ts_dir)
    rc_ok, out_ok, err_ok = _run_cli_inproc(
        capsys,
        [
            "diagnose",
            "--data",
            str(jsonl_p),
            "--target",
            "score",
            "--tests",
            str(ts_dir),
            "--token-costs",
            "clause_a=120,",
            "--sign-flip",
            "100",
        ],
    )
    assert rc_ok == 0, err_ok
    assert "KEEP" in out_ok

    # Wrong split hint when confirmation data is passed under default --split discovery
    conf_jsonl = tmp_path / "conf_only.jsonl"
    conf_rows = [
        {"run_id": a, "sample_id": f"c_{i:02d}", "A": a, "score": 0.5 + 0.2 * a}
        for a in (0, 1)
        for i in range(6)
    ]
    conf_jsonl.write_text(
        "\n".join(json.dumps(r) for r in conf_rows) + "\n", encoding="utf-8"
    )
    rc_split, _, err_split = _run_cli_inproc(
        capsys,
        [
            "diagnose",
            "--data",
            str(conf_jsonl),
            "--target",
            "score",
            "--tests",
            str(ts_dir),
            "--split",
            "discovery",
        ],
    )
    assert rc_split == 1
    assert "Pass --split confirmation" in err_split

    # Mixed discovery + confirmation data triggers split leakage warning on --split all
    mixed_jsonl = tmp_path / "mixed.jsonl"
    mixed_jsonl.write_text(
        "\n".join(json.dumps(r) for r in (rows + conf_rows)) + "\n", encoding="utf-8"
    )
    rc_mix, out_mix, err_mix = _run_cli_inproc(
        capsys,
        [
            "diagnose",
            "--data",
            str(mixed_jsonl),
            "--target",
            "score",
            "--tests",
            str(ts_dir),
            "--split",
            "all",
            "--sign-flip",
            "0",
        ],
    )
    assert rc_mix == 0, err_mix
    assert "Split leakage detected" in out_mix


def test_cli_import_purity_and_slim_main_entrypoint(tmp_path):
    """Subprocess smoke #2: cli/main.py stays slim (<250 lines) and --version / verify-cert import zero heavy scientific/plotting libraries."""
    import prompt_prism

    pkg_dir = str(Path(prompt_prism.__file__).resolve().parent)
    main_py = Path(pkg_dir) / "cli" / "main.py"
    assert len(main_py.read_text(encoding="utf-8").splitlines()) < 250

    probe = """
import sys, types

# Isolate CLI + core import purity from root package __init__.py
pkg = types.ModuleType("prompt_prism")
pkg.__path__ = [__PKG_DIR__]
sys.modules["prompt_prism"] = pkg

FORBIDDEN = ("pandas", "numpy", "scipy", "statsmodels", "matplotlib")

from prompt_prism.cli.main import main

try:
    main(["--version"])
except SystemExit as exc:
    assert exc.code == 0, exc.code

leaked_v = [m for m in FORBIDDEN if m in sys.modules]
assert not leaked_v, f"--version leaked: {leaked_v}"

from prompt_prism.core.models import OperatingEnvelopeSpec, PromptStabilityCertificate

env = OperatingEnvelopeSpec(
    task_id="t",
    model_id="m",
    model_version="v1",
    dataset_partition_hash="dh",
    parser_hash="ph",
    perturbation_env_ids=["e1"],
)
cert = PromptStabilityCertificate(
    envelope=env,
    status="PASS",
    alpha=0.05,
    n_items=40,
    reference_mean=0.9,
    d_stability_estimate=0.005,
    d_stability_upper_95_sim=0.01,
    epsilon_stability=0.02,
)
cert_path = sys.argv[1]
with open(cert_path, "w", encoding="utf-8") as f:
    f.write(cert.model_dump_json())

main([
    "verify-cert",
    "--cert", cert_path,
    "--task-id", "t",
    "--model-id", "m",
    "--model-version", "v1",
    "--dataset-hash", "dh",
    "--parser-hash", "ph",
    "--envs", "e1",
    "--json",
])

leaked_vc = [m for m in FORBIDDEN if m in sys.modules]
assert not leaked_vc, f"verify-cert leaked: {leaked_vc}"
""".replace("__PKG_DIR__", repr(pkg_dir))
    cert_file = tmp_path / "purity_cert.json"
    res = subprocess.run(
        [sys.executable, "-c", probe, str(cert_file)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_cli_subprocess_design_and_verify_cert_smoke(tmp_path):
    """Subprocess smoke #3: real subprocess round-trip for ``design`` + ``verify-cert``."""
    from prompt_prism.core.models import (
        OperatingEnvelopeSpec,
        PromptStabilityCertificate,
    )

    out_design = tmp_path / "subproc_design.json"
    res_design = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism",
            "design",
            "--factors",
            "5",
            "--runs",
            "16",
            "--output",
            str(out_design),
        ],
        capture_output=True,
        text=True,
    )
    assert res_design.returncode == 0, res_design.stderr
    assert out_design.is_file()
    design_payload = json.loads(out_design.read_text(encoding="utf-8"))
    assert design_payload["plan_id"] == "2(5-1)V"

    env = OperatingEnvelopeSpec(
        task_id="smoke_task",
        model_id="gemini-2.5-flash",
        model_version="gemini-2.5-flash",
        dataset_partition_hash="sha256_ds_smoke",
        parser_hash="sha256_p_smoke",
        perturbation_env_ids=["fmt_ws"],
    )
    cert = PromptStabilityCertificate(
        envelope=env,
        status="PASS",
        alpha=0.05,
        n_items=60,
        reference_mean=0.92,
        d_stability_estimate=0.002,
        d_stability_upper_95_sim=0.009,
        epsilon_stability=0.02,
    )
    cert_path = tmp_path / "smoke_cert.json"
    cert_path.write_text(cert.model_dump_json(indent=2) + "\n", encoding="utf-8")

    res_verify = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism",
            "verify-cert",
            "--cert",
            str(cert_path),
            "--task-id",
            "smoke_task",
            "--model-id",
            "gemini-2.5-flash",
            "--model-version",
            "gemini-2.5-flash",
            "--dataset-hash",
            "sha256_ds_smoke",
            "--parser-hash",
            "sha256_p_smoke",
            "--envs",
            "fmt_ws",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert res_verify.returncode == 0, res_verify.stderr
    v_payload = json.loads(res_verify.stdout)
    assert v_payload["valid"] is True
    assert v_payload["evidence_state"] == "stability-certified"
