"""
Unit tests for CLI commands.
"""

import re
import subprocess
import sys

import pytest


def test_cli_list_designs():
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "list-designs",
            "--factors",
            "5",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "2(5-1)V" in res.stdout
    assert "2(5-2)III" in res.stdout


def test_cli_generate_design():
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "design",
            "--factors",
            "5",
            "--runs",
            "16",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "2(5-1)V" in res.stdout
    assert "combination" in res.stdout


def test_cli_alias():
    res = subprocess.run(
        [sys.executable, "-m", "prompt_prism.cli.main", "alias", "--plan", "2(5-1)V"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "Plan: 2(5-1)V" in res.stdout
    assert "Defining Relation:" in res.stdout

    # Unknown plan exits non-zero and prints error strictly to stderr
    res_err = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "alias",
            "--plan",
            "unknown_plan_xyz",
        ],
        capture_output=True,
        text=True,
    )
    assert res_err.returncode != 0
    assert res_err.stdout == ""
    assert "not found in catalog" in res_err.stderr


def test_cli_list_metrics():
    res = subprocess.run(
        [sys.executable, "-m", "prompt_prism.cli.main", "list-metrics"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "exact_match" in res.stdout
    assert "faithfulness" in res.stdout
    assert "hallucination" in res.stdout

    # No decorative emojis anywhere in list-metrics output
    for emoji in ("📊", "⚡", "🎯", "🔍", "✅", "⚠️"):
        assert emoji not in res.stdout

    # check_suite and custom_metric must be outside the Zero-Cost / Offline deterministic bucket
    det_section = res.stdout.split("1. Built-in Deterministic Metrics", 1)[1].split(
        "2. Composite & User-Defined Metrics", 1
    )[0]
    comp_section = res.stdout.split("2. Composite & User-Defined Metrics", 1)[1].split(
        "3. DeepEval LLM-as-a-Judge Metrics", 1
    )[0]
    assert "exact_match" in det_section
    assert "check_suite" not in det_section
    assert "custom_metric" not in det_section
    assert "check_suite" in comp_section
    assert "custom_metric" in comp_section

    # JudgeCache is calibrated as opt-in
    assert "Opt-in SQLite JudgeCache" in res.stdout

    # Introspected DeepEval catalog must include EVERY kind, its actual Metric.name
    # (deepeval_<kind>), and its direction from DEEPEVAL_METRIC_SPECS.
    from prompt_prism.evaluation.deepeval_metrics import DEEPEVAL_METRIC_SPECS

    for kind, spec in DEEPEVAL_METRIC_SPECS.items():
        line = next(
            (
                ln
                for ln in res.stdout.splitlines()
                if ln.strip().startswith(f"- {kind} ")
            ),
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
def test_cli_analyze_minimize_report_agrees_with_recommendation(tmp_path):
    """`analyze --minimize` must apply the direction to the effects, not just the optimizer.

    Regression: run_anova was called without `maximize`, so every FactorEffect kept the
    maximize-direction action_recommendation that the report table and Pareto chart
    render, while the optimizer flipped. The same report then called f1 harmful in its
    recommendation and told the reader to ENABLE it one table down.
    """
    data_p = tmp_path / "tox.csv"
    report_p = tmp_path / "report.md"
    _write_toxicity_csv(data_p)

    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "analyze",
            "--data",
            str(data_p),
            "--target",
            "toxicity",
            "--minimize",
            "--output-report",
            str(report_p),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    # The recommendation calls the toxicity-raising factor harmful ...
    assert "**f1**" in _section(res.stdout, "Harmful Factors")

    # ... and the report's main-effects table must not contradict it.
    f1_row = _effects_table_row(report_p.read_text(), "f1")
    assert (
        "DISABLE" in f1_row
    ), f"report table contradicts the recommendation: {f1_row!r}"
    assert "ENABLE" not in f1_row


@pytest.mark.legacy
def test_cli_analyze_maximize_is_unaffected(tmp_path):
    """The default (maximize) direction keeps calling a score-raising factor a booster."""
    data_p = tmp_path / "score.csv"
    report_p = tmp_path / "report.md"
    _write_toxicity_csv(data_p)

    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "analyze",
            "--data",
            str(data_p),
            "--target",
            "toxicity",
            "--output-report",
            str(report_p),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    assert "**f1**" in _section(res.stdout, "Significant Boosters")

    f1_row = _effects_table_row(report_p.read_text(), "f1")
    assert "ENABLE" in f1_row


def test_cli_version_reports_2_0():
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


def test_cli_diagnose_calibrated_attribution_and_token_pruning(tmp_path):
    import json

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

    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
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
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "SAFE_TO_PRUNE" in res.stdout
    assert "KEEP" in res.stdout
    assert "REMOVE_HARMFUL" in res.stdout
    assert md_p.exists() and json_p.exists()

    payload = json.loads(json_p.read_text(encoding="utf-8"))
    verdicts = {f["factor_id"]: f["pruning_verdict"] for f in payload["factors"]}
    assert verdicts["A"] == "KEEP"
    assert verdicts["B"] == "REMOVE_HARMFUL"
    assert verdicts["C"] == "SAFE_TO_PRUNE"
    assert payload["estimated_prunable_tokens"] == 320
    assert payload["noise_floor"]["small_sample_warning"] is False


def test_cli_certify_and_verify_cert_fail_closed(tmp_path):
    import json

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

    res_cert = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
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
        capture_output=True,
        text=True,
    )
    assert res_cert.returncode == 0, res_cert.stderr
    assert "Status:              PASS" in res_cert.stdout
    assert cert_p.exists()

    # 1. Exact envelope match passes CI gate (exit code 0)
    res_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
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
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    v_ok = json.loads(res_ok.stdout)
    assert v_ok["valid"] is True
    assert v_ok["evidence_state"] == "stability-certified"
    assert v_ok["can_display_passing_stability_badge"] is True

    # 2. Provider model version swap fails closed (exit code 1, no passing badge)
    res_drift = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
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
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert res_drift.returncode == 1
    v_drift = json.loads(res_drift.stdout)
    assert v_drift["valid"] is False
    assert v_drift["evidence_state"] == "predicted"
    assert v_drift["can_display_passing_stability_badge"] is False
    assert "OUT-OF-ENVELOPE" in v_drift["badge_label"]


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

    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "4.2.0")
    ok_status = _deepeval_status_line()
    assert "AVAILABLE (deepeval 4.2.0 >= 4.2.0)" == ok_status


def test_cli_no_subcommand_exits_2_and_help_clean():
    """Missing subcommands exit 2; help uses prompt-prism and omits [v2.0]/[v2.1] tags."""
    for argv in ([], ["tests"], ["tests", "review"]):
        res = subprocess.run(
            [sys.executable, "-m", "prompt_prism.cli.main", *argv],
            capture_output=True,
            text=True,
        )
        assert (
            res.returncode == 2
        ), f"Expected exit 2 for {argv!r}, got {res.returncode}"
        assert "prompt-prism" in (res.stderr + res.stdout)

    help_res = subprocess.run(
        [sys.executable, "-m", "prompt_prism.cli.main", "--help"],
        capture_output=True,
        text=True,
    )
    assert help_res.returncode == 0
    assert "[v2.0]" not in help_res.stdout
    assert "[v2.1]" not in help_res.stdout

    cert_help = subprocess.run(
        [sys.executable, "-m", "prompt_prism.cli.main", "certify", "--help"],
        capture_output=True,
        text=True,
    )
    assert cert_help.returncode == 0
    cert_help_norm = " ".join(cert_help.stdout.split())
    assert "promptprism_cert_v2.2.1" in cert_help_norm
    assert "20261118" in cert_help_norm
    assert "--minimize" in cert_help_norm
    assert "--prompt-sha256" in cert_help_norm
    assert "fail-closed default" in cert_help_norm

    vcert_help = subprocess.run(
        [sys.executable, "-m", "prompt_prism.cli.main", "verify-cert", "--help"],
        capture_output=True,
        text=True,
    )
    assert vcert_help.returncode == 0
    vcert_help_norm = " ".join(vcert_help.stdout.split())
    assert "promptprism_cert_v2.2.1" in vcert_help_norm
    assert "--max-epsilon" in vcert_help_norm
    assert "--minimize" in vcert_help_norm
    assert "--prompt-sha256" in vcert_help_norm
    assert "fail-closed default" in vcert_help_norm


def test_cli_design_plan_optional_factors_consistency_and_nested_outputs(tmp_path):
    """`design` allows --plan without --factors, validates mismatches, and creates parent dirs."""
    import json

    out_json = tmp_path / "nested" / "sub" / "design.json"
    res_plan_only = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "design",
            "--plan",
            "2(5-1)V",
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
    )
    assert res_plan_only.returncode == 0, res_plan_only.stderr
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["plan_id"] == "2(5-1)V"
    assert len(payload["factor_ids"]) == 5

    out_csv = tmp_path / "deep" / "csv" / "design.csv"
    res_match = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "design",
            "--factors",
            "5",
            "--plan",
            "2(5-1)V",
            "--output",
            str(out_csv),
        ],
        capture_output=True,
        text=True,
    )
    assert res_match.returncode == 0, res_match.stderr
    assert out_csv.exists()

    # Mismatch between --factors and --plan fails cleanly to stderr
    res_mismatch = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "design",
            "--factors",
            "4",
            "--plan",
            "2(5-1)V",
        ],
        capture_output=True,
        text=True,
    )
    assert res_mismatch.returncode == 1
    assert res_mismatch.stdout == ""
    assert "Conflicting arguments" in res_mismatch.stderr

    # Unknown --plan fails cleanly to stderr
    res_unknown = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "design",
            "--plan",
            "bogus_plan_999",
        ],
        capture_output=True,
        text=True,
    )
    assert res_unknown.returncode == 1
    assert res_unknown.stdout == ""
    assert "not found in catalog" in res_unknown.stderr

    # Neither --factors nor --plan fails cleanly to stderr
    res_neither = subprocess.run(
        [sys.executable, "-m", "prompt_prism.cli.main", "design"],
        capture_output=True,
        text=True,
    )
    assert res_neither.returncode == 1
    assert res_neither.stdout == ""
    assert "Specify --factors" in res_neither.stderr


@pytest.mark.legacy
def test_cli_analyze_error_streams_and_case_insensitive_html(tmp_path):
    """`analyze` writes errors to stderr, creates parent dirs, and detects .HTML case-insensitively."""
    data_p = tmp_path / "tox.csv"
    _write_toxicity_csv(data_p)

    # analyze missing target -> stderr only
    res_missing = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "analyze",
            "--data",
            str(data_p),
            "--target",
            "does_not_exist",
        ],
        capture_output=True,
        text=True,
    )
    assert res_missing.returncode == 1
    assert res_missing.stdout == ""
    assert "not found in dataset" in res_missing.stderr

    # analyze uppercase .HTML in nested directory
    html_out = tmp_path / "reports" / "nested" / "SUMMARY.HTML"
    res_html = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "analyze",
            "--data",
            str(data_p),
            "--target",
            "toxicity",
            "--output-report",
            str(html_out),
        ],
        capture_output=True,
        text=True,
    )
    assert res_html.returncode == 0, res_html.stderr
    assert html_out.exists()
    assert "<!DOCTYPE html>" in html_out.read_text(encoding="utf-8")


def test_cli_error_streams_malformed_inputs(tmp_path):
    """`diagnose` CLI errors on malformed inputs write cleanly to stderr (no traceback)."""
    data_p = tmp_path / "tox.csv"
    _write_toxicity_csv(data_p)

    # Malformed JSONL & empty CSV fail cleanly to stderr (no traceback)
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"a": 1}\n{not valid json\n', encoding="utf-8")
    res_jsonl = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "diagnose",
            "--data",
            str(bad_jsonl),
            "--target",
            "a",
        ],
        capture_output=True,
        text=True,
    )
    assert res_jsonl.returncode == 1
    assert "Error:" in res_jsonl.stderr
    assert "Traceback" not in res_jsonl.stderr

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    res_csv = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "diagnose",
            "--data",
            str(empty_csv),
            "--target",
            "a",
        ],
        capture_output=True,
        text=True,
    )
    assert res_csv.returncode == 1
    assert "Error:" in res_csv.stderr
    assert "Traceback" not in res_csv.stderr

    # Bad --token-costs (non-int, float, negative) exit cleanly via stderr
    for bad_cost in ("f1=abc", "f1=12.5", "f1=-10", "f1"):
        res_tc = subprocess.run(
            [
                sys.executable,
                "-m",
                "prompt_prism.cli.main",
                "diagnose",
                "--data",
                str(data_p),
                "--target",
                "toxicity",
                "--token-costs",
                bad_cost,
            ],
            capture_output=True,
            text=True,
        )
        assert res_tc.returncode == 1
        assert "Error:" in res_tc.stderr
        assert "Traceback" not in res_tc.stderr


def test_auto_detect_binary_factors_requires_two_values_and_excludes_metrics():
    """_auto_detect_binary_factors rejects constant columns and sibling binary metrics."""
    import pandas as pd

    from prompt_prism.cli.main import _auto_detect_binary_factors

    df = pd.DataFrame(
        {
            "run_id": [0, 1, 2, 3],
            "sample_id": ["s0", "s0", "s1", "s1"],
            "A": [0, 1, 0, 1],
            "B": [-1, 1, -1, 1],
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
            "deepeval_faithfulness": [0, 1, 1, 0],
            "deepeval_toxicity": [1, 0, 1, 0],
            "score": [0.2, 0.9, 0.3, 0.8],
        }
    )
    assert _auto_detect_binary_factors(df, "score") == ["A", "B"]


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
    tmp_path,
):
    """End-to-end regression suite for certify pairing, null versions, --minimize, --prompt-sha256, --max-epsilon, and verify-cert fail-closed guarantees."""
    import json

    import pandas as pd

    base_args = [
        sys.executable,
        "-m",
        "prompt_prism.cli.main",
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
    res_disjoint = subprocess.run(
        [*base_args, "--data", str(disjoint_csv)],
        capture_output=True,
        text=True,
    )
    assert res_disjoint.returncode == 1
    assert "Strict 1:1 'sample_id' pairing violated" in res_disjoint.stderr

    # 2. Duplicate sample_ids in ref or pert MUST be rejected
    dup_rows = _build_cert_rows(30)
    dup_rows.append(dict(dup_rows[0]))
    dup_csv = tmp_path / "dup.csv"
    pd.DataFrame(dup_rows).to_csv(dup_csv, index=False)
    res_dup = subprocess.run(
        [*base_args, "--data", str(dup_csv)],
        capture_output=True,
        text=True,
    )
    assert res_dup.returncode == 1
    assert "Duplicate 'sample_id'" in res_dup.stderr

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
    res_extra = subprocess.run(
        [*base_args, "--data", str(extra_csv)],
        capture_output=True,
        text=True,
    )
    assert res_extra.returncode == 1
    assert "extra/unmatched sample_id" in res_extra.stderr

    # 4. Null/missing returned_model_version MUST NOT be silently dropped
    null_ver_rows = _build_cert_rows(30)
    null_ver_rows[1]["returned_model_version"] = None
    null_ver_csv = tmp_path / "null_ver.csv"
    pd.DataFrame(null_ver_rows).to_csv(null_ver_csv, index=False)
    res_null_ver = subprocess.run(
        [*base_args, "--data", str(null_ver_csv)],
        capture_output=True,
        text=True,
    )
    assert res_null_ver.returncode == 1
    assert "missing/null value(s)" in res_null_ver.stderr

    # 5. --minimize catches lower-is-better regression as FAIL (and verify-cert MUST NOT report confirmation-validated)
    min_fail_csv = tmp_path / "min_fail.csv"
    pd.DataFrame(_build_cert_rows(30, ref_score=0.05, pert_score=0.25)).to_csv(
        min_fail_csv, index=False
    )
    fail_cert_p = tmp_path / "certs" / "fail_min.json"
    res_min_fail = subprocess.run(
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
        capture_output=True,
        text=True,
    )
    assert res_min_fail.returncode == 2
    assert fail_cert_p.exists()
    fail_cert_obj = json.loads(fail_cert_p.read_text(encoding="utf-8"))
    assert fail_cert_obj["status"] == "FAIL"
    assert fail_cert_obj["envelope"]["maximize"] is False
    assert fail_cert_obj["envelope"]["prompt_sha256"] == "sha_prompt_abc"

    res_verify_fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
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
        capture_output=True,
        text=True,
    )
    assert res_verify_fail.returncode == 1
    v_fail = json.loads(res_verify_fail.stdout)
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
    res_min_pass = subprocess.run(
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
        capture_output=True,
        text=True,
    )
    assert res_min_pass.returncode == 0, res_min_pass.stderr

    verify_base = [
        sys.executable,
        "-m",
        "prompt_prism.cli.main",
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
    res_ok = subprocess.run(
        [
            *verify_base,
            "--minimize",
            "--prompt-sha256",
            "sha_prompt_abc",
            "--max-epsilon",
            "0.05",
        ],
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert json.loads(res_ok.stdout)["valid"] is True

    # Stricter --max-epsilon refuses cert
    res_eps = subprocess.run(
        [
            *verify_base,
            "--minimize",
            "--prompt-sha256",
            "sha_prompt_abc",
            "--max-epsilon",
            "0.01",
        ],
        capture_output=True,
        text=True,
    )
    assert res_eps.returncode == 1
    assert any(
        "epsilon_exceeds_max" in r
        for r in json.loads(res_eps.stdout)["mismatch_reasons"]
    )

    # Missing --minimize fails closed
    res_dir = subprocess.run(
        [*verify_base, "--prompt-sha256", "sha_prompt_abc"],
        capture_output=True,
        text=True,
    )
    assert res_dir.returncode == 1
    assert any(
        "maximize_mismatch" in r for r in json.loads(res_dir.stdout)["mismatch_reasons"]
    )

    # Wrong --prompt-sha256 fails closed
    res_prompt = subprocess.run(
        [*verify_base, "--minimize", "--prompt-sha256", "sha_prompt_CHANGED"],
        capture_output=True,
        text=True,
    )
    assert res_prompt.returncode == 1
    assert any(
        "prompt_sha256_mismatch" in r
        for r in json.loads(res_prompt.stdout)["mismatch_reasons"]
    )

    # 7. Malformed --cert JSON & malformed --decoding-json exit cleanly to stderr (no traceback)
    bad_cert = tmp_path / "bad_cert.json"
    bad_cert.write_text("{not valid json", encoding="utf-8")
    res_bad_cert = subprocess.run(
        [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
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
        capture_output=True,
        text=True,
    )
    assert res_bad_cert.returncode == 1
    assert "Error:" in res_bad_cert.stderr
    assert "Traceback" not in res_bad_cert.stderr

    res_bad_dec = subprocess.run(
        [
            *verify_base,
            "--minimize",
            "--prompt-sha256",
            "sha_prompt_abc",
            "--decoding-json",
            "[1, 2, 3]",
        ],
        capture_output=True,
        text=True,
    )
    assert res_bad_dec.returncode == 1
    assert "Error:" in res_bad_dec.stderr
    assert "Traceback" not in res_bad_dec.stderr


def test_cli_import_purity_and_slim_main_entrypoint(tmp_path):
    """cli/main.py stays slim (<250 lines) and --version / verify-cert import zero heavy scientific/plotting libraries."""
    from pathlib import Path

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
