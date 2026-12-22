"""CLI contract tests: universal ``--json``, unified ``ExitCode``, module sizes & lazy imports."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import pytest

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.cli.main import build_parser
from prompt_prism.cli.main import main as cli_main
from prompt_prism.core.exit_codes import ExitCode
from prompt_prism.core.models import (
    OperatingEnvelopeSpec,
    PromptStabilityCertificate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_DIR = REPO_ROOT / "prompt_prism" / "cli"
AGENT_CLI_DIR = CLI_DIR / "agent"


def _run_cli(capsys: Any, argv: Sequence[str]) -> tuple[int, str, str]:
    """Invoke ``prompt_prism.cli.main.main`` in-process and capture stdout/stderr."""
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


def _write_diagnose_csv(path: Path, *, n_items: int = 120) -> Path:
    rng = np.random.default_rng(11)
    rows: List[Dict[str, Any]] = []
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
        for s in range(n_items):
            base = 0.50 + 0.04 * ((s % 5) - 2)
            y = float(
                np.clip(
                    base + 0.22 * a - 0.14 * b + float(rng.normal(0.0, 0.005)),
                    0.0,
                    1.0,
                )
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
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_cert_csv(
    path: Path,
    *,
    n_items: int = 220,
    ref_score: float = 0.90,
    pert_score: float = 0.898,
    version: str = "v1",
) -> Path:
    rows: List[Dict[str, Any]] = []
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
                "sample_id": f"s_{i:03d}",
                "env_id": "fmt_ws",
                "score": round(pert_score + jitter, 6),
                "returned_model_version": version,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_help_epilog_documents_unified_exit_codes(capsys: Any) -> None:
    """Top-level ``prompt-prism --help`` epilog documents the full unified ExitCode table."""
    rc, stdout, _ = _run_cli(capsys, ["--help"])
    assert rc == int(ExitCode.OK)
    for token in (
        "Unified Exit Codes",
        "0",
        "OK",
        "2",
        "GATE_FAIL",
        "INVALID_SCHEMA",
        "3",
        "SPLIT_OR_DATA_ERROR",
        "4",
        "INTEGRITY_OR_DRIFT",
        "5",
        "BUDGET_OR_POWER",
        "6",
        "PROVIDER_OR_RUNTIME_ERROR",
    ):
        assert token in stdout, f"Missing {token!r} in prompt-prism --help epilog"


def test_all_non_agent_subcommands_register_json_flag_with_help() -> None:
    """Every non-agent CLI leaf subcommand exposes ``--json`` with non-empty help text."""
    parser = build_parser()
    found_json: Dict[tuple[str, ...], str] = {}

    def _walk(p: argparse.ArgumentParser, path: tuple[str, ...]) -> None:
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub_name, sub_parser in action.choices.items():
                    _walk(sub_parser, (*path, str(sub_name)))
            elif "--json" in action.option_strings:
                found_json[path] = str(action.help or "").strip()

    _walk(parser, ())

    required_paths = (
        ("list-designs",),
        ("design",),
        ("alias",),
        ("list-metrics",),
        ("diagnose",),
        ("certify",),
        ("verify-cert",),
        ("tests", "generate"),
        ("tests", "review", "export"),
        ("tests", "review", "import"),
        ("tests", "freeze"),
        ("tests", "stats"),
        ("agent", "business-impact"),
    )
    for path in required_paths:
        assert path in found_json, f"Subcommand {path} is missing --json flag"
        assert found_json[path], f"Subcommand {path} has empty --json help string"


def test_universal_json_stdout_clean_for_design_alias_and_metrics(
    tmp_path: Path, capsys: Any
) -> None:
    """``list-designs``, ``alias``, ``design``, and ``list-metrics`` emit clean JSON on stdout."""
    # list-designs --json
    rc, stdout, stderr = _run_cli(
        capsys, ["list-designs", "--factors", "5", "--min-resolution", "4", "--json"]
    )
    assert rc == int(ExitCode.OK), stderr
    assert stderr == ""
    ld = json.loads(stdout)
    assert ld["count"] == len(ld["plans"]) >= 1
    assert ld["num_factors"] == 5
    assert ld["min_resolution"] == 4
    assert all(p["resolution"] >= 4 for p in ld["plans"])

    # alias --json
    rc, stdout, stderr = _run_cli(capsys, ["alias", "--plan", "2(7-3)IV", "--json"])
    assert rc == int(ExitCode.OK), stderr
    assert stderr == ""
    al = json.loads(stdout)
    assert al["plan_id"] == "2(7-3)IV"
    assert al["num_factors"] == 7
    assert al["resolution"] == 4
    assert isinstance(al["defining_relation"], list) and al["defining_relation"]
    assert isinstance(al["aliases"], dict) and al["aliases"]

    # design --json with --output: JSON exclusively on stdout, save notice on stderr
    out_csv = tmp_path / "design.csv"
    rc, stdout, stderr = _run_cli(
        capsys,
        ["design", "--plan", "2(5-1)V", "--output", str(out_csv), "--json"],
    )
    assert rc == int(ExitCode.OK), stderr
    des = json.loads(stdout)
    assert des["plan_id"] == "2(5-1)V"
    assert len(des["factor_ids"]) == 5
    assert out_csv.is_file()
    assert "Saved design" in stderr

    # list-metrics --json
    rc, stdout, stderr = _run_cli(capsys, ["list-metrics", "--json"])
    assert rc == int(ExitCode.OK), stderr
    assert stderr == ""
    lm = json.loads(stdout)
    det_names = {m["name"] for m in lm["deterministic"]}
    comp_names = {m["name"] for m in lm["composite_or_custom"]}
    de_kinds = {m["kind"] for m in lm["deepeval"]}
    assert "exact_match" in det_names
    assert "check_suite" in comp_names
    assert "faithfulness" in de_kinds
    assert isinstance(lm["deepeval_status"], str) and lm["deepeval_status"]


def test_universal_json_stdout_clean_for_diagnose_certify_and_verify_cert(
    tmp_path: Path, capsys: Any
) -> None:
    """``diagnose``, ``certify``, and ``verify-cert`` emit clean JSON stdout and route logs to stderr."""
    diag_csv = _write_diagnose_csv(tmp_path / "diag.csv")
    md_out = tmp_path / "diag.md"
    json_out = tmp_path / "diag.json"
    rc, stdout, stderr = _run_cli(
        capsys,
        [
            "diagnose",
            "--data",
            str(diag_csv),
            "--target",
            "f1",
            "--prune-margin",
            "0.05",
            "--sign-flip",
            "200",
            "--output-report",
            str(md_out),
            "--json-out",
            str(json_out),
            "--json",
        ],
    )
    assert rc == int(ExitCode.OK), stderr
    diag_payload = json.loads(stdout)
    assert diag_payload["schema_version"] == "3.0.0"
    verdicts = {f["factor_id"]: f["pruning_verdict"] for f in diag_payload["factors"]}
    assert verdicts["A"] == "KEEP"
    assert verdicts["B"] == "REMOVE_HARMFUL"
    assert verdicts["C"] == "SAFE_TO_PRUNE"
    assert "Saved calibrated audit report" in stderr
    assert "Saved calibrated audit JSON" in stderr
    assert md_out.is_file() and json_out.is_file()

    # certify --json with --output -> valid PromptStabilityCertificate on stdout, log on stderr
    cert_csv = _write_cert_csv(tmp_path / "cert.csv")
    cert_path = tmp_path / "cert.json"
    rc, stdout, stderr = _run_cli(
        capsys,
        [
            "certify",
            "--data",
            str(cert_csv),
            "--target",
            "score",
            "--task-id",
            "contract_task",
            "--model-id",
            "m1",
            "--model-version",
            "v1",
            "--dataset-hash",
            "dh_contract",
            "--parser-hash",
            "ph_contract",
            "--prompt-sha256",
            "p_sha_contract",
            "--bounded-unit-interval",
            "--bootstrap",
            "150",
            "--output",
            str(cert_path),
            "--fail-on-error",
            "--json",
        ],
    )
    assert rc == int(ExitCode.OK), stderr
    cert_obj = PromptStabilityCertificate.model_validate_json(stdout)
    assert cert_obj.status == "PASS"
    assert "Saved stability certificate" in stderr
    assert cert_path.is_file()

    # verify-cert --json
    rc, stdout, stderr = _run_cli(
        capsys,
        [
            "verify-cert",
            "--cert",
            str(cert_path),
            "--task-id",
            "contract_task",
            "--model-id",
            "m1",
            "--model-version",
            "v1",
            "--dataset-hash",
            "dh_contract",
            "--parser-hash",
            "ph_contract",
            "--prompt-sha256",
            "p_sha_contract",
            "--envs",
            "fmt_ws",
            "--json",
        ],
    )
    assert rc == int(ExitCode.OK), stderr
    assert stderr == ""
    vc = json.loads(stdout)
    assert vc["valid"] is True
    assert vc["evidence_state"] == "stability-certified"


def test_universal_json_stdout_clean_for_tests_subcommands(
    tmp_path: Path, capsys: Any
) -> None:
    """``tests {review export, review import, freeze, stats}`` emit clean JSON with ``--json``."""
    from prompt_prism.testgen.models import CheckSpec, TestCase, TestSet

    ts_dir = tmp_path / "ts"
    case = TestCase(
        id="c_01",
        inputs={"q": "hello"},
        target="ok",
        checks=[CheckSpec(kind="exact", value="ok")],
        kind="baseline",
        split="discovery",
        review="pending",
    )
    ts = TestSet.create([case], freeze=False)
    ts.save(ts_dir)

    rev_csv = tmp_path / "review.csv"
    rc, out, err = _run_cli(
        capsys,
        ["tests", "review", "export", str(ts_dir), "--out", str(rev_csv), "--json"],
    )
    assert rc == int(ExitCode.OK), err
    assert err == ""
    exp_json = json.loads(out)
    assert exp_json["ok"] is True
    assert exp_json["exported"] == 1

    # Import accepted decision with --json
    edit_csv = tmp_path / "review_accept.csv"
    edit_csv.write_text("id,accept\nc_01,yes\n", encoding="utf-8")
    rc, out, err = _run_cli(
        capsys,
        ["tests", "review", "import", str(ts_dir), str(edit_csv), "--json"],
    )
    assert rc == int(ExitCode.OK), err
    assert err == ""
    imp_json = json.loads(out)
    assert imp_json["ok"] is True
    assert imp_json["accepted"] == 1

    # Re-freeze with --force --json
    rc, out, err = _run_cli(
        capsys, ["tests", "freeze", str(ts_dir), "--force", "--json"]
    )
    assert rc == int(ExitCode.OK), err
    assert err == ""
    frz_json = json.loads(out)
    assert frz_json["ok"] is True
    assert frz_json["cases_sha256"]

    # Stats --json
    rc, out, err = _run_cli(capsys, ["tests", "stats", str(ts_dir), "--json"])
    assert rc == int(ExitCode.OK), err
    assert err == ""
    stats_json = json.loads(out)
    assert stats_json["status"] == "frozen"
    assert stats_json["counts"]["total"] == 1


def test_unified_exit_codes_verify_cert_certify_and_diagnose(
    tmp_path: Path, capsys: Any
) -> None:
    """Verify unified ExitCode contract across ``verify-cert`` (0/2/4), ``certify`` (0/2), ``diagnose`` (0/2)."""
    # 1. certify --fail-on-error: PASS -> 0, FAIL -> 2 (GATE_FAIL)
    pass_csv = _write_cert_csv(tmp_path / "pass.csv", ref_score=0.90, pert_score=0.898)
    pass_cert = tmp_path / "pass_cert.json"
    cert_common = [
        "certify",
        "--target",
        "score",
        "--task-id",
        "t_ec",
        "--model-id",
        "m_ec",
        "--model-version",
        "v1",
        "--dataset-hash",
        "dh_ec",
        "--parser-hash",
        "ph_ec",
        "--prompt-sha256",
        "psha_ec",
        "--bounded-unit-interval",
        "--bootstrap",
        "150",
        "--fail-on-error",
        "--json",
    ]
    rc_pass, out_pass, _ = _run_cli(
        capsys, [*cert_common, "--data", str(pass_csv), "--output", str(pass_cert)]
    )
    assert rc_pass == int(ExitCode.OK)
    assert json.loads(out_pass)["status"] == "PASS"

    fail_csv = _write_cert_csv(
        tmp_path / "fail.csv", n_items=40, ref_score=0.90, pert_score=0.60
    )
    fail_cert = tmp_path / "fail_cert.json"
    rc_fail, out_fail, _ = _run_cli(
        capsys, [*cert_common, "--data", str(fail_csv), "--output", str(fail_cert)]
    )
    assert rc_fail == int(ExitCode.GATE_FAIL) == 2
    assert json.loads(out_fail)["status"] == "FAIL"

    # 2. verify-cert: 0 (OK), 2 (GATE_FAIL on status FAIL or --max-epsilon), 4 (INTEGRITY_OR_DRIFT)
    vc_base = [
        "verify-cert",
        "--task-id",
        "t_ec",
        "--model-id",
        "m_ec",
        "--model-version",
        "v1",
        "--dataset-hash",
        "dh_ec",
        "--parser-hash",
        "ph_ec",
        "--prompt-sha256",
        "psha_ec",
        "--envs",
        "fmt_ws",
        "--json",
    ]
    rc_ok, out_ok, _ = _run_cli(capsys, [*vc_base, "--cert", str(pass_cert)])
    assert rc_ok == int(ExitCode.OK) == 0
    assert json.loads(out_ok)["valid"] is True

    # Gate failure: FAIL cert -> ExitCode.GATE_FAIL (2)
    rc_gate, out_gate, _ = _run_cli(capsys, [*vc_base, "--cert", str(fail_cert)])
    assert rc_gate == int(ExitCode.GATE_FAIL) == 2
    assert json.loads(out_gate)["valid"] is False

    # Threshold failure: --max-epsilon tighter than cert -> ExitCode.GATE_FAIL (2)
    rc_thresh, out_thresh, _ = _run_cli(
        capsys, [*vc_base, "--cert", str(pass_cert), "--max-epsilon", "0.005"]
    )
    assert rc_thresh == int(ExitCode.GATE_FAIL) == 2
    assert any(
        "epsilon_exceeds_max" in r for r in json.loads(out_thresh)["mismatch_reasons"]
    )

    # Envelope / digest mismatch -> ExitCode.INTEGRITY_OR_DRIFT (4)
    rc_digest, out_digest, _ = _run_cli(
        capsys,
        [
            "verify-cert",
            "--cert",
            str(pass_cert),
            "--task-id",
            "t_ec",
            "--model-id",
            "m_ec",
            "--model-version",
            "v1",
            "--dataset-hash",
            "dh_ec",
            "--parser-hash",
            "ph_ec",
            "--prompt-sha256",
            "DIFFERENT_DIGEST",
            "--envs",
            "fmt_ws",
            "--json",
        ],
    )
    assert rc_digest == int(ExitCode.INTEGRITY_OR_DRIFT) == 4
    assert "prompt_sha256_mismatch" in json.loads(out_digest)["mismatch_reasons"]

    # Drift event inside cert -> ExitCode.INTEGRITY_OR_DRIFT (4)
    drift_env = OperatingEnvelopeSpec(
        task_id="t_ec",
        model_id="m_ec",
        model_version="v1",
        dataset_partition_hash="dh_ec",
        parser_hash="ph_ec",
        perturbation_env_ids=["fmt_ws"],
        prompt_sha256="psha_ec",
    )
    drift_cert = PromptStabilityCertificate(
        envelope=drift_env,
        status="INVALID",
        alpha=0.05,
        n_items=60,
        reference_mean=0.90,
        d_stability_estimate=0.002,
        d_stability_upper_95_sim=0.008,
        epsilon_stability=0.02,
        drift_events=["provider_model_version_drift:v2"],
    )
    drift_cert_p = tmp_path / "drift_cert.json"
    drift_cert_p.write_text(drift_cert.model_dump_json(indent=2), encoding="utf-8")
    rc_drift, out_drift, _ = _run_cli(capsys, [*vc_base, "--cert", str(drift_cert_p)])
    assert rc_drift == int(ExitCode.INTEGRITY_OR_DRIFT) == 4
    assert any(
        r.startswith("drift:") for r in json.loads(out_drift)["mismatch_reasons"]
    )

    # 3. diagnose: 0 (OK), 2 (INVALID_SCHEMA), 3 (SPLIT_OR_DATA_ERROR)
    diag_csv = _write_diagnose_csv(tmp_path / "diag_ec.csv", n_items=40)
    rc_d0, out_d0, _ = _run_cli(
        capsys,
        [
            "diagnose",
            "--data",
            str(diag_csv),
            "--target",
            "f1",
            "--sign-flip",
            "0",
            "--json",
        ],
    )
    assert rc_d0 == int(ExitCode.OK) == 0
    assert json.loads(out_d0)["schema_version"] == "3.0.0"

    rc_d2, out_d2, err_d2 = _run_cli(
        capsys,
        ["diagnose", "--data", str(diag_csv), "--target", "missing_col", "--json"],
    )
    assert rc_d2 == int(ExitCode.INVALID_SCHEMA) == 2
    assert out_d2 == ""
    assert "not found in dataset" in err_d2

    rc_d3, out_d3, err_d3 = _run_cli(
        capsys,
        ["diagnose", "--data", str(tmp_path / "nope.csv"), "--target", "f1", "--json"],
    )
    assert rc_d3 == int(ExitCode.SPLIT_OR_DATA_ERROR) == 3
    assert out_d3 == ""
    assert "not found" in err_d3


@pytest.mark.parametrize(
    ("error_code", "expected_exit"),
    [
        (ErrorCode.INVALID_SCHEMA, ExitCode.INVALID_SCHEMA),
        (ErrorCode.SAFETY_REGRESSION, ExitCode.GATE_FAIL),
        (ErrorCode.SPLIT_LEAKAGE, ExitCode.SPLIT_OR_DATA_ERROR),
        (ErrorCode.ARTIFACT_HASH_MISMATCH, ExitCode.INTEGRITY_OR_DRIFT),
        (ErrorCode.COST_LIMIT_EXCEEDED, ExitCode.BUDGET_OR_POWER),
        (ErrorCode.PROVIDER_ERROR, ExitCode.PROVIDER_OR_RUNTIME_ERROR),
    ],
)
def test_unified_exit_codes_agent_handler_all_six_buckets(
    capsys: Any,
    error_code: ErrorCode,
    expected_exit: ExitCode,
) -> None:
    """``agent *`` handlers map all error families onto unified ``ExitCode`` {0,2,3,4,5,6}."""
    from prompt_prism.cli.agent.common import _run_handler

    # Exit 0 happy path via `agent schema` models (including business_impact & business_portfolio)
    for model_name in ("campaign", "business_impact", "business_portfolio"):
        rc_ok, out_ok, err_ok = _run_cli(capsys, ["agent", "schema", model_name])
        assert rc_ok == int(ExitCode.OK) == 0, err_ok
        parsed_schema = json.loads(out_ok)
        assert parsed_schema["$schema"].startswith("https://json-schema.org/")
        assert "properties" in parsed_schema

    def _failing_handler(_args: argparse.Namespace) -> tuple[Dict[str, Any], int]:
        raise AgentHarnessError.from_code(error_code, f"synthetic {error_code.value}")

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_info:
        _run_handler(_failing_handler, argparse.Namespace())
    assert exc_info.value.code == int(expected_exit)
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["error"]["code"] == error_code.value
    assert payload["error"]["exit_code"] == int(expected_exit)
    assert error_code.value in captured.err


def test_cli_module_size_invariant_zero_exit_1_and_facade_exports() -> None:
    """All CLI modules are <= 650 LOC, facade <= 250 LOC, and zero legacy ``sys.exit(1)`` exist."""
    expected_agent_files = {
        "__init__.py",
        "business.py",
        "common.py",
        "init_plan.py",
        "screen_confirm.py",
        "verify.py",
        "import_export.py",
    }
    actual_agent_files = {p.name for p in AGENT_CLI_DIR.glob("*.py")}
    assert expected_agent_files.issubset(
        actual_agent_files
    ), f"Missing prompt_prism/cli/agent modules: {expected_agent_files - actual_agent_files}"

    all_cli_py = sorted(CLI_DIR.rglob("*.py"))
    assert all_cli_py, "No CLI python files found"

    oversized: List[tuple[str, int]] = []
    exit_one_hits: List[tuple[str, int]] = []
    for py_file in all_cli_py:
        text = py_file.read_text(encoding="utf-8")
        loc = len(text.splitlines())
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        if loc > 650:
            oversized.append((rel, loc))
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "exit"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "sys"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == 1
            ):
                exit_one_hits.append((rel, node.lineno))

    assert oversized == [], f"CLI modules exceeding 650 LOC limit: {oversized}"
    assert exit_one_hits == [], f"Legacy sys.exit(1) found in CLI: {exit_one_hits}"

    facade_loc = len(
        (CLI_DIR / "cmd_agent.py").read_text(encoding="utf-8").splitlines()
    )
    assert facade_loc <= 250, f"cmd_agent.py facade too large: {facade_loc} LOC"

    # Facade preserves backward-compatible imports used by tests and external callers
    from prompt_prism.cli import cmd_agent

    for sym in (
        "register_subcommands",
        "_apply_patch_in_temp_dir",
        "_git_show_file",
        "_resolve_client",
        "_run_handler",
    ):
        assert hasattr(cmd_agent, sym), f"cmd_agent facade missing {sym!r}"


def test_cli_lazy_import_purity_version_and_agent_subpackage(tmp_path: Path) -> None:
    """``python -m prompt_prism --version`` and ``cli.agent`` imports load zero heavy modules."""
    import prompt_prism

    pkg_dir = str(Path(prompt_prism.__file__).resolve().parent)

    # 1. Real `python -m prompt_prism --version` + heavy-module check
    probe_version = """
import sys
FORBIDDEN = ("pandas", "numpy", "scipy", "statsmodels", "matplotlib", "litellm", "deepeval")
import prompt_prism.cli.main as cli_main_mod
try:
    cli_main_mod.main(["--version"])
except SystemExit as exc:
    assert exc.code == 0, exc.code
leaked = [m for m in FORBIDDEN if m in sys.modules]
assert not leaked, f"--version leaked heavy modules: {leaked}"
"""
    env_probe = subprocess.run(
        [sys.executable, "-c", probe_version],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert env_probe.returncode == 0, env_probe.stderr + env_probe.stdout

    # 2. Direct `python -m prompt_prism --version` smoke
    res_mod = subprocess.run(
        [sys.executable, "-m", "prompt_prism", "--version"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_mod.returncode == 0, res_mod.stderr
    assert prompt_prism.__version__ in res_mod.stdout

    # 3. Importing prompt_prism.cli.cmd_agent and all prompt_prism.cli.agent.* submodules stays pure
    probe_agent_pkg = """
import sys, types
pkg = types.ModuleType("prompt_prism")
pkg.__path__ = [__PKG_DIR__]
sys.modules["prompt_prism"] = pkg
FORBIDDEN = ("pandas", "numpy", "scipy", "statsmodels", "matplotlib", "litellm", "deepeval")
import prompt_prism.cli.cmd_agent
import prompt_prism.cli.agent
import prompt_prism.cli.agent.business
import prompt_prism.cli.agent.common
import prompt_prism.cli.agent.init_plan
import prompt_prism.cli.agent.screen_confirm
import prompt_prism.cli.agent.verify
import prompt_prism.cli.agent.import_export
leaked = [m for m in FORBIDDEN if m in sys.modules]
assert not leaked, f"cli.agent submodules leaked heavy modules: {leaked}"
""".replace("__PKG_DIR__", repr(pkg_dir))
    res_pkg = subprocess.run(
        [sys.executable, "-c", probe_agent_pkg],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res_pkg.returncode == 0, res_pkg.stderr + res_pkg.stdout


def test_cli_agent_single_source_on_agent_audit_and_zero_duplicate_git_helpers() -> (
    None
):
    """CLI agent handlers delegate to ``AgentAudit`` and share canonical git/patch helpers."""
    from prompt_prism.agent import _audit_verify, audit
    from prompt_prism.cli import cmd_agent

    # 1. Exact object identity across _audit_verify, audit, and cli.cmd_agent re-exports
    assert cmd_agent._git_run is audit._git_run is _audit_verify._git_run
    assert (
        cmd_agent._resolve_git_context
        is audit._resolve_git_context
        is _audit_verify._resolve_git_context
    )
    assert (
        cmd_agent._git_show_file is audit._git_show_file is _audit_verify._git_show_file
    )
    assert (
        cmd_agent._apply_patch_in_temp_dir
        is audit._apply_patch_in_temp_dir
        is _audit_verify._apply_patch_in_temp_dir
    )
    assert cmd_agent._load_campaign_yaml is _audit_verify.load_campaign_yaml

    # 2. AST guard: canonical git/patch helper defs exist ONLY in prompt_prism/agent/_audit_verify.py
    canonical_file = "prompt_prism/agent/_audit_verify.py"
    canonical_helpers = {
        "_git_run",
        "_resolve_git_context",
        "_git_show_file",
        "_apply_patch_in_temp_dir",
    }
    pkg_root = REPO_ROOT / "prompt_prism"
    duplicates: List[tuple[str, int, str]] = []
    found_canonical: set[str] = set()
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name in canonical_helpers
            ):
                if rel == canonical_file:
                    found_canonical.add(node.name)
                else:
                    duplicates.append((rel, node.lineno, node.name))
    assert found_canonical == canonical_helpers
    assert (
        duplicates == []
    ), f"Duplicate git/patch helper definitions outside {canonical_file}: {duplicates}"

    # 3. AST guard: _handle_{plan,screen,confirm,verify_promotion} delegate to AgentAudit
    #    instead of duplicating lower-level orchestration calls.
    forbidden_callees = {
        "run_replay_matrix",
        "evaluate_confirmation",
        "check_synthesized_vertex",
        "validate_locklist",
        "estimate_run_cost",
        "select_screening_design",
        "acquire_holdout_lease",
        "splice_campaign",
        "emit_unified_diff",
        "run_screening_attribution",
        "build_round_summary",
    }
    handler_targets = (
        (AGENT_CLI_DIR / "init_plan.py", "_handle_plan"),
        (AGENT_CLI_DIR / "screen_confirm.py", "_handle_screen"),
        (AGENT_CLI_DIR / "screen_confirm.py", "_handle_confirm"),
        (AGENT_CLI_DIR / "verify.py", "_handle_verify_promotion"),
    )
    for mod_path, fn_name in handler_targets:
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        referenced_names: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Name):
                referenced_names.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                referenced_names.add(sub.attr)
            elif isinstance(sub, ast.ImportFrom):
                for alias in sub.names:
                    referenced_names.add(alias.name)
        assert (
            "AgentAudit" in referenced_names
        ), f"{mod_path.name}:{fn_name} must delegate to AgentAudit"
        leaked_callees = sorted(referenced_names & forbidden_callees)
        assert (
            leaked_callees == []
        ), f"{mod_path.name}:{fn_name} duplicates lower-level orchestration: {leaked_callees}"

    # 4. Analysis modules also stay <= 650 LOC
    analysis_oversized = [
        (
            p.relative_to(REPO_ROOT).as_posix(),
            len(p.read_text(encoding="utf-8").splitlines()),
        )
        for p in sorted((pkg_root / "analysis").glob("*.py"))
        if len(p.read_text(encoding="utf-8").splitlines()) > 650
    ]
    assert (
        analysis_oversized == []
    ), f"Analysis modules exceeding 650 LOC: {analysis_oversized}"
