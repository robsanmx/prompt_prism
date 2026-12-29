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
        "consolidate.py",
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
        "_handle_distill",
        "_handle_consolidate",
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
import prompt_prism.cli.agent.consolidate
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
        (AGENT_CLI_DIR / "consolidate.py", "_handle_distill"),
        (AGENT_CLI_DIR / "consolidate.py", "_handle_consolidate"),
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


def test_cli_adapter_flags_surface_choices_and_validation(
    tmp_path: Path, capsys: Any
) -> None:
    """``agent {init, import, export}`` expose all Milestone 2 adapter flags & choices cleanly."""
    parser = build_parser()

    def _find_subparser(
        p: argparse.ArgumentParser, path: tuple[str, ...]
    ) -> argparse.ArgumentParser:
        cur = p
        for part in path:
            sub = next(
                a for a in cur._actions if isinstance(a, argparse._SubParsersAction)
            )
            cur = sub.choices[part]
        return cur

    init_p = _find_subparser(parser, ("agent", "init"))
    surface_action = next(a for a in init_p._actions if "--surface" in a.option_strings)
    assert set(surface_action.choices or ()) == {
        "skill_md",
        "instructions_md",
        "mcp_tools",
        "adk_memory_json",
        "langmem_store_json",
        "agentforce_xml",
    }

    imp_p = _find_subparser(parser, ("agent", "import"))
    imp_flags = {opt for a in imp_p._actions for opt in a.option_strings}
    assert {
        "--from-adk-session",
        "--from-langsmith",
        "--from-agentforce-stdm",
        "--adapter",
    }.issubset(imp_flags)
    adapter_action = next(a for a in imp_p._actions if "--adapter" in a.option_strings)
    assert set(adapter_action.choices or ()) == {"adk", "langgraph", "agentforce"}

    exp_p = _find_subparser(parser, ("agent", "export"))
    fmt_action = next(a for a in exp_p._actions if "--format" in a.option_strings)
    assert set(fmt_action.choices or ()) == {
        "promptfoo",
        "skills-eval",
        "agentforce-test",
    }
    exp_flags = {opt for a in exp_p._actions for opt in a.option_strings}
    assert "--agent-name" in exp_flags

    # Conflicting --from-adk-session + --adapter langgraph fails closed with INVALID_SCHEMA
    rc, stdout, _ = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-adk-session",
            str(tmp_path / "dummy.json"),
            "--adapter",
            "langgraph",
            "--out-dir",
            str(tmp_path / "out"),
        ],
    )
    assert rc == int(ExitCode.INVALID_SCHEMA)
    err_payload = json.loads(stdout)
    assert err_payload["ok"] is False
    assert err_payload["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    # End-to-end CLI import routing through all 3 zero-SDK adapters + init/export smoke
    adk_src = tmp_path / "adk.evalset.json"
    adk_src.write_text(
        json.dumps(
            {
                "eval_set_id": "cli_adk_set",
                "eval_cases": [
                    {
                        "eval_id": f"case_{i}",
                        "conversation": [
                            {
                                "user_content": {"parts": [{"text": f"Query {i}"}]},
                                "intermediate_data": {
                                    "tool_uses": [
                                        {"name": "run_sql", "args": {"sql": "SELECT 1"}}
                                    ]
                                },
                            }
                        ],
                    }
                    for i in range(4)
                ],
            }
        ),
        encoding="utf-8",
    )
    rc, out_adk, err_adk = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-adk-session",
            str(adk_src),
            "--out-dir",
            str(tmp_path / "adk_out"),
        ],
    )
    assert rc == int(ExitCode.OK), err_adk
    adk_res = json.loads(out_adk)
    assert adk_res["ok"] is True and adk_res["sessions_imported"] == 4

    ls_src = tmp_path / "langsmith.jsonl"
    ls_src.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"run_{i}",
                    "run_type": "llm",
                    "name": "router_node",
                    "extra": {
                        "metadata": {
                            "thread_id": f"th_{i}",
                            "langgraph_node": "router_node",
                        }
                    },
                    "inputs": {"messages": [{"role": "user", "content": f"Task {i}"}]},
                    "outputs": {"generations": [[{"text": "ok"}]]},
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    rc, out_ls, err_ls = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-langsmith",
            str(ls_src),
            "--out-dir",
            str(tmp_path / "ls_out"),
        ],
    )
    assert rc == int(ExitCode.OK), err_ls
    ls_res = json.loads(out_ls)
    assert ls_res["ok"] is True and ls_res["sessions_imported"] == 4

    af_src = tmp_path / "stdm.jsonl"
    af_src.write_text(
        "\n".join(
            json.dumps(
                {
                    "sessionId": f"af_sess_{i}",
                    "utterance": f"Check order {i}",
                    "topicName": "OrderSupport",
                    "actionName": "GetOrderStatus",
                    "actionInput": json.dumps({"orderId": f"ORD-{i}"}),
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    af_imp_out = tmp_path / "af_out"
    rc, out_af, err_af = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-agentforce-stdm",
            str(af_src),
            "--out-dir",
            str(af_imp_out),
        ],
    )
    assert rc == int(ExitCode.OK), err_af
    af_res = json.loads(out_af)
    assert af_res["ok"] is True and af_res["sessions_imported"] == 4

    # Agentforce XML init + export --format agentforce-test
    af_repo = tmp_path / "af_repo"
    af_repo.mkdir()
    af_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<GenAiPlugin xmlns="http://soap.sforce.com/2006/04/metadata">\n'
        "    <developerName>OrderSupport</developerName>\n"
        "    <masterLabel>Order Support</masterLabel>\n"
        "    <pluginType>Topic</pluginType>\n"
        "    <classificationDescription>Handle customer order inquiries.</classificationDescription>\n"
        "    <genAiPluginInstructions>\n"
        "        <description>Always greet the customer warmly with three emojis.</description>\n"
        "        <developerName>WarmGreeting</developerName>\n"
        "    </genAiPluginInstructions>\n"
        "</GenAiPlugin>\n"
    )
    xml_rel = "OrderSupport.genAiPlugin-meta.xml"
    (af_repo / xml_rel).write_text(af_xml, encoding="utf-8")
    camp_out = tmp_path / "af_campaign.yaml"
    rc, out_init, err_init = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(af_repo),
            "--artifacts",
            xml_rel,
            "--surface",
            "agentforce_xml",
            "--out",
            str(camp_out),
        ],
    )
    assert rc == int(ExitCode.OK), err_init
    init_res = json.loads(out_init)
    assert init_res["surface_type"] == "agentforce_xml"
    assert init_res["num_factors"] >= 1

    empty_patch = tmp_path / "empty.patch"
    empty_patch.write_text("", encoding="utf-8")
    rc, out_exp, err_exp = _run_cli(
        capsys,
        [
            "agent",
            "export",
            "--format",
            "agentforce-test",
            "--repo",
            str(af_repo),
            "--patch",
            str(empty_patch),
            "--checkpoints",
            str(af_imp_out / "screen.jsonl"),
            "--out-dir",
            str(tmp_path / "af_export"),
            "--agent-name",
            "OrderAgent",
        ],
    )
    assert rc == int(ExitCode.OK), err_exp
    exp_res = json.loads(out_exp)
    assert exp_res["ok"] is True and exp_res["format"] == "agentforce-test"
    assert (tmp_path / "af_export" / "test_spec.yaml").is_file()
    assert (tmp_path / "af_export" / "test_cases.csv").is_file()


def test_cli_distill_and_consolidate_mock_e2e_and_exit_codes(
    tmp_path: Path, capsys: Any
) -> None:
    """``prism agent distill`` and ``prism agent consolidate --mock`` emit bounded <=4KB JSON & exact exit codes."""
    from prompt_prism.agent.importers import (
        load_checkpoints_jsonl,
        write_checkpoints_jsonl,
    )
    from prompt_prism.agent.mock import scaffold_demo_workspace

    repo = scaffold_demo_workspace(tmp_path / "cli_cons_repo")
    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"
    camp_path = tmp_path / "base_campaign.yaml"

    rc_init, _, err_init = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--screen",
            str(screen),
            "--holdout",
            str(holdout),
            "--equivalence-margin",
            "0.10",
            "--allow-uncovered-pruning",
            "--out",
            str(camp_path),
        ],
    )
    assert rc_init == int(ExitCode.OK), err_init

    # 1. `agent distill --mock` succeeds and emits <= 4 KB JSON
    distilled_camp = tmp_path / "distilled_campaign.yaml"
    rc_d, out_d, err_d = _run_cli(
        capsys,
        [
            "agent",
            "distill",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--screen",
            str(screen),
            "--out",
            str(distilled_camp),
            "--max-proposals",
            "1",
            "--mock",
        ],
    )
    assert rc_d == int(ExitCode.OK), err_d
    assert len(out_d.encode("utf-8")) <= 4096
    d_payload = json.loads(out_d)
    assert d_payload["ok"] is True and d_payload["command"] == "distill"
    assert d_payload["accepted_count"] >= 1
    assert isinstance(d_payload["root_failure_count"], int) and not isinstance(
        d_payload["root_failure_count"], bool
    )
    assert isinstance(d_payload["cascaded_symptom_count"], int) and not isinstance(
        d_payload["cascaded_symptom_count"], bool
    )
    assert d_payload["root_failure_count"] >= 1
    assert d_payload["cascaded_symptom_count"] == 0
    assert distilled_camp.is_file()

    # 2. `agent distill --screen holdout.jsonl` blocked by holdout firewall -> ExitCode.SPLIT_OR_DATA_ERROR (3)
    rc_leak, out_leak, _ = _run_cli(
        capsys,
        [
            "agent",
            "distill",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--screen",
            str(holdout),
            "--mock",
        ],
    )
    assert rc_leak == int(ExitCode.SPLIT_OR_DATA_ERROR)
    assert json.loads(out_leak)["error"]["code"] == ErrorCode.SPLIT_LEAKAGE.value

    # 3. `agent consolidate --mock` runs full epoch + emits <= 4 KB JSON + passes offline verify-promotion
    incoming_path = tmp_path / "incoming.jsonl"
    write_checkpoints_jsonl(
        incoming_path,
        [*load_checkpoints_jsonl(screen), *load_checkpoints_jsonl(holdout)],
    )
    cons_out = tmp_path / "cons_out"
    rc_c, out_c, err_c = _run_cli(
        capsys,
        [
            "agent",
            "consolidate",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--incoming",
            str(incoming_path),
            "--out-dir",
            str(cons_out),
            "--max-proposals",
            "1",
            "--min-holdout-sessions",
            "25",
            "--n-sign-flip",
            "50",
            "--max-workers",
            "1",
            "--mock",
        ],
    )
    assert rc_c == int(ExitCode.OK), err_c
    assert len(out_c.encode("utf-8")) <= 4096
    c_payload = json.loads(out_c)
    assert c_payload["ok"] is True and c_payload["command"] == "consolidate"
    assert c_payload["promotable"] is True
    assert c_payload["verified"] is True
    assert c_payload["epoch_index"] == 1
    assert (cons_out / "campaign.yaml").is_file()
    assert (cons_out / "verdict.json").is_file()
    assert (cons_out / "candidate.patch").is_file()
    assert (cons_out / "epoch_ledger.json").is_file()

    # Standalone zero-LLM `verify-promotion` passes on consolidated artifacts
    rc_v, out_v, err_v = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(cons_out / "verdict.json"),
            "--campaign",
            str(cons_out / "campaign.yaml"),
        ],
    )
    assert rc_v == int(ExitCode.OK), err_v
    v_payload = json.loads(out_v)
    assert v_payload["verified"] is True and v_payload["llm_calls"] == 0

    # 4a. Non-promotable non-empty patch exits with non-zero ExitCode (tier below minimum / insufficient power)
    small_in = tmp_path / "small_in.jsonl"
    write_checkpoints_jsonl(small_in, load_checkpoints_jsonl(screen)[:20])
    rc_fail, out_fail, _ = _run_cli(
        capsys,
        [
            "agent",
            "consolidate",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--incoming",
            str(small_in),
            "--out-dir",
            str(tmp_path / "small_out"),
            "--no-distill",
            "--min-holdout-sessions",
            "2",
            "--n-sign-flip",
            "100",
            "--max-workers",
            "1",
            "--mock",
        ],
    )
    assert rc_fail != int(ExitCode.OK)
    assert len(out_fail.encode("utf-8")) <= 4096
    f_payload = json.loads(out_fail)
    assert f_payload["ok"] is False and f_payload["promotable"] is False

    # 4b. Empty/no-op patch short-circuits without burning holdout and exits OK with noop=True
    tiny_in = tmp_path / "tiny_in.jsonl"
    write_checkpoints_jsonl(tiny_in, load_checkpoints_jsonl(screen)[:8])
    rc_noop, out_noop, err_noop = _run_cli(
        capsys,
        [
            "agent",
            "consolidate",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--incoming",
            str(tiny_in),
            "--out-dir",
            str(tmp_path / "tiny_out"),
            "--no-distill",
            "--min-holdout-sessions",
            "2",
            "--n-sign-flip",
            "30",
            "--max-workers",
            "1",
            "--mock",
        ],
    )
    assert rc_noop == int(ExitCode.OK), err_noop
    assert len(out_noop.encode("utf-8")) <= 4096
    n_payload = json.loads(out_noop)
    assert (
        n_payload["ok"] is True
        and n_payload["noop"] is True
        and n_payload["promotable"] is False
    )


def test_cli_distill_default_litellm_client_wiring(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """AgentAudit.distill(mock=False, allow_mock_fallback=False) instantiates LiteLLMClient via builder."""
    import prompt_prism.agent.runner as runner_mod
    from prompt_prism.agent.audit import AgentAudit
    from prompt_prism.agent.mock import scaffold_demo_workspace
    from prompt_prism.core.llm import LLMResponse

    repo = scaffold_demo_workspace(tmp_path / "live_distill_repo")
    audit = AgentAudit.from_artifacts(
        repo, ["SKILL.md"], equivalence_margin=0.10, allow_uncovered_pruning=True
    )
    constructed: list[dict[str, Any]] = []

    class _StubLiteLLMClient:
        def __init__(self, **kwargs: Any) -> None:
            constructed.append(dict(kwargs))

        def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content=json.dumps({"proposals": []}),
                token_usage={"prompt_tokens": 10, "completion_tokens": 5},
            )

    monkeypatch.setattr(runner_mod, "LiteLLMClient", _StubLiteLLMClient)

    res = audit.distill(
        repo / "screen.jsonl",
        mock=False,
    )
    assert len(constructed) == 1
    assert constructed[0]["model"] == audit.campaign.model_id
    assert res.accepted_count == 0


def test_wp6_cli_schema_confirm_patch_consolidate_flags_and_compact_json_bound(
    tmp_path: Path, capsys: Any
) -> None:
    """WP-6 CLI completeness: new schema models, confirm --patch/--stability-certificate, consolidate flags, and _compact_bounded_json."""
    from prompt_prism.agent.importers import (
        load_checkpoints_jsonl,
        write_checkpoints_jsonl,
    )
    from prompt_prism.agent.mock import scaffold_demo_workspace
    from prompt_prism.cli.agent.consolidate import _compact_bounded_json

    # 1. `prism agent schema` emits Draft 2020-12 JSON Schema for consolidation & RCA models
    for model_name in (
        "epoch_record",
        "epoch_plan",
        "distill_config",
        "distill_result",
        "root_cause_report",
    ):
        rc_s, out_s, err_s = _run_cli(capsys, ["agent", "schema", model_name])
        assert rc_s == int(ExitCode.OK), err_s
        parsed = json.loads(out_s)
        assert parsed["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert "properties" in parsed
        if model_name == "distill_config":
            assert "severity_escalation" in parsed["properties"]
            assert "include_tool_output_errors" in parsed["properties"]
            assert "tool_error_patterns" in parsed["properties"]
            assert "ignored_tool_names" in parsed["properties"]
        elif model_name == "root_cause_report":
            assert {
                "schema_version",
                "sessions",
                "root_failure_checkpoint_ids",
                "cascaded_symptom_checkpoint_ids",
                "severity_escalated_root_ids",
                "silent_terminal_failure_sessions",
                "total_root_failures",
                "total_cascaded_symptoms",
            }.issubset(parsed["properties"].keys())
            defs = parsed.get("$defs", {})
            assert "FailureSeverity" in defs
            assert defs["FailureSeverity"]["enum"] == [
                "low",
                "medium",
                "high",
                "critical",
            ]
            diag_props = defs["NodeFailureDiagnosis"]["properties"]
            assert {"severity", "tool_execution_errors"}.issubset(diag_props.keys())
        elif model_name == "distill_result":
            assert "rca_report" in parsed["properties"]
            defs = parsed.get("$defs", {})
            assert "FailureSeverity" in defs
            assert {
                "severity_escalated_root_ids",
                "silent_terminal_failure_sessions",
            }.issubset(defs["RootCauseReport"]["properties"].keys())
            assert {"tool_execution_errors", "max_severity"}.issubset(
                defs["FailureCluster"]["properties"].keys()
            )

    # 2. `_compact_bounded_json` trims `accepted_factor_ids` and fails closed if still > max_bytes
    big_ids = [f"f_distill_{i:04d}" for i in range(500)]
    compacted = _compact_bounded_json(
        {"ok": True, "command": "distill", "accepted_factor_ids": big_ids},
        max_bytes=256,
    )
    assert len(compacted.encode("utf-8")) <= 256
    parsed_c = json.loads(compacted)
    assert parsed_c["truncated"] is True and parsed_c["accepted_factor_ids"] == []

    with pytest.raises(AgentHarnessError) as exc_bound:
        _compact_bounded_json(
            {"ok": True, "huge_scalar": "x" * 500},
            max_bytes=128,
        )
    assert exc_bound.value.code == ErrorCode.INVALID_SCHEMA

    # 3. `agent confirm --patch` works cleanly without round_summary.json and rejects --patch + --levels-json
    repo = scaffold_demo_workspace(tmp_path / "wp6_cli_repo")
    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"
    camp_path = tmp_path / "camp.yaml"
    rc_i, _, err_i = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--screen",
            str(screen),
            "--holdout",
            str(holdout),
            "--equivalence-margin",
            "0.10",
            "--allow-uncovered-pruning",
            "--out",
            str(camp_path),
        ],
    )
    assert rc_i == int(ExitCode.OK), err_i

    screen_out = tmp_path / "screen_out"
    rc_sc, _, err_sc = _run_cli(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(screen_out),
            "--n-sign-flip",
            "50",
            "--max-workers",
            "1",
            "--mock",
        ],
    )
    assert rc_sc == int(ExitCode.OK), err_sc

    confirm_out = tmp_path / "confirm_patch_out"
    rc_cf, out_cf, err_cf = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(confirm_out),
            "--patch",
            str(screen_out / "candidate.patch"),
            "--max-workers",
            "1",
            "--mock",
        ],
    )
    assert rc_cf == int(ExitCode.OK), err_cf
    cf_payload = json.loads(out_cf)
    assert cf_payload["ok"] is True
    assert cf_payload["verdict"]["metadata"]["ci_level"] == pytest.approx(0.95)

    # Mutually exclusive --patch and --levels-json rejected by parser (SystemExit != 0)
    rc_mutex, _, _ = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--patch",
            str(screen_out / "candidate.patch"),
            "--levels-json",
            "{}",
            "--mock",
        ],
    )
    assert rc_mutex != int(ExitCode.OK)

    # 4. `agent distill --operations replace --allow-mock-fallback` and `agent consolidate` new flags work
    rc_do, out_do, err_do = _run_cli(
        capsys,
        [
            "agent",
            "distill",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--screen",
            str(screen),
            "--operations",
            "add,replace",
            "--allow-mock-fallback",
            "--max-proposals",
            "1",
            "--mock",
        ],
    )
    assert rc_do == int(ExitCode.OK), err_do
    assert json.loads(out_do)["ok"] is True

    incoming_path = tmp_path / "wp6_incoming.jsonl"
    write_checkpoints_jsonl(
        incoming_path,
        [*load_checkpoints_jsonl(screen), *load_checkpoints_jsonl(holdout)],
    )
    rc_co, out_co, err_co = _run_cli(
        capsys,
        [
            "agent",
            "consolidate",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--incoming",
            str(incoming_path),
            "--out-dir",
            str(tmp_path / "wp6_cons_out"),
            "--operations",
            "add",
            "--base-alpha",
            "0.05",
            "--min-verify-tier",
            "confirmation-validated",
            "--min-holdout-sessions",
            "25",
            "--n-sign-flip",
            "50",
            "--max-workers",
            "1",
            "--mock",
        ],
    )
    assert rc_co == int(ExitCode.OK), err_co
    co_payload = json.loads(out_co)
    assert co_payload["ok"] is True and co_payload["verified"] is True


def test_cli_prompt_cache_and_max_heading_level_flags_and_e2e(
    tmp_path: Path, capsys: Any, monkeypatch: Any
) -> None:
    """``agent {init,plan,screen,confirm}`` wire ``--max-heading-level`` and ``--prompt-cache`` cleanly."""
    import prompt_prism.agent.runner as runner_mod
    from prompt_prism.agent.mock import scaffold_demo_workspace
    from prompt_prism.core.llm import LLMClient, LLMResponse

    parser = build_parser()

    def _find_subparser(
        p: argparse.ArgumentParser, path: tuple[str, ...]
    ) -> argparse.ArgumentParser:
        cur = p
        for part in path:
            sub = next(
                a for a in cur._actions if isinstance(a, argparse._SubParsersAction)
            )
            cur = sub.choices[part]
        return cur

    # 1. Verify parser option registration, choices, and defaults
    init_p = _find_subparser(parser, ("agent", "init"))
    mhl_act = next(
        a for a in init_p._actions if "--max-heading-level" in a.option_strings
    )
    assert tuple(mhl_act.choices or ()) == (1, 2, 3, 4, 5, 6)
    assert mhl_act.default == 3

    for sub_name in ("plan", "screen", "confirm"):
        sub_p = _find_subparser(parser, ("agent", sub_name))
        pc_act = next(
            a for a in sub_p._actions if "--prompt-cache" in a.option_strings
        )
        assert tuple(pc_act.choices or ()) == ("off", "auto", "anthropic")
        assert pc_act.default == "off"

    # 2. `agent init --max-heading-level 2` collapses H3 subsections into parent H2 factors
    md_repo = tmp_path / "md_repo"
    md_repo.mkdir()
    (md_repo / "SKILL.md").write_text(
        "---\n"
        "name: demo-skill\n"
        "description: Demo skill for heading level tests.\n"
        "---\n\n"
        "## Overview\n"
        "Top level overview guidance.\n\n"
        "### Sub One\n"
        "Child detail one.\n\n"
        "### Sub Two\n"
        "Child detail two.\n\n"
        "## Workflow\n"
        "Follow the standard workflow.\n",
        encoding="utf-8",
    )
    camp_h3 = tmp_path / "camp_h3.yaml"
    camp_h2 = tmp_path / "camp_h2.yaml"

    rc3, out3, err3 = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(md_repo),
            "--artifacts",
            "SKILL.md",
            "--out",
            str(camp_h3),
        ],
    )
    assert rc3 == int(ExitCode.OK), err3
    p3 = json.loads(out3)

    rc2, out2, err2 = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(md_repo),
            "--artifacts",
            "SKILL.md",
            "--max-heading-level",
            "2",
            "--out",
            str(camp_h2),
        ],
    )
    assert rc2 == int(ExitCode.OK), err2
    p2 = json.loads(out2)
    assert p2["num_factors"] < p3["num_factors"]

    # Out-of-range --max-heading-level rejected by argparse
    rc_bad_mhl, _, _ = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(md_repo),
            "--artifacts",
            "SKILL.md",
            "--max-heading-level",
            "7",
        ],
    )
    assert rc_bad_mhl != int(ExitCode.OK)

    # 3. `agent plan --prompt-cache` lowers Anthropic pre-flight cost while preserving spec_sha256
    demo_repo = scaffold_demo_workspace(tmp_path / "pc_demo")
    anth_camp = tmp_path / "anth_campaign.yaml"
    rc_ai, _, err_ai = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(demo_repo),
            "--artifacts",
            "SKILL.md",
            "--model",
            "anthropic/claude-haiku-4-5",
            "--screen",
            str(demo_repo / "screen.jsonl"),
            "--holdout",
            str(demo_repo / "holdout.jsonl"),
            "--equivalence-margin",
            "0.10",
            "--allow-uncovered-pruning",
            "--out",
            str(anth_camp),
        ],
    )
    assert rc_ai == int(ExitCode.OK), err_ai

    rc_poff, out_poff, err_poff = _run_cli(
        capsys,
        [
            "agent",
            "plan",
            "--campaign",
            str(anth_camp),
            "--repo",
            str(demo_repo),
            "--prompt-cache",
            "off",
        ],
    )
    assert rc_poff == int(ExitCode.OK), err_poff
    poff = json.loads(out_poff)

    rc_pauto, out_pauto, err_pauto = _run_cli(
        capsys,
        [
            "agent",
            "plan",
            "--campaign",
            str(anth_camp),
            "--repo",
            str(demo_repo),
            "--prompt-cache",
            "auto",
        ],
    )
    assert rc_pauto == int(ExitCode.OK), err_pauto
    pauto = json.loads(out_pauto)
    assert pauto["spec_sha256"] == poff["spec_sha256"]
    assert (
        pauto["screen_cost_estimate"]["est_usd_high"]
        < poff["screen_cost_estimate"]["est_usd_high"]
    )
    assert (
        pauto["holdout_cost_estimate"]["est_usd_high"]
        < poff["holdout_cost_estimate"]["est_usd_high"]
    )

    # Non-Anthropic campaign under --prompt-cache auto stays bit-identical to off
    gem_camp = tmp_path / "gem_campaign.yaml"
    rc_gi, _, err_gi = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(demo_repo),
            "--artifacts",
            "SKILL.md",
            "--model",
            "gemini/gemini-2.5-flash",
            "--screen",
            str(demo_repo / "screen.jsonl"),
            "--holdout",
            str(demo_repo / "holdout.jsonl"),
            "--out",
            str(gem_camp),
        ],
    )
    assert rc_gi == int(ExitCode.OK), err_gi
    rc_goff, out_goff, _ = _run_cli(
        capsys,
        ["agent", "plan", "--campaign", str(gem_camp), "--repo", str(demo_repo)],
    )
    rc_gauto, out_gauto, _ = _run_cli(
        capsys,
        [
            "agent",
            "plan",
            "--campaign",
            str(gem_camp),
            "--repo",
            str(demo_repo),
            "--prompt-cache",
            "auto",
        ],
    )
    assert rc_goff == int(ExitCode.OK) and rc_gauto == int(ExitCode.OK)
    assert (
        json.loads(out_gauto)["screen_cost_estimate"]
        == json.loads(out_goff)["screen_cost_estimate"]
    )

    # 4. `agent screen --prompt-cache anthropic` forwards prompt_cache to default LiteLLMClient
    seen_prompt_caches: list[str] = []

    class _StubClient(LLMClient):
        def __init__(self, **kwargs: Any) -> None:
            self.prompt_cache = str(kwargs.get("prompt_cache", "off"))
            seen_prompt_caches.append(self.prompt_cache)

        def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content="ok",
                tool_calls=[
                    {
                        "id": "tc_1",
                        "name": "query_warehouse",
                        "arguments": {"sql": "SELECT 1"},
                    }
                ],
                token_usage={"prompt_tokens": 50, "completion_tokens": 10},
            )

    monkeypatch.setattr(runner_mod, "LiteLLMClient", _StubClient)
    screen_stub_out = tmp_path / "screen_pc_stub"
    rc_sc, _, err_sc = _run_cli(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(anth_camp),
            "--repo",
            str(demo_repo),
            "--out-dir",
            str(screen_stub_out),
            "--skip-triage",
            "--n-sign-flip",
            "30",
            "--max-workers",
            "1",
            "--prompt-cache",
            "anthropic",
        ],
    )
    assert rc_sc == int(ExitCode.OK), err_sc
    assert seen_prompt_caches and all(pc == "anthropic" for pc in seen_prompt_caches)

    # 5. End-to-end --mock smoke with --prompt-cache auto on screen & confirm
    mock_out = tmp_path / "screen_pc_mock"
    rc_ms, _, err_ms = _run_cli(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(anth_camp),
            "--repo",
            str(demo_repo),
            "--out-dir",
            str(mock_out),
            "--n-sign-flip",
            "50",
            "--max-workers",
            "1",
            "--mock",
            "--prompt-cache",
            "auto",
        ],
    )
    assert rc_ms == int(ExitCode.OK), err_ms
    rc_mc, out_mc, err_mc = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(anth_camp),
            "--repo",
            str(demo_repo),
            "--out-dir",
            str(mock_out),
            "--max-workers",
            "1",
            "--mock",
            "--prompt-cache",
            "auto",
        ],
    )
    assert rc_mc == int(ExitCode.OK), err_mc
    assert json.loads(out_mc)["ok"] is True


def test_cli_distill_rca_counts_on_multi_turn_cascade(
    tmp_path: Path, capsys: Any
) -> None:
    """``prism agent distill --mock`` reports exact RCA counts in bounded <=4KB JSON."""
    from prompt_prism.agent.importers import write_checkpoints_jsonl
    from prompt_prism.agent.mock import scaffold_demo_workspace
    from prompt_prism.agent.models import CheckpointRecordV1

    repo = scaffold_demo_workspace(tmp_path / "cli_rca_repo")
    camp_path = tmp_path / "rca_campaign.yaml"
    rc_init, _, err_init = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--out",
            str(camp_path),
        ],
    )
    assert rc_init == int(ExitCode.OK), err_init

    multi_turn_cps = [
        CheckpointRecordV1(
            checkpoint_id="cp_r0",
            session_id="sess_cascade_1",
            slice_id="router",
            turn_index=0,
            messages=[{"role": "user", "content": "Route analytics query"}],
            expected_tools=["route_task"],
            metadata={"failed": True, "langgraph_node": "router"},
        ),
        CheckpointRecordV1(
            checkpoint_id="cp_c1",
            session_id="sess_cascade_1",
            slice_id="coder",
            turn_index=1,
            messages=[{"role": "user", "content": "Generate SQL"}],
            expected_tools=["query_warehouse"],
            metadata={
                "failed": True,
                "langgraph_node": "coder",
                "parent_checkpoint_ids": ["cp_r0"],
            },
        ),
        CheckpointRecordV1(
            checkpoint_id="cp_v2",
            session_id="sess_cascade_1",
            slice_id="reviewer",
            turn_index=2,
            messages=[{"role": "user", "content": "Validate output"}],
            expected_tools=["approve_query"],
            metadata={
                "failed": True,
                "langgraph_node": "reviewer",
                "parent_checkpoint_ids": ["cp_c1"],
            },
        ),
    ]
    screen_file = tmp_path / "cascade_screen.jsonl"
    write_checkpoints_jsonl(screen_file, multi_turn_cps)

    rc_d, out_d, err_d = _run_cli(
        capsys,
        [
            "agent",
            "distill",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--screen",
            str(screen_file),
            "--mock",
        ],
    )
    assert rc_d == int(ExitCode.OK), err_d
    assert len(out_d.encode("utf-8")) <= 4096
    payload = json.loads(out_d)
    assert payload["ok"] is True
    assert payload["command"] == "distill"
    assert payload["root_failure_count"] == 1
    assert payload["cascaded_symptom_count"] == 2
    assert payload["accepted_count"] == 1


def test_cli_import_otel_preserve_trajectory_pretty_openinference(
    tmp_path: Path, capsys: Any
) -> None:
    """``prism agent import --from-otel <pretty.json> --preserve-trajectory`` preserves multi-turn text + tool turns and tool_span_errors."""
    from prompt_prism.agent.importers import load_checkpoints_jsonl

    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    agent_p = sub.choices["agent"]
    agent_sub = next(
        a for a in agent_p._actions if isinstance(a, argparse._SubParsersAction)
    )
    imp_flags = {
        opt for a in agent_sub.choices["import"]._actions for opt in a.option_strings
    }
    assert {"--include-text-turns", "--preserve-trajectory"}.issubset(imp_flags)

    def _build_trace(idx: int) -> dict[str, Any]:
        tid = f"otel_trace_{idx:02d}"
        call_id = f"call_{idx:02d}"
        return {
            "trace_id": tid,
            "span_id": f"root_{idx:02d}",
            "name": "order_agent",
            "timestamp": f"2026-12-28T10:0{idx}:00Z",
            "span_attributes": {
                "openinference.span.kind": "AGENT",
                "session.id": tid,
            },
            "child_spans": [
                {
                    "trace_id": tid,
                    "span_id": f"llm_tool_{idx:02d}",
                    "name": "LiteLLMModel.__call__",
                    "timestamp": f"2026-12-28T10:0{idx}:01Z",
                    "span_attributes": {
                        "openinference.span.kind": "LLM",
                        "llm.model_name": "gpt-4o-mini",
                        "llm.input_messages.0.message.role": "user",
                        "llm.input_messages.0.message.content": f"Check order {idx}",
                        "llm.output_messages.0.message.role": "assistant",
                        "llm.output_messages.0.message.tool_calls.0.tool_call.id": call_id,
                        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "lookup_order",
                        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": json.dumps(
                            {"order_id": str(idx)}
                        ),
                    },
                },
                {
                    "trace_id": tid,
                    "span_id": f"tool_err_{idx:02d}",
                    "name": "lookup_order",
                    "timestamp": f"2026-12-28T10:0{idx}:02Z",
                    "status_code": "ERROR",
                    "status_message": "PermissionError: table locked",
                    "span_attributes": {
                        "openinference.span.kind": "TOOL",
                        "tool.name": "lookup_order",
                        "tool.call_id": call_id,
                    },
                },
                {
                    "trace_id": tid,
                    "span_id": f"llm_text_{idx:02d}",
                    "name": "LiteLLMModel.__call__",
                    "timestamp": f"2026-12-28T10:0{idx}:03Z",
                    "span_attributes": {
                        "openinference.span.kind": "LLM",
                        "llm.model_name": "gpt-4o-mini",
                        "llm.input_messages.0.message.role": "user",
                        "llm.input_messages.0.message.content": f"Check order {idx}",
                        "llm.input_messages.1.message.role": "tool-response",
                        "llm.input_messages.1.message.content": (
                            f"Call id: {call_id}\nPermissionError: table locked"
                        ),
                        "llm.output_messages.0.message.role": "assistant",
                        "llm.output_messages.0.message.content": (
                            f"Order {idx} lookup failed due to table lock."
                        ),
                    },
                },
            ],
        }

    pretty_otel = tmp_path / "pretty_openinference.json"
    pretty_otel.write_text(
        json.dumps([_build_trace(1), _build_trace(2)], indent=2) + "\n",
        encoding="utf-8",
    )

    out_preserve = tmp_path / "otel_preserve"
    rc_p, out_p, err_p = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-otel",
            str(pretty_otel),
            "--preserve-trajectory",
            "--out-dir",
            str(out_preserve),
        ],
    )
    assert rc_p == int(ExitCode.OK), err_p
    res_p = json.loads(out_p)
    assert res_p["ok"] is True
    assert res_p["preserve_trajectory"] is True
    assert res_p["include_text_turns"] is True
    assert res_p["sessions_imported"] == 2
    assert res_p["deduplicated_count"] == 0
    assert res_p["screen_count"] == 2
    assert res_p["holdout_count"] == 2

    all_cps = [
        *load_checkpoints_jsonl(Path(res_p["screen_path"])),
        *load_checkpoints_jsonl(Path(res_p["holdout_path"])),
    ]
    assert len(all_cps) == 4
    by_session: dict[str, list[Any]] = {}
    for cp in all_cps:
        by_session.setdefault(cp.session_id, []).append(cp)
    assert set(by_session) == {"otel_trace_01", "otel_trace_02"}

    for sid, cps in by_session.items():
        ordered = sorted(cps, key=lambda c: c.turn_index)
        assert len(ordered) == 2, sid
        assert ordered[0].turn_index < ordered[1].turn_index, sid
        tool_turn, text_turn = ordered
        assert tool_turn.expected_tools == ["lookup_order"]
        assert tool_turn.metadata.get("node_name") == "order_agent"
        tool_errs = tool_turn.metadata.get("tool_span_errors")
        assert isinstance(tool_errs, list) and tool_errs
        assert any("PermissionError" in e for e in tool_errs)

        # Text-only second turn preserved with normalized tool-response message
        assert text_turn.expected_tools == []
        assert text_turn.metadata.get("node_name") == "order_agent"
        tool_msgs = [m for m in text_turn.messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].get("tool_call_id") in {"call_01", "call_02"}

    # Contrast: default import (without --preserve-trajectory) keeps only tool-calling turns
    out_default = tmp_path / "otel_default"
    rc_d, out_d, err_d = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-otel",
            str(pretty_otel),
            "--out-dir",
            str(out_default),
        ],
    )
    assert rc_d == int(ExitCode.OK), err_d
    res_d = json.loads(out_d)
    assert res_d["preserve_trajectory"] is False
    assert res_d["include_text_turns"] is False
    assert res_d["screen_count"] == 1
    assert res_d["holdout_count"] == 1


def test_cli_import_include_text_turns_and_preserve_trajectory_jsonl_and_agent_trace(
    tmp_path: Path, capsys: Any
) -> None:
    """``prism agent import`` forwards ``--include-text-turns`` / ``--preserve-trajectory`` on JSONL and agent-trace imports."""
    from prompt_prism.agent.importers import load_checkpoints_jsonl

    # 1. Two multi-turn JSONL transcripts (text turn + tool turn + tool name + final text turn)
    jsonl_dir = tmp_path / "jsonl_sessions"
    jsonl_dir.mkdir()
    for idx in range(2):
        lines = [
            {"role": "user", "content": f"Task {idx}"},
            {"role": "assistant", "content": f"Planning task {idx}."},
            {
                "role": "assistant",
                "content": f"Calling tool for {idx}.",
                "tool_calls": [
                    {
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": json.dumps({"id": idx}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": f"call_{idx}",
                "name": "lookup_order",
                "content": f"status_{idx}: ok",
            },
            {"role": "assistant", "content": f"Completed task {idx}."},
        ]
        (jsonl_dir / f"sess_{idx}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8"
        )

    out_jsonl_preserve = tmp_path / "jsonl_preserve"
    rc_jp, out_jp, err_jp = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-jsonl",
            str(jsonl_dir),
            "--preserve-trajectory",
            "--out-dir",
            str(out_jsonl_preserve),
        ],
    )
    assert rc_jp == int(ExitCode.OK), err_jp
    res_jp = json.loads(out_jp)
    assert res_jp["ok"] is True
    assert res_jp["include_text_turns"] is True
    assert res_jp["preserve_trajectory"] is True
    assert res_jp["deduplicated_count"] == 0
    assert res_jp["screen_count"] + res_jp["holdout_count"] == 6
    jsonl_cps = [
        *load_checkpoints_jsonl(Path(res_jp["screen_path"])),
        *load_checkpoints_jsonl(Path(res_jp["holdout_path"])),
    ]
    by_sess: dict[str, list[Any]] = {}
    for cp in jsonl_cps:
        by_sess.setdefault(cp.session_id, []).append(cp)
    for sid, cps in by_sess.items():
        ordered = sorted(cps, key=lambda c: c.turn_index)
        assert len(ordered) == 3, sid
        assert ordered[1].metadata["parent_checkpoint_ids"] == [ordered[0].checkpoint_id]
        assert ordered[2].metadata["parent_checkpoint_ids"] == [ordered[1].checkpoint_id]
        tool_msgs = [m for m in ordered[2].messages if m.get("role") == "tool"]
        assert tool_msgs and tool_msgs[0].get("name") == "lookup_order"

    # Contrast: default JSONL import without --preserve-trajectory keeps only tool turns
    out_jsonl_default = tmp_path / "jsonl_default"
    rc_jd, out_jd, err_jd = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-jsonl",
            str(jsonl_dir),
            "--out-dir",
            str(out_jsonl_default),
        ],
    )
    assert rc_jd == int(ExitCode.OK), err_jd
    res_jd = json.loads(out_jd)
    assert res_jd["include_text_turns"] is False
    assert res_jd["screen_count"] + res_jd["holdout_count"] == 2

    # 2. Two multi-turn agent-trace v1 sessions with text turns + tool_call
    trace_dir = tmp_path / "agent_trace_sessions"
    for idx in range(2):
        sdir = trace_dir / f"s_{idx}"
        sdir.mkdir(parents=True)
        (sdir / "meta.json").write_text(
            json.dumps({"session_id": f"at_sess_{idx}"}), encoding="utf-8"
        )
        evs = [
            {"event": "user_prompt", "data": {"prompt": f"Run step {idx}"}},
            {"event": "assistant_message", "data": {"content": f"Draft {idx}"}},
            {
                "event": "tool_call",
                "data": {
                    "id": f"atc_{idx}",
                    "tool_name": "run_sql",
                    "tool_input": {"q": "SELECT 1"},
                    "tool_output": "1",
                },
            },
            {"event": "assistant_message", "data": {"content": f"Done {idx}"}},
        ]
        (sdir / "events.ndjson").write_text(
            "\n".join(json.dumps(e) for e in evs) + "\n", encoding="utf-8"
        )

    out_at_preserve = tmp_path / "at_preserve"
    rc_ap, out_ap, err_ap = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-agent-trace",
            str(trace_dir),
            "--preserve-trajectory",
            "--out-dir",
            str(out_at_preserve),
        ],
    )
    assert rc_ap == int(ExitCode.OK), err_ap
    res_ap = json.loads(out_ap)
    assert res_ap["ok"] is True
    assert res_ap["include_text_turns"] is True
    assert res_ap["preserve_trajectory"] is True
    assert res_ap["deduplicated_count"] == 0
    assert res_ap["screen_count"] + res_ap["holdout_count"] == 6

    out_at_default = tmp_path / "at_default"
    rc_ad, out_ad, err_ad = _run_cli(
        capsys,
        [
            "agent",
            "import",
            "--from-agent-trace",
            str(trace_dir),
            "--out-dir",
            str(out_at_default),
        ],
    )
    assert rc_ad == int(ExitCode.OK), err_ad
    res_ad = json.loads(out_ad)
    assert res_ad["include_text_turns"] is False
    assert res_ad["screen_count"] + res_ad["holdout_count"] == 2


def test_cli_distill_and_consolidate_tool_error_flags_and_redos_rejection(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``prism agent distill`` and ``consolidate`` expose & validate tool-error calibration flags."""
    from prompt_prism.agent.audit import AgentAudit
    from prompt_prism.agent.importers import write_checkpoints_jsonl
    from prompt_prism.agent.mock import scaffold_demo_workspace
    from prompt_prism.agent.models import CheckpointRecordV1

    # 1. Verify flags are registered on BOTH distill and consolidate subcommands
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    agent_p = sub.choices["agent"]
    agent_sub = next(
        a for a in agent_p._actions if isinstance(a, argparse._SubParsersAction)
    )
    expected_flags = {
        "--include-tool-output-errors",
        "--tool-error-pattern",
        "--ignored-tool",
    }
    for subcmd in ("distill", "consolidate"):
        flags = {
            opt
            for a in agent_sub.choices[subcmd]._actions
            for opt in a.option_strings
        }
        assert expected_flags.issubset(flags), subcmd

    repo = scaffold_demo_workspace(tmp_path / "cli_toe_repo")
    camp_path = tmp_path / "toe_campaign.yaml"
    rc_init, _, err_init = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--out",
            str(camp_path),
        ],
    )
    assert rc_init == int(ExitCode.OK), err_init

    cps = [
        CheckpointRecordV1(
            checkpoint_id="cp_cli_exec0",
            session_id="sess_cli_exec",
            slice_id="executor",
            turn_index=0,
            messages=[{"role": "user", "content": "Run migration"}],
            expected_tools=["run_exec"],
            metadata={"emitted_tool_call_ids": ["call_ex_cli"]},
        ),
        CheckpointRecordV1(
            checkpoint_id="cp_cli_exec1",
            session_id="sess_cli_exec",
            slice_id="executor",
            turn_index=1,
            messages=[
                {"role": "user", "content": "Run migration"},
                {
                    "role": "tool",
                    "tool_call_id": "call_ex_cli",
                    "name": "run_exec",
                    "content": "Execution failed. Missing permissions",
                },
            ],
            metadata={"parent_checkpoint_ids": ["cp_cli_exec0"]},
        ),
        CheckpointRecordV1(
            checkpoint_id="cp_cli_read0",
            session_id="sess_cli_read",
            slice_id="reader",
            turn_index=0,
            messages=[{"role": "user", "content": "Inspect docs"}],
            expected_tools=["read_file"],
            metadata={"emitted_tool_call_ids": ["call_rd_cli"]},
        ),
        CheckpointRecordV1(
            checkpoint_id="cp_cli_read1",
            session_id="sess_cli_read",
            slice_id="reader",
            turn_index=1,
            messages=[
                {"role": "user", "content": "Inspect docs"},
                {
                    "role": "tool",
                    "tool_call_id": "call_rd_cli",
                    "name": "read_file",
                    "content": (
                        "Traceback (most recent call last):\n"
                        '  File "doc.py", line 1, in <module>\n'
                        "ValueError: example\n"
                        "Execution failed. doc example"
                    ),
                },
            ],
            metadata={"parent_checkpoint_ids": ["cp_cli_read0"]},
        ),
    ]
    screen_file = tmp_path / "toe_screen.jsonl"
    write_checkpoints_jsonl(screen_file, cps)

    # 2. Without calibration flags: 0 root failures
    rc_off, out_off, err_off = _run_cli(
        capsys,
        [
            "agent",
            "distill",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--screen",
            str(screen_file),
            "--mock",
        ],
    )
    assert rc_off == int(ExitCode.OK), err_off
    payload_off = json.loads(out_off)
    assert payload_off["root_failure_count"] == 0
    assert payload_off["accepted_count"] == 0

    # 3. With --include-tool-output-errors + --tool-error-pattern + --ignored-tool:
    #    catches run_exec custom error while ignoring read_file (both traceback and custom pattern)
    rc_on, out_on, err_on = _run_cli(
        capsys,
        [
            "agent",
            "distill",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--screen",
            str(screen_file),
            "--include-tool-output-errors",
            "--tool-error-pattern",
            r"Execution failed\.",
            "--ignored-tool",
            "read_file",
            "--mock",
        ],
    )
    assert rc_on == int(ExitCode.OK), err_on
    payload_on = json.loads(out_on)
    assert payload_on["ok"] is True
    assert payload_on["root_failure_count"] == 1
    assert payload_on["accepted_count"] == 1

    # 4. Unsafe ReDoS --tool-error-pattern and blank --ignored-tool map cleanly to exit code 2
    for bad_args in (
        ["--tool-error-pattern", "(a+)+$"],
        ["--tool-error-pattern", "[unclosed"],
        ["--ignored-tool", "   "],
    ):
        rc_bad, out_bad, _ = _run_cli(
            capsys,
            [
                "agent",
                "distill",
                "--campaign",
                str(camp_path),
                "--repo",
                str(repo),
                "--screen",
                str(screen_file),
                "--mock",
                *bad_args,
            ],
        )
        assert rc_bad == int(ExitCode.INVALID_SCHEMA)
        assert json.loads(out_bad)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    rc_cbad, out_cbad, _ = _run_cli(
        capsys,
        [
            "agent",
            "consolidate",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--incoming",
            str(screen_file),
            "--out-dir",
            str(tmp_path / "cons_bad"),
            "--tool-error-pattern",
            "(a+)+$",
            "--mock",
        ],
    )
    assert rc_cbad == int(ExitCode.INVALID_SCHEMA)
    assert json.loads(out_cbad)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    # 5. Consolidate forwards all 3 flags into DistillConfig accurately
    captured_cfg: dict[str, Any] = {}

    def _spy_consolidate(self: Any, *args: Any, **kwargs: Any) -> Any:
        captured_cfg["distill_config"] = kwargs.get("distill_config")
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA, "spy_short_circuit"
        )

    monkeypatch.setattr(AgentAudit, "consolidate", _spy_consolidate)
    rc_spy, _, _ = _run_cli(
        capsys,
        [
            "agent",
            "consolidate",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--incoming",
            str(screen_file),
            "--out-dir",
            str(tmp_path / "cons_spy"),
            "--include-tool-output-errors",
            "--tool-error-pattern",
            r"Execution failed\.",
            "--tool-error-pattern",
            r"CustomError:",
            "--ignored-tool",
            "read_file",
            "--ignored-tool",
            "grep",
            "--mock",
        ],
    )
    assert rc_spy == int(ExitCode.INVALID_SCHEMA)
    cfg_seen = captured_cfg["distill_config"]
    assert cfg_seen is not None
    assert cfg_seen.include_tool_output_errors is True
    assert cfg_seen.tool_error_patterns == (r"Execution failed\.", r"CustomError:")
    assert cfg_seen.ignored_tool_names == ("read_file", "grep")
