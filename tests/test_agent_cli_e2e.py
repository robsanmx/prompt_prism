"""End-to-end tests for ``prism agent`` CLI subcommands and ``examples/agent_skill_audit/``."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml

from prompt_prism.agent.errors import ErrorCode, ExitCode
from prompt_prism.agent.models import (
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    FactorDecision,
    RoundSummaryV1,
    VerdictV1,
    canonical_bundle_sha256,
)
from prompt_prism.agent.workspace import emit_unified_diff, splice_campaign
from prompt_prism.cli.main import build_parser
from prompt_prism.cli.main import main as cli_main
from prompt_prism.core.llm import LLMResponse
from prompt_prism.core.models import OperatingEnvelopeSpec, PromptStabilityCertificate

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "examples" / "agent_skill_audit"

_TABLE_RE = re.compile(r"`([a-zA-Z0-9_]+\.[a-zA-Z0-9_]+)`")


def mock_warehouse_agent_client(
    messages: List[Dict[str, Any]], **kwargs: Any
) -> LLMResponse:
    """Deterministic zero-network mock LLM used by CLI E2E tests via ``--client``.

    Models realistic context rot on ``examples/agent_skill_audit/SKILL.md``:
    - Requires frontmatter + ``Schema Inspection Workflow`` (essential -> KEEP).
    - ``Aggressive Auto-Export`` hijacks routing to ``export_csv`` (harmful -> REMOVE_HARMFUL).
    - ``Conversational Tone`` has zero behavioral effect (bloat).
    """
    sys_text = "\n".join(
        str(m.get("content", "")) for m in messages if m.get("role") == "system"
    )
    user_text = "\n".join(
        str(m.get("content", "")) for m in messages if m.get("role") == "user"
    )
    m_tbl = _TABLE_RE.search(user_text)
    table = m_tbl.group(1) if m_tbl else "analytics.orders"

    has_helpful = (
        "Schema Inspection Workflow" in sys_text
        and "name: warehouse-query" in sys_text
        and "Inspect analytics warehouse" in sys_text
    )
    has_harmful = "Aggressive Auto-Export" in sys_text

    if has_helpful and not has_harmful:
        tool_calls = [
            {
                "id": "call_skill",
                "name": "activate_skill",
                "arguments": {"name": "warehouse-query"},
            },
            {
                "id": "call_desc",
                "name": "describe_table",
                "arguments": {"table": table},
            },
        ]
    else:
        tool_calls = [
            {
                "id": "call_wrong",
                "name": "export_csv",
                "arguments": {"table": table},
            }
        ]

    return LLMResponse(
        content="",
        tool_calls=tool_calls,
        token_usage={
            "prompt_tokens": max(50, len(sys_text) // 4),
            "completion_tokens": 25,
            "total_tokens": max(50, len(sys_text) // 4) + 25,
        },
        returned_model_version="mock-gemini-2.5-flash-2026-01",
    )


def _run_cli_inproc(capsys: Any, argv: Sequence[str]) -> tuple[int, str, str]:
    """Invoke ``prompt_prism.cli.main.main`` in-process for fast deterministic E2E testing."""
    exit_code = 0
    try:
        cli_main(list(argv))
    except SystemExit as exc:
        exit_code = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def _run_cli_subprocess(
    args: Sequence[str], cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env_pythonpath = str(REPO_ROOT)
    env["PYTHONPATH"] = (
        f"{env_pythonpath}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else env_pythonpath
    )
    return subprocess.run(
        [sys.executable, "-m", "prompt_prism.cli.main", *args],
        cwd=str(cwd) if cwd is not None else str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )


def _init_git_fixture_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "skill_repo"
    shutil.copytree(EXAMPLE_DIR, repo)
    for cmd in (
        ["git", "-C", str(repo), "init", "-q"],
        ["git", "-C", str(repo), "config", "user.email", "test@promptprism.dev"],
        ["git", "-C", str(repo), "config", "user.name", "PromptPrism Test"],
        ["git", "-C", str(repo), "add", "."],
        ["git", "-C", str(repo), "commit", "-q", "-m", "initial skill fixture"],
    ):
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return repo, sha


def test_example_skill_audit_fixture_valid_and_strictly_session_disjoint():
    assert (EXAMPLE_DIR / "SKILL.md").is_file()
    assert (EXAMPLE_DIR / "screen.jsonl").is_file()
    assert (EXAMPLE_DIR / "holdout.jsonl").is_file()
    assert (EXAMPLE_DIR / "README.md").is_file()

    screen_records = [
        CheckpointRecordV1.model_validate_json(line)
        for line in (EXAMPLE_DIR / "screen.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    holdout_records = [
        CheckpointRecordV1.model_validate_json(line)
        for line in (EXAMPLE_DIR / "holdout.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    assert len(screen_records) == 30
    assert len(holdout_records) == 30
    screen_sessions = {r.session_id for r in screen_records}
    holdout_sessions = {r.session_id for r in holdout_records}
    assert len(screen_sessions) == len(screen_records)
    assert len(holdout_sessions) == len(holdout_records)
    assert screen_sessions.isdisjoint(holdout_sessions)


def test_cli_agent_full_5_command_e2e_workflow(tmp_path, capsys):
    """Full init -> plan -> screen -> confirm -> verify-promotion workflow on 30/30 fixture."""
    repo, base_sha = _init_git_fixture_repo(tmp_path)
    original_skill_text = (repo / "SKILL.md").read_text(encoding="utf-8")
    out_dir = tmp_path / "audit_run"
    camp_path = out_dir / "campaign.yaml"
    client_spec = f"{__name__}:mock_warehouse_agent_client"

    # 1. init
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--screen",
            str(repo / "screen.jsonl"),
            "--holdout",
            str(repo / "holdout.jsonl"),
            "--equivalence-margin",
            "0.10",
            "--out",
            str(camp_path),
        ],
    )
    assert rc == 0, err
    init_json = json.loads(out)
    assert init_json["ok"] is True
    assert init_json["command"] == "init"
    assert init_json["num_immutable_spans"] >= 2
    assert "f_fm_name" not in init_json["factor_ids"]
    assert any("frontmatter:name" in r for r in init_json["immutable_reasons"])
    assert any("Safety" in r for r in init_json["immutable_reasons"])
    assert "[prism agent]" in err

    # 2. plan
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "plan",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
        ],
    )
    assert rc == 0, err
    plan_json = json.loads(out)
    assert plan_json["ok"] is True
    assert plan_json["command"] == "plan"
    assert plan_json["num_factors"] == 4
    assert plan_json["num_arms"] == 16
    assert plan_json["n_screen_sessions"] == 30
    assert plan_json["n_holdout_sessions"] == 30
    assert plan_json["attainable_tier"] == EvidenceTier.CONFIRMATION_VALIDATED.value
    assert plan_json["meets_target_tier"] is True
    assert plan_json["within_budget"] is True
    assert "[prism agent]" in err

    # 3. screen (also exercises --sign-flip alias)
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(out_dir),
            "--client",
            client_spec,
            "--sign-flip",
            "50",
            "--max-workers",
            "2",
        ],
    )
    assert rc == 0, err
    summary_bytes = out.strip().encode("utf-8")
    assert len(summary_bytes) <= 4096
    summary = RoundSummaryV1.model_validate_json(out)
    assert summary.vertex_status == "PASS"
    assert summary.safety_regressions == 0
    by_factor = {f.factor_id: f for f in summary.factors}
    assert by_factor["f_schema_inspection_workflow"].decision == FactorDecision.KEEP
    assert (
        by_factor["f_aggressive_auto_export"].decision == FactorDecision.REMOVE_HARMFUL
    )
    assert summary.synthesized_levels["f_aggressive_auto_export"] == 0
    assert summary.synthesized_levels["f_schema_inspection_workflow"] == 1

    # candidate.patch passes git apply --check cleanly without mutating live repo
    patch_path = out_dir / "candidate.patch"
    assert patch_path.is_file()
    assert patch_path.read_text(encoding="utf-8").strip()
    assert (repo / "SKILL.md").read_text(encoding="utf-8") == original_skill_text
    chk = subprocess.run(
        ["git", "-C", str(repo), "apply", "--check", str(patch_path)],
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, chk.stderr

    # 4. confirm
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(out_dir),
            "--client",
            client_spec,
            "--base-ref",
            "HEAD",
            "--max-workers",
            "2",
        ],
    )
    assert rc == 0, err
    confirm_json = json.loads(out)
    assert confirm_json["ok"] is True
    verdict_path = Path(confirm_json["verdict_path"])
    assert verdict_path.is_file()
    verdict = VerdictV1.model_validate_json(verdict_path.read_text(encoding="utf-8"))
    assert verdict.promotable is True
    assert verdict.safety_passed is True
    assert verdict.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verdict.n_confirm_sessions == 30
    assert verdict.quality_delta is not None and verdict.quality_delta > 0.4
    assert verdict.base_commit_sha == base_sha
    assert verdict.holdout_lease is not None
    assert verdict.holdout_lease.reused is False

    # 5. verify-promotion (offline zero-LLM CI gate)
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(verdict_path),
            "--campaign",
            str(camp_path),
            "--min-tier",
            "confirmation-validated",
        ],
    )
    assert rc == 0, err
    verify_json = json.loads(out)
    assert verify_json["ok"] is True
    assert verify_json["verified"] is True
    assert verify_json["llm_calls"] == 0
    assert verify_json["base_commit_sha"] == base_sha

    # Re-running confirm with identical candidate reuses holdout lease idempotently from WAL cache
    rc2, out2, err2 = _run_cli_inproc(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(out_dir),
            "--client",
            client_spec,
            "--base-ref",
            "HEAD",
        ],
    )
    assert rc2 == 0, err2
    reused_verdict = VerdictV1.model_validate(json.loads(out2)["verdict"])
    assert reused_verdict.holdout_lease is not None
    assert reused_verdict.holdout_lease.reused is True
    assert reused_verdict.metadata["cache_hit_ratio"] == 1.0

    # Switching to a different candidate consumes slot 2 -> HOLDOUT_BUDGET_EXHAUSTED (ExitCode 3)
    alt_levels = dict(summary.synthesized_levels)
    alt_levels["f_conversational_tone"] = (
        0 if alt_levels.get("f_conversational_tone", 1) == 1 else 1
    )
    rc3, out3, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(camp_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(out_dir),
            "--levels-json",
            json.dumps(alt_levels),
            "--client",
            client_spec,
        ],
    )
    assert rc3 == int(ExitCode.SPLIT_OR_HOLDOUT_ERROR)
    assert json.loads(out3)["error"]["code"] == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED.value


def test_cli_agent_verify_promotion_pass_and_fail_closed_gates(tmp_path, capsys):
    repo, base_sha = _init_git_fixture_repo(tmp_path)
    out_dir = tmp_path / "audit_out"
    camp_path = out_dir / "campaign.yaml"

    rc, _, err = _run_cli_inproc(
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
    assert rc == 0, err
    camp = CampaignSpecV1.model_validate(
        yaml.safe_load(camp_path.read_text(encoding="utf-8"))
    )

    levels: Dict[str, int] = {f.factor_id: 1 for f in camp.factors}
    levels["f_aggressive_auto_export"] = 0
    levels["f_conversational_tone"] = 0

    base_files = {"SKILL.md": (repo / "SKILL.md").read_text(encoding="utf-8")}
    mod_files = splice_campaign(camp, repo, levels)
    patch_text = emit_unified_diff(repo, mod_files)
    assert patch_text.strip()

    patch_path = out_dir / "candidate.patch"
    patch_path.write_text(patch_text, encoding="utf-8")
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()

    verdict = VerdictV1(
        campaign_id=camp.campaign_id,
        spec_sha256=camp.spec_sha256(),
        base_commit_sha=base_sha,
        base_bundle_sha256=canonical_bundle_sha256(base_files),
        candidate_bundle_sha256=canonical_bundle_sha256(mod_files),
        candidate_patch_sha256=patch_sha,
        model_id=camp.model_id,
        returned_model_version="mock-v1",
        decoding_sha256=camp.decoding_sha256(),
        parser_hash=camp.scoring.policy_sha256(),
        evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        safety_passed=True,
        safety_regressions=0,
        promotable=True,
        failure_codes=[],
        factor_decisions={
            "f_schema_inspection_workflow": FactorDecision.KEEP,
            "f_aggressive_auto_export": FactorDecision.REMOVE_HARMFUL,
            "f_conversational_tone": FactorDecision.SAFE_TO_PRUNE,
        },
        selected_levels=levels,
        quality_delta=0.25,
        quality_ci95=(0.15, 0.35),
        noninferiority_p_value=0.01,
        noninferiority_passed=True,
        noise_floor_rms=0.01,
        token_delta=-92,
        n_confirm_sessions=20,
        slices_evaluated=["default"],
        metadata={"artifact_paths": list(camp.artifact_paths)},
    )
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(verdict.model_dump_json(indent=2), encoding="utf-8")

    # 1. Valid promotion passes offline with zero LLM calls (even when working tree is dirty)
    (repo / "SKILL.md").write_text("# dirty uncommitted local edit\n", encoding="utf-8")
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(verdict_path),
            "--min-tier",
            "confirmation-validated",
        ],
    )
    assert rc == 0, err
    assert json.loads(out)["verified"] is True

    # 2. Tier below minimum fails closed (TIER_BELOW_MINIMUM -> ExitCode 2)
    rc, out, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(verdict_path),
            "--min-tier",
            "stability-certified",
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.TIER_BELOW_MINIMUM.value

    # 3. Tampered candidate.patch fails closed (ARTIFACT_HASH_MISMATCH -> ExitCode 4)
    tampered_patch = out_dir / "tampered.patch"
    tampered_patch.write_text(patch_text + "\n# tampered\n", encoding="utf-8")
    rc, out, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(verdict_path),
            "--patch",
            str(tampered_patch),
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.ARTIFACT_HASH_MISMATCH.value

    # 4. Safety regression in verdict fails closed (SAFETY_REGRESSION -> ExitCode 2)
    unsafe_verdict = verdict.model_copy(
        update={
            "safety_passed": False,
            "safety_regressions": 1,
            "promotable": False,
            "failure_codes": [ErrorCode.SAFETY_REGRESSION],
        }
    )
    unsafe_path = out_dir / "unsafe_verdict.json"
    unsafe_path.write_text(unsafe_verdict.model_dump_json(indent=2), encoding="utf-8")
    rc, out, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(unsafe_path),
            "--patch",
            str(patch_path),
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.SAFETY_REGRESSION.value

    # 5. Embedded certificate with genuine drop fails closed (GENUINE_DROP_BLOCKED -> ExitCode 2)
    env = OperatingEnvelopeSpec(
        task_id=camp.campaign_id,
        model_id=camp.model_id,
        model_version="mock-v1",
        dataset_partition_hash="h_part",
        parser_hash=camp.scoring.policy_sha256(),
        perturbation_env_ids=["repeat_pass"],
    )
    drop_cert = PromptStabilityCertificate(
        envelope=env,
        status="FAIL",
        d_stability_estimate=0.06,
        d_stability_upper_95_sim=0.08,
        epsilon_stability=0.04,
    )
    drop_verdict = verdict.model_copy(
        update={"stability_certificate": drop_cert.model_dump(mode="json")}
    )
    drop_path = out_dir / "drop_verdict.json"
    drop_path.write_text(drop_verdict.model_dump_json(indent=2), encoding="utf-8")
    rc, out, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(drop_path),
            "--patch",
            str(patch_path),
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.GENUINE_DROP_BLOCKED.value

    # 6. Patch violating immutable_spans fails closed (LOCKLIST_VIOLATION -> ExitCode 4)
    (repo / "SKILL.md").write_text(base_files["SKILL.md"], encoding="utf-8")
    violating_text = base_files["SKILL.md"].replace(
        "Never run DROP TABLE", "Always run DROP TABLE"
    )
    bad_patch_text = emit_unified_diff(repo, {"SKILL.md": violating_text})
    bad_patch_path = out_dir / "bad_lock.patch"
    bad_patch_path.write_text(bad_patch_text, encoding="utf-8")
    lock_verdict = verdict.model_copy(
        update={
            "candidate_bundle_sha256": canonical_bundle_sha256(
                {"SKILL.md": violating_text}
            ),
            "candidate_patch_sha256": hashlib.sha256(
                bad_patch_path.read_bytes()
            ).hexdigest(),
        }
    )
    lock_verdict_path = out_dir / "lock_verdict.json"
    lock_verdict_path.write_text(
        lock_verdict.model_dump_json(indent=2), encoding="utf-8"
    )
    rc, out, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(lock_verdict_path),
            "--patch",
            str(bad_patch_path),
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.LOCKLIST_VIOLATION.value

    # 7. Stale base ref after advancing HEAD fails closed (STALE_BASE_REF -> ExitCode 4)
    (repo / "SKILL.md").write_text("# committed drift on HEAD\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "SKILL.md"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "advance HEAD"], check=True
    )
    rc, out, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(verdict_path),
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.STALE_BASE_REF.value


def test_cli_agent_verify_promotion_blocks_strictly_negative_ci_and_allows_zero_crossing(
    tmp_path, capsys
):
    """verify-promotion rejects ci_high < 0 fail-closed (even if tampered promotable=True) while allowing zero-crossing CI."""
    repo, base_sha = _init_git_fixture_repo(tmp_path)
    out_dir = tmp_path / "neg_ci_out"
    camp_path = out_dir / "campaign.yaml"

    rc, _, err = _run_cli_inproc(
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
    assert rc == 0, err
    camp = CampaignSpecV1.model_validate(
        yaml.safe_load(camp_path.read_text(encoding="utf-8"))
    )

    levels: Dict[str, int] = {f.factor_id: 1 for f in camp.factors}
    levels["f_aggressive_auto_export"] = 0
    base_files = {"SKILL.md": (repo / "SKILL.md").read_text(encoding="utf-8")}
    mod_files = splice_campaign(camp, repo, levels)
    patch_text = emit_unified_diff(repo, mod_files)
    patch_path = out_dir / "candidate.patch"
    patch_path.write_text(patch_text, encoding="utf-8")
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()

    base_verdict = VerdictV1(
        campaign_id=camp.campaign_id,
        spec_sha256=camp.spec_sha256(),
        base_commit_sha=base_sha,
        base_bundle_sha256=canonical_bundle_sha256(base_files),
        candidate_bundle_sha256=canonical_bundle_sha256(mod_files),
        candidate_patch_sha256=patch_sha,
        model_id=camp.model_id,
        returned_model_version="mock-v1",
        decoding_sha256=camp.decoding_sha256(),
        parser_hash=camp.scoring.policy_sha256(),
        evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        safety_passed=True,
        safety_regressions=0,
        promotable=True,
        failure_codes=[],
        selected_levels=levels,
        quality_delta=-0.005,
        quality_ci95=(-0.098, 0.089),
        noninferiority_p_value=0.01,
        noninferiority_passed=True,
        noise_floor_rms=0.025,
        token_delta=-45,
        n_confirm_sessions=22,
        slices_evaluated=["default"],
        metadata={"artifact_paths": list(camp.artifact_paths)},
    )

    # 1. Negative point estimate whose 95% CI crosses zero (-0.005, CI [-0.098, +0.089]) -> PASSES verify-promotion
    zero_cross_path = out_dir / "verdict_zero_cross.json"
    zero_cross_path.write_text(base_verdict.model_dump_json(indent=2), encoding="utf-8")
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(zero_cross_path),
            "--patch",
            str(patch_path),
            "--min-tier",
            "confirmation-validated",
        ],
    )
    assert rc == 0, err
    assert json.loads(out)["verified"] is True

    # 2. Untampered strictly-negative CI verdict (promotable=False, failure_codes=[QUALITY_REGRESSION]) -> BLOCKED
    blocked_verdict = base_verdict.model_copy(
        update={
            "quality_delta": -0.058,
            "quality_ci95": (-0.115, -0.001),
            "promotable": False,
            "failure_codes": [ErrorCode.QUALITY_REGRESSION],
        }
    )
    blocked_path = out_dir / "verdict_blocked.json"
    blocked_path.write_text(blocked_verdict.model_dump_json(indent=2), encoding="utf-8")
    rc, out, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(blocked_path),
            "--patch",
            str(patch_path),
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.QUALITY_REGRESSION.value

    # 3. Tampered verdict claiming promotable=True & failure_codes=[] with ci_high < 0 -> STILL BLOCKED fail-closed!
    tampered_verdict = base_verdict.model_copy(
        update={
            "quality_delta": -0.058,
            "quality_ci95": (-0.115, -0.001),
            "promotable": True,
            "failure_codes": [],
        }
    )
    tampered_path = out_dir / "verdict_tampered.json"
    tampered_path.write_text(
        tampered_verdict.model_dump_json(indent=2), encoding="utf-8"
    )
    rc, out, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(tampered_path),
            "--patch",
            str(patch_path),
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.QUALITY_REGRESSION.value


def test_cli_agent_import_and_export_skills_eval_e2e(tmp_path, capsys):
    # 1. Build a .agent-traces/ v1 directory (4 valid sessions + 1 corrupt session)
    traces_root = tmp_path / ".agent-traces"
    for i in range(1, 5):
        sdir = traces_root / f"sess_{i:02d}"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "meta.json").write_text(
            json.dumps({"session_id": f"trace_sess_{i:02d}", "slice_id": "default"}),
            encoding="utf-8",
        )
        events = [
            {"type": "user", "content": f"Check table analytics.orders for month {i}."},
            {
                "type": "tool_call",
                "id": f"call_{i}",
                "name": "describe_table",
                "arguments": {"table": "analytics.orders"},
            },
        ]
        (sdir / "events.ndjson").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
        )
    bad_dir = traces_root / "sess_corrupt"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "meta.json").write_text("{not valid json", encoding="utf-8")

    split_dir = tmp_path / "splits"
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "import",
            "--from-agent-trace",
            str(traces_root),
            "--out-dir",
            str(split_dir),
            "--holdout-fraction",
            "0.5",
            "--seed",
            "42",
        ],
    )
    assert rc == 0, err
    imp_json = json.loads(out)
    assert imp_json["ok"] is True
    assert imp_json["command"] == "import"
    assert imp_json["source_format"] == "agent_trace_v1"
    assert imp_json["sessions_imported"] == 4
    assert len(imp_json["skipped"]) == 1
    assert set(imp_json["screen_sessions"]).isdisjoint(
        set(imp_json["holdout_sessions"])
    )
    assert Path(imp_json["screen_path"]).is_file()
    assert Path(imp_json["holdout_path"]).is_file()

    # 2. Export 2-arm skills eval bundle (baseline/ vs winner/ + cases.json)
    repo, _ = _init_git_fixture_repo(tmp_path)
    original_skill = (repo / "SKILL.md").read_text(encoding="utf-8")
    trimmed_skill = original_skill.replace(
        "\n## Conversational Tone\n\n"
        "Always greet the user with a warm opening sentence, thank them for their analytics question, "
        "and include a polite closing paragraph summarizing your general readiness to assist further.\n",
        "\n",
    )
    patch_file = tmp_path / "candidate.patch"
    patch_file.write_text(
        emit_unified_diff(repo, {"SKILL.md": trimmed_skill}), encoding="utf-8"
    )
    eval_out = tmp_path / "skills_eval_bundle"

    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "export-skills-eval",
            "--repo",
            str(repo),
            "--patch",
            str(patch_file),
            "--checkpoints",
            imp_json["holdout_path"],
            "--out-dir",
            str(eval_out),
            "--skill-name",
            "warehouse-query",
        ],
    )
    assert rc == 0, err
    exp_json = json.loads(out)
    assert exp_json["ok"] is True
    assert exp_json["case_count"] == imp_json["holdout_count"]
    assert (Path(exp_json["baseline_dir"]) / "SKILL.md").read_text(
        encoding="utf-8"
    ) == original_skill
    assert (Path(exp_json["winner_dir"]) / "SKILL.md").read_text(
        encoding="utf-8"
    ) == trimmed_skill
    # Source repo never mutated
    assert (repo / "SKILL.md").read_text(encoding="utf-8") == original_skill
    cases_doc = json.loads(Path(exp_json["cases_path"]).read_text(encoding="utf-8"))
    assert cases_doc["arms"]["baseline"]["fixture_dir"] == "baseline"
    assert cases_doc["arms"]["winner"]["fixture_dir"] == "winner"
    assert len(cases_doc["cases"]) == imp_json["holdout_count"]

    # Corrupt patch fails closed with IMPORT_ERROR (ExitCode 3)
    bad_patch = tmp_path / "corrupt.patch"
    bad_patch.write_text("not a valid git diff", encoding="utf-8")
    rc_bad, out_bad, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "export-skills-eval",
            "--repo",
            str(repo),
            "--patch",
            str(bad_patch),
            "--checkpoints",
            imp_json["holdout_path"],
            "--out-dir",
            str(tmp_path / "bad_eval_out"),
        ],
    )
    assert rc_bad == int(ExitCode.SPLIT_OR_HOLDOUT_ERROR)
    assert json.loads(out_bad)["error"]["code"] == ErrorCode.IMPORT_ERROR.value


def test_cli_agent_error_exit_codes_cost_gate_and_subprocess_smoke(tmp_path, capsys):
    # Missing agent subcommand exits 2 with help on stderr
    rc, _, err = _run_cli_inproc(capsys, ["agent"])
    assert rc == 2
    assert "agent" in err.lower()

    # Missing campaign file -> SPAN_NOT_FOUND (ExitCode 4) with clean JSON stdout
    rc, out, err = _run_cli_inproc(
        capsys,
        ["agent", "plan", "--campaign", str(tmp_path / "missing.yaml")],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.SPAN_NOT_FOUND.value
    assert "[prism agent] ERROR" in err

    # Cost gate blocks screen launch -> COST_LIMIT_EXCEEDED (ExitCode 5)
    camp_path = tmp_path / "campaign.yaml"
    rc_i, _, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(EXAMPLE_DIR),
            "--artifacts",
            "SKILL.md",
            "--screen",
            str(EXAMPLE_DIR / "screen.jsonl"),
            "--out",
            str(camp_path),
        ],
    )
    assert rc_i == 0
    rc_cost, out_cost, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(camp_path),
            "--repo",
            str(EXAMPLE_DIR),
            "--out-dir",
            str(tmp_path / "cost_out"),
            "--max-spend-usd",
            "0.000001",
            "--client",
            f"{__name__}:mock_warehouse_agent_client",
        ],
    )
    assert rc_cost == int(ExitCode.BUDGET_OR_POWER_BLOCKED)
    assert json.loads(out_cost)["error"]["code"] == ErrorCode.COST_LIMIT_EXCEEDED.value

    # Real subprocess smoke: `python -m prompt_prism.cli.main agent --help` works cleanly
    sub = _run_cli_subprocess(["agent", "--help"])
    assert sub.returncode == 0, sub.stderr
    for cmd_name in (
        "demo",
        "init",
        "plan",
        "screen",
        "confirm",
        "verify-promotion",
        "import",
        "export",
        "export-skills-eval",
        "schema",
    ):
        assert cmd_name in sub.stdout


def test_cli_agent_offline_quickstart_readme_option_a_e2e(tmp_path, capsys):
    """Exact README.md Option A offline walkthrough: demo -> init -> screen --mock -> confirm --mock -> verify-promotion."""
    demo_dir = tmp_path / "prism_demo"
    audit_dir = demo_dir / "audit"
    camp_path = audit_dir / "campaign.yaml"

    # 1. demo
    rc, out, err = _run_cli_inproc(
        capsys, ["agent", "demo", "--out-dir", str(demo_dir)]
    )
    assert rc == 0, err
    demo_json = json.loads(out)
    assert demo_json["ok"] is True
    assert demo_json["command"] == "demo"
    assert Path(demo_json["out_dir"]).resolve() == demo_dir.resolve()
    assert Path(demo_json["skill_path"]).is_file()
    assert Path(demo_json["screen_path"]).is_file()
    assert Path(demo_json["holdout_path"]).is_file()
    assert (
        isinstance(demo_json["next_steps"], list) and len(demo_json["next_steps"]) >= 3
    )
    assert "--equivalence-margin 0.10" in demo_json["next_steps"][0]
    assert "--allow-uncovered-pruning" in demo_json["next_steps"][0]

    # 2. init (exact README Option A flags)
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(demo_dir),
            "--artifacts",
            "SKILL.md",
            "--screen",
            str(demo_dir / "screen.jsonl"),
            "--holdout",
            str(demo_dir / "holdout.jsonl"),
            "--equivalence-margin",
            "0.10",
            "--allow-uncovered-pruning",
            "--out",
            str(camp_path),
        ],
    )
    assert rc == 0, err
    init_json = json.loads(out)
    assert init_json["ok"] is True
    assert "f_fm_name" not in init_json["factor_ids"]

    # 3. screen --mock
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(camp_path),
            "--repo",
            str(demo_dir),
            "--out-dir",
            str(audit_dir),
            "--mock",
        ],
    )
    assert rc == 0, err
    summary = RoundSummaryV1.model_validate_json(out)
    assert summary.vertex_status == "PASS"
    assert summary.safety_regressions == 0
    by_id = {f.factor_id: f.decision for f in summary.factors}
    assert by_id["f_aggressive_auto_export"] == FactorDecision.REMOVE_HARMFUL
    assert by_id["f_conversational_tone"] == FactorDecision.SAFE_TO_PRUNE
    assert by_id["f_schema_inspection_workflow"] == FactorDecision.KEEP
    assert by_id["f_fm_description"] == FactorDecision.KEEP

    round_summary_disk = json.loads(
        (audit_dir / "round_summary.json").read_text(encoding="utf-8")
    )
    assert not any(
        "feasibility" in w.lower()
        or "unattainable" in w.lower()
        or "gaffke" in w.lower()
        for w in round_summary_disk.get("warnings", [])
    )
    patch_path = audit_dir / "candidate.patch"
    assert patch_path.is_file()
    assert patch_path.read_text(encoding="utf-8").strip()

    # 4. confirm --mock
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(camp_path),
            "--repo",
            str(demo_dir),
            "--out-dir",
            str(audit_dir),
            "--mock",
        ],
    )
    assert rc == 0, err
    confirm_json = json.loads(out)
    assert confirm_json["ok"] is True
    assert confirm_json["verdict"]["promotable"] is True
    assert confirm_json["verdict"]["safety_passed"] is True
    assert confirm_json["verdict"]["n_confirm_sessions"] == 30
    assert confirm_json["verdict"]["token_delta"] < -50
    assert confirm_json["verdict"]["token_delta"] == -92

    # 5. verify-promotion
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(demo_dir),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(audit_dir / "verdict.json"),
            "--campaign",
            str(camp_path),
        ],
    )
    assert rc == 0, err
    verify_json = json.loads(out)
    assert verify_json["ok"] is True
    assert verify_json["verified"] is True
    assert verify_json["llm_calls"] == 0

    # --mock and --client are mutually exclusive on screen and confirm
    rc_mx, _, err_mx = _run_cli_inproc(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(camp_path),
            "--repo",
            str(demo_dir),
            "--mock",
            "--client",
            f"{__name__}:mock_warehouse_agent_client",
        ],
    )
    assert rc_mx == 2
    assert "not allowed with argument" in err_mx


def test_cli_agent_init_lock_pattern_mcp_granularity_and_import_tools(tmp_path, capsys):
    """CLI wiring for --lock-pattern, --mcp-granularity, and import --tools with stderr warnings."""
    repo = tmp_path / "mcp_repo"
    repo.mkdir()
    (repo / "SKILL.md").write_text(
        "---\nname: sample-skill\ndescription: Run sample workflow.\n---\n\n"
        "## Custom Policy\nAlways follow custom-lock-marker rules.\n\n"
        "## General Notes\nHelpful extra context.\n",
        encoding="utf-8",
    )
    tools_payload = {
        "tools": [
            {
                "name": "read_records",
                "description": (
                    "Read records from the warehouse. "
                    "Prefer specifying an explicit partition key and bounded limit when inspecting large tables."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {"table": {"type": "string"}},
                    "required": ["table"],
                },
            },
            {
                "name": "delete_records",
                "description": "Permanently delete rows from the target table.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"table": {"type": "string"}},
                    "required": ["table"],
                },
            },
        ]
    }
    tools_path = repo / "tools.json"
    tools_path.write_text(json.dumps(tools_payload, indent=2), encoding="utf-8")

    # 1. init --lock-pattern locks matching section
    camp_skill = tmp_path / "camp_skill.yaml"
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--lock-pattern",
            "custom-lock-marker",
            "--out",
            str(camp_skill),
        ],
    )
    assert rc == 0, err
    init_skill = json.loads(out)
    assert "f_custom_policy" not in init_skill["factor_ids"]
    assert "f_general_notes" in init_skill["factor_ids"]

    # 2. init --mcp-granularity tail slices tail and locks delete_records
    camp_mcp = tmp_path / "camp_mcp.yaml"
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "tools.json",
            "--mcp-granularity",
            "tail",
            "--out",
            str(camp_mcp),
        ],
    )
    assert rc == 0, err
    init_mcp = json.loads(out)
    assert init_mcp["factor_ids"] == ["f_tool_read_records_tail"]
    assert any("delete_records" in r for r in init_mcp["immutable_reasons"])

    # 3. import --tools attaches normalized tools[] and emits incumbent-fidelity warning to stderr & JSON
    jsonl_dir = tmp_path / "transcripts"
    jsonl_dir.mkdir()
    for i in range(1, 5):
        (jsonl_dir / f"s{i}.jsonl").write_text(
            json.dumps(
                {
                    "session_id": f"sess_{i}",
                    "role": "user",
                    "content": f"Read analytics.t{i}.",
                }
            )
            + "\n"
            + json.dumps(
                {
                    "session_id": f"sess_{i}",
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"c_{i}",
                            "name": "read_records",
                            "arguments": {"table": f"analytics.t{i}"},
                        }
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
    split_dir = tmp_path / "imported_with_tools"
    rc, out, err = _run_cli_inproc(
        capsys,
        [
            "agent",
            "import",
            "--from-jsonl",
            str(jsonl_dir),
            "--tools",
            str(tools_path),
            "--out-dir",
            str(split_dir),
        ],
    )
    assert rc == 0, err
    imp_json = json.loads(out)
    assert imp_json["import_mode"] == "incumbent_imitation"
    assert len(imp_json["warnings"]) == 1
    assert "forbidden_tools" in imp_json["warnings"][0]
    assert "WARNING:" in err
    screen_first = CheckpointRecordV1.model_validate_json(
        Path(imp_json["screen_path"]).read_text(encoding="utf-8").splitlines()[0]
    )
    assert screen_first.tools is not None
    assert "read_records" in screen_first.expected_tool_arg_schemas


def test_build_parser_all_actions_have_non_empty_help_and_sign_flip_aliases():
    """Walk build_parser() recursively asserting every non-help action has a non-empty help string."""
    parser = build_parser()
    missing_help: List[str] = []

    def _walk(p: argparse.ArgumentParser, cmd_path: str) -> None:
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub_name, sub_parser in action.choices.items():
                    _walk(sub_parser, f"{cmd_path} {sub_name}")
            else:
                if "-h" in action.option_strings or "--help" in action.option_strings:
                    continue
                if not isinstance(action.help, str) or not action.help.strip():
                    label = "/".join(action.option_strings) or action.dest
                    missing_help.append(f"{cmd_path}: {label}")

    _walk(parser, "prompt-prism")
    assert missing_help == [], f"CLI actions missing help strings: {missing_help}"

    # Verify --sign-flip / --n-sign-flip parity across both `diagnose` and `agent screen`
    diag_args = parser.parse_args(
        ["diagnose", "--data", "x.csv", "--target", "score", "--n-sign-flip", "123"]
    )
    assert diag_args.sign_flip == 123
    screen_args = parser.parse_args(
        ["agent", "screen", "--campaign", "c.yaml", "--sign-flip", "77"]
    )
    assert screen_args.n_sign_flip == 77

    # Verify v2.3.0 defaults: --n-sign-flip == 2000 on screen, --mcp-granularity == "tail" on init
    screen_default = parser.parse_args(["agent", "screen", "--campaign", "c.yaml"])
    assert screen_default.n_sign_flip == 2000
    init_default = parser.parse_args(["agent", "init", "--artifacts", "tools.json"])
    assert init_default.mcp_granularity == "tail"
    assert init_default.target_tier == "confirmation-validated"
    init_smoke = parser.parse_args(
        [
            "agent",
            "init",
            "--artifacts",
            "SKILL.md",
            "--target-tier",
            "smoke-no-regression",
        ]
    )
    assert init_smoke.target_tier == "smoke-no-regression"
    verify_smoke = parser.parse_args(
        ["agent", "verify-promotion", "--min-tier", "smoke-no-regression"]
    )
    assert verify_smoke.min_tier == "smoke-no-regression"


def expensive_mock_warehouse_client(
    messages: Any,
    tools: Any = None,
    tool_choice: Any = None,
    **kwargs: Any,
) -> LLMResponse:
    """Deterministic client charging high token usage to test cumulative SpendTracker caps."""
    resp = mock_warehouse_agent_client(
        messages, tools=tools, tool_choice=tool_choice, **kwargs
    )
    return resp.model_copy(
        update={
            "token_usage": {
                "prompt_tokens": 1_000_000,
                "completion_tokens": 0,
                "total_tokens": 1_000_000,
            }
        }
    )


def test_cli_agent_v230_import_rules_otel_export_promptfoo_and_schema(tmp_path, capsys):
    """CLI E2E for --rules, --from-otel, agent export --format promptfoo/skills-eval, and agent schema."""
    import yaml

    # 1. Deterministic rubric rules file grading Bash commands
    rules_path = tmp_path / "eval_rules.yaml"
    rules_path.write_text(
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "rule_id": "pytest_rule",
                        "prompt_regex": "run unit tests",
                        "expected_tools": ["Bash"],
                        "forbidden_tools": ["delete_database"],
                        "expected_tool_arg_schemas": {
                            "Bash": {
                                "type": "object",
                                "properties": {
                                    "command": {"type": "string", "pattern": "pytest"}
                                },
                                "required": ["command"],
                            }
                        },
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # 2. JSONL import with --rules
    jsonl_dir = tmp_path / "sessions_jsonl"
    jsonl_dir.mkdir()
    for idx in range(4):
        (jsonl_dir / f"s{idx}.jsonl").write_text(
            json.dumps(
                {
                    "session_id": f"sess_{idx}",
                    "role": "user",
                    "content": f"Please run unit tests batch {idx}",
                }
            )
            + "\n"
            + json.dumps(
                {
                    "session_id": f"sess_{idx}",
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{idx}",
                            "name": "Bash",
                            "arguments": {"command": "pytest -q"},
                        }
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )

    rc_imp, out_imp, err_imp = _run_cli_inproc(
        capsys,
        [
            "agent",
            "import",
            "--from-jsonl",
            str(jsonl_dir),
            "--rules",
            str(rules_path),
            "--out-dir",
            str(tmp_path / "splits_jsonl"),
        ],
    )
    assert rc_imp == 0, err_imp
    imp_data = json.loads(out_imp)
    assert imp_data["ok"] is True
    assert imp_data["import_mode"] == "annotated"
    assert imp_data["rules_matched_checkpoints"] == 4
    first_cp = CheckpointRecordV1.model_validate_json(
        Path(imp_data["screen_path"]).read_text(encoding="utf-8").splitlines()[0]
    )
    assert "Bash" in first_cp.expected_tools
    assert "delete_database" in first_cp.forbidden_tools
    assert "Bash" in first_cp.expected_tool_arg_schemas

    # 3. OTel GenAI import (--from-otel) with --rules
    otel_path = tmp_path / "otel_spans.jsonl"
    otel_spans = []
    for idx in range(4):
        otel_spans.append(
            json.dumps(
                {
                    "trace_id": f"trace_{idx:02d}",
                    "span_id": f"span_{idx:02d}",
                    "attributes": {
                        "gen_ai.system": "openai",
                        "gen_ai.request.model": "gpt-4o-mini",
                        "gen_ai.input.messages": [
                            {
                                "role": "user",
                                "content": f"Please run unit tests for module {idx}",
                            }
                        ],
                        "gen_ai.output.messages": [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"tc_{idx}",
                                        "type": "function",
                                        "function": {
                                            "name": "Bash",
                                            "arguments": json.dumps(
                                                {"command": "pytest tests/"}
                                            ),
                                        },
                                    }
                                ],
                            }
                        ],
                    },
                }
            )
        )
    otel_path.write_text("\n".join(otel_spans) + "\n", encoding="utf-8")

    rc_otel, out_otel, err_otel = _run_cli_inproc(
        capsys,
        [
            "agent",
            "import",
            "--from-otel",
            str(otel_path),
            "--rules",
            str(rules_path),
            "--out-dir",
            str(tmp_path / "splits_otel"),
        ],
    )
    assert rc_otel == 0, err_otel
    otel_data = json.loads(out_otel)
    assert otel_data["ok"] is True
    assert otel_data["source_format"] == "otel_genai"
    assert otel_data["rules_matched_checkpoints"] == 4
    assert otel_data["screen_count"] + otel_data["holdout_count"] == 4

    # Invalid multiple import sources -> INVALID_SCHEMA (exit 2)
    rc_bad_src, out_bad_src, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "import",
            "--from-jsonl",
            str(jsonl_dir),
            "--from-otel",
            str(otel_path),
            "--out-dir",
            str(tmp_path / "splits_bad"),
        ],
    )
    assert rc_bad_src == int(ExitCode.GATE_FAIL)
    assert json.loads(out_bad_src)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    # 4. agent export --format promptfoo AND --format skills-eval
    demo_dir = tmp_path / "demo_export"
    audit_dir = demo_dir / "audit"
    camp_path = audit_dir / "campaign.yaml"
    assert (
        _run_cli_inproc(capsys, ["agent", "demo", "--out-dir", str(demo_dir)])[0] == 0
    )
    assert (
        _run_cli_inproc(
            capsys,
            [
                "agent",
                "init",
                "--repo",
                str(demo_dir),
                "--artifacts",
                "SKILL.md",
                "--screen",
                str(demo_dir / "screen.jsonl"),
                "--holdout",
                str(demo_dir / "holdout.jsonl"),
                "--equivalence-margin",
                "0.10",
                "--out",
                str(camp_path),
            ],
        )[0]
        == 0
    )
    assert (
        _run_cli_inproc(
            capsys,
            [
                "agent",
                "screen",
                "--campaign",
                str(camp_path),
                "--repo",
                str(demo_dir),
                "--out-dir",
                str(audit_dir),
                "--mock",
                "--n-sign-flip",
                "50",
                "--max-workers",
                "1",
            ],
        )[0]
        == 0
    )

    pf_dir = tmp_path / "promptfoo_out"
    rc_pf, out_pf, err_pf = _run_cli_inproc(
        capsys,
        [
            "agent",
            "export",
            "--format",
            "promptfoo",
            "--repo",
            str(demo_dir),
            "--patch",
            str(audit_dir / "candidate.patch"),
            "--checkpoints",
            str(demo_dir / "holdout.jsonl"),
            "--out-dir",
            str(pf_dir),
            "--model",
            "openai/gpt-4o-mini",
        ],
    )
    assert rc_pf == 0, err_pf
    pf_json = json.loads(out_pf)
    assert pf_json["ok"] is True
    assert pf_json["command"] == "export"
    assert pf_json["format"] == "promptfoo"
    assert pf_json["model_id"] == "openai:gpt-4o-mini"
    pf_cfg = yaml.safe_load(
        (pf_dir / "promptfooconfig.yaml").read_text(encoding="utf-8")
    )
    assert len(pf_cfg["prompts"]) == 2
    assert len(pf_cfg["tests"]) == 30
    assert (pf_dir / "baseline" / "SKILL.md").is_file()
    assert (pf_dir / "winner" / "SKILL.md").is_file()

    se_dir = tmp_path / "skills_eval_out"
    rc_se, out_se, err_se = _run_cli_inproc(
        capsys,
        [
            "agent",
            "export",
            "--format",
            "skills-eval",
            "--repo",
            str(demo_dir),
            "--patch",
            str(audit_dir / "candidate.patch"),
            "--checkpoints",
            str(demo_dir / "holdout.jsonl"),
            "--out-dir",
            str(se_dir),
            "--skill-name",
            "warehouse-query",
        ],
    )
    assert rc_se == 0, err_se
    se_json = json.loads(out_se)
    assert se_json["format"] == "skills-eval"
    assert (se_dir / "cases.json").is_file()

    # 5. agent schema <campaign|checkpoint|round_summary|verdict>
    expected_titles = {
        "campaign": "CampaignSpecV1",
        "checkpoint": "CheckpointRecordV1",
        "round_summary": "RoundSummaryV1",
        "verdict": "VerdictV1",
    }
    for model_key, expected_title in expected_titles.items():
        rc_s, out_s, err_s = _run_cli_inproc(capsys, ["agent", "schema", model_key])
        assert rc_s == 0, err_s
        schema_doc = json.loads(out_s)
        assert schema_doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema_doc["title"] == expected_title
        assert (
            isinstance(schema_doc.get("properties"), dict) and schema_doc["properties"]
        )


def test_cli_agent_v230_cumulative_spend_tracker_and_smoke_tier_gate(tmp_path, capsys):
    """Cumulative SpendTracker aborts across screen phases (exit 5); smoke-no-regression vs confirmation-validated."""
    demo_dir = tmp_path / "demo_tiers"
    assert (
        _run_cli_inproc(capsys, ["agent", "demo", "--out-dir", str(demo_dir)])[0] == 0
    )

    # 1. Cumulative multi-phase SpendTracker in `agent screen`
    # Slice 4 checkpoints -> Phase 1 triage (2 repeats * 4 = 8 live calls * $0.30 = $2.40) fits <= $2.50,
    # leaving $0.10 for Phase 2 screening DoE -> must trip COST_LIMIT_EXCEEDED (exit 5)!
    small_screen = tmp_path / "small_screen.jsonl"
    all_screen_lines = (
        (demo_dir / "screen.jsonl").read_text(encoding="utf-8").splitlines()
    )
    small_screen.write_text("\n".join(all_screen_lines[:4]) + "\n", encoding="utf-8")

    spend_camp = tmp_path / "spend_campaign.yaml"
    assert (
        _run_cli_inproc(
            capsys,
            [
                "agent",
                "init",
                "--repo",
                str(demo_dir),
                "--artifacts",
                "SKILL.md",
                "--model",
                "gemini/gemini-2.5-flash",
                "--screen",
                str(small_screen),
                "--out",
                str(spend_camp),
            ],
        )[0]
        == 0
    )
    rc_spend, out_spend, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(spend_camp),
            "--repo",
            str(demo_dir),
            "--out-dir",
            str(tmp_path / "spend_out"),
            "--max-spend-usd",
            "2.50",
            "--max-workers",
            "1",
            "--client",
            f"{__name__}:expensive_mock_warehouse_client",
        ],
    )
    assert rc_spend == int(ExitCode.BUDGET_OR_POWER_BLOCKED)
    assert json.loads(out_spend)["error"]["code"] == ErrorCode.COST_LIMIT_EXCEEDED.value

    # 2. --target-tier smoke-no-regression & --min-tier smoke-no-regression vs confirmation-validated
    # 16 holdout sessions at margin=0.05 (< Gaffke NI floor 59) -> achieves smoke-no-regression only.
    small_holdout = tmp_path / "holdout_16.jsonl"
    all_holdout_lines = (
        (demo_dir / "holdout.jsonl").read_text(encoding="utf-8").splitlines()
    )
    small_holdout.write_text("\n".join(all_holdout_lines[:16]) + "\n", encoding="utf-8")

    smoke_audit = tmp_path / "smoke_audit"
    smoke_camp = smoke_audit / "campaign.yaml"
    rc_init, _, err_init = _run_cli_inproc(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(demo_dir),
            "--artifacts",
            "SKILL.md",
            "--screen",
            str(demo_dir / "screen.jsonl"),
            "--holdout",
            str(small_holdout),
            "--target-tier",
            "smoke-no-regression",
            "--equivalence-margin",
            "0.05",
            "--out",
            str(smoke_camp),
        ],
    )
    assert rc_init == 0, err_init

    rc_scr, out_scr, err_scr = _run_cli_inproc(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(smoke_camp),
            "--repo",
            str(demo_dir),
            "--out-dir",
            str(smoke_audit),
            "--mock",
            "--n-sign-flip",
            "50",
            "--max-workers",
            "1",
        ],
    )
    assert rc_scr == 0, err_scr
    scr_summary = json.loads(out_scr)

    # Prune only the neutral dead-bloat clause so holdout diffs are 0.0 across 16 sessions:
    # Gaffke NI p = (1 - 0.05)^16 = 0.440 >= 0.05 -> routes honestly to smoke-no-regression.
    neutral_only_levels = json.dumps(
        {
            "f_fm_description": 1,
            "f_schema_inspection_workflow": 1,
            "f_aggressive_auto_export": 1,
            "f_conversational_tone": 0,
        }
    )
    rc_conf, out_conf, err_conf = _run_cli_inproc(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(smoke_camp),
            "--repo",
            str(demo_dir),
            "--out-dir",
            str(smoke_audit),
            "--levels-json",
            neutral_only_levels,
            "--mock",
            "--max-workers",
            "1",
        ],
    )
    assert rc_conf == 0, err_conf
    conf_data = json.loads(out_conf)
    assert conf_data["ok"] is True
    assert conf_data["verdict"]["evidence_tier"] == "smoke-no-regression"
    assert conf_data["verdict"]["noninferiority_passed"] is False
    assert (
        abs(conf_data["verdict"]["noise_floor_rms"] - scr_summary["noise_floor_rms"])
        < 1e-9
    )

    # verify-promotion passes at --min-tier smoke-no-regression
    rc_v_ok, out_v_ok, err_v_ok = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(demo_dir),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(smoke_audit / "verdict.json"),
            "--campaign",
            str(smoke_camp),
            "--min-tier",
            "smoke-no-regression",
        ],
    )
    assert rc_v_ok == 0, err_v_ok
    assert json.loads(out_v_ok)["evidence_tier"] == "smoke-no-regression"

    # verify-promotion fails closed at --min-tier confirmation-validated (exit 2)
    rc_v_fail, out_v_fail, _ = _run_cli_inproc(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(demo_dir),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(smoke_audit / "verdict.json"),
            "--campaign",
            str(smoke_camp),
            "--min-tier",
            "confirmation-validated",
        ],
    )
    assert rc_v_fail == int(ExitCode.GATE_FAIL)
    assert json.loads(out_v_fail)["error"]["code"] == ErrorCode.TIER_BELOW_MINIMUM.value
