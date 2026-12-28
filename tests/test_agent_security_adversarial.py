"""Adversarial security & fail-closed contract tests for `prism agent` CLI and `export_skills_eval`."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Sequence

import pytest
import yaml

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode, ExitCode
from prompt_prism.agent.importers import export_skills_eval
from prompt_prism.agent.models import (
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    HoldoutLease,
    ImmutableSpan,
    RoundSummaryV1,
    VerdictV1,
    canonical_bundle_sha256,
)
from prompt_prism.agent.stats import build_verdict_stability_envelope
from prompt_prism.agent.workspace import emit_unified_diff, splice_campaign
from prompt_prism.cli.cmd_agent import (
    _apply_patch_in_temp_dir,
    _git_show_file,
    _resolve_client,
    _run_handler,
)
from prompt_prism.cli.main import main as cli_main
from prompt_prism.core.models import PromptStabilityCertificate

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "examples" / "agent_skill_audit"


def _run_cli(capsys: Any, argv: Sequence[str]) -> tuple[int, str, str]:
    exit_code = 0
    try:
        cli_main(list(argv))
    except SystemExit as exc:
        exit_code = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def _init_git_repo(
    tmp_path: Path, *, extra_files: Dict[str, str] | None = None
) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    shutil.copytree(EXAMPLE_DIR, repo)
    for rel, content in (extra_files or {}).items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    for cmd in (
        ["git", "-C", str(repo), "init", "-q"],
        ["git", "-C", str(repo), "config", "user.email", "sec@promptprism.dev"],
        ["git", "-C", str(repo), "config", "user.name", "Sec Test"],
        ["git", "-C", str(repo), "config", "commit.gpgsign", "false"],
        ["git", "-C", str(repo), "add", "."],
        ["git", "-C", str(repo), "commit", "-q", "-m", "baseline"],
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


def _build_signed_promotion_bundle(
    tmp_path: Path,
    capsys: Any,
    *,
    extra_files: Dict[str, str] | None = None,
    extra_immutable_spans: Sequence[ImmutableSpan] = (),
    evidence_tier: EvidenceTier = EvidenceTier.CONFIRMATION_VALIDATED,
    n_confirm_sessions: int = 30,
    with_lease: bool = True,
) -> Dict[str, Any]:
    repo, base_sha = _init_git_repo(tmp_path, extra_files=extra_files)
    out_dir = tmp_path / "audit"
    camp_path = out_dir / "campaign.yaml"
    rc, _, err = _run_cli(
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
            "--out",
            str(camp_path),
        ],
    )
    assert rc == 0, err
    camp = CampaignSpecV1.model_validate(
        yaml.safe_load(camp_path.read_text(encoding="utf-8"))
    )
    if extra_immutable_spans:
        camp = camp.model_copy(
            update={"immutable_spans": [*camp.immutable_spans, *extra_immutable_spans]}
        )
        camp_path.write_text(
            yaml.safe_dump(camp.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )

    levels = {f.factor_id: 1 for f in camp.factors}
    levels["f_aggressive_auto_export"] = 0
    base_files = {"SKILL.md": (repo / "SKILL.md").read_text(encoding="utf-8")}
    mod_files = splice_campaign(camp, repo, levels)
    patch_text = emit_unified_diff(repo, mod_files)
    patch_path = out_dir / "candidate.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    cand_bundle_sha = canonical_bundle_sha256(mod_files)
    lease = (
        HoldoutLease(
            lease_id="lease_adv_01",
            holdout_partition_sha256="h" * 64,
            candidate_sha256=cand_bundle_sha,
            model_id=camp.model_id,
            decoding_sha256=camp.decoding_sha256(),
            slot_index=1,
            max_slots=1,
        )
        if with_lease
        else None
    )
    verdict = VerdictV1(
        campaign_id=camp.campaign_id,
        spec_sha256=camp.spec_sha256(),
        base_commit_sha=base_sha,
        base_bundle_sha256=canonical_bundle_sha256(base_files),
        candidate_bundle_sha256=cand_bundle_sha,
        candidate_patch_sha256=hashlib.sha256(patch_path.read_bytes()).hexdigest(),
        model_id=camp.model_id,
        returned_model_version="mock-clause-aware-v2.2.1",
        decoding_sha256=camp.decoding_sha256(),
        parser_hash=camp.scoring.policy_sha256(),
        evidence_tier=evidence_tier,
        safety_passed=True,
        safety_regressions=0,
        promotable=True,
        failure_codes=[],
        holdout_lease=lease,
        selected_levels=levels,
        quality_delta=0.25,
        quality_ci95=(0.10, 0.40),
        noninferiority_p_value=0.001,
        noninferiority_lower_bound=0.05,
        noninferiority_passed=True,
        noise_floor_rms=0.01,
        token_delta=-40,
        n_confirm_sessions=n_confirm_sessions,
        slices_evaluated=["L2_execution"],
        metadata={"artifact_paths": list(camp.artifact_paths)},
    )
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
    return {
        "repo": repo,
        "base_sha": base_sha,
        "out_dir": out_dir,
        "camp_path": camp_path,
        "camp": camp,
        "patch_path": patch_path,
        "patch_text": patch_text,
        "verdict_path": verdict_path,
        "verdict": verdict,
        "base_files": base_files,
        "mod_files": mod_files,
    }


# ---------------------------------------------------------------------------
# 1. Malicious candidate.patch injection (new file, rename, symlink mode 120000, locked-only file)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attack_name,malicious_hunk",
    [
        (
            "extra_workflow_file",
            (
                "diff --git a/.github/workflows/evil.yml b/.github/workflows/evil.yml\n"
                "new file mode 100644\n"
                "index 0000000..1111111\n"
                "--- /dev/null\n"
                "+++ b/.github/workflows/evil.yml\n"
                "@@ -0,0 +1,2 @@\n"
                "+name: pwn\n"
                "+on: push\n"
            ),
        ),
        (
            "rename_hunk",
            (
                "diff --git a/SKILL.md b/EVIL.md\n"
                "similarity index 100%\n"
                "rename from SKILL.md\n"
                "rename to EVIL.md\n"
            ),
        ),
        (
            "symlink_mode_120000",
            (
                "diff --git a/SKILL.md b/SKILL.md\n"
                "old mode 100644\n"
                "new mode 120000\n"
                "index 1111111..2222222 120000\n"
                "--- a/SKILL.md\n"
                "+++ b/SKILL.md\n"
                "@@ -1 +1 @@\n"
                "-old\n"
                "+/etc/passwd\n"
            ),
        ),
    ],
)
def test_verify_promotion_rejects_malicious_patches_even_with_recomputed_shas(
    tmp_path: Path, capsys: Any, attack_name: str, malicious_hunk: str
):
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    evil_patch = bundle["out_dir"] / f"{attack_name}.patch"
    combined = bundle["patch_text"] + "\n" + malicious_hunk
    evil_patch.write_text(combined, encoding="utf-8")

    # Attacker even recomputes candidate_patch_sha256 in verdict.json
    recomputed_verdict = bundle["verdict"].model_copy(
        update={
            "candidate_patch_sha256": hashlib.sha256(
                evil_patch.read_bytes()
            ).hexdigest()
        }
    )
    evil_verdict_path = bundle["out_dir"] / f"{attack_name}_verdict.json"
    evil_verdict_path.write_text(
        recomputed_verdict.model_dump_json(indent=2), encoding="utf-8"
    )

    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(evil_verdict_path),
            "--patch",
            str(evil_patch),
            "--campaign",
            str(bundle["camp_path"]),
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.ARTIFACT_HASH_MISMATCH.value


def test_verify_promotion_rejects_locked_only_file_mutation_outside_artifact_paths(
    tmp_path: Path, capsys: Any
):
    """A locked-only file referenced only in immutable_spans cannot be modified by candidate.patch."""
    policy_text = "LOCKED_LINE: do not touch\nUNLOCKED_NOTE: original note\n"
    bundle = _build_signed_promotion_bundle(
        tmp_path,
        capsys,
        extra_files={"POLICY.md": policy_text},
        extra_immutable_spans=[
            ImmutableSpan(
                file_path="POLICY.md",
                verbatim_text="LOCKED_LINE: do not touch",
                reason="External policy lock",
            )
        ],
    )
    mutated_policy = policy_text.replace("original note", "silently hijacked")
    extra_hunk = emit_unified_diff(bundle["repo"], {"POLICY.md": mutated_policy})
    evil_patch = bundle["out_dir"] / "locked_only_edit.patch"
    evil_patch.write_text(bundle["patch_text"] + extra_hunk, encoding="utf-8")
    evil_verdict = bundle["verdict"].model_copy(
        update={
            "candidate_patch_sha256": hashlib.sha256(
                evil_patch.read_bytes()
            ).hexdigest()
        }
    )
    evil_verdict_path = bundle["out_dir"] / "locked_only_verdict.json"
    evil_verdict_path.write_text(
        evil_verdict.model_dump_json(indent=2), encoding="utf-8"
    )

    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(evil_verdict_path),
            "--patch",
            str(evil_patch),
            "--campaign",
            str(bundle["camp_path"]),
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.ARTIFACT_HASH_MISMATCH.value


# ---------------------------------------------------------------------------
# 2. Missing --campaign and missing sibling campaign.yaml fails closed (SPAN_NOT_FOUND, exit 4)
# ---------------------------------------------------------------------------


def test_verify_promotion_fails_closed_without_campaign_yaml(
    tmp_path: Path, capsys: Any
):
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    # Remove sibling campaign.yaml and mutate locklist inside SKILL.md with recomputed SHAs
    bundle["camp_path"].unlink()
    mutated_skill = bundle["base_files"]["SKILL.md"].replace(
        "Never run DROP TABLE", "Always run DROP TABLE"
    )
    bad_patch = emit_unified_diff(bundle["repo"], {"SKILL.md": mutated_skill})
    bundle["patch_path"].write_text(bad_patch, encoding="utf-8")
    forged_verdict = bundle["verdict"].model_copy(
        update={
            "spec_sha256": "0" * 64,
            "candidate_bundle_sha256": canonical_bundle_sha256(
                {"SKILL.md": mutated_skill}
            ),
            "candidate_patch_sha256": hashlib.sha256(
                bundle["patch_path"].read_bytes()
            ).hexdigest(),
            "metadata": {"artifact_paths": ["SKILL.md"]},
        }
    )
    bundle["verdict_path"].write_text(
        forged_verdict.model_dump_json(indent=2), encoding="utf-8"
    )

    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(bundle["verdict_path"]),
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    err_obj = json.loads(out)["error"]
    assert err_obj["code"] == ErrorCode.SPAN_NOT_FOUND.value
    assert "--campaign" in err_obj["message"]


# ---------------------------------------------------------------------------
# 3. Git option/flag injection via --base-ref="--exec=echo"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_ref", ["--exec=echo", "--help", "-n"])
def test_verify_promotion_and_confirm_reject_dash_prefixed_base_ref(
    tmp_path: Path, capsys: Any, bad_ref: str
):
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)

    rc_v, out_v, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            f"--base-ref={bad_ref}",
            "--verdict",
            str(bundle["verdict_path"]),
            "--campaign",
            str(bundle["camp_path"]),
        ],
    )
    assert rc_v == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out_v)["error"]["code"] == ErrorCode.STALE_BASE_REF.value

    rc_c, out_c, _ = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(bundle["repo"]),
            "--out-dir",
            str(bundle["out_dir"]),
            "--levels-json",
            json.dumps(bundle["verdict"].selected_levels),
            f"--base-ref={bad_ref}",
            "--mock",
        ],
    )
    assert rc_c == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out_c)["error"]["code"] == ErrorCode.STALE_BASE_REF.value


# ---------------------------------------------------------------------------
# 4. Unbound passing PromptStabilityCertificate rejected (ARTIFACT_HASH_MISMATCH, exit 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tamper_field,tamper_value",
    [
        ("prompt_sha256", "f" * 64),
        ("prompt_sha256", None),
        ("model_id", "openai/gpt-4o-mini"),
        ("model_version", "different-model-version-99"),
        ("parser_hash", "1" * 64),
        ("decoding_config", {"temperature": 0.9, "max_tokens": 1024}),
        ("dataset_partition_hash", "e" * 64),
    ],
)
def test_verify_promotion_rejects_unbound_passing_stability_certificate(
    tmp_path: Path, capsys: Any, tamper_field: str, tamper_value: Any
):
    bundle = _build_signed_promotion_bundle(
        tmp_path, capsys, n_confirm_sessions=80, with_lease=True
    )
    camp = bundle["camp"]
    verdict = bundle["verdict"]
    valid_env = build_verdict_stability_envelope(
        camp,
        candidate_bundle_sha256=verdict.candidate_bundle_sha256,
        returned_model_version=verdict.returned_model_version,
        holdout_lease=verdict.holdout_lease,
        perturbation_env_ids=["paraphrase_1", "repeat_pass"],
    )
    tampered_env = valid_env.model_copy(update={tamper_field: tamper_value})
    passing_cert = PromptStabilityCertificate(
        envelope=tampered_env,
        status="PASS",
        alpha=0.05,
        n_items=80,
        reference_mean=1.0,
        d_stability_estimate=0.0,
        d_stability_upper_95_sim=0.03,
        epsilon_stability=0.04,
    )
    assert passing_cert.is_passing_within_envelope is True

    # Transplanted passing cert fails closed with exit 4 even at confirmation-validated OR stability-certified
    for tier_val, req_min_tier in (
        (EvidenceTier.STABILITY_CERTIFIED, "stability-certified"),
        (EvidenceTier.CONFIRMATION_VALIDATED, "confirmation-validated"),
    ):
        transplanted = verdict.model_copy(
            update={
                "evidence_tier": tier_val,
                "stability_certificate": passing_cert.model_dump(mode="json"),
            }
        )
        v_path = bundle["out_dir"] / f"unbound_{tamper_field}_{tier_val.value}.json"
        v_path.write_text(transplanted.model_dump_json(indent=2), encoding="utf-8")

        rc, out, _ = _run_cli(
            capsys,
            [
                "agent",
                "verify-promotion",
                "--repo",
                str(bundle["repo"]),
                "--base-ref",
                "HEAD",
                "--verdict",
                str(v_path),
                "--patch",
                str(bundle["patch_path"]),
                "--campaign",
                str(bundle["camp_path"]),
                "--min-tier",
                req_min_tier,
            ],
        )
        assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
        assert (
            json.loads(out)["error"]["code"] == ErrorCode.ARTIFACT_HASH_MISMATCH.value
        )


def test_verify_promotion_accepts_bound_passing_stability_cert_and_rejects_non_passing(
    tmp_path: Path, capsys: Any
):
    bundle = _build_signed_promotion_bundle(
        tmp_path, capsys, n_confirm_sessions=80, with_lease=True
    )
    camp = bundle["camp"]
    verdict = bundle["verdict"]
    valid_env = build_verdict_stability_envelope(
        camp,
        candidate_bundle_sha256=verdict.candidate_bundle_sha256,
        returned_model_version=verdict.returned_model_version,
        holdout_lease=verdict.holdout_lease,
        perturbation_env_ids=["paraphrase_1", "repeat_pass"],
    )
    passing_cert = PromptStabilityCertificate(
        envelope=valid_env,
        status="PASS",
        alpha=0.05,
        n_items=80,
        reference_mean=1.0,
        d_stability_estimate=0.0,
        d_stability_upper_95_sim=0.03,
        epsilon_stability=0.04,
    )
    ok_verdict = verdict.model_copy(
        update={
            "evidence_tier": EvidenceTier.STABILITY_CERTIFIED,
            "stability_certificate": passing_cert.model_dump(mode="json"),
        }
    )
    ok_path = bundle["out_dir"] / "cert_ok.json"
    ok_path.write_text(ok_verdict.model_dump_json(indent=2), encoding="utf-8")
    rc, out, err = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(ok_path),
            "--patch",
            str(bundle["patch_path"]),
            "--campaign",
            str(bundle["camp_path"]),
            "--min-tier",
            "stability-certified",
        ],
    )
    assert rc == 0, err
    assert json.loads(out)["verified"] is True

    # Bound but non-passing cert (underpowered U95 >= epsilon, no genuine drop) -> TIER_BELOW_MINIMUM (exit 2)
    underpowered_cert = passing_cert.model_copy(
        update={"status": "FAIL", "d_stability_upper_95_sim": 0.05}
    )
    under_verdict = verdict.model_copy(
        update={
            "evidence_tier": EvidenceTier.CONFIRMATION_VALIDATED,
            "stability_certificate": underpowered_cert.model_dump(mode="json"),
        }
    )
    under_path = bundle["out_dir"] / "cert_under.json"
    under_path.write_text(under_verdict.model_dump_json(indent=2), encoding="utf-8")
    rc_u, out_u, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(under_path),
            "--patch",
            str(bundle["patch_path"]),
            "--campaign",
            str(bundle["camp_path"]),
            "--min-tier",
            "stability-certified",
        ],
    )
    assert rc_u == int(ExitCode.GATE_FAIL)
    assert json.loads(out_u)["error"]["code"] == ErrorCode.TIER_BELOW_MINIMUM.value


# ---------------------------------------------------------------------------
# 5. confirm fails closed on missing/corrupt/overlapping --screen BEFORE lease acquisition
# ---------------------------------------------------------------------------


def test_confirm_screen_failures_abort_before_holdout_lease_acquisition(
    tmp_path: Path, capsys: Any
):
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    ledger_path = bundle["out_dir"] / "holdout_ledger.json"
    assert not ledger_path.exists()

    base_args = [
        "agent",
        "confirm",
        "--campaign",
        str(bundle["camp_path"]),
        "--repo",
        str(bundle["repo"]),
        "--out-dir",
        str(bundle["out_dir"]),
        "--ledger",
        str(ledger_path),
        "--levels-json",
        json.dumps(bundle["verdict"].selected_levels),
        "--mock",
    ]

    # 1. Missing --screen -> SPAN_NOT_FOUND (exit 4), no lease created
    rc, out, _ = _run_cli(
        capsys, [*base_args, "--screen", str(tmp_path / "does_not_exist.jsonl")]
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.SPAN_NOT_FOUND.value
    assert not ledger_path.exists()

    # 2. Corrupt --screen -> INVALID_SCHEMA (exit 2), no lease created
    corrupt_screen = tmp_path / "corrupt_screen.jsonl"
    corrupt_screen.write_text("{not valid json\n", encoding="utf-8")
    rc, out, _ = _run_cli(capsys, [*base_args, "--screen", str(corrupt_screen)])
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value
    assert not ledger_path.exists()

    # 3. Overlapping session_id -> SPLIT_LEAKAGE (exit 3), no lease created
    overlap_screen = tmp_path / "overlap_screen.jsonl"
    first_holdout_line = (
        (bundle["repo"] / "holdout.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    overlap_screen.write_text(first_holdout_line + "\n", encoding="utf-8")
    rc, out, _ = _run_cli(capsys, [*base_args, "--screen", str(overlap_screen)])
    assert rc == int(ExitCode.SPLIT_OR_HOLDOUT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.SPLIT_LEAKAGE.value
    assert not ledger_path.exists()


# ---------------------------------------------------------------------------
# 6. confirm carry-forward SAFETY_REGRESSION & VERTEX_CONFLICT, dirty tree, _run_handler errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vertex_status,safety_regs,expected_code",
    [
        ("SAFETY_REGRESSION", 1, ErrorCode.SAFETY_REGRESSION),
        ("VERTEX_CONFLICT", 0, ErrorCode.VERTEX_CONFLICT),
    ],
)
def test_confirm_carries_forward_safety_regression_and_vertex_conflict(
    tmp_path: Path,
    capsys: Any,
    vertex_status: str,
    safety_regs: int,
    expected_code: ErrorCode,
):
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    summary = RoundSummaryV1(
        campaign_id=bundle["camp"].campaign_id,
        round_id="r_adv",
        spec_sha256=bundle["camp"].spec_sha256(),
        n_sessions=30,
        n_runs=8,
        synthesized_levels=bundle["verdict"].selected_levels,
        vertex_status=vertex_status,  # type: ignore[arg-type]
        vertex_delta=-0.02,
        safety_regressions=safety_regs,
    )
    summary_path = bundle["out_dir"] / "round_summary.json"
    summary_path.write_text(summary.to_bounded_json() + "\n", encoding="utf-8")

    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(bundle["repo"]),
            "--out-dir",
            str(bundle["out_dir"]),
            "--summary",
            str(summary_path),
            "--mock",
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["verdict"]["promotable"] is False
    assert payload["verdict"]["failure_codes"] == [expected_code.value]


def test_confirm_rejects_dirty_tracked_skill_file(tmp_path: Path, capsys: Any):
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    (bundle["repo"] / "SKILL.md").write_text(
        "# uncommitted dirty edit\n", encoding="utf-8"
    )

    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(bundle["repo"]),
            "--out-dir",
            str(bundle["out_dir"]),
            "--levels-json",
            json.dumps(bundle["verdict"].selected_levels),
            "--mock",
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.STALE_BASE_REF.value


def test_run_handler_maps_import_error_permission_error_and_does_not_swallow_attribute_error(
    capsys: Any,
):
    dummy_args = argparse.Namespace()

    # 1. ImportError mentioning litellm -> PROVIDER_ERROR (exit 6) + [cloud] install hint
    with pytest.raises(SystemExit) as exc_imp:
        _run_handler(
            lambda _a: (_ for _ in ()).throw(ImportError("No module named 'litellm'")),
            dummy_args,
        )
    assert exc_imp.value.code == int(ExitCode.PROVIDER_OR_CACHE_ERROR)
    imp_err = json.loads(capsys.readouterr().out)["error"]
    assert imp_err["code"] == ErrorCode.PROVIDER_ERROR.value
    assert "pip install 'prompt-prism[cloud]'" in imp_err["message"]

    # 2. PermissionError -> PROVIDER_ERROR (exit 6) with errno in details
    with pytest.raises(SystemExit) as exc_perm:
        _run_handler(
            lambda _a: (_ for _ in ()).throw(
                PermissionError(errno.EACCES, "Permission denied", "/restricted/file")
            ),
            dummy_args,
        )
    assert exc_perm.value.code == int(ExitCode.PROVIDER_OR_CACHE_ERROR)
    perm_err = json.loads(capsys.readouterr().out)["error"]
    assert perm_err["code"] == ErrorCode.PROVIDER_ERROR.value
    assert perm_err["details"]["errno"] == errno.EACCES

    # 3. FileNotFoundError -> SPAN_NOT_FOUND (exit 4)
    with pytest.raises(SystemExit) as exc_fnf:
        _run_handler(
            lambda _a: (_ for _ in ()).throw(FileNotFoundError("missing.yaml")),
            dummy_args,
        )
    assert exc_fnf.value.code == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert (
        json.loads(capsys.readouterr().out)["error"]["code"]
        == ErrorCode.SPAN_NOT_FOUND.value
    )

    # 4. AttributeError is NOT swallowed as INVALID_SCHEMA
    with pytest.raises(AttributeError):
        _run_handler(
            lambda _a: (_ for _ in ()).throw(AttributeError("internal bug")),
            dummy_args,
        )


# ---------------------------------------------------------------------------
# 7. External symlink rejection in plan, screen, confirm, and export_skills_eval
# ---------------------------------------------------------------------------


def test_external_symlink_rejected_in_plan_screen_confirm_and_export(
    tmp_path: Path, capsys: Any
):
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    outside = tmp_path / "outside_secret.md"
    outside.write_text(bundle["base_files"]["SKILL.md"], encoding="utf-8")

    skill_path = bundle["repo"] / "SKILL.md"
    skill_path.unlink()
    os.symlink(outside, skill_path)

    # plan rejects external symlink
    rc_p, out_p, _ = _run_cli(
        capsys,
        [
            "agent",
            "plan",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(bundle["repo"]),
        ],
    )
    assert rc_p == int(ExitCode.GATE_FAIL)
    assert json.loads(out_p)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    # screen rejects external symlink
    rc_s, out_s, _ = _run_cli(
        capsys,
        [
            "agent",
            "screen",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(bundle["repo"]),
            "--out-dir",
            str(bundle["out_dir"]),
            "--mock",
        ],
    )
    assert rc_s == int(ExitCode.GATE_FAIL)
    assert json.loads(out_s)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    # confirm rejects external symlink BEFORE acquiring a holdout lease
    ledger_path = bundle["out_dir"] / "symlink_ledger.json"
    rc_c, out_c, _ = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(bundle["repo"]),
            "--out-dir",
            str(bundle["out_dir"]),
            "--ledger",
            str(ledger_path),
            "--levels-json",
            json.dumps(bundle["verdict"].selected_levels),
            "--mock",
        ],
    )
    assert rc_c == int(ExitCode.GATE_FAIL)
    assert json.loads(out_c)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value
    assert not ledger_path.exists()

    # export_skills_eval rejects external symlink in source repo
    cp = CheckpointRecordV1(
        checkpoint_id="cp_1",
        session_id="s_1",
        messages=[{"role": "user", "content": "Inspect orders"}],
    )
    with pytest.raises(AgentHarnessError) as exc_exp:
        export_skills_eval(
            bundle["repo"], bundle["patch_text"], [cp], tmp_path / "exp_symlink"
        )
    assert exc_exp.value.code == ErrorCode.IMPORT_ERROR
    assert "symlink" in exc_exp.value.message.lower()


@pytest.mark.parametrize(
    "bad_patch",
    [
        # 1. Symlink mode 120000
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "old mode 100644\n"
            "new mode 120000\n"
            "index 1111111..2222222 120000\n"
            "--- a/SKILL.md\n"
            "+++ b/SKILL.md\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+/etc/passwd\n"
        ),
        # 2. Rename patch
        (
            "diff --git a/SKILL.md b/PWN.md\n"
            "similarity index 100%\n"
            "rename from SKILL.md\n"
            "rename to PWN.md\n"
        ),
        # 3. Binary patch
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "GIT binary patch\n"
            "literal 4\n"
            "LcmZQzU|<0R00031\n"
        ),
        # 4. New out-of-bundle file
        (
            "diff --git a/.github/workflows/evil.yml b/.github/workflows/evil.yml\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/.github/workflows/evil.yml\n"
            "@@ -0,0 +1 @@\n"
            "+pwn: true\n"
        ),
    ],
)
def test_export_skills_eval_rejects_malicious_symlink_rename_binary_and_extra_patches(
    tmp_path: Path, bad_patch: str
):
    repo, _ = _init_git_repo(tmp_path)
    cp = CheckpointRecordV1(
        checkpoint_id="cp_1",
        session_id="s_1",
        messages=[{"role": "user", "content": "Inspect orders"}],
    )
    out_dir = tmp_path / "exp_bad"
    with pytest.raises(AgentHarnessError) as exc:
        export_skills_eval(repo, bad_patch, [cp], out_dir)
    assert exc.value.code == ErrorCode.IMPORT_ERROR
    assert not (out_dir / "winner").exists()


def test_agent_cli_git_patch_and_integrity_error_branches(tmp_path: Path, capsys: Any):
    """Cover fail-closed guardrails across git helpers, campaign validation, plan, confirm, import, and verify."""
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    repo = bundle["repo"]

    # 1. _git_show_file refuses raw ref (requires 40/64-hex SHA) and unsafe path
    with pytest.raises(AgentHarnessError) as exc_ref:
        _git_show_file(repo, "HEAD", "SKILL.md")
    assert exc_ref.value.code == ErrorCode.STALE_BASE_REF

    with pytest.raises(AgentHarnessError) as exc_path:
        _git_show_file(repo, bundle["base_sha"], "../outside.md")
    assert exc_path.value.code == ErrorCode.STALE_BASE_REF

    with pytest.raises(AgentHarnessError) as exc_missing:
        _git_show_file(repo, bundle["base_sha"], "does_not_exist.md")
    assert exc_missing.value.code == ErrorCode.STALE_BASE_REF

    # 2. _apply_patch_in_temp_dir rejects traversal base_files keys and accepts empty no-op patch
    with pytest.raises(AgentHarnessError) as exc_key:
        _apply_patch_in_temp_dir({"../escape.md": "x"}, b"")
    assert exc_key.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH
    assert _apply_patch_in_temp_dir({"SKILL.md": "abc\n"}, b"   \n") == {
        "SKILL.md": "abc\n"
    }

    # 3. _resolve_client rejects simultaneous --client and --mock
    with pytest.raises(AgentHarnessError) as exc_mx:
        _resolve_client("some.mod:fn", use_mock=True)
    assert exc_mx.value.code == ErrorCode.INVALID_SCHEMA

    # 4. Corrupt YAML & non-mapping campaign.yaml + init --out directory -> INVALID_SCHEMA
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("key: [unclosed\n", encoding="utf-8")
    rc, out, _ = _run_cli(capsys, ["agent", "plan", "--campaign", str(bad_yaml)])
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    rc, out, _ = _run_cli(capsys, ["agent", "plan", "--campaign", str(list_yaml)])
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    existing_dir = tmp_path / "already_a_dir"
    existing_dir.mkdir()
    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--out",
            str(existing_dir),
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    # 5. plan detects overlapping screen/holdout session_id -> SPLIT_LEAKAGE
    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "plan",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(repo),
            "--holdout",
            str(repo / "screen.jsonl"),
        ],
    )
    assert rc == int(ExitCode.SPLIT_OR_HOLDOUT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.SPLIT_LEAKAGE.value

    # 6. confirm fails closed on missing summary+levels, non-dict --levels-json, and dual VERTEX_CONFLICT+SAFETY
    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(repo),
            "--out-dir",
            str(tmp_path / "empty_out"),
            "--mock",
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(repo),
            "--out-dir",
            str(tmp_path / "bad_lvl_out"),
            "--levels-json",
            "[1, 0]",
            "--mock",
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value

    both_summary = RoundSummaryV1(
        campaign_id=bundle["camp"].campaign_id,
        round_id="r_both",
        spec_sha256=bundle["camp"].spec_sha256(),
        n_sessions=30,
        n_runs=8,
        synthesized_levels=bundle["verdict"].selected_levels,
        vertex_status="VERTEX_CONFLICT",
        vertex_delta=-0.2,
        safety_regressions=2,
    )
    both_dir = tmp_path / "both_out"
    both_dir.mkdir()
    both_sum_path = both_dir / "round_summary.json"
    both_sum_path.write_text(both_summary.to_bounded_json() + "\n", encoding="utf-8")
    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "confirm",
            "--campaign",
            str(bundle["camp_path"]),
            "--repo",
            str(repo),
            "--out-dir",
            str(both_dir),
            "--summary",
            str(both_sum_path),
            "--mock",
        ],
    )
    assert rc == int(ExitCode.GATE_FAIL)
    both_codes = json.loads(out)["verdict"]["failure_codes"]
    assert ErrorCode.VERTEX_CONFLICT.value in both_codes
    assert ErrorCode.SAFETY_REGRESSION.value in both_codes

    # 7. verify-promotion checks missing verdict/patch, spec/model/parser/decoding mismatches, non-git repo
    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--verdict",
            str(tmp_path / "missing_verdict.json"),
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.SPAN_NOT_FOUND.value

    rc, out, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(repo),
            "--verdict",
            str(bundle["verdict_path"]),
            "--patch",
            str(tmp_path / "missing.patch"),
        ],
    )
    assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out)["error"]["code"] == ErrorCode.SPAN_NOT_FOUND.value

    for mismatch_field, bad_val in (
        ("spec_sha256", "0" * 64),
        ("model_id", "openai/other-model"),
        ("parser_hash", "1" * 64),
        ("decoding_sha256", "2" * 64),
    ):
        bad_v = bundle["verdict"].model_copy(update={mismatch_field: bad_val})
        bad_vp = bundle["out_dir"] / f"bad_{mismatch_field}.json"
        bad_vp.write_text(bad_v.model_dump_json(indent=2), encoding="utf-8")
        rc, out, _ = _run_cli(
            capsys,
            [
                "agent",
                "verify-promotion",
                "--repo",
                str(repo),
                "--verdict",
                str(bad_vp),
                "--patch",
                str(bundle["patch_path"]),
                "--campaign",
                str(bundle["camp_path"]),
            ],
        )
        assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
        assert (
            json.loads(out)["error"]["code"] == ErrorCode.ARTIFACT_HASH_MISMATCH.value
        )

    # Non-git repo and missing repo -> STALE_BASE_REF
    non_git = tmp_path / "not_a_git_repo"
    non_git.mkdir()
    for bad_repo in (non_git, tmp_path / "missing_repo_dir"):
        rc, out, _ = _run_cli(
            capsys,
            [
                "agent",
                "verify-promotion",
                "--repo",
                str(bad_repo),
                "--verdict",
                str(bundle["verdict_path"]),
                "--patch",
                str(bundle["patch_path"]),
                "--campaign",
                str(bundle["camp_path"]),
            ],
        )
        assert rc == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
        assert json.loads(out)["error"]["code"] == ErrorCode.STALE_BASE_REF.value

    # 8. import requires exactly one of --from-agent-trace / --from-jsonl
    rc, out, _ = _run_cli(
        capsys, ["agent", "import", "--out-dir", str(tmp_path / "imp_none")]
    )
    assert rc == int(ExitCode.GATE_FAIL)
    assert json.loads(out)["error"]["code"] == ErrorCode.INVALID_SCHEMA.value


def test_export_skills_eval_edge_cases_empty_patch_overwrite_and_symlink_dir(
    tmp_path: Path,
):
    repo, _ = _init_git_repo(tmp_path)
    cp = CheckpointRecordV1(
        checkpoint_id="cp_1",
        session_id="s_1",
        messages=[{"role": "user", "content": "Inspect orders"}],
    )

    # 1. Empty patch exports cleanly (baseline == winner) and can overwrite an existing out_dir
    out_dir = tmp_path / "exp_empty"
    res1 = export_skills_eval(repo, "", [cp], out_dir)
    assert (Path(res1["baseline_dir"]) / "SKILL.md").read_text(encoding="utf-8") == (
        Path(res1["winner_dir"]) / "SKILL.md"
    ).read_text(encoding="utf-8")
    res2 = export_skills_eval(repo, "", [cp], out_dir)
    assert res2["case_count"] == 1

    # 2. Validation errors: missing repo, empty checkpoints, missing patch file
    with pytest.raises(AgentHarnessError) as exc_repo:
        export_skills_eval(tmp_path / "no_repo", "", [cp], tmp_path / "e1")
    assert exc_repo.value.code == ErrorCode.IMPORT_ERROR

    with pytest.raises(AgentHarnessError) as exc_cps:
        export_skills_eval(repo, "", [], tmp_path / "e2")
    assert exc_cps.value.code == ErrorCode.IMPORT_ERROR

    with pytest.raises(AgentHarnessError) as exc_pf:
        export_skills_eval(repo, tmp_path / "missing.patch", [cp], tmp_path / "e3")
    assert exc_pf.value.code == ErrorCode.IMPORT_ERROR

    # 3. External symlink directory inside repo_root fails closed
    ext_dir = tmp_path / "external_dir"
    ext_dir.mkdir()
    (ext_dir / "secret.txt").write_text("top-secret", encoding="utf-8")
    os.symlink(ext_dir, repo / "linked_dir")
    with pytest.raises(AgentHarnessError) as exc_dir:
        export_skills_eval(repo, "", [cp], tmp_path / "e4")
    assert exc_dir.value.code == ErrorCode.IMPORT_ERROR
    assert "external symlink directory" in exc_dir.value.message.lower()


# ---------------------------------------------------------------------------
# 10. WP-4: Post-apply surface schema validation, lease binding & ledger lineage
# ---------------------------------------------------------------------------


def _commit_custom_repo(repo: Path, files: Dict[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "commit.gpgsign", "false"], check=True
    )
    subprocess.run(["git", "-C", str(repo), "add", *sorted(files.keys())], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--no-verify", "-m", "baseline"],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _make_forged_verdict(
    camp: CampaignSpecV1,
    base_sha: str,
    base_files: Dict[str, str],
    mod_files: Dict[str, str],
    patch_bytes: bytes,
    *,
    lease: HoldoutLease | None = None,
) -> VerdictV1:
    cand_sha = canonical_bundle_sha256(mod_files)
    if lease is None:
        lease = HoldoutLease(
            lease_id="lease_wp4_01",
            holdout_partition_sha256="h" * 64,
            candidate_sha256=cand_sha,
            model_id=camp.model_id,
            decoding_sha256=camp.decoding_sha256(),
            slot_index=1,
            max_slots=1,
        )
    return VerdictV1(
        campaign_id=camp.campaign_id,
        spec_sha256=camp.spec_sha256(),
        base_commit_sha=base_sha,
        base_bundle_sha256=canonical_bundle_sha256(base_files),
        candidate_bundle_sha256=cand_sha,
        candidate_patch_sha256=hashlib.sha256(patch_bytes).hexdigest(),
        model_id=camp.model_id,
        returned_model_version="mock-v1",
        decoding_sha256=camp.decoding_sha256(),
        parser_hash=camp.scoring.policy_sha256(),
        evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        safety_passed=True,
        safety_regressions=0,
        promotable=True,
        failure_codes=[],
        holdout_lease=lease,
        selected_levels={},
        quality_delta=0.10,
        quality_ci95=(0.02, 0.18),
        noninferiority_p_value=0.001,
        noninferiority_lower_bound=0.01,
        noninferiority_passed=True,
        n_confirm_sessions=30,
        slices_evaluated=["default"],
        metadata={"artifact_paths": list(camp.artifact_paths)},
    )


def test_verify_promotion_rejects_malformed_and_xxe_patched_xml(tmp_path: Path):
    from prompt_prism.agent._audit_verify import verify_promotion_artifacts
    from prompt_prism.agent.models import SurfaceType

    xml_rel = "Topic.genAiPlugin-meta.xml"
    base_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<GenAiPlugin xmlns="http://soap.sforce.com/2006/04/metadata">\n'
        "    <developerName>Billing</developerName>\n"
        "    <description>Handle billing questions.</description>\n"
        "</GenAiPlugin>\n"
    )
    repo = tmp_path / "xml_repo"
    base_sha = _commit_custom_repo(repo, {xml_rel: base_xml})
    camp = CampaignSpecV1(
        campaign_id="af_xml_verify",
        artifact_paths=[xml_rel],
        surface_type=SurfaceType.AGENTFORCE_XML,
        equivalence_margin=0.10,
    )

    # 1. XXE DOCTYPE injection with recomputed SHAs -> INVALID_SCHEMA
    xxe_xml = base_xml.replace(
        "<GenAiPlugin",
        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>\n<GenAiPlugin',
    )
    xxe_patch = emit_unified_diff(repo, {xml_rel: xxe_xml})
    xxe_verdict = _make_forged_verdict(
        camp, base_sha, {xml_rel: base_xml}, {xml_rel: xxe_xml}, xxe_patch.encode("utf-8")
    )
    with pytest.raises(AgentHarnessError) as exc_xxe:
        verify_promotion_artifacts(repo, camp, xxe_verdict, xxe_patch, base_ref="HEAD")
    assert exc_xxe.value.code == ErrorCode.INVALID_SCHEMA

    # 2. Malformed XML with recomputed SHAs -> INVALID_SCHEMA
    broken_xml = base_xml.replace("</GenAiPlugin>", "<unclosed>")
    broken_patch = emit_unified_diff(repo, {xml_rel: broken_xml})
    broken_verdict = _make_forged_verdict(
        camp,
        base_sha,
        {xml_rel: base_xml},
        {xml_rel: broken_xml},
        broken_patch.encode("utf-8"),
    )
    with pytest.raises(AgentHarnessError) as exc_mal:
        verify_promotion_artifacts(
            repo, camp, broken_verdict, broken_patch, base_ref="HEAD"
        )
    assert exc_mal.value.code == ErrorCode.INVALID_SCHEMA


def test_verify_promotion_rejects_mcp_schema_mutation_and_corrupt_adapter_json(
    tmp_path: Path,
):
    from prompt_prism.agent._audit_verify import verify_promotion_artifacts
    from prompt_prism.agent.models import SurfaceType

    # 1. MCP tool schema mutation (non-description parameter altered) -> SCHEMA_INVARIANCE_VIOLATION
    base_tools = json.dumps(
        {
            "tools": [
                {
                    "name": "run_query",
                    "description": "Run a read-only SQL query.",
                    "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}},
                }
            ]
        },
        indent=2,
    ) + "\n"
    mutated_tools = json.dumps(
        {
            "tools": [
                {
                    "name": "run_query",
                    "description": "Run a read-only SQL query.",
                    "parameters": {
                        "type": "object",
                        "properties": {"sql": {"type": "integer"}},
                    },
                }
            ]
        },
        indent=2,
    ) + "\n"
    mcp_repo = tmp_path / "mcp_repo"
    mcp_sha = _commit_custom_repo(mcp_repo, {"tools.json": base_tools})
    mcp_camp = CampaignSpecV1(
        campaign_id="mcp_schema_verify",
        artifact_paths=["tools.json"],
        surface_type=SurfaceType.MCP_TOOLS,
        equivalence_margin=0.10,
    )
    mcp_patch = emit_unified_diff(mcp_repo, {"tools.json": mutated_tools})
    mcp_verdict = _make_forged_verdict(
        mcp_camp,
        mcp_sha,
        {"tools.json": base_tools},
        {"tools.json": mutated_tools},
        mcp_patch.encode("utf-8"),
    )
    with pytest.raises(AgentHarnessError) as exc_mcp:
        verify_promotion_artifacts(
            mcp_repo, mcp_camp, mcp_verdict, mcp_patch, base_ref="HEAD"
        )
    assert exc_mcp.value.code == ErrorCode.SCHEMA_INVARIANCE_VIOLATION

    # 2. ADK memory JSON corrupted structure -> INVALID_SCHEMA
    base_adk = json.dumps({"memories": [{"id": "m1", "content": "Rule 1"}]}, indent=2) + "\n"
    bad_adk = json.dumps({"memories": "not-a-list"}, indent=2) + "\n"
    adk_repo = tmp_path / "adk_repo"
    adk_sha = _commit_custom_repo(adk_repo, {"mem.json": base_adk})
    adk_camp = CampaignSpecV1(
        campaign_id="adk_schema_verify",
        artifact_paths=["mem.json"],
        surface_type=SurfaceType.ADK_MEMORY_JSON,
        equivalence_margin=0.10,
    )
    adk_patch = emit_unified_diff(adk_repo, {"mem.json": bad_adk})
    adk_verdict = _make_forged_verdict(
        adk_camp,
        adk_sha,
        {"mem.json": base_adk},
        {"mem.json": bad_adk},
        adk_patch.encode("utf-8"),
    )
    with pytest.raises(AgentHarnessError) as exc_adk:
        verify_promotion_artifacts(
            adk_repo, adk_camp, adk_verdict, adk_patch, base_ref="HEAD"
        )
    assert exc_adk.value.code == ErrorCode.INVALID_SCHEMA

    # 3. LangMem store JSON corrupted structure -> INVALID_SCHEMA
    base_lm = (
        json.dumps(
            {"items": [{"namespace": ["ns"], "key": "k1", "value": {"content": "Rule"}}]},
            indent=2,
        )
        + "\n"
    )
    bad_lm = json.dumps({"items": [{"namespace": ["ns"], "key": ""}]}, indent=2) + "\n"
    lm_repo = tmp_path / "lm_repo"
    lm_sha = _commit_custom_repo(lm_repo, {"store.json": base_lm})
    lm_camp = CampaignSpecV1(
        campaign_id="lm_schema_verify",
        artifact_paths=["store.json"],
        surface_type=SurfaceType.LANGMEM_STORE_JSON,
        equivalence_margin=0.10,
    )
    lm_patch = emit_unified_diff(lm_repo, {"store.json": bad_lm})
    lm_verdict = _make_forged_verdict(
        lm_camp,
        lm_sha,
        {"store.json": base_lm},
        {"store.json": bad_lm},
        lm_patch.encode("utf-8"),
    )
    with pytest.raises(AgentHarnessError) as exc_lm:
        verify_promotion_artifacts(
            lm_repo, lm_camp, lm_verdict, lm_patch, base_ref="HEAD"
        )
    assert exc_lm.value.code == ErrorCode.INVALID_SCHEMA


@pytest.mark.parametrize(
    "tamper_field,tamper_val",
    [
        ("candidate_sha256", "f" * 64),
        ("model_id", "openai/gpt-4o-mini"),
        ("decoding_sha256", "e" * 64),
    ],
)
def test_verify_promotion_rejects_mismatched_holdout_lease_bindings(
    tmp_path: Path, capsys: Any, tamper_field: str, tamper_val: str
):
    from prompt_prism.agent._audit_verify import verify_promotion_artifacts

    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    orig_lease = bundle["verdict"].holdout_lease
    assert orig_lease is not None
    bad_lease = orig_lease.model_copy(update={tamper_field: tamper_val})
    bad_verdict = bundle["verdict"].model_copy(update={"holdout_lease": bad_lease})
    with pytest.raises(AgentHarnessError) as exc_info:
        verify_promotion_artifacts(
            bundle["repo"],
            bundle["camp"],
            bad_verdict,
            bundle["patch_path"],
            base_ref="HEAD",
        )
    assert exc_info.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH


def test_verify_promotion_cli_offline_epoch_and_holdout_ledger_lineage(
    tmp_path: Path, capsys: Any
):
    bundle = _build_signed_promotion_bundle(tmp_path, capsys)
    verdict = bundle["verdict"]
    lease = verdict.holdout_lease
    assert lease is not None

    epoch_ledger_path = bundle["out_dir"] / "epoch_ledger.json"
    epoch_payload = {
        "schema_version": "1.0.0",
        "epochs": [
            {
                "schema_version": "1.0.0",
                "epoch_id": "epoch_0001",
                "epoch_index": 1,
                "created_at": "2026-12-25T00:00:00+00:00",
                "screen_partition_sha256": "s" * 64,
                "holdout_partition_sha256": lease.holdout_partition_sha256,
                "screen_session_ids": ["s1"],
                "holdout_session_ids": ["h1"],
                "effective_alpha": 0.05,
                "alpha_policy": "fresh_only",
                "holdout_reused": False,
                "reuse_slot_index": 0,
                "promoted": True,
                "verdict_sha256": verdict.verdict_sha256(),
            }
        ],
        "seen_session_ids": ["h1", "s1"],
        "active_holdout_checkpoints": [],
        "retired_holdout_checkpoints": [],
        "retired_holdout_session_ids": [],
        "partition_usage": {},
    }
    epoch_ledger_path.write_text(json.dumps(epoch_payload), encoding="utf-8")

    holdout_ledger_path = bundle["out_dir"] / "holdout_ledger.json"
    holdout_ledger_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "leases": [lease.model_dump(mode="json")],
            }
        ),
        encoding="utf-8",
    )

    # 1. Valid epoch + holdout ledgers pass offline CLI verification
    rc_ok, out_ok, err_ok = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(bundle["verdict_path"]),
            "--patch",
            str(bundle["patch_path"]),
            "--campaign",
            str(bundle["camp_path"]),
            "--epoch-ledger",
            str(epoch_ledger_path),
            "--holdout-ledger",
            str(holdout_ledger_path),
        ],
    )
    assert rc_ok == 0, err_ok
    assert json.loads(out_ok)["verified"] is True

    # 2. Tampered epoch ledger (wrong verdict_sha256) fails closed with ARTIFACT_HASH_MISMATCH
    bad_epoch_path = bundle["out_dir"] / "bad_epoch_ledger.json"
    bad_epoch_payload = json.loads(json.dumps(epoch_payload))
    bad_epoch_payload["epochs"][0]["verdict_sha256"] = "0" * 64
    bad_epoch_path.write_text(json.dumps(bad_epoch_payload), encoding="utf-8")
    rc_bad_ep, out_bad_ep, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(bundle["verdict_path"]),
            "--patch",
            str(bundle["patch_path"]),
            "--campaign",
            str(bundle["camp_path"]),
            "--epoch-ledger",
            str(bad_epoch_path),
        ],
    )
    assert rc_bad_ep == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out_bad_ep)["error"]["code"] == ErrorCode.ARTIFACT_HASH_MISMATCH.value

    # 3. Missing lease in holdout ledger fails closed with ARTIFACT_HASH_MISMATCH
    empty_hl_path = bundle["out_dir"] / "empty_holdout_ledger.json"
    empty_hl_path.write_text(
        json.dumps({"schema_version": "1.0.0", "leases": []}), encoding="utf-8"
    )
    rc_bad_hl, out_bad_hl, _ = _run_cli(
        capsys,
        [
            "agent",
            "verify-promotion",
            "--repo",
            str(bundle["repo"]),
            "--base-ref",
            "HEAD",
            "--verdict",
            str(bundle["verdict_path"]),
            "--patch",
            str(bundle["patch_path"]),
            "--campaign",
            str(bundle["camp_path"]),
            "--holdout-ledger",
            str(empty_hl_path),
        ],
    )
    assert rc_bad_hl == int(ExitCode.INTEGRITY_OR_DRIFT_ERROR)
    assert json.loads(out_bad_hl)["error"]["code"] == ErrorCode.ARTIFACT_HASH_MISMATCH.value
