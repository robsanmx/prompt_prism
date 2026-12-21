"""CLI handler and parser registration for ``agent verify-promotion``."""

from __future__ import annotations

import argparse
import hashlib
import math
import tempfile
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Sequence, Tuple

from ...core.exit_codes import ExitCode
from .common import (
    _git_run,
    _git_show_file,
    _load_campaign_yaml,
    _log,
    _resolve_git_context,
    _run_handler,
)


def _apply_patch_in_temp_dir(
    base_files: Dict[str, str],
    patch_bytes: bytes,
    *,
    allowed_patch_paths: AbstractSet[str] | None = None,
) -> Dict[str, str]:
    """Verify and apply ``candidate.patch`` cleanly in an isolated temp directory."""
    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.models import _validate_rel_path
    from ...agent.patch_utils import (
        validate_unified_patch,
        verify_patch_with_git_apply,
        verify_workspace_tree_post_apply,
    )

    key_map: Dict[str, str] = {}
    norm_base: Dict[str, str] = {}
    for rel, content in base_files.items():
        try:
            norm_rel = _validate_rel_path(rel)
        except ValueError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Unsafe base artifact path: {rel!r}: {exc}",
                {"path": rel},
            ) from exc
        if any(part in ("", ".", "..") for part in norm_rel.split("/")):
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Non-canonical base artifact path: {rel!r}.",
                {"path": rel},
            )
        key_map[rel] = norm_rel
        norm_base[norm_rel] = content

    expected_ws_files = set(norm_base)
    allowed = (
        set(allowed_patch_paths)
        if allowed_patch_paths is not None
        else set(expected_ws_files)
    )
    validate_unified_patch(patch_bytes, allowed)

    if not patch_bytes.strip():
        return dict(base_files)

    with (
        tempfile.TemporaryDirectory(prefix="prism_verify_ws_") as ws_tmp,
        tempfile.TemporaryDirectory(prefix="prism_verify_patch_") as patch_tmp,
    ):
        tmp_root = Path(ws_tmp).resolve()
        for norm_rel, content in norm_base.items():
            dest = (tmp_root / norm_rel).resolve()
            if not dest.is_relative_to(tmp_root):
                raise AgentHarnessError.from_code(
                    ErrorCode.ARTIFACT_HASH_MISMATCH,
                    f"Base artifact path escapes temp workspace: {norm_rel!r}.",
                    {"path": norm_rel},
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        rc_init, _, err_init = _git_run(tmp_root, ["init", "-q"])
        if rc_init != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"Failed to initialize isolated verification workspace: {err_init.strip()}",
            )

        patch_file = Path(patch_tmp).resolve() / "candidate.patch"
        patch_file.write_bytes(patch_bytes)

        verify_patch_with_git_apply(tmp_root, patch_file, allowed)

        rc_chk, _, err_chk = _git_run(
            tmp_root, ["apply", "--check", "--", str(patch_file)]
        )
        if rc_chk != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"candidate.patch does not apply cleanly to base closure: {err_chk.strip()}",
            )

        rc_app, _, err_app = _git_run(tmp_root, ["apply", "--", str(patch_file)])
        if rc_app != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"candidate.patch failed to apply in isolated workspace: {err_app.strip()}",
            )

        verify_workspace_tree_post_apply(tmp_root, expected_ws_files)

        return {
            rel: (tmp_root / norm_rel).read_text(encoding="utf-8")
            for rel, norm_rel in key_map.items()
        }


def _handle_verify_promotion(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.models import EvidenceTier, VerdictV1, canonical_bundle_sha256
    from ...agent.stats import build_verdict_stability_envelope
    from ...agent.workspace import validate_locklist
    from ...core.models import PromptStabilityCertificate

    repo_root = Path(args.repo).resolve()
    min_tier = EvidenceTier(args.min_tier)

    verdict_path = Path(args.verdict) if args.verdict else (repo_root / "verdict.json")
    if not verdict_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Verdict file not found: {verdict_path}",
            {"verdict_path": str(verdict_path)},
        )
    verdict = VerdictV1.model_validate_json(verdict_path.read_text(encoding="utf-8"))

    patch_path = (
        Path(args.patch) if args.patch else (verdict_path.parent / "candidate.patch")
    )
    if not patch_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Candidate patch file not found: {patch_path}",
            {"patch_path": str(patch_path)},
        )
    patch_bytes = patch_path.read_bytes()
    actual_patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    if actual_patch_sha != verdict.candidate_patch_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "candidate.patch SHA-256 does not match verdict.candidate_patch_sha256.",
            {
                "expected": verdict.candidate_patch_sha256,
                "actual": actual_patch_sha,
            },
        )

    if args.campaign:
        campaign = _load_campaign_yaml(Path(args.campaign))
    else:
        sibling_campaign = verdict_path.parent / "campaign.yaml"
        if not sibling_campaign.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Mandatory campaign.yaml not found at '{sibling_campaign}'; "
                "pass --campaign <path/to/campaign.yaml> so spec_sha256, locklist, "
                "and bundle boundaries can be verified fail-closed.",
                {
                    "expected_sibling_campaign": str(sibling_campaign),
                    "verdict_path": str(verdict_path),
                },
            )
        campaign = _load_campaign_yaml(sibling_campaign)

    if campaign.spec_sha256() != verdict.spec_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "campaign.yaml spec_sha256 does not match verdict.spec_sha256.",
            {
                "expected": verdict.spec_sha256,
                "actual": campaign.spec_sha256(),
            },
        )
    if campaign.model_id != verdict.model_id:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "campaign.yaml model_id does not match verdict.model_id.",
            {
                "expected": verdict.model_id,
                "actual": campaign.model_id,
            },
        )
    if campaign.scoring.policy_sha256() != verdict.parser_hash:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Scoring policy hash does not match verdict.parser_hash.",
        )
    if campaign.decoding_sha256() != verdict.decoding_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Decoding config hash does not match verdict.decoding_sha256.",
        )

    git_top, prefix, actual_base_sha = _resolve_git_context(repo_root, args.base_ref)
    if actual_base_sha != verdict.base_commit_sha:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Base ref '{args.base_ref}' resolved to {actual_base_sha}, "
            f"expected verdict.base_commit_sha={verdict.base_commit_sha}.",
            {
                "base_ref": args.base_ref,
                "expected_base_commit_sha": verdict.base_commit_sha,
                "actual_base_commit_sha": actual_base_sha,
            },
        )

    artifact_paths: List[str] = list(
        dict.fromkeys(
            [
                *campaign.artifact_paths,
                *(s.file_path for s in campaign.immutable_spans),
            ]
        )
    )
    base_files: Dict[str, str] = {}
    for rel in artifact_paths:
        norm_rel = rel.strip().replace("\\", "/")
        base_files[norm_rel] = _git_show_file(
            git_top, actual_base_sha, f"{prefix}{norm_rel}"
        )

    base_bundle_paths = list(campaign.artifact_paths)
    base_bundle_set = set(base_bundle_paths)
    actual_base_bundle = canonical_bundle_sha256(
        {p: base_files[p] for p in base_bundle_paths}
    )
    if actual_base_bundle != verdict.base_bundle_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            "Base artifact bundle SHA-256 at --base-ref does not match verdict.base_bundle_sha256.",
            {
                "expected": verdict.base_bundle_sha256,
                "actual": actual_base_bundle,
            },
        )

    patched_files = _apply_patch_in_temp_dir(
        base_files, patch_bytes, allowed_patch_paths=base_bundle_set
    )
    for rel in base_files:
        if rel not in base_bundle_set and patched_files[rel] != base_files[rel]:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Patch mutated locked-only file outside campaign.artifact_paths: {rel!r}.",
                {"path": rel},
            )

    actual_cand_bundle = canonical_bundle_sha256(
        {p: patched_files[p] for p in base_bundle_paths}
    )
    if actual_cand_bundle != verdict.candidate_bundle_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Patched candidate bundle SHA-256 does not match verdict.candidate_bundle_sha256.",
            {
                "expected": verdict.candidate_bundle_sha256,
                "actual": actual_cand_bundle,
            },
        )

    validate_locklist(campaign, base_files, patched_files)

    if not verdict.safety_passed or verdict.safety_regressions > 0:
        raise AgentHarnessError.from_code(
            ErrorCode.SAFETY_REGRESSION,
            f"Promotion blocked: safety_passed={verdict.safety_passed}, "
            f"safety_regressions={verdict.safety_regressions}.",
        )

    if verdict.failure_codes:
        primary_code = verdict.failure_codes[0]
        raise AgentHarnessError.from_code(
            primary_code,
            f"Promotion blocked by verdict failure_codes: {[c.value for c in verdict.failure_codes]}.",
            {"failure_codes": [c.value for c in verdict.failure_codes]},
        )

    if (
        verdict.quality_ci95 is not None
        and math.isfinite(verdict.quality_ci95[1])
        and verdict.quality_ci95[1] < 0.0
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.QUALITY_REGRESSION,
            f"Promotion blocked: holdout 95% CI upper bound is strictly negative "
            f"({verdict.quality_ci95[0]:+.4f}, {verdict.quality_ci95[1]:+.4f}).",
            {
                "quality_delta": verdict.quality_delta,
                "quality_ci95": list(verdict.quality_ci95),
            },
        )

    if verdict.stability_certificate is not None:
        cert = PromptStabilityCertificate.model_validate(verdict.stability_certificate)
        expected_env = build_verdict_stability_envelope(
            campaign,
            candidate_bundle_sha256=actual_cand_bundle,
            returned_model_version=verdict.returned_model_version,
            holdout_lease=verdict.holdout_lease,
            perturbation_env_ids=cert.envelope.perturbation_env_ids,
        )
        val_res = cert.validate_request(
            expected_env,
            has_confirmation_validation=True,
            max_epsilon=campaign.epsilon_stability,
            strict=False,
            require_prompt_digest=True,
        )
        # Preserve GENUINE_DROP_BLOCKED-first precedence before envelope/digest checks.
        if any(
            r.startswith("genuine_perturbation_drop:") for r in val_res.mismatch_reasons
        ) or (
            cert.d_stability_estimate is not None
            and math.isfinite(float(cert.d_stability_estimate))
            and math.isfinite(float(cert.epsilon_stability))
            and float(cert.d_stability_estimate)
            >= min(float(cert.epsilon_stability), float(campaign.epsilon_stability))
        ):
            eff_eps = min(
                float(cert.epsilon_stability), float(campaign.epsilon_stability)
            )
            raise AgentHarnessError.from_code(
                ErrorCode.GENUINE_DROP_BLOCKED,
                f"Embedded stability certificate shows genuine perturbation drop "
                f"({float(cert.d_stability_estimate or 0.0):.4f} >= {eff_eps:.4f}).",
                {"mismatch_reasons": list(val_res.mismatch_reasons)},
            )
        envelope_or_integrity_reasons = [
            r
            for r in val_res.mismatch_reasons
            if (
                r.endswith("_mismatch")
                or "_mismatch:" in r
                or r.startswith(
                    (
                        "missing_request_envelope",
                        "missing_prompt_sha256",
                        "missing_cells:",
                        "empty_",
                        "drift:",
                        "schema_version_invalid:",
                        "request_schema_version_invalid:",
                        "invalid_",
                        "non_finite_",
                        "epsilon_exceeds_max:",
                    )
                )
            )
        ]
        if envelope_or_integrity_reasons:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "Embedded stability certificate failed envelope/digest verification: "
                + "; ".join(envelope_or_integrity_reasons),
                {"mismatch_reasons": envelope_or_integrity_reasons},
            )
        if (
            min_tier == EvidenceTier.STABILITY_CERTIFIED
            or verdict.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
        ) and not (val_res.valid and cert.is_passing_within_envelope):
            raise AgentHarnessError.from_code(
                ErrorCode.TIER_BELOW_MINIMUM,
                f"Embedded stability certificate is not passing (status={cert.status}).",
                {"mismatch_reasons": list(val_res.mismatch_reasons)},
            )
    elif (
        min_tier == EvidenceTier.STABILITY_CERTIFIED
        or verdict.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.TIER_BELOW_MINIMUM,
            "stability-certified tier requires a passing embedded stability_certificate.",
        )

    if not verdict.promotable:
        raise AgentHarnessError.from_code(
            ErrorCode.INSUFFICIENT_EVIDENCE,
            "Verdict is marked promotable=False.",
        )

    if not verdict.meets_min_tier(min_tier):
        raise AgentHarnessError.from_code(
            ErrorCode.TIER_BELOW_MINIMUM,
            f"Achieved evidence tier '{verdict.evidence_tier.value}' is below "
            f"required minimum '{min_tier.value}'.",
            {
                "achieved": verdict.evidence_tier.value,
                "required": min_tier.value,
            },
        )

    _log(
        f"VERIFIED promotion for '{verdict.campaign_id}' at {args.base_ref} "
        f"({actual_base_sha[:10]}, tier={verdict.evidence_tier.value}, 0 LLM calls)."
    )
    return (
        {
            "ok": True,
            "command": "verify-promotion",
            "verified": True,
            "campaign_id": verdict.campaign_id,
            "base_ref": args.base_ref,
            "base_commit_sha": actual_base_sha,
            "evidence_tier": verdict.evidence_tier.value,
            "min_tier": min_tier.value,
            "verdict_sha256": verdict.verdict_sha256(),
            "candidate_patch_sha256": actual_patch_sha,
            "llm_calls": 0,
        },
        int(ExitCode.OK),
    )


def register_verify_subcommands(
    agent_sub: Any,
    *,
    tier_choices: Sequence[str],
    default_tier: str,
) -> None:
    """Register ``verify-promotion`` on ``agent_sub``."""
    p_verify = agent_sub.add_parser(
        "verify-promotion",
        help="Offline zero-LLM CI gate verifying verdict.json, candidate.patch, and git base closure",
    )
    p_verify.add_argument(
        "--repo", type=str, default=".", help="Target git repository root (default: .)"
    )
    p_verify.add_argument(
        "--base-ref",
        type=str,
        default="HEAD",
        help="Git ref used to verify base artifact closure via git show (default: HEAD)",
    )
    p_verify.add_argument(
        "--verdict",
        type=str,
        default=None,
        help="Path to verdict.json (default: <repo>/verdict.json)",
    )
    p_verify.add_argument(
        "--patch",
        type=str,
        default=None,
        help="Path to candidate.patch (default: sibling of verdict.json)",
    )
    p_verify.add_argument(
        "--campaign",
        "--spec",
        dest="campaign",
        type=str,
        default=None,
        help="Path to campaign.yaml for mandatory spec_sha256, locklist, and envelope checks (default: sibling campaign.yaml)",
    )
    p_verify.add_argument(
        "--min-tier",
        type=str,
        choices=list(tier_choices),
        default=default_tier,
        help="Minimum required evidence tier (default: confirmation-validated)",
    )
    p_verify.set_defaults(_handler=lambda a: _run_handler(_handle_verify_promotion, a))


__all__ = [
    "_apply_patch_in_temp_dir",
    "_handle_verify_promotion",
    "register_verify_subcommands",
]
