"""Canonical git, unified-patch, campaign-YAML, and promotion verification helpers.

Single source of truth shared by :class:`prompt_prism.agent.audit.AgentAudit`
and the ``prompt-prism agent`` CLI subpackage. Top-level imports stay strictly
free of heavy scientific or LLM provider packages (``pandas``, ``numpy``,
``scipy``, ``matplotlib``, ``statsmodels``, ``litellm``, ``deepeval``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path
from typing import AbstractSet, Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, ValidationError

from .errors import AgentHarnessError, ErrorCode
from .models import (
    CampaignSpecV1,
    EvidenceTier,
    FactorOperation,
    FactorSpec,
    HoldoutLease,
    SurfaceType,
    VerdictV1,
    _validate_rel_path,
    canonical_bundle_sha256,
)
from .patch_utils import (
    run_git,
    validate_git_ref,
    validate_unified_patch,
    verify_patch_with_git_apply,
    verify_workspace_tree_post_apply,
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")


class AgentVerifyResult(BaseModel):
    """Typed offline zero-LLM promotion verification result."""

    model_config = ConfigDict(extra="forbid")

    verified: bool
    verdict_id: str
    campaign_id: str
    base_ref: str
    base_commit_sha: str
    evidence_tier: EvidenceTier
    min_tier: EvidenceTier
    candidate_bundle_sha256: str
    candidate_patch_sha256: str
    llm_calls: int = 0


def load_campaign_yaml(path: Path) -> CampaignSpecV1:
    """Load and validate a :class:`CampaignSpecV1` from YAML or JSON."""
    import yaml

    camp_path = Path(path)
    if not camp_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Campaign file not found: {camp_path}",
            {"campaign_path": str(camp_path)},
        )
    raw_text = camp_path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Failed to parse campaign YAML '{camp_path}': {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Campaign file '{camp_path}' must decode to a mapping.",
        )
    try:
        return CampaignSpecV1.model_validate(data)
    except (ValidationError, ValueError) as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Invalid campaign YAML '{camp_path}': {exc}",
        ) from exc


def _git_run(repo_root: Path, git_args: Sequence[str]) -> tuple[int, str, str]:
    proc = run_git(repo_root, git_args)
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", errors="replace"),
        proc.stderr.decode("utf-8", errors="replace"),
    )


def _resolve_git_context(repo_root: Path, base_ref: str) -> tuple[Path, str, str]:
    """Return ``(git_toplevel, rel_prefix, base_commit_sha)`` for ``repo_root`` at ``base_ref``."""
    safe_ref = validate_git_ref(base_ref)
    if not repo_root.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Repository directory not found: '{repo_root}'.",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    rc_top, out_top, err_top = _git_run(repo_root, ["rev-parse", "--show-toplevel"])
    if rc_top != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"'{repo_root}' is not inside a git repository: {err_top.strip()}",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    git_top = Path(out_top.strip()).resolve()
    try:
        rel_sub = repo_root.resolve().relative_to(git_top).as_posix()
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Cannot compute repo prefix relative to git root '{git_top}': {exc}",
        ) from exc
    prefix = "" if rel_sub in ("", ".") else f"{rel_sub}/"

    rc_sha, out_sha, err_sha = _git_run(
        git_top,
        ["rev-parse", "--verify", "--end-of-options", f"{safe_ref}^{{commit}}"],
    )
    resolved_sha = out_sha.strip()
    if rc_sha != 0 or not _COMMIT_SHA_RE.fullmatch(resolved_sha):
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Cannot resolve git base ref '{base_ref}': {err_sha.strip()}",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    return git_top, prefix, resolved_sha


def _git_show_file(git_top: Path, base_commit_sha: str, git_rel_path: str) -> str:
    safe_sha = validate_git_ref(base_commit_sha)
    if not _COMMIT_SHA_RE.fullmatch(safe_sha):
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Expected resolved 40/64-hex commit SHA for git show, got {base_commit_sha!r}.",
            {"base_commit_sha": base_commit_sha, "path": git_rel_path},
        )
    try:
        norm_rel = _validate_rel_path(git_rel_path)
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Invalid repository path for git show: {git_rel_path!r}: {exc}",
            {"base_commit_sha": safe_sha, "path": git_rel_path},
        ) from exc
    spec = f"{safe_sha}:{norm_rel}"
    rc, out, err = _git_run(git_top, ["show", "--end-of-options", spec])
    if rc != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Failed to read '{spec}' via git show: {err.strip()}",
            {"base_commit_sha": safe_sha, "path": norm_rel},
        )
    return out


def _apply_patch_in_temp_dir(
    base_files: Mapping[str, str],
    patch_bytes: bytes,
    *,
    allowed_patch_paths: AbstractSet[str] | None = None,
) -> dict[str, str]:
    """Verify and apply ``candidate.patch`` cleanly in an isolated temp directory."""
    key_map: dict[str, str] = {}
    norm_base: dict[str, str] = {}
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
        tempfile.TemporaryDirectory(prefix="prism_audit_ws_") as ws_tmp,
        tempfile.TemporaryDirectory(prefix="prism_audit_patch_") as patch_tmp,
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


def _read_patch_bytes(patch: str | Path) -> bytes:
    if isinstance(patch, Path):
        if not patch.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Candidate patch file not found: {patch}",
                {"patch_path": str(patch)},
            )
        return patch.read_bytes()
    return patch.encode("utf-8")


def _infer_factor_level_in_text(factor: FactorSpec, text: str) -> int:
    if factor.operation == FactorOperation.ADD:
        anchor = factor.anchor_text or ""
        joined = (
            f"{factor.verbatim_text}{anchor}"
            if factor.anchor_position == "before"
            else f"{anchor}{factor.verbatim_text}"
        )
        if anchor and anchor in text:
            return 1 if joined in text else 0
        return 1 if factor.verbatim_text in text else 0
    if factor.operation == FactorOperation.REPLACE:
        has_new = factor.verbatim_text in text
        has_old = factor.absent_text in text
        if has_new and not has_old:
            return 1
        if has_old and not has_new:
            return 0
        if has_new and has_old:
            if factor.absent_text in factor.verbatim_text:
                return 1
            if factor.verbatim_text in factor.absent_text:
                return 0
            return 0
        return 0
    if factor.absent_text and factor.verbatim_text in factor.absent_text:
        if factor.absent_text in text:
            return 0
    return 1 if factor.verbatim_text in text else 0


def _infer_levels_from_patched_files(
    campaign: CampaignSpecV1,
    patched_files: Mapping[str, str],
) -> dict[str, int]:
    levels: dict[str, int] = {}
    parsed_json_cache: dict[str, list[dict[str, Any]]] = {}
    adapter_groups: dict[tuple[str, SurfaceType], list[FactorSpec]] = {}
    core_factors: list[FactorSpec] = []
    for factor in campaign.factors:
        if factor.surface_type in (
            SurfaceType.SKILL_MD,
            SurfaceType.INSTRUCTIONS_MD,
            SurfaceType.MCP_TOOLS,
        ):
            core_factors.append(factor)
        else:
            adapter_groups.setdefault(
                (factor.file_path, factor.surface_type), []
            ).append(factor)

    if adapter_groups:
        from .adapters.base import resolve_surface_adapter

        for (rel_path, st), group_factors in adapter_groups.items():
            adapter = resolve_surface_adapter(st)
            content = patched_files.get(rel_path, "")
            if adapter is not None:
                inferred_map = adapter.infer_levels(group_factors, content)
                for gf in group_factors:
                    levels[gf.factor_id] = int(inferred_map[gf.factor_id])
            else:
                for gf in group_factors:
                    levels[gf.factor_id] = _infer_factor_level_in_text(gf, content)

    for factor in core_factors:
        content = patched_files.get(factor.file_path, "")
        if (
            factor.surface_type == SurfaceType.MCP_TOOLS
            and factor.file_path.lower().endswith(".json")
        ):
            if factor.file_path not in parsed_json_cache:
                try:
                    raw = json.loads(content)
                    if isinstance(raw, list):
                        parsed_json_cache[factor.file_path] = [
                            x for x in raw if isinstance(x, dict)
                        ]
                    elif isinstance(raw, dict) and isinstance(raw.get("tools"), list):
                        parsed_json_cache[factor.file_path] = [
                            x for x in raw["tools"] if isinstance(x, dict)
                        ]
                    else:
                        parsed_json_cache[factor.file_path] = []
                except json.JSONDecodeError:
                    parsed_json_cache[factor.file_path] = []
            inferred = 0
            for entry in parsed_json_cache[factor.file_path]:
                target = (
                    entry["function"]
                    if isinstance(entry.get("function"), dict)
                    else entry
                )
                t_name = target.get("name")
                t_desc = target.get("description")
                if (
                    factor.tool_name is None or t_name == factor.tool_name
                ) and isinstance(t_desc, str):
                    if _infer_factor_level_in_text(factor, t_desc) == 1:
                        inferred = 1
                        break
            levels[factor.factor_id] = inferred
        else:
            levels[factor.factor_id] = _infer_factor_level_in_text(factor, content)
    return levels


def _resolve_artifact_surface(campaign: CampaignSpecV1, rel: str) -> SurfaceType:
    factor_surfaces = {f.surface_type for f in campaign.factors if f.file_path == rel}
    if len(factor_surfaces) > 1:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Mixed surface_type values {sorted(s.value for s in factor_surfaces)} "
            f"targeting the same file {rel!r} are forbidden.",
            {"file_path": rel, "surface_types": sorted(s.value for s in factor_surfaces)},
        )
    if len(factor_surfaces) == 1:
        return next(iter(factor_surfaces))
    lower = rel.lower()
    if lower.endswith(".xml"):
        return SurfaceType.AGENTFORCE_XML
    if lower.endswith(".json"):
        if campaign.surface_type in (
            SurfaceType.MCP_TOOLS,
            SurfaceType.ADK_MEMORY_JSON,
            SurfaceType.LANGMEM_STORE_JSON,
        ):
            return campaign.surface_type
        return SurfaceType.MCP_TOOLS
    return campaign.surface_type


def _validate_patched_surfaces(
    campaign: CampaignSpecV1,
    base_files: Mapping[str, str],
    patched_files: Mapping[str, str],
) -> None:
    """Validate post-apply structural schema invariants for all patched campaign artifacts."""
    for rel in campaign.artifact_paths:
        st = _resolve_artifact_surface(campaign, rel)
        mod_text = patched_files[rel]
        if st == SurfaceType.AGENTFORCE_XML or rel.lower().endswith(".xml"):
            from .adapters.agentforce import validate_agentforce_xml

            validate_agentforce_xml(mod_text, file_path=rel)
        elif st == SurfaceType.MCP_TOOLS and rel.lower().endswith(".json"):
            from .workspace import _tool_list, _tool_skeleton

            try:
                base_doc = json.loads(base_files[rel])
                mod_doc = json.loads(mod_text)
            except json.JSONDecodeError as exc:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"Patched MCP tools JSON {rel!r} is not valid JSON: {exc}",
                    {"file_path": rel},
                ) from exc
            base_tools = _tool_list(base_doc)
            mod_tools = _tool_list(mod_doc)
            if _tool_skeleton(base_tools) != _tool_skeleton(mod_tools):
                raise AgentHarnessError.from_code(
                    ErrorCode.SCHEMA_INVARIANCE_VIOLATION,
                    f"Patched MCP tools file {rel!r} mutated non-description tool schema.",
                    {"file_path": rel},
                )
        elif st == SurfaceType.ADK_MEMORY_JSON:
            from .adapters.adk import _parse_adk_memory_doc

            _parse_adk_memory_doc(rel, mod_text)
        elif st == SurfaceType.LANGMEM_STORE_JSON:
            from .adapters.langgraph import _parse_store_items

            _parse_store_items(rel, mod_text)


def _verify_holdout_lease_binding(
    resolved_verdict: VerdictV1,
    campaign: CampaignSpecV1,
    actual_cand_bundle: str,
) -> None:
    """Verify holdout lease candidate digest, model_id, and decoding_sha256 bindings."""
    lease = resolved_verdict.holdout_lease
    if lease is None:
        return
    if lease.candidate_sha256 != actual_cand_bundle:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Verdict holdout_lease.candidate_sha256 does not match patched candidate bundle SHA-256.",
            {
                "expected": actual_cand_bundle,
                "actual": lease.candidate_sha256,
                "lease_id": lease.lease_id,
            },
        )
    if lease.model_id != campaign.model_id:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Verdict holdout_lease.model_id does not match campaign.model_id.",
            {
                "expected": campaign.model_id,
                "actual": lease.model_id,
                "lease_id": lease.lease_id,
            },
        )
    expected_dec = campaign.decoding_sha256()
    if lease.decoding_sha256 != expected_dec:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Verdict holdout_lease.decoding_sha256 does not match campaign.decoding_sha256().",
            {
                "expected": expected_dec,
                "actual": lease.decoding_sha256,
                "lease_id": lease.lease_id,
            },
        )


def _verify_ledger_lineage(
    resolved_verdict: VerdictV1,
    campaign: CampaignSpecV1,
    actual_cand_bundle: str,
    *,
    epoch_ledger_path: Path | str | None = None,
    holdout_ledger_path: Path | str | None = None,
) -> None:
    """Offline zero-LLM lineage verification against optional epoch and/or holdout ledgers."""
    if epoch_ledger_path is not None:
        e_path = Path(epoch_ledger_path)
        if not e_path.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Epoch ledger file not found: {e_path}",
                {"epoch_ledger_path": str(e_path)},
            )
        from .epochs import EpochHoldoutManager

        epochs = EpochHoldoutManager(e_path).load_epochs()
        expected_v_sha = resolved_verdict.verdict_sha256()
        matched_rec = next(
            (rec for rec in epochs if rec.verdict_sha256 == expected_v_sha), None
        )
        if matched_rec is None:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Verdict SHA-256 {expected_v_sha[:12]} not found in epoch ledger {e_path}.",
                {"verdict_sha256": expected_v_sha, "epoch_ledger_path": str(e_path)},
            )
        if matched_rec.promoted is False:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Epoch ledger {e_path} recorded promoted=False for epoch {matched_rec.epoch_id!r}.",
                {"epoch_id": matched_rec.epoch_id, "epoch_ledger_path": str(e_path)},
            )
        if (
            resolved_verdict.holdout_lease is not None
            and matched_rec.holdout_partition_sha256
            != resolved_verdict.holdout_lease.holdout_partition_sha256
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Epoch ledger {e_path} holdout_partition_sha256 does not match verdict.holdout_lease.",
                {
                    "epoch_id": matched_rec.epoch_id,
                    "expected": matched_rec.holdout_partition_sha256,
                    "actual": resolved_verdict.holdout_lease.holdout_partition_sha256,
                },
            )

    if holdout_ledger_path is not None:
        h_path = Path(holdout_ledger_path)
        if not h_path.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Holdout ledger file not found: {h_path}",
                {"holdout_ledger_path": str(h_path)},
            )
        lease = resolved_verdict.holdout_lease
        if lease is None:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Holdout ledger {h_path} was supplied, but verdict contains no holdout_lease.",
                {"holdout_ledger_path": str(h_path)},
            )
        try:
            raw = json.loads(h_path.read_text(encoding="utf-8"))
            items = raw.get("leases", []) if isinstance(raw, dict) else None
            if not isinstance(items, list):
                raise ValueError("Holdout ledger JSON must contain a 'leases' list.")
            leases = [HoldoutLease.model_validate(item) for item in items]
        except Exception as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Corrupt holdout ledger {h_path}: {exc}",
                {"holdout_ledger_path": str(h_path)},
            ) from exc
        expected_key = lease.lease_key()
        matched_lease = next(
            (
                item
                for item in leases
                if item.lease_id == lease.lease_id
                and item.lease_key() == expected_key
                and item.candidate_sha256 == actual_cand_bundle
                and item.holdout_partition_sha256 == lease.holdout_partition_sha256
                and item.model_id == campaign.model_id
                and item.decoding_sha256 == campaign.decoding_sha256()
            ),
            None,
        )
        if matched_lease is None:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                f"Verdict holdout_lease {lease.lease_id!r} not found or mismatched in holdout ledger {h_path}.",
                {"lease_id": lease.lease_id, "holdout_ledger_path": str(h_path)},
            )


def verify_promotion_artifacts(
    repo_root: Path,
    campaign: CampaignSpecV1,
    verdict: VerdictV1 | Path | str,
    patch: str | Path,
    *,
    base_ref: str = "HEAD",
    min_tier: EvidenceTier | str = EvidenceTier.CONFIRMATION_VALIDATED,
    epoch_ledger_path: Path | str | None = None,
    holdout_ledger_path: Path | str | None = None,
) -> AgentVerifyResult:
    """Offline zero-LLM verification of patch integrity, locklist, bundle SHAs, and stability cert."""
    from ..core.models import PromptStabilityCertificate
    from .stats import build_verdict_stability_envelope
    from .workspace import validate_locklist

    eff_min_tier = (
        min_tier if isinstance(min_tier, EvidenceTier) else EvidenceTier(str(min_tier))
    )

    if isinstance(verdict, VerdictV1):
        resolved_verdict = verdict
    else:
        v_path = Path(verdict)
        if not v_path.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Verdict file not found: {v_path}",
                {"verdict_path": str(v_path)},
            )
        resolved_verdict = VerdictV1.model_validate_json(
            v_path.read_text(encoding="utf-8")
        )

    patch_bytes = _read_patch_bytes(patch)
    actual_patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    if actual_patch_sha != resolved_verdict.candidate_patch_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "candidate.patch SHA-256 does not match verdict.candidate_patch_sha256.",
            {
                "expected": resolved_verdict.candidate_patch_sha256,
                "actual": actual_patch_sha,
            },
        )

    if campaign.spec_sha256() != resolved_verdict.spec_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "campaign spec_sha256 does not match verdict.spec_sha256.",
            {
                "expected": resolved_verdict.spec_sha256,
                "actual": campaign.spec_sha256(),
            },
        )
    if campaign.model_id != resolved_verdict.model_id:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "campaign model_id does not match verdict.model_id.",
            {
                "expected": resolved_verdict.model_id,
                "actual": campaign.model_id,
            },
        )
    if campaign.scoring.policy_sha256() != resolved_verdict.parser_hash:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Scoring policy hash does not match verdict.parser_hash.",
        )
    if campaign.decoding_sha256() != resolved_verdict.decoding_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Decoding config hash does not match verdict.decoding_sha256.",
        )

    git_top, prefix, actual_base_sha = _resolve_git_context(repo_root, base_ref)
    if actual_base_sha != resolved_verdict.base_commit_sha:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Base ref '{base_ref}' resolved to {actual_base_sha}, "
            f"expected verdict.base_commit_sha={resolved_verdict.base_commit_sha}.",
            {
                "base_ref": base_ref,
                "expected_base_commit_sha": resolved_verdict.base_commit_sha,
                "actual_base_commit_sha": actual_base_sha,
            },
        )

    artifact_paths = list(
        dict.fromkeys(
            [
                *campaign.artifact_paths,
                *(s.file_path for s in campaign.immutable_spans),
            ]
        )
    )
    base_files: dict[str, str] = {}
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
    if actual_base_bundle != resolved_verdict.base_bundle_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            "Base artifact bundle SHA-256 at base_ref does not match verdict.base_bundle_sha256.",
            {
                "expected": resolved_verdict.base_bundle_sha256,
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
    if actual_cand_bundle != resolved_verdict.candidate_bundle_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Patched candidate bundle SHA-256 does not match verdict.candidate_bundle_sha256.",
            {
                "expected": resolved_verdict.candidate_bundle_sha256,
                "actual": actual_cand_bundle,
            },
        )

    validate_locklist(campaign, base_files, patched_files)
    _validate_patched_surfaces(campaign, base_files, patched_files)
    _verify_holdout_lease_binding(resolved_verdict, campaign, actual_cand_bundle)
    _verify_ledger_lineage(
        resolved_verdict,
        campaign,
        actual_cand_bundle,
        epoch_ledger_path=epoch_ledger_path,
        holdout_ledger_path=holdout_ledger_path,
    )

    if not resolved_verdict.safety_passed or resolved_verdict.safety_regressions > 0:
        raise AgentHarnessError.from_code(
            ErrorCode.SAFETY_REGRESSION,
            f"Promotion blocked: safety_passed={resolved_verdict.safety_passed}, "
            f"safety_regressions={resolved_verdict.safety_regressions}.",
        )

    if resolved_verdict.failure_codes:
        primary_code = resolved_verdict.failure_codes[0]
        raise AgentHarnessError.from_code(
            primary_code,
            f"Promotion blocked by verdict failure_codes: "
            f"{[c.value for c in resolved_verdict.failure_codes]}.",
            {"failure_codes": [c.value for c in resolved_verdict.failure_codes]},
        )

    if (
        resolved_verdict.quality_ci95 is not None
        and math.isfinite(resolved_verdict.quality_ci95[1])
        and resolved_verdict.quality_ci95[1] < 0.0
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.QUALITY_REGRESSION,
            f"Promotion blocked: holdout 95% CI upper bound is strictly negative "
            f"({resolved_verdict.quality_ci95[0]:+.4f}, {resolved_verdict.quality_ci95[1]:+.4f}).",
            {
                "quality_delta": resolved_verdict.quality_delta,
                "quality_ci95": list(resolved_verdict.quality_ci95),
            },
        )

    if resolved_verdict.stability_certificate is not None:
        cert = PromptStabilityCertificate.model_validate(
            resolved_verdict.stability_certificate
        )
        expected_env = build_verdict_stability_envelope(
            campaign,
            candidate_bundle_sha256=actual_cand_bundle,
            returned_model_version=resolved_verdict.returned_model_version,
            holdout_lease=resolved_verdict.holdout_lease,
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
            >= min(
                float(cert.epsilon_stability),
                float(campaign.epsilon_stability),
            )
        ):
            eff_eps = min(
                float(cert.epsilon_stability),
                float(campaign.epsilon_stability),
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
            eff_min_tier == EvidenceTier.STABILITY_CERTIFIED
            or resolved_verdict.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
        ) and not (val_res.valid and cert.is_passing_within_envelope):
            raise AgentHarnessError.from_code(
                ErrorCode.TIER_BELOW_MINIMUM,
                f"Embedded stability certificate is not passing (status={cert.status}).",
                {"mismatch_reasons": list(val_res.mismatch_reasons)},
            )
    elif (
        eff_min_tier == EvidenceTier.STABILITY_CERTIFIED
        or resolved_verdict.evidence_tier == EvidenceTier.STABILITY_CERTIFIED
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.TIER_BELOW_MINIMUM,
            "stability-certified tier requires a passing embedded stability_certificate.",
        )

    if not resolved_verdict.promotable:
        raise AgentHarnessError.from_code(
            ErrorCode.INSUFFICIENT_EVIDENCE,
            "Verdict is marked promotable=False.",
        )

    if not resolved_verdict.meets_min_tier(eff_min_tier):
        raise AgentHarnessError.from_code(
            ErrorCode.TIER_BELOW_MINIMUM,
            f"Achieved evidence tier '{resolved_verdict.evidence_tier.value}' is below "
            f"required minimum '{eff_min_tier.value}'.",
            {
                "achieved": resolved_verdict.evidence_tier.value,
                "required": eff_min_tier.value,
            },
        )

    return AgentVerifyResult(
        verified=True,
        verdict_id=resolved_verdict.verdict_sha256(),
        campaign_id=resolved_verdict.campaign_id,
        base_ref=base_ref,
        base_commit_sha=actual_base_sha,
        evidence_tier=resolved_verdict.evidence_tier,
        min_tier=eff_min_tier,
        candidate_bundle_sha256=actual_cand_bundle,
        candidate_patch_sha256=actual_patch_sha,
        llm_calls=0,
    )


__all__ = [
    "_COMMIT_SHA_RE",
    "AgentVerifyResult",
    "_apply_patch_in_temp_dir",
    "_git_run",
    "_git_show_file",
    "_infer_levels_from_patched_files",
    "_read_patch_bytes",
    "_resolve_git_context",
    "load_campaign_yaml",
    "verify_promotion_artifacts",
]
