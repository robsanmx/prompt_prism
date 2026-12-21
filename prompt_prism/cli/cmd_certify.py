"""CLI subcommands for fail-closed stability certification (`certify`) and gating (`verify-cert`).

Top-level imports are strictly stdlib so ``prompt-prism --version`` and
``prompt-prism verify-cert`` never load ``pandas``, ``numpy``, ``scipy``,
or ``matplotlib``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

from ..core.exit_codes import ExitCode
from .common import (
    DEFAULT_DECODING_CONFIG,
    exit_error,
    load_tabular,
    parse_decoding_json,
    write_text_utf8,
)

if TYPE_CHECKING:
    import pandas as pd

# Matches OperatingEnvelopeSpec.algorithm_version and CERTIFICATION_ALGORITHM_VERSION
DEFAULT_ALGORITHM_VERSION: str = "promptprism_cert_v3.0.0"
DEFAULT_BOOTSTRAP_SEED: int = 20261118


def _default_decoding_help() -> str:
    return json.dumps(DEFAULT_DECODING_CONFIG, separators=(",", ":"))


def register_subcommands(subparsers: Any) -> None:
    """Register ``certify`` and ``verify-cert`` subcommands."""
    decoding_default_str = _default_decoding_help()

    # Command: certify
    cert_parser = subparsers.add_parser(
        "certify",
        help="Issue a fail-closed OperatingEnvelopeSpec stability certificate from paired perturbation results",
    )
    cert_parser.add_argument(
        "--data",
        "-d",
        type=str,
        required=True,
        help="Path to paired confirmation/perturbation CSV or JSONL",
    )
    cert_parser.add_argument(
        "--target",
        "-t",
        type=str,
        required=True,
        help="Score column name (higher is better by default; pass --minimize for lower-is-better metrics)",
    )
    cert_parser.add_argument(
        "--task-id", type=str, required=True, help="Pinned task identifier"
    )
    cert_parser.add_argument(
        "--model-id", type=str, required=True, help="Pinned model identifier"
    )
    cert_parser.add_argument(
        "--model-version",
        type=str,
        required=True,
        help="Pinned provider version or local weight commit hash",
    )
    cert_parser.add_argument(
        "--dataset-hash",
        type=str,
        required=True,
        help="SHA-256 hash of the confirmation item partition",
    )
    cert_parser.add_argument(
        "--parser-hash",
        type=str,
        required=True,
        help="SHA-256 hash of the deterministic metric/parser",
    )
    cert_parser.add_argument(
        "--prompt-sha256",
        type=str,
        default=None,
        help="Optional SHA-256 digest of the prompt template/content bound into the operating envelope",
    )
    cert_parser.add_argument(
        "--minimize",
        action="store_true",
        help="Minimize target metric instead of maximizing (sets maximize=False on the envelope)",
    )
    cert_parser.add_argument(
        "--env-col",
        type=str,
        default="env_id",
        help="Environment column name (default: env_id)",
    )
    cert_parser.add_argument(
        "--ref-env",
        type=str,
        default="ref",
        help="Clean reference environment label (default: ref)",
    )
    cert_parser.add_argument(
        "--envs",
        nargs="+",
        help="Expected perturbation environment IDs (defaults to all non-ref env_ids present in data)",
    )
    cert_parser.add_argument(
        "--sample-col",
        type=str,
        default="sample_id",
        help="Item identifier column (default: sample_id)",
    )
    cert_parser.add_argument(
        "--group-col",
        type=str,
        default="group_id",
        help="Optional cluster/group column for paired group bootstrap (default: group_id if present)",
    )
    cert_parser.add_argument(
        "--version-col",
        type=str,
        default=None,
        help="Optional column of observed provider model versions to audit for drift (auto-checked if 'returned_model_version' column is present)",
    )
    cert_parser.add_argument(
        "--algorithm-version",
        type=str,
        default=DEFAULT_ALGORITHM_VERSION,
        help=f"Pinned certification algorithm version string (default: {DEFAULT_ALGORITHM_VERSION})",
    )
    cert_parser.add_argument(
        "--decoding-json",
        type=str,
        default=None,
        help=f"Optional JSON object of decoding settings (fail-closed default: {decoding_default_str})",
    )
    cert_parser.add_argument(
        "--epsilon",
        type=float,
        default=0.02,
        help="Maximum allowable simultaneous drop margin epsilon_stability (default: 0.02)",
    )
    cert_parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="One-sided confidence level alpha in (0, 0.5) (default: 0.05)",
    )
    cert_parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="Paired bootstrap replicates >= 100 (default: 1000)",
    )
    cert_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Bootstrap RNG seed (default: {DEFAULT_BOOTSTRAP_SEED})",
    )
    cert_parser.add_argument(
        "--bounded-unit-interval",
        action="store_true",
        help="Declare target scores are bounded in [0, 1] for exact deterministic Bonferroni-Gaffke bounds (default: False, fail-closed)",
    )
    cert_parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="Save machine-readable stability certificate JSON to filepath",
    )
    cert_parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with code 2 (GATE_FAIL) if certificate status is not PASS (useful in CI/CD gates)",
    )
    cert_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit stability certificate as machine-readable JSON on stdout (routing status logs to stderr)",
    )
    cert_parser.set_defaults(_handler=handle_certify)

    # Command: verify-cert
    verify_parser = subparsers.add_parser(
        "verify-cert",
        help="Fail-closed CI/CD gate verifying a PromptStabilityCertificate against a live deployment envelope",
    )
    verify_parser.add_argument(
        "--cert",
        "-c",
        type=str,
        required=True,
        help="Path to stability certificate JSON file",
    )
    verify_parser.add_argument(
        "--task-id", type=str, required=True, help="Live task identifier"
    )
    verify_parser.add_argument(
        "--model-id", type=str, required=True, help="Live model identifier"
    )
    verify_parser.add_argument(
        "--model-version",
        type=str,
        required=True,
        help="Live provider version or local weight commit hash",
    )
    verify_parser.add_argument(
        "--dataset-hash",
        type=str,
        required=True,
        help="Live confirmation dataset partition hash",
    )
    verify_parser.add_argument(
        "--parser-hash",
        type=str,
        required=True,
        help="Live deterministic metric/parser hash",
    )
    verify_parser.add_argument(
        "--envs",
        nargs="+",
        required=True,
        help="Required perturbation environment IDs covered by deployment gate",
    )
    verify_parser.add_argument(
        "--prompt-sha256",
        type=str,
        default=None,
        help="Expected prompt SHA-256 digest bound into the certificate envelope",
    )
    verify_parser.add_argument(
        "--minimize",
        action="store_true",
        help="Expect a lower-is-better certificate (sets maximize=False on the expected envelope)",
    )
    verify_parser.add_argument(
        "--max-epsilon",
        type=float,
        default=None,
        help="Maximum allowable certificate epsilon_stability threshold (fails closed if exceeded)",
    )
    verify_parser.add_argument(
        "--algorithm-version",
        type=str,
        default=DEFAULT_ALGORITHM_VERSION,
        help=f"Expected pinned algorithm version string (fail-closed default: {DEFAULT_ALGORITHM_VERSION})",
    )
    verify_parser.add_argument(
        "--decoding-json",
        type=str,
        default=None,
        help=f"Optional JSON object of live decoding config (fail-closed default: {decoding_default_str})",
    )
    verify_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print validation verdict as machine-readable JSON",
    )
    verify_parser.set_defaults(_handler=handle_verify_cert)


def _is_integrity_or_drift_reason(reason: str) -> bool:
    """Classify ``validate_request`` mismatch reasons indicating envelope/digest/drift mismatch."""
    return (
        reason.endswith("_mismatch")
        or "_mismatch:" in reason
        or reason.startswith(
            (
                "missing_request_envelope",
                "missing_prompt_sha256",
                "empty_perturbation_environments",
                "drift:",
                "missing_cells:",
                "invalid_",
                "non_finite_",
                "schema_version_invalid:",
                "request_schema_version_invalid:",
            )
        )
    )


def _extract_observed_version(
    sub_df: pd.DataFrame,
    version_col: str,
    env_id: str,
    expected_model_version: str,
) -> str:
    """Validate non-null provider model versions for ``env_id`` and return observed version."""
    ver_series = sub_df[version_col]
    na_mask = ver_series.isna()
    if na_mask.any():
        n_na = int(na_mask.sum())
        exit_error(
            f"Column '{version_col}' contains {n_na} missing/null value(s) in "
            f"environment '{env_id}'; fail-closed version auditing rejects missing provider versions.",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )
    raw_vals = [str(v).strip() for v in ver_series.tolist()]
    n_blank = sum(1 for v in raw_vals if not v)
    if n_blank > 0:
        exit_error(
            f"Column '{version_col}' contains {n_blank} empty/blank value(s) in "
            f"environment '{env_id}'; fail-closed version auditing rejects missing provider versions.",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )
    distinct = sorted(set(raw_vals))
    return next((v for v in distinct if v != expected_model_version), distinct[0])


def handle_certify(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism certify`` with strict 1:1 sample_id bijection."""
    df = load_tabular(Path(args.data))
    for req_col in (args.target, args.env_col, args.sample_col):
        if req_col not in df.columns:
            exit_error(
                f"required column '{req_col}' not found in dataset. Columns: {list(df.columns)}",
                code=ExitCode.INVALID_SCHEMA,
            )

    if df[args.env_col].isna().any():
        exit_error(
            f"Column '{args.env_col}' contains missing/null values; "
            "fail-closed certification requires explicit environment labels on every row.",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )
    if df[args.sample_col].isna().any():
        exit_error(
            f"Column '{args.sample_col}' contains missing/null values; "
            "fail-closed certification requires explicit sample IDs on every row.",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )

    env_str = df[args.env_col].astype(str)
    ref_df = df[env_str == args.ref_env].copy()
    if ref_df.empty:
        exit_error(
            f"reference environment '{args.ref_env}' not found in column '{args.env_col}'.",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )

    ref_raw_ids = ref_df[args.sample_col].astype(str)
    ref_dup_mask = ref_raw_ids.duplicated()
    if ref_dup_mask.any():
        dups = sorted(ref_raw_ids[ref_dup_mask].unique().tolist())
        exit_error(
            f"Duplicate '{args.sample_col}' value(s) in reference environment "
            f"'{args.ref_env}': {dups[:5]} (strict 1:1 pairing required).",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )

    ref_df = ref_df.assign(_prism_sid=ref_raw_ids).sort_values("_prism_sid")
    ref_samples = ref_df["_prism_sid"].tolist()
    ref_sample_set = set(ref_samples)

    try:
        ref_scores = ref_df[args.target].astype(float).tolist()
    except (ValueError, TypeError) as exc:
        exit_error(
            f"Non-numeric values in target column '{args.target}': {exc}",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )

    group_ids = None
    if args.group_col and args.group_col in ref_df.columns:
        if ref_df[args.group_col].isna().any():
            exit_error(
                f"Column '{args.group_col}' contains missing/null values in "
                f"reference environment '{args.ref_env}'.",
                code=ExitCode.SPLIT_OR_DATA_ERROR,
            )
        group_ids = ref_df[args.group_col].astype(str).tolist()

    all_other_envs = sorted(
        {str(e) for e in env_str.unique() if str(e) != args.ref_env}
    )
    pert_envs = list(args.envs) if args.envs else all_other_envs
    if args.ref_env in pert_envs:
        exit_error(
            f"Reference environment '{args.ref_env}' cannot also be listed in --envs.",
            code=ExitCode.INVALID_SCHEMA,
        )

    pert_scores: Dict[str, List[float]] = {}
    obs_versions: Dict[str, str] = {}
    if args.version_col is not None:
        if args.version_col not in df.columns:
            exit_error(
                f"Specified --version-col '{args.version_col}' not found in dataset. "
                f"Columns: {list(df.columns)}",
                code=ExitCode.INVALID_SCHEMA,
            )
        ver_col_name: str | None = args.version_col
    elif "returned_model_version" in df.columns:
        ver_col_name = "returned_model_version"
    else:
        ver_col_name = None

    if ver_col_name is not None:
        obs_versions[args.ref_env] = _extract_observed_version(
            ref_df, ver_col_name, args.ref_env, args.model_version
        )

    for e_id in pert_envs:
        edf = df[env_str == e_id]
        if edf.empty:
            # Keep absent registered env omitted so certificate fails closed as INVALID/OUT_OF_ENVELOPE
            continue

        e_ids = edf[args.sample_col].astype(str)
        e_dup_mask = e_ids.duplicated()
        if e_dup_mask.any():
            dups = sorted(e_ids[e_dup_mask].unique().tolist())
            exit_error(
                f"Duplicate '{args.sample_col}' value(s) in perturbation environment "
                f"'{e_id}': {dups[:5]} (strict 1:1 pairing required).",
                code=ExitCode.SPLIT_OR_DATA_ERROR,
            )

        e_sample_set = set(e_ids.tolist())
        missing_ids = sorted(ref_sample_set - e_sample_set)
        extra_ids = sorted(e_sample_set - ref_sample_set)
        if missing_ids or extra_ids:
            details: List[str] = []
            if missing_ids:
                details.append(
                    f"missing {len(missing_ids)} reference sample_id(s) (e.g. {missing_ids[:5]})"
                )
            if extra_ids:
                details.append(
                    f"found {len(extra_ids)} extra/unmatched sample_id(s) (e.g. {extra_ids[:5]})"
                )
            exit_error(
                f"Strict 1:1 '{args.sample_col}' pairing violated for environment '{e_id}': "
                + "; ".join(details)
                + ".",
                code=ExitCode.SPLIT_OR_DATA_ERROR,
            )

        try:
            e_scores = edf[args.target].astype(float)
        except (ValueError, TypeError) as exc:
            exit_error(
                f"Non-numeric values in target column '{args.target}' for environment '{e_id}': {exc}",
                code=ExitCode.SPLIT_OR_DATA_ERROR,
            )

        by_sample = dict(zip(e_ids.tolist(), e_scores.tolist()))
        pert_scores[e_id] = [by_sample[s] for s in ref_samples]

        if ver_col_name is not None:
            obs_versions[e_id] = _extract_observed_version(
                edf, ver_col_name, e_id, args.model_version
            )

    decoding_cfg = parse_decoding_json(args.decoding_json)
    maximize = not args.minimize

    from pydantic import ValidationError

    from ..analysis.selection import evaluate_simultaneous_perturbation_certificate
    from ..core.models import OperatingEnvelopeSpec

    try:
        envelope = OperatingEnvelopeSpec(
            task_id=args.task_id,
            model_id=args.model_id,
            model_version=args.model_version,
            dataset_partition_hash=args.dataset_hash,
            parser_hash=args.parser_hash,
            perturbation_env_ids=pert_envs,
            algorithm_version=args.algorithm_version,
            maximize=maximize,
            prompt_sha256=args.prompt_sha256,
            decoding_config=decoding_cfg,
        )
        cert = evaluate_simultaneous_perturbation_certificate(
            envelope=envelope,
            reference_scores=ref_scores,
            perturbation_scores_by_env=pert_scores,
            group_ids=group_ids,
            maximize=maximize,
            epsilon_stability=args.epsilon,
            alpha=args.alpha,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            observed_model_versions_by_env=obs_versions or None,
            bounded_unit_interval=bool(getattr(args, "bounded_unit_interval", False)),
        )
    except (ValueError, ValidationError) as exc:
        exit_error(str(exc), code=ExitCode.INVALID_SCHEMA)

    as_json = bool(getattr(args, "as_json", False))
    cert_json = cert.model_dump_json(indent=2) if (as_json or args.output) else ""
    if as_json:
        print(cert_json)
    else:
        print("\n=== PromptPrism Stability Envelope Certificate ===")
        print(f"Status:              {cert.status}")
        print(
            f"Task / Model:        {envelope.task_id} / {envelope.model_id}@{envelope.model_version}"
        )
        print(f"Optimization Dir:    {'maximize' if envelope.maximize else 'minimize'}")
        if envelope.prompt_sha256:
            print(f"Prompt SHA-256:      {envelope.prompt_sha256}")
        print(
            f"Perturbation Envs:   {', '.join(envelope.perturbation_env_ids) or '(none)'}"
        )
        if cert.reference_mean is not None:
            print(f"Reference Mean:      {cert.reference_mean:.4f}")
        if (
            cert.d_stability_estimate is not None
            and cert.d_stability_upper_95_sim is not None
        ):
            worst_str = f" [{cert.worst_env_id}]" if cert.worst_env_id else ""
            print(
                f"Max Drop / U95_sim:  {cert.d_stability_estimate:+.4f}{worst_str} / "
                f"{cert.d_stability_upper_95_sim:.4f} (margin < {cert.epsilon_stability:.4f})"
            )
        if cert.repeat_noise_se is not None:
            print(f"Repeat Noise SE:     {cert.repeat_noise_se:.4f}")
        if cert.diagnostic_note:
            print(f"Diagnostic:          {cert.diagnostic_note}")
        if cert.drift_events:
            print(f"Drift / Integrity:   {'; '.join(cert.drift_events)}")
        print(f"Envelope SHA-256:    {envelope.envelope_sha256()}")
        print(f"Certificate SHA-256: {cert.certificate_sha256()}\n")

    if args.output:
        write_text_utf8(args.output, cert_json + "\n")
        if as_json:
            print(f"Saved stability certificate to {args.output}", file=sys.stderr)
        else:
            print(f"Saved stability certificate to {args.output}")

    if args.fail_on_error and not cert.is_passing_within_envelope:
        sys.exit(int(ExitCode.GATE_FAIL))


def handle_verify_cert(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism verify-cert`` without loading scientific/plotting libraries."""
    cert_p = Path(args.cert)
    if not cert_p.exists() or not cert_p.is_file():
        exit_error(
            f"certificate file '{args.cert}' not found.",
            code=ExitCode.INTEGRITY_OR_DRIFT,
        )

    decoding_cfg = parse_decoding_json(args.decoding_json)

    from pydantic import ValidationError

    from ..core.models import OperatingEnvelopeSpec, PromptStabilityCertificate

    try:
        cert_raw = cert_p.read_text(encoding="utf-8")
    except OSError as exc:
        exit_error(
            f"Failed to read certificate file '{args.cert}': {exc}",
            code=ExitCode.PROVIDER_OR_RUNTIME_ERROR,
        )
    except UnicodeDecodeError as exc:
        exit_error(
            f"Invalid certificate file '{args.cert}': {exc}",
            code=ExitCode.INVALID_SCHEMA,
        )

    try:
        cert = PromptStabilityCertificate.model_validate_json(cert_raw)
    except (json.JSONDecodeError, ValueError, ValidationError) as exc:
        exit_error(
            f"Invalid certificate file '{args.cert}': {exc}",
            code=ExitCode.INVALID_SCHEMA,
        )

    try:
        req_env = OperatingEnvelopeSpec(
            task_id=args.task_id,
            model_id=args.model_id,
            model_version=args.model_version,
            dataset_partition_hash=args.dataset_hash,
            parser_hash=args.parser_hash,
            perturbation_env_ids=list(args.envs),
            algorithm_version=args.algorithm_version,
            maximize=not args.minimize,
            prompt_sha256=args.prompt_sha256,
            decoding_config=decoding_cfg,
        )
        res = cert.validate_request(
            req_env,
            has_confirmation_validation=False,
            max_epsilon=args.max_epsilon,
            strict=False,
        )
    except (ValueError, ValidationError) as exc:
        exit_error(str(exc), code=ExitCode.INVALID_SCHEMA)

    if args.as_json:
        print(res.model_dump_json(indent=2))
    else:
        print("\n=== PromptPrism Envelope Gate Verification ===")
        print(f"Valid:               {res.valid}")
        print(f"Evidence State:      {res.evidence_state}")
        print(f"Stability Badge:     {res.badge_label}")
        if res.mismatch_reasons:
            print(f"Refusal Reasons:     {'; '.join(res.mismatch_reasons)}")
        print()

    if not (res.valid and res.can_display_passing_stability_badge):
        if any(_is_integrity_or_drift_reason(r) for r in res.mismatch_reasons):
            sys.exit(int(ExitCode.INTEGRITY_OR_DRIFT))
        sys.exit(int(ExitCode.GATE_FAIL))


__all__ = [
    "DEFAULT_ALGORITHM_VERSION",
    "DEFAULT_BOOTSTRAP_SEED",
    "handle_certify",
    "handle_verify_cert",
    "register_subcommands",
]
