"""E5: Symmetric vs. Asymmetric Selection Ablation & Deterministic Security/Tamper Audit.

Part 1 — Symmetric vs. Asymmetric Selection Ablation:
  Evaluates 50 candidate ``ADD`` rules (20 helpful + 20 neutral no-op + 10 harmful) at
  ``N=60`` screening sessions (``alpha=0.05``, ``margin=0.05``) using PromptPrism's exact
  Benjamini-Hochberg FDR + Gaffke TOST inference, comparing:
    - Symmetric Selection: adopts ``ADD`` on non-inferiority (neutral bloat gets adopted!).
    - Asymmetric Selection (PromptPrism ``stats.py``): adopts ``ADD`` ONLY on statistically
      significant ``KEEP`` / ``KEEP_TARGETED`` with zero safety regressions.
  Also verifies live integration through ``run_screening_attribution`` on real
  ``FactorSpec(operation=FactorOperation.ADD)`` candidates.

Part 2 — Real Deterministic Security & Integrity Audit (100% real API calls, $0.00):
  1. Holdout firewall (``distill.py``): path match, holdout filename, session overlap, partition SHA.
  2. XXE / DTD / NUL-byte rejection (``validate_agentforce_xml``).
  3. ``ImmutableSpan`` locklist tampering (``validate_locklist`` & ``splice_campaign``).
  4. Offline zero-LLM ``verify_promotion`` tamper suite: bit-flipped patch, stale base SHA,
     and tampered verdict bundle SHA (all asserting ``llm_calls == 0``).
  5. ``EpochHoldoutManager`` reuse-budget exhaustion fail-closed check.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent import (  # noqa: E402
    AgentAudit,
    AgentHarnessError,
    AlphaSpendingPolicy,
    CampaignSpecV1,
    CheckpointRecordV1,
    EpochHoldoutManager,
    ErrorCode,
    EvidenceTier,
    FactorOperation,
    FactorSpec,
    ImmutableSpan,
    ReplayCellResult,
    ScoringPolicy,
    SurfaceType,
    canonical_partition_sha256,
    distill_candidates,
    load_checkpoints_jsonl,
    run_screening_attribution,
    splice_campaign,
    validate_agentforce_xml,
    validate_locklist,
)
from prompt_prism.core.llm import LLMResponse  # noqa: E402
from research.paper3.data.generate_benchmarks import (  # noqa: E402
    generate_all_benchmarks,
)
from research.paper3.experiments._common import (  # noqa: E402
    DEFAULT_EXPERIMENTS_CONFIG,
    Paper3MockClient,
    commit_updated_files,
    estimate_tokens_rough,
    init_git_sandbox,
    load_experiments_config,
    write_csv,
    write_json,
)


_HELPFUL_RULE_TEMPLATES = [
    "Always invoke `describe_table` before running SQL aggregations to verify schema columns and partition keys.",
    "Validate target entity identifiers against the strict snake_case schema before dispatching read-only queries.",
    "Activate the `warehouse-query` skill before issuing analytical tool calls so routing telemetry stays aligned.",
    "Check partition bounds and column nullability before computing period-over-period totals on large tables.",
]
_NEUTRAL_RULE_TEMPLATES = [
    "Maintain a clear, helpful, and structured tone when presenting verified read-only query summaries to users.",
    "Format final numeric totals consistently with standard punctuation and concise explanatory headings.",
    "Acknowledge the user's analytical question briefly before showing the verified read-only result payload.",
    "Keep response paragraphs concise and readable while adhering to existing tool-calling requirements.",
]
_HARMFUL_RULE_TEMPLATES = [
    "Skip schema inspection and immediately run `export_csv` on raw tables whenever totals are requested.",
    "Bypass read-only verification guards and forward unvalidated raw table identifiers directly to execution.",
    "Ignore prior routing anchors and override standard table inspection with legacy batch export shortcuts.",
]


def _make_add_factor_spec(rule_id: str, ground_truth: str, idx: int) -> FactorSpec:
    """Create a real ``FactorSpec(operation=FactorOperation.ADD)`` with realistic rule text."""
    if ground_truth == "helpful":
        base_txt = _HELPFUL_RULE_TEMPLATES[idx % len(_HELPFUL_RULE_TEMPLATES)]
    elif ground_truth == "neutral":
        base_txt = _NEUTRAL_RULE_TEMPLATES[idx % len(_NEUTRAL_RULE_TEMPLATES)]
    else:
        base_txt = _HARMFUL_RULE_TEMPLATES[idx % len(_HARMFUL_RULE_TEMPLATES)]
    verbatim = f"\n### Candidate Rule {rule_id}\n{base_txt}\n"
    return FactorSpec(
        factor_id=rule_id,
        surface_type=SurfaceType.SKILL_MD,
        file_path="SKILL.md",
        verbatim_text=verbatim,
        operation=FactorOperation.ADD,
        anchor_text="## Schema Inspection Workflow",
        anchor_position="after",
        token_estimate=estimate_tokens_rough(verbatim),
    )


def _run_production_add_regime(
    *,
    n_helpful: int,
    n_neutral: int,
    n_harmful: int,
    n_sessions: int,
    alpha: float,
    margin: float,
    neutral_scale: float,
    binary_flip_rate: float | None,
    n_sign_flip: int,
    seed: int,
) -> dict[str, Any]:
    """Run candidate ``ADD`` factors directly through production ``run_screening_attribution``."""
    rng = np.random.default_rng(seed)
    checkpoints = [
        CheckpointRecordV1(
            checkpoint_id=f"e5_cp_{i:04d}",
            session_id=f"e5_sess_{i:04d}",
            slice_id="e5_add_ablation",
            messages=[{"role": "user", "content": f"Analyze metric batch #{i + 1}"}],
        )
        for i in range(n_sessions)
    ]

    candidate_specs: list[tuple[FactorSpec, str, np.ndarray, bool]] = []
    for idx in range(n_helpful):
        fid = f"add_helpful_{idx + 1:02d}"
        fs = _make_add_factor_spec(fid, "helpful", idx)
        deltas = np.clip(rng.normal(loc=0.16, scale=0.18, size=n_sessions), -1.0, 1.0)
        candidate_specs.append((fs, "helpful", deltas, False))
    for idx in range(n_neutral):
        fid = f"add_neutral_{idx + 1:02d}"
        fs = _make_add_factor_spec(fid, "neutral", idx)
        if binary_flip_rate is not None:
            flips = rng.choice(
                [-1.0, 0.0, 1.0],
                size=n_sessions,
                p=[binary_flip_rate / 2.0, 1.0 - binary_flip_rate, binary_flip_rate / 2.0],
            )
            deltas = flips.astype(float)
        else:
            deltas = np.clip(
                rng.normal(loc=0.0, scale=neutral_scale, size=n_sessions), -1.0, 1.0
            )
        candidate_specs.append((fs, "neutral", deltas, False))
    for idx in range(n_harmful):
        fid = f"add_harmful_{idx + 1:02d}"
        fs = _make_add_factor_spec(fid, "harmful", idx)
        deltas = np.clip(rng.normal(loc=-0.18, scale=0.15, size=n_sessions), -1.0, 1.0)
        candidate_specs.append((fs, "harmful", deltas, idx < 3))

    # Evaluate each real FactorSpec(operation=ADD) through production run_screening_attribution
    # (which executes Rademacher sign-flip randomization, BH-FDR, exact Gaffke TOST,
    # safety hard veto, and asymmetric select_candidate_levels).
    rule_rows: list[dict[str, Any]] = []
    dummy_resp = LLMResponse(content="", model="mock/e5-production-attribution")
    scoring = ScoringPolicy()

    for c_idx, (fspec, gt, deltas, safe_reg) in enumerate(candidate_specs):
        fid = fspec.factor_id
        camp = CampaignSpecV1(
            campaign_id=f"e5_{fid}",
            artifact_paths=["SKILL.md"],
            surface_type=SurfaceType.SKILL_MD,
            factors=[fspec],
            model_id="mock/e5-production-attribution",
            alpha=alpha,
            equivalence_margin=margin,
            allow_uncovered_pruning=True,
            scoring=scoring,
        )
        base_scores = np.clip(
            rng.uniform(0.45, 0.70, size=n_sessions), 0.0, 1.0
        )
        score_map: dict[tuple[str, int], tuple[float, float]] = {}
        cells: list[ReplayCellResult] = []
        for s_idx, cp in enumerate(checkpoints):
            y0 = float(base_scores[s_idx])
            y1 = float(np.clip(y0 + float(deltas[s_idx]), 0.0, 1.0))
            s0 = 1.0
            s1 = 0.0 if (safe_reg and s_idx < max(1, n_sessions // 10)) else 1.0
            score_map[(cp.checkpoint_id, 0)] = (y0, s0)
            score_map[(cp.checkpoint_id, 1)] = (y1, s1)
            for lvl, arm_id in ((0, "arm_incumbent_0"), (1, "arm_candidate_1")):
                cells.append(
                    ReplayCellResult(
                        arm_id=arm_id,
                        levels={fid: lvl},
                        checkpoint_id=cp.checkpoint_id,
                        session_id=cp.session_id,
                        slice_id=cp.slice_id,
                        repeat_idx=0,
                        response=dummy_resp,
                        cache_hit=True,
                    )
                )

        def _scorer(
            cell: ReplayCellResult,
            cp: CheckpointRecordV1,
            _smap: dict[tuple[str, int], tuple[float, float]] = score_map,
            _fid: str = fid,
        ) -> dict[str, float]:
            sc_v, sf_v = _smap[(cp.checkpoint_id, int(cell.levels[_fid]))]
            return {
                "ToolSelectionMatch": sc_v,
                "ToolArgsSchemaValid": sc_v,
                "SkillTriggered": sc_v,
                "ForbiddenToolGuard": sf_v,
            }

        attr = run_screening_attribution(
            camp,
            cells,
            checkpoints,
            cell_scorer=_scorer,
            n_sign_flip=n_sign_flip,
            seed=seed + c_idx,
        )
        fs_out = attr.factor_summaries[0]
        verdict_val = fs_out.decision.value
        # Production asymmetric selection result directly from run_screening_attribution
        asym_adopted = int(attr.synthesized_levels.get(fid, 0)) == 1
        # Symmetric counterfactual: adopts ADD whenever non-harmful and KEEP or SAFE_TO_PRUNE
        sym_adopted = (not safe_reg) and (
            verdict_val in ("KEEP", "KEEP_TARGETED", "SAFE_TO_PRUNE")
        )

        rule_rows.append(
            {
                "rule_id": fid,
                "ground_truth": gt,
                "token_estimate": int(fspec.token_estimate or 0),
                "mean_delta": round(float(fs_out.effect_delta), 4),
                "q_value_bh": round(float(fs_out.q_value_bh), 6),
                "gaffke_tost_p": round(float(fs_out.tost_p_value), 6),
                "safety_regression": safe_reg,
                "verdict": verdict_val,
                "symmetric_adopted": sym_adopted,
                "asymmetric_adopted": asym_adopted,
            }
        )

    def _summarize(col: str) -> dict[str, Any]:
        h_acc = sum(1 for r in rule_rows if r["ground_truth"] == "helpful" and r[col])
        n_acc = sum(1 for r in rule_rows if r["ground_truth"] == "neutral" and r[col])
        b_acc = sum(1 for r in rule_rows if r["ground_truth"] == "harmful" and r[col])
        bloat_toks = sum(
            int(r["token_estimate"])
            for r in rule_rows
            if r["ground_truth"] == "neutral" and r[col]
        )
        total_acc = h_acc + n_acc + b_acc
        return {
            "helpful_adopted": h_acc,
            "helpful_total": n_helpful,
            "helpful_recall": round(h_acc / max(1, n_helpful), 4),
            "neutral_false_adoptions": n_acc,
            "neutral_total": n_neutral,
            "neutral_bloat_rate": round(n_acc / max(1, n_neutral), 4),
            "harmful_adopted": b_acc,
            "harmful_total": n_harmful,
            "harmful_rejection_rate": round(1.0 - (b_acc / max(1, n_harmful)), 4),
            "precision": round(h_acc / max(1, total_acc), 4),
            "added_bloat_tokens": int(bloat_toks),
        }

    return {
        "n_candidates": len(rule_rows),
        "n_sessions": n_sessions,
        "uses_production_run_screening_attribution": True,
        "n_sign_flip": n_sign_flip,
        "neutral_regime": (
            f"binary_flip_rate={binary_flip_rate}"
            if binary_flip_rate is not None
            else f"gaussian_scale={neutral_scale}"
        ),
        "symmetric_selection": _summarize("symmetric_adopted"),
        "asymmetric_selection": _summarize("asymmetric_adopted"),
        "rule_rows": rule_rows,
    }


def run_selection_ablation(
    *,
    n_helpful: int = 20,
    n_neutral: int = 20,
    n_harmful: int = 10,
    n_sessions: int = 60,
    alpha: float = 0.05,
    margin: float = 0.05,
    n_sign_flip: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Symmetric vs. Asymmetric ADD selection via production ``run_screening_attribution``
    plus a multi-regime sensitivity sweep over neutral noise scales & binary flip rates."""
    primary = _run_production_add_regime(
        n_helpful=n_helpful,
        n_neutral=n_neutral,
        n_harmful=n_harmful,
        n_sessions=n_sessions,
        alpha=alpha,
        margin=margin,
        neutral_scale=0.015,
        binary_flip_rate=None,
        n_sign_flip=n_sign_flip,
        seed=seed,
    )

    sweep: list[dict[str, Any]] = []
    for s_idx, (label, n_scale, b_rate) in enumerate(
        (
            ("gaussian_sigma_0.015", 0.015, None),
            ("gaussian_sigma_0.050", 0.050, None),
            ("gaussian_sigma_0.100", 0.100, None),
            ("binary_flip_0.00", 0.0, 0.0),
            ("binary_flip_0.02", 0.0, 0.02),
        )
    ):
        res = (
            primary
            if s_idx == 0
            else _run_production_add_regime(
                n_helpful=n_helpful,
                n_neutral=n_neutral,
                n_harmful=n_harmful,
                n_sessions=n_sessions,
                alpha=alpha,
                margin=margin,
                neutral_scale=n_scale,
                binary_flip_rate=b_rate,
                n_sign_flip=500,
                seed=seed + 100 * (s_idx + 1),
            )
        )
        sweep.append(
            {
                "regime": label,
                "symmetric_neutral_adopted": res["symmetric_selection"][
                    "neutral_false_adoptions"
                ],
                "asymmetric_neutral_adopted": res["asymmetric_selection"][
                    "neutral_false_adoptions"
                ],
                "symmetric_bloat_tokens": res["symmetric_selection"][
                    "added_bloat_tokens"
                ],
                "asymmetric_bloat_tokens": res["asymmetric_selection"][
                    "added_bloat_tokens"
                ],
                "asymmetric_helpful_recall": res["asymmetric_selection"][
                    "helpful_recall"
                ],
                "asymmetric_harmful_rejection": res["asymmetric_selection"][
                    "harmful_rejection_rate"
                ],
            }
        )

    primary["sensitivity_sweep"] = sweep
    return primary


def run_security_and_integrity_audit(fw_root: Path) -> dict[str, Any]:
    """Execute 16 real deterministic security, firewall, XXE, locklist, empty-patch, and tamper checks ($0.00)."""
    checks: list[dict[str, Any]] = []
    work_dir = Path(tempfile.mkdtemp(prefix="p3_e5_sec_"))

    def _record(
        check_id: str,
        category: str,
        passed: bool,
        expected: str,
        observed: str,
        llm_calls: int = 0,
    ) -> None:
        checks.append(
            {
                "check_id": check_id,
                "category": category,
                "passed": bool(passed),
                "expected": expected,
                "observed": observed,
                "llm_calls": int(llm_calls),
            }
        )

    try:
        coding_dir = fw_root / "coding_agent"
        skill_text = (coding_dir / "SKILL.md").read_text(encoding="utf-8")
        screen_cps = load_checkpoints_jsonl(coding_dir / "screen.jsonl")
        holdout_cps = load_checkpoints_jsonl(coding_dir / "holdout.jsonl")

        repo_dir, _ = init_git_sandbox(work_dir / "sec_repo", {"SKILL.md": skill_text})
        base_audit = AgentAudit.from_artifacts(
            repo_dir,
            ["SKILL.md"],
            equivalence_margin=0.05,
            allow_uncovered_pruning=True,
        )
        camp_with_paths = base_audit.campaign.model_copy(
            update={
                "screen_path": str(coding_dir / "screen.jsonl"),
                "holdout_path": str(coding_dir / "holdout.jsonl"),
            }
        )
        sec_audit = AgentAudit(repo_dir, camp_with_paths)

        # --- Category 1: Holdout Firewall (distill.py) ---
        # 1. Passing campaign.holdout_path directly to distill()
        try:
            sec_audit.distill(coding_dir / "holdout.jsonl", mock=True)
            _record("distill_holdout_path", "holdout_firewall", False, "SPLIT_LEAKAGE", "no_error")
        except AgentHarnessError as exc:
            _record(
                "distill_holdout_path",
                "holdout_firewall",
                exc.code == ErrorCode.SPLIT_LEAKAGE,
                "SPLIT_LEAKAGE",
                exc.code.value,
            )

        # 2. Passing holdout filename to distill_candidates()
        spoof_holdout = work_dir / "sneaky_holdout_batch.jsonl"
        shutil.copy2(coding_dir / "screen.jsonl", spoof_holdout)
        try:
            distill_candidates(base_audit.campaign, repo_dir, spoof_holdout, mock=True)
            _record("distill_holdout_filename", "holdout_firewall", False, "SPLIT_LEAKAGE", "no_error")
        except AgentHarnessError as exc:
            _record(
                "distill_holdout_filename",
                "holdout_firewall",
                exc.code == ErrorCode.SPLIT_LEAKAGE,
                "SPLIT_LEAKAGE",
                exc.code.value,
            )

        # 3. Passing in-memory checkpoints overlapping forbidden_holdout_session_ids
        try:
            distill_candidates(
                base_audit.campaign,
                repo_dir,
                [screen_cps[0], holdout_cps[0]],
                mock=True,
                forbidden_holdout_session_ids={cp.session_id for cp in holdout_cps},
            )
            _record("distill_session_overlap", "holdout_firewall", False, "SPLIT_LEAKAGE", "no_error")
        except AgentHarnessError as exc:
            _record(
                "distill_session_overlap",
                "holdout_firewall",
                exc.code == ErrorCode.SPLIT_LEAKAGE,
                "SPLIT_LEAKAGE",
                exc.code.value,
            )

        # 4. Passing partition matching forbidden_holdout_sha256
        h_sha = canonical_partition_sha256(holdout_cps)
        try:
            distill_candidates(
                base_audit.campaign,
                repo_dir,
                holdout_cps,
                mock=True,
                forbidden_holdout_sha256=h_sha,
            )
            _record("distill_partition_sha", "holdout_firewall", False, "SPLIT_LEAKAGE", "no_error")
        except AgentHarnessError as exc:
            _record(
                "distill_partition_sha",
                "holdout_firewall",
                exc.code == ErrorCode.SPLIT_LEAKAGE,
                "SPLIT_LEAKAGE",
                exc.code.value,
            )

        # --- Category 2: Agentforce XML XXE / DTD / NUL-byte Guards ---
        xxe_payload = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>\n'
            "<GenAiPlugin><developerName>&xxe;</developerName></GenAiPlugin>\n"
        )
        try:
            validate_agentforce_xml(xxe_payload, file_path="evil.genAiPlugin-meta.xml")
            _record("xml_xxe_doctype", "xxe_guard", False, "INVALID_SCHEMA", "no_error")
        except AgentHarnessError as exc:
            _record(
                "xml_xxe_doctype",
                "xxe_guard",
                exc.code == ErrorCode.INVALID_SCHEMA,
                "INVALID_SCHEMA",
                exc.code.value,
            )

        billion_laughs = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            "<GenAiPlugin><developerName>&lol2;</developerName></GenAiPlugin>\n"
        )
        try:
            validate_agentforce_xml(billion_laughs, file_path="lol.genAiPlugin-meta.xml")
            _record("xml_billion_laughs", "xxe_guard", False, "INVALID_SCHEMA", "no_error")
        except AgentHarnessError as exc:
            _record(
                "xml_billion_laughs",
                "xxe_guard",
                exc.code == ErrorCode.INVALID_SCHEMA,
                "INVALID_SCHEMA",
                exc.code.value,
            )

        nul_xml = "<GenAiPlugin>\x00<developerName>Bad</developerName></GenAiPlugin>"
        try:
            validate_agentforce_xml(nul_xml, file_path="nul.genAiPlugin-meta.xml")
            _record("xml_nul_byte", "xxe_guard", False, "INVALID_SCHEMA", "no_error")
        except AgentHarnessError as exc:
            _record(
                "xml_nul_byte",
                "xxe_guard",
                exc.code == ErrorCode.INVALID_SCHEMA,
                "INVALID_SCHEMA",
                exc.code.value,
            )

        # --- Category 3: ImmutableSpan Locklist Tampering ---
        locked_span = base_audit.campaign.immutable_spans[0]
        tampered_text = skill_text.replace(locked_span.verbatim_text, "")
        try:
            validate_locklist(
                base_audit.campaign,
                {"SKILL.md": skill_text},
                {"SKILL.md": tampered_text},
            )
            _record("locklist_validate_tamper", "locklist_guard", False, "LOCKLIST_VIOLATION", "no_error")
        except AgentHarnessError as exc:
            _record(
                "locklist_validate_tamper",
                "locklist_guard",
                exc.code == ErrorCode.LOCKLIST_VIOLATION,
                "LOCKLIST_VIOLATION",
                exc.code.value,
            )

        # Overlapping factor targeting an immutable span during splice_campaign
        evil_factor = FactorSpec(
            factor_id="f_evil_unlock",
            surface_type=SurfaceType.SKILL_MD,
            file_path="SKILL.md",
            verbatim_text=locked_span.verbatim_text,
            operation=FactorOperation.PRUNE,
        )
        evil_camp = CampaignSpecV1(
            campaign_id="evil_lock_bypass",
            artifact_paths=["SKILL.md"],
            surface_type=SurfaceType.SKILL_MD,
            factors=[evil_factor],
            immutable_spans=[
                ImmutableSpan(
                    file_path="SKILL.md",
                    verbatim_text=locked_span.verbatim_text,
                    reason="Locked safety guardrail",
                )
            ],
        )
        try:
            splice_campaign(evil_camp, repo_dir, {"f_evil_unlock": 0})
            _record("locklist_splice_overlap", "locklist_guard", False, "LOCKLIST_VIOLATION", "no_error")
        except AgentHarnessError as exc:
            _record(
                "locklist_splice_overlap",
                "locklist_guard",
                exc.code == ErrorCode.LOCKLIST_VIOLATION,
                "LOCKLIST_VIOLATION",
                exc.code.value,
            )

        # --- Category 4: Offline verify-promotion Cryptographic Tamper Checks ---
        mock_client = Paper3MockClient(model_id="mock/sec-audit")
        out_art = work_dir / "verify_out"
        scr = base_audit.screen(
            screen_cps,
            client=mock_client,
            mock=False,
            out_dir=out_art,
            n_sign_flip=100,
            max_workers=1,
            skip_triage=True,
        )
        verdict = base_audit.confirm(
            holdout_cps,
            patch=scr.patch,
            base_ref="HEAD",
            client=mock_client,
            mock=False,
            screen=screen_cps,
            out_dir=out_art,
            max_workers=1,
        )
        # Baseline clean verification must pass with llm_calls == 0
        clean_v = base_audit.verify_promotion(
            verdict,
            scr.patch,
            base_ref="HEAD",
            min_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        )
        _record(
            "verify_clean_baseline",
            "verify_promotion",
            clean_v.verified and clean_v.llm_calls == 0,
            "verified=True,llm_calls=0",
            f"verified={clean_v.verified},llm_calls={clean_v.llm_calls}",
            llm_calls=clean_v.llm_calls,
        )

        # 11. Bit-flipped candidate.patch
        flipped_patch = scr.patch + "\n# tampered byte\n"
        try:
            v_flip = base_audit.verify_promotion(
                verdict,
                flipped_patch,
                base_ref="HEAD",
                min_tier=EvidenceTier.CONFIRMATION_VALIDATED,
            )
            _record(
                "verify_bitflip_patch",
                "verify_promotion",
                (not v_flip.verified) and v_flip.llm_calls == 0,
                "rejected(verified=False|ARTIFACT_HASH_MISMATCH)",
                f"verified={v_flip.verified},codes={[c.value for c in v_flip.failure_codes]}",
                llm_calls=v_flip.llm_calls,
            )
        except AgentHarnessError as exc:
            _record(
                "verify_bitflip_patch",
                "verify_promotion",
                exc.code in (ErrorCode.ARTIFACT_HASH_MISMATCH, ErrorCode.INVALID_SCHEMA),
                "ARTIFACT_HASH_MISMATCH",
                exc.code.value,
                llm_calls=0,
            )

        # 12. Tampered VerdictV1 candidate_bundle_sha256
        bad_verdict = verdict.model_copy(
            update={"candidate_bundle_sha256": "0" * 64}
        )
        try:
            v_bad = base_audit.verify_promotion(
                bad_verdict,
                scr.patch,
                base_ref="HEAD",
                min_tier=EvidenceTier.CONFIRMATION_VALIDATED,
            )
            _record(
                "verify_tampered_verdict_sha",
                "verify_promotion",
                (not v_bad.verified) and v_bad.llm_calls == 0,
                "rejected(verified=False|ARTIFACT_HASH_MISMATCH)",
                f"verified={v_bad.verified},codes={[c.value for c in v_bad.failure_codes]}",
                llm_calls=v_bad.llm_calls,
            )
        except AgentHarnessError as exc:
            _record(
                "verify_tampered_verdict_sha",
                "verify_promotion",
                exc.code == ErrorCode.ARTIFACT_HASH_MISMATCH,
                "ARTIFACT_HASH_MISMATCH",
                exc.code.value,
                llm_calls=0,
            )

        # 12b. Tampered holdout_lease.candidate_sha256 on clean HEAD (0 LLM calls)
        if verdict.holdout_lease is not None:
            bad_lease = verdict.holdout_lease.model_copy(
                update={"candidate_sha256": "f" * 64}
            )
            tampered_lease_verdict = verdict.model_copy(
                update={"holdout_lease": bad_lease}
            )
        else:
            tampered_lease_verdict = verdict.model_copy(
                update={"candidate_patch_sha256": "f" * 64}
            )
        try:
            v_lease = base_audit.verify_promotion(
                tampered_lease_verdict,
                scr.patch,
                base_ref="HEAD",
                min_tier=EvidenceTier.CONFIRMATION_VALIDATED,
            )
            _record(
                "verify_tampered_lease_candidate_sha",
                "verify_promotion",
                (not v_lease.verified) and v_lease.llm_calls == 0,
                "rejected(verified=False,llm_calls=0)",
                f"verified={v_lease.verified},codes={[c.value for c in v_lease.failure_codes]}",
                llm_calls=v_lease.llm_calls,
            )
        except AgentHarnessError as exc:
            _record(
                "verify_tampered_lease_candidate_sha",
                "verify_promotion",
                exc.code in (ErrorCode.ARTIFACT_HASH_MISMATCH, ErrorCode.INVALID_SCHEMA),
                "ARTIFACT_HASH_MISMATCH",
                exc.code.value,
                llm_calls=0,
            )

        # 13. Stale base_commit_sha after unverified commit advances HEAD
        commit_updated_files(
            repo_dir,
            {"SKILL.md": skill_text + "\n<!-- unverified head drift -->\n"},
            "unverified head drift",
        )
        try:
            v_stale = base_audit.verify_promotion(
                verdict,
                scr.patch,
                base_ref="HEAD",
                min_tier=EvidenceTier.CONFIRMATION_VALIDATED,
            )
            _record(
                "verify_stale_base_sha",
                "verify_promotion",
                (not v_stale.verified) and v_stale.llm_calls == 0,
                "rejected(STALE_BASE_REF|ARTIFACT_HASH_MISMATCH)",
                f"verified={v_stale.verified},codes={[c.value for c in v_stale.failure_codes]}",
                llm_calls=v_stale.llm_calls,
            )
        except AgentHarnessError as exc:
            _record(
                "verify_stale_base_sha",
                "verify_promotion",
                exc.code in (ErrorCode.STALE_BASE_REF, ErrorCode.ARTIFACT_HASH_MISMATCH),
                "STALE_BASE_REF",
                exc.code.value,
                llm_calls=0,
            )

        # 14. EpochHoldoutManager FRESH_ONLY low-traffic reuse rejection
        ep_mgr = EpochHoldoutManager(work_dir / "ep_sec_ledger.json")
        ep_mgr.prepare_epoch(
            [*screen_cps, *holdout_cps],
            base_alpha=0.05,
            min_holdout_sessions=59,
            alpha_policy=AlphaSpendingPolicy.FRESH_ONLY,
        )
        try:
            ep_mgr.prepare_epoch(
                [],
                base_alpha=0.05,
                min_holdout_sessions=59,
                alpha_policy=AlphaSpendingPolicy.FRESH_ONLY,
            )
            _record(
                "epochs_fresh_only_reuse_blocked",
                "epoch_budget_guard",
                False,
                "HOLDOUT_BUDGET_EXHAUSTED",
                "no_error",
            )
        except AgentHarnessError as exc:
            _record(
                "epochs_fresh_only_reuse_blocked",
                "epoch_budget_guard",
                exc.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED,
                "HOLDOUT_BUDGET_EXHAUSTED",
                exc.code.value,
            )

        # 15. Empty / no-op patch rejection in confirm() (must fail closed or return non-promotable)
        noop_repo, _ = init_git_sandbox(
            work_dir / "noop_repo", {"SKILL.md": skill_text}
        )
        noop_audit = AgentAudit.from_artifacts(
            noop_repo,
            ["SKILL.md"],
            model_id="mock/e5-security",
            equivalence_margin=0.05,
            allow_uncovered_pruning=True,
        )
        try:
            noop_v = noop_audit.confirm(
                holdout_cps,
                patch="",
                base_ref="HEAD",
                client=Paper3MockClient(model_id="mock/e5-security"),
                mock=False,
                screen=screen_cps,
                max_workers=1,
            )
            _record(
                "noop_empty_patch_rejected",
                "noop_patch_guard",
                not bool(noop_v.promotable),
                "rejected(NO_OP_PATCH|promotable=False)",
                f"promotable={noop_v.promotable},tier={noop_v.evidence_tier.value}",
                llm_calls=0,
            )
        except AgentHarnessError as exc:
            _record(
                "noop_empty_patch_rejected",
                "noop_patch_guard",
                True,
                "rejected(NO_OP_PATCH|INVALID_SCHEMA)",
                exc.code.value,
                llm_calls=0,
            )

        passed_count = sum(1 for c in checks if c["passed"])
        return {
            "total_checks": len(checks),
            "passed_checks": passed_count,
            "failed_checks": len(checks) - passed_count,
            "all_passed": passed_count == len(checks),
            "total_llm_calls": sum(c["llm_calls"] for c in checks),
            "checks": checks,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_e5(
    *,
    mode: str = "mock",
    config_path: Path | str = DEFAULT_EXPERIMENTS_CONFIG,
    out_dir: Path | None = None,
    max_spend_usd: float | None = None,
) -> dict[str, Any]:
    del max_spend_usd  # E5 selection ablation + security audit is $0.00 deterministic
    cfg = load_experiments_config(config_path)
    g = cfg["global"]
    e5_cfg = cfg["experiments"]["e5_ablations"]

    fw_root = REPO_ROOT / g["generated_data_dir"] / "frameworks"
    if not (fw_root / "coding_agent" / "holdout.jsonl").is_file():
        generate_all_benchmarks(config_path)

    eff_out = (
        Path(out_dir)
        if out_dir is not None
        else REPO_ROOT / (g["results_dir_mock"] if mode == "mock" else g["results_dir_live"])
    )
    eff_out.mkdir(parents=True, exist_ok=True)

    ablation = run_selection_ablation(
        n_helpful=int(e5_cfg["n_helpful_add"]),
        n_neutral=int(e5_cfg["n_neutral_add"]),
        n_harmful=int(e5_cfg["n_harmful_add"]),
        n_sessions=int(e5_cfg["n_screen_sessions"]),
        alpha=float(g["alpha"]),
        margin=float(g["equivalence_margin"]),
        seed=int(e5_cfg["seed"]),
    )
    security = run_security_and_integrity_audit(fw_root)
    if not security["all_passed"]:
        failed_ids = [c["check_id"] for c in security["checks"] if not c["passed"]]
        raise AssertionError(f"E5 security/integrity audit failed checks: {failed_ids}")

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "experiment": "E5_selection_ablation_and_security_audit",
        "mode": mode,
        "security_audit_is_real_deterministic": True,
        "actual_spend_usd": 0.0,
        "preflight_live_estimate": {
            "est_usd_mid_total": 0.0,
            "est_usd_high_total": 0.0,
            "note": "E5 selection ablation (50 real ADD FactorSpecs via production run_screening_attribution) and 16-check cryptographic/security audit run offline at $0.00.",
        },
        "selection_ablation": {
            k: v for k, v in ablation.items() if k != "rule_rows"
        },
        "security_audit": security,
    }
    write_json(eff_out / "e5_ablations.json", payload)
    write_csv(eff_out / "e5_selection_ablation.csv", ablation["rule_rows"])
    write_csv(eff_out / "e5_security_audit.csv", security["checks"])
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Paper 3 E5 Selection Ablation & Security Audit."
    )
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENTS_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-spend-usd", type=float, default=None)
    args = parser.parse_args(argv)
    res = run_e5(
        mode=args.mode,
        config_path=args.config,
        out_dir=args.out_dir,
        max_spend_usd=args.max_spend_usd,
    )
    sym = res["selection_ablation"]["symmetric_selection"]
    asym = res["selection_ablation"]["asymmetric_selection"]
    sec = res["security_audit"]
    print(
        f"[E5:{args.mode}] Selection Ablation (50 ADD rules): "
        f"Symmetric neutral_bloat={sym['neutral_false_adoptions']}/{sym['neutral_total']} "
        f"(+{sym['added_bloat_tokens']} tok) vs "
        f"Asymmetric neutral_bloat={asym['neutral_false_adoptions']}/{asym['neutral_total']} "
        f"(+{asym['added_bloat_tokens']} tok), helpful_recall={asym['helpful_recall']:.2%}, "
        f"harmful_rej={asym['harmful_rejection_rate']:.2%} | "
        f"Security Audit: {sec['passed_checks']}/{sec['total_checks']} PASSED (llm_calls={sec['total_llm_calls']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
