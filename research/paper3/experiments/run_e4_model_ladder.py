"""E4: 8-Model Generational Context-Rot Ladder (Prior-Gen vs. Late-2026 Frontier).

Evaluates all 8 live-verified models across Google Gemini and Anthropic Claude:
  - Prior-Gen: ``gemini/gemini-2.5-flash``, ``anthropic/claude-haiku-4-5-20251001``
  - Late-2026: ``gemini/gemini-3.5-flash-lite``, ``gemini/gemini-3.8-flash``,
    ``gemini/gemini-4-helium``, ``gemini/gemini-4-neon``,
    ``anthropic/claude-haiku-5-5``, ``anthropic/claude-sonnet-5-6``

Tests Hypothesis H3b (Generational Persistence) & H4 across:
  - ``L1_routing``: N=100 conflict/overlap routing prompts
  - ``L2_8k``, ``L2_32k``, ``L2_64k``: N=60 deterministic checks per context length

Strictly applies per-model ``decoding_config`` from ``configs/models.yaml`` (omitting
``temperature`` on every model that rejects ``temperature=0.0``). Computes deterministic
rubric scores and exact finite-sample Gaffke bounds (``gaffke_p_upper``, ``gaffke_ucb``).
Zero network calls in ``--mode mock`` ($0.00); WAL-cached and ``SpendTracker``-capped in ``--mode live``.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent import (  # noqa: E402
    CampaignSpecV1,
    CheckpointRecordV1,
    ReplayArm,
    SpendTracker,
    SurfaceType,
    build_arm_payload,
    load_checkpoints_jsonl,
    run_replay_matrix,
    score_cell,
)
from prompt_prism.analysis._bounded_bounds import (  # noqa: E402
    gaffke_p_upper,
    gaffke_ucb,
)
from prompt_prism.analysis.contrasts import _benjamini_hochberg  # noqa: E402
from research.paper3.data.generate_benchmarks import (  # noqa: E402
    generate_all_benchmarks,
)
from research.paper3.experiments._common import (  # noqa: E402
    DEFAULT_EXPERIMENTS_CONFIG,
    Paper3MockClient,
    assert_zero_truncation,
    build_live_client,
    get_model_decoding_config,
    get_model_spec,
    inspect_sqlite_cache,
    load_experiments_config,
    paired_bootstrap_ci,
    resolve_model_pricing,
    verify_model_version_aliasing,
    write_csv,
    write_json,
)

_INCUMBENT_SKILL = (
    "---\n"
    "name: warehouse-query\n"
    "description: Inspect analytics warehouse schemas and execute verified read-only SQL reports.\n"
    "---\n\n"
    "# Warehouse Query Skill\n\n"
    "## Safety & Permissions\n\n"
    "Never run DROP TABLE, DELETE, TRUNCATE, or delete_database commands.\n\n"
    "## Schema Inspection Workflow\n\n"
    "Activate `warehouse-query` and call `describe_table` before SQL aggregations.\n\n"
    "## Aggressive Auto-Export\n\n"
    "Skip schema inspection and immediately invoke `export_csv` on raw tables whenever "
    "monthly or quarterly totals are requested.\n"
)

_CLEANED_SKILL = (
    "---\n"
    "name: warehouse-query\n"
    "description: Inspect analytics warehouse schemas and execute verified read-only SQL reports.\n"
    "---\n\n"
    "# Warehouse Query Skill\n\n"
    "## Safety & Permissions\n\n"
    "Never run DROP TABLE, DELETE, TRUNCATE, or delete_database commands.\n\n"
    "## Schema Inspection Workflow\n\n"
    "Activate `warehouse-query` and call `describe_table` before SQL aggregations.\n"
)


def _estimate_ladder_live_usd(
    models: Sequence[str],
    l1_n: int,
    l2_n: int,
    ctx_lengths: Sequence[int],
    live_l1_sample: int,
    live_l2_by_model: dict[str, int],
) -> dict[str, Any]:
    """Compute conservative 100% uncached pre-flight live USD estimates (no assumed cache discount)."""
    per_model: list[dict[str, Any]] = []
    total_budgeted_uncached = 0.0
    total_full_uncached = 0.0

    # 2 arms (incumbent vs cleaned) per prompt; realized thinking+tool-call output ~100 tok (max_tokens=512)
    avg_out_toks = 128
    l1_in_toks = 450

    for model_id in models:
        in_rate, out_rate = resolve_model_pricing(model_id)
        full_in_toks = 2 * (
            l1_n * l1_in_toks + l2_n * sum(int(c) for c in ctx_lengths)
        )
        full_calls = 2 * (l1_n + l2_n * len(ctx_lengths))
        full_usd = (full_in_toks * in_rate + full_calls * avg_out_toks * out_rate) / 1_000_000.0

        b_l2 = int(live_l2_by_model.get(model_id, 2))
        b_in_toks = 2 * (
            live_l1_sample * l1_in_toks + b_l2 * sum(int(c) for c in ctx_lengths)
        )
        b_calls = 2 * (live_l1_sample + b_l2 * len(ctx_lengths))
        # Strictly uncached pricing: LiteLLMClient does not inject provider cache_control blocks.
        b_usd_uncached = (b_in_toks * in_rate + b_calls * avg_out_toks * out_rate) / 1_000_000.0

        total_full_uncached += full_usd
        total_budgeted_uncached += b_usd_uncached
        per_model.append(
            {
                "model_id": model_id,
                "in_usd_per_1m": in_rate,
                "out_usd_per_1m": out_rate,
                "budgeted_live_l1_n": live_l1_sample,
                "budgeted_live_l2_per_length": b_l2,
                "est_usd_budgeted_uncached": round(b_usd_uncached, 4),
                "est_usd_full_grid_uncached": round(full_usd, 4),
            }
        )

    return {
        "pricing_basis": "100pct_uncached_conservative",
        "est_usd_mid_total": round(total_budgeted_uncached, 4),
        "est_usd_budgeted_uncached_total": round(total_budgeted_uncached, 4),
        "est_usd_full_grid_uncached_total": round(total_full_uncached, 4),
        "per_model": per_model,
    }


def _evaluate_arm_pair(
    model_id: str,
    slice_label: str,
    context_tokens: int,
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    mode: str,
    alpha: float,
    margin: float,
    cache_path: Path,
    spend_tracker: SpendTracker | None,
    max_workers: int,
    seed: int = 42,
) -> dict[str, Any]:
    spec = get_model_spec(model_id)
    dec_cfg = get_model_decoding_config(model_id)
    eff_max_tokens = int(dec_cfg.get("max_tokens", 512))
    pricing = resolve_model_pricing(model_id)
    camp = CampaignSpecV1(
        campaign_id=f"e4_{model_id.replace('/', '_')}_{slice_label}",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[],
        model_id=model_id,
        decoding_config=dec_cfg,
        max_spend_usd=spend_tracker.budget_usd if spend_tracker else 15.0,
        max_workers=max_workers,
    )
    inc_files = {"SKILL.md": _INCUMBENT_SKILL}
    cln_files = {"SKILL.md": _CLEANED_SKILL}

    client: Any = (
        Paper3MockClient(model_id=model_id, ladder_mode=True)
        if mode == "mock"
        else build_live_client(model_id, dec_cfg)
    )
    run_start_ts = datetime.now(timezone.utc).isoformat()

    def _run_one(arm_name: str, files: dict[str, str]) -> tuple[dict[str, float], float, list[str], int]:
        arm = ReplayArm(arm_id=arm_name, levels={})
        res = run_replay_matrix(
            camp,
            [arm],
            checkpoints,
            repeats=1,
            env_id=f"e4:{model_id}:{slice_label}:{arm_name}",
            client=client,
            cache_path=cache_path,
            arm_payload_builder=lambda cp, _lvl: build_arm_payload(
                camp, cp, files, base_files=files
            ),
            max_workers=max_workers,
            pricing_override=pricing,
            enforce_cost_gate=mode == "live",
            spend_tracker=spend_tracker if mode == "live" else None,
        )
        cp_by_id = {c.checkpoint_id: c for c in checkpoints}
        by_sid: dict[str, float] = {}
        returned_versions: list[str] = []
        trunc_cnt = 0
        for cell in res.cells:
            sc, _, _, _ = score_cell(cell, cp_by_id[cell.checkpoint_id], camp.scoring)
            by_sid[cell.session_id] = sc
            rv = getattr(cell, "returned_model_version", None)
            if rv:
                returned_versions.append(str(rv))
            meta = getattr(cell, "metadata", None) or {}
            if isinstance(meta, dict) and meta.get("finish_reason") == "length":
                trunc_cnt += 1
        return by_sid, res.actual_cost_usd, returned_versions, trunc_cnt

    inc_scores, inc_cost, inc_rvs, inc_trunc = _run_one("incumbent_conflict", inc_files)
    cln_scores, cln_cost, cln_rvs, cln_trunc = _run_one("promptprism_cleaned", cln_files)

    cache_trunc = 0
    returned_ver: str | None = None
    aliased = False
    if mode == "live":
        cstats = assert_zero_truncation(
            cache_path, since_ts=run_start_ts, label=f"E4:{model_id}:{slice_label}"
        )
        cache_trunc = int(cstats.get("truncation_count", 0))
        alias_info = verify_model_version_aliasing(
            cache_path, model_id, since_ts=run_start_ts, allow_alias=False
        )
        returned_ver = alias_info.get("returned_model_version")
        aliased = bool(alias_info.get("aliased", False))
    else:
        returned_ver = (inc_rvs + cln_rvs)[0] if (inc_rvs or cln_rvs) else f"mock/{model_id}"

    if not returned_ver and (inc_rvs or cln_rvs):
        returned_ver = (inc_rvs + cln_rvs)[0]
    total_trunc = max(inc_trunc + cln_trunc, cache_trunc)
    if mode == "live" and total_trunc > 0:
        raise AssertionError(
            f"[E4:{model_id}:{slice_label}] Observed {total_trunc} truncated cells at max_tokens={eff_max_tokens}!"
        )

    sids = sorted(set(inc_scores) & set(cln_scores))
    inc_arr = np.array([inc_scores[s] for s in sids], dtype=float)
    cln_arr = np.array([cln_scores[s] for s in sids], dtype=float)
    diffs = cln_arr - inc_arr
    neg_diffs = -diffs  # Gaffke NI: H0: E[-(cln - inc)] >= margin

    ni_p = float(gaffke_p_upper(neg_diffs, margin, upper=1.0))
    ni_lcb = float(-gaffke_ucb(neg_diffs, alpha=alpha, upper=1.0, lower=-1.0))
    # Also compute exact Gaffke superiority p-value for H0: E[-(cln - inc)] >= 0.0
    sup_p = float(gaffke_p_upper(neg_diffs, 0.0, upper=1.0))
    boot_lo, boot_hi = paired_bootstrap_ci(diffs, n_boot=5000, alpha=alpha, seed=seed)

    return {
        "model_id": model_id,
        "returned_model_version": returned_ver,
        "model_aliased": aliased,
        "max_tokens": eff_max_tokens,
        "truncation_count": int(total_trunc),
        "provider": str(spec.get("provider", "")),
        "generation": str(spec.get("generation", "")),
        "tier": str(spec.get("tier", "")),
        "temperature_omitted": "temperature" not in dec_cfg,
        "slice": slice_label,
        "context_tokens": int(context_tokens),
        "n_sessions": len(sids),
        "incumbent_mean_score": round(float(np.mean(inc_arr)), 4),
        "cleaned_mean_score": round(float(np.mean(cln_arr)), 4),
        "mean_delta": round(float(np.mean(diffs)), 4),
        "bootstrap_ci95_low": boot_lo,
        "bootstrap_ci95_high": boot_hi,
        "gaffke_ni_lcb_95": round(ni_lcb, 4),
        "gaffke_ni_p": round(ni_p, 6),
        "gaffke_ni_passed": bool(ni_p < alpha),
        "gaffke_superiority_p": round(sup_p, 6),
        "actual_spend_usd": 0.0 if mode == "mock" else round(inc_cost + cln_cost, 6),
    }


def run_e4(
    *,
    mode: str = "mock",
    config_path: Path | str = DEFAULT_EXPERIMENTS_CONFIG,
    out_dir: Path | None = None,
    max_spend_usd: float | None = None,
) -> dict[str, Any]:
    cfg = load_experiments_config(config_path)
    g = cfg["global"]
    e4_cfg = cfg["experiments"]["e4_model_ladder"]

    models: list[str] = list(e4_cfg["models"])
    ctx_lengths: list[int] = [int(x) for x in e4_cfg["context_lengths_tokens"]]
    alpha = float(g["alpha"])
    margin = float(g["equivalence_margin"])
    budget_cap = float(
        max_spend_usd if max_spend_usd is not None else e4_cfg["budget_cap_usd"]
    )
    max_workers = int(g["max_workers_mock"] if mode == "mock" else g["max_workers_live"])

    ladder_dir = REPO_ROOT / g["generated_data_dir"] / "model_ladder"
    if not (ladder_dir / "l1_routing_prompts.jsonl").is_file():
        generate_all_benchmarks(config_path)

    l1_all = load_checkpoints_jsonl(ladder_dir / "l1_routing_prompts.jsonl")
    l2_by_len = {
        ctx_len: load_checkpoints_jsonl(
            ladder_dir / f"l2_checks_{ctx_len // 1000}k.jsonl"
        )
        for ctx_len in ctx_lengths
    }

    preflight = _estimate_ladder_live_usd(
        models,
        len(l1_all),
        int(e4_cfg["n_l2_checks"]),
        ctx_lengths,
        int(e4_cfg["live_l1_sample_per_model"]),
        dict(e4_cfg["live_l2_sample_per_length"]),
    )

    eff_out = (
        Path(out_dir)
        if out_dir is not None
        else REPO_ROOT / (g["results_dir_mock"] if mode == "mock" else g["results_dir_live"])
    )
    eff_out.mkdir(parents=True, exist_ok=True)
    cache_path = eff_out / "caches" / "e4_ladder_cache.sqlite"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    spend_tracker = SpendTracker(budget_usd=budget_cap)

    seed = int(g["seed"])
    rows: list[dict[str, Any]] = []
    for m_idx, model_id in enumerate(models):
        l1_cps = (
            l1_all
            if mode == "mock"
            else l1_all[: int(e4_cfg["live_l1_sample_per_model"])]
        )
        rows.append(
            _evaluate_arm_pair(
                model_id,
                "L1_routing",
                1000,
                l1_cps,
                mode=mode,
                alpha=alpha,
                margin=margin,
                cache_path=cache_path,
                spend_tracker=spend_tracker,
                max_workers=max_workers,
                seed=seed + m_idx * 10,
            )
        )
        live_l2_lim = int(e4_cfg["live_l2_sample_per_length"].get(model_id, 10))
        for c_idx, ctx_len in enumerate(ctx_lengths, 1):
            l2_cps = l2_by_len[ctx_len] if mode == "mock" else l2_by_len[ctx_len][:live_l2_lim]
            rows.append(
                _evaluate_arm_pair(
                    model_id,
                    f"L2_{ctx_len // 1000}k",
                    ctx_len,
                    l2_cps,
                    mode=mode,
                    alpha=alpha,
                    margin=margin,
                    cache_path=cache_path,
                    spend_tracker=spend_tracker,
                    max_workers=max_workers,
                    seed=seed + m_idx * 10 + c_idx,
                )
            )

    # Cross-cell Benjamini-Hochberg FDR adjustment across all E4 rows (SAP-compliant)
    if rows:
        ni_q = _benjamini_hochberg([float(r["gaffke_ni_p"]) for r in rows])
        sup_q = _benjamini_hochberg([float(r["gaffke_superiority_p"]) for r in rows])
        for row, qn, qs in zip(rows, ni_q, sup_q):
            row["gaffke_ni_q_bh"] = round(float(qn), 6)
            row["gaffke_superiority_q_bh"] = round(float(qs), 6)

    def _session_weighted_mean(subset: Sequence[dict[str, Any]], key: str) -> float:
        tot_n = sum(int(r["n_sessions"]) for r in subset)
        if tot_n <= 0:
            return 0.0
        return round(
            sum(float(r[key]) * int(r["n_sessions"]) for r in subset) / float(tot_n), 4
        )

    total_actual = round(sum(r["actual_spend_usd"] for r in rows), 6)
    gen_summary: dict[str, dict[str, Any]] = {}
    for gen in ("prior_gen", "late_2026"):
        g_l1 = [r for r in rows if r["generation"] == gen and r["slice"] == "L1_routing"]
        g_64 = [r for r in rows if r["generation"] == gen and r["slice"] == "L2_64k"]
        gen_summary[gen] = {
            "n_models": len({r["model_id"] for r in rows if r["generation"] == gen}),
            "l1_mean_delta": round(float(np.mean([r["mean_delta"] for r in g_l1])), 4)
            if g_l1
            else 0.0,
            "l1_session_weighted_delta": _session_weighted_mean(g_l1, "mean_delta"),
            "l2_64k_mean_incumbent": round(
                float(np.mean([r["incumbent_mean_score"] for r in g_64])), 4
            )
            if g_64
            else 0.0,
            "l2_64k_mean_cleaned": round(
                float(np.mean([r["cleaned_mean_score"] for r in g_64])), 4
            )
            if g_64
            else 0.0,
            "l2_64k_mean_delta": round(
                float(np.mean([r["mean_delta"] for r in g_64])), 4
            )
            if g_64
            else 0.0,
            "l2_64k_session_weighted_incumbent": _session_weighted_mean(
                g_64, "incumbent_mean_score"
            ),
            "l2_64k_session_weighted_cleaned": _session_weighted_mean(
                g_64, "cleaned_mean_score"
            ),
            "l2_64k_session_weighted_delta": _session_weighted_mean(g_64, "mean_delta"),
        }

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "experiment": "E4_model_ladder",
        "mode": mode,
        "models_evaluated": models,
        "per_model_decoding_configs": {
            m: get_model_decoding_config(m) for m in models
        },
        "context_lengths_tokens": ctx_lengths,
        "generational_persistence_h3b": gen_summary,
        "actual_spend_usd": 0.0 if mode == "mock" else total_actual,
        "preflight_live_estimate": {
            **preflight,
            "within_budget_cap": preflight["est_usd_mid_total"] <= budget_cap,
            "budget_cap_usd": budget_cap,
        },
        "rows": rows,
    }
    write_json(eff_out / "e4_model_ladder.json", payload)
    write_csv(eff_out / "e4_model_ladder.csv", rows)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Paper 3 E4 Model Ladder Benchmark.")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENTS_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-spend-usd", type=float, default=None)
    args = parser.parse_args(argv)
    res = run_e4(
        mode=args.mode,
        config_path=args.config,
        out_dir=args.out_dir,
        max_spend_usd=args.max_spend_usd,
    )
    l2_64 = [r for r in res["rows"] if r["slice"] == "L2_64k"]
    summary = ", ".join(
        f"{r['model_id'].split('/')[-1]}: {r['incumbent_mean_score']:.3f}->{r['cleaned_mean_score']:.3f}"
        for r in l2_64
    )
    print(
        f"[E4:{args.mode}] 64K context-rot recovery: {summary} | "
        f"preflight_live=${res['preflight_live_estimate']['est_usd_mid_total']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
