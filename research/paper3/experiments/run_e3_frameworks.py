"""E3: Zero-SDK 4-Framework End-to-End Pipeline Benchmark.

Runs all 4 production frameworks through the full PromptPrism Milestone 1-3 pipeline:
  ``import -> init (auto_slice) -> plan -> screen -> confirm -> verify-promotion (llm_calls == 0)``
Frameworks:
  1. Coding Agent (``SKILL.md`` + MCP ``tools.json`` + ``eval_rules.yaml``)
  2. Google ADK (``prompts/root_instructions.md`` + ``adk_memory.json`` + ADK Session JSONL)
  3. LangGraph / LangMem (``langmem_store.json`` + multi-node ``router``/``coder``/``reviewer`` LangSmith JSONL)
  4. Salesforce Agentforce (``OrderSupport.genAiPlugin-meta.xml`` + Data Cloud STDM JSONL/CSV)

Emits exact pre-flight live USD cost estimates (via ``AgentAudit.plan()``) + Tier-3 JSON & CSV.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent import (  # noqa: E402
    AgentAudit,
    EvidenceTier,
    SpendTracker,
    SurfaceType,
    import_adk_traces,
    import_agentforce_stdm,
    import_jsonl_transcripts,
    import_langgraph_traces,
    load_checkpoints_jsonl,
    lock_adk_routing_spans,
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
    filter_supported_kwargs,
    get_model_decoding_config,
    init_git_sandbox,
    inspect_sqlite_cache,
    load_experiments_config,
    resolve_model_pricing,
    verify_model_version_aliasing,
    write_csv,
    write_json,
)


def _run_single_framework(
    fw_key: str,
    fw_dir: Path,
    *,
    mode: str,
    live_model: str,
    equivalence_margin: float,
    n_sign_flip: int,
    max_workers: int,
    budget_cap: float,
    spend_tracker: SpendTracker | None,
    cache_dir: Path,
    seed: int,
) -> dict[str, Any]:
    work_dir = Path(tempfile.mkdtemp(prefix=f"p3_e3_{fw_key}_"))
    try:
        screen_cps = load_checkpoints_jsonl(fw_dir / "screen.jsonl")
        holdout_cps = load_checkpoints_jsonl(fw_dir / "holdout.jsonl")

        # 1. Re-verify native zero-SDK trace import stage directly on raw traces
        if fw_key == "coding_agent":
            raw_files = sorted((fw_dir / "raw_traces").glob("*.jsonl"))
            imp_rep = import_jsonl_transcripts(
                raw_files,
                tools_path=fw_dir / "tools.json",
                rules_path=fw_dir / "eval_rules.yaml",
            )
            sandbox_files = {
                "SKILL.md": (fw_dir / "SKILL.md").read_text(encoding="utf-8"),
                "tools.json": (fw_dir / "tools.json").read_text(encoding="utf-8"),
            }
            target_artifacts = ["SKILL.md"]
            surface = SurfaceType.SKILL_MD
        elif fw_key == "google_adk":
            imp_rep = import_adk_traces(
                fw_dir / "adk_sessions.jsonl",
                tools_path=fw_dir / "tools.json",
                rules_path=fw_dir / "eval_rules.yaml",
            )
            root_md = (fw_dir / "prompts" / "root_instructions.md").read_text(
                encoding="utf-8"
            )
            adk_mem = (fw_dir / "adk_memory.json").read_text(encoding="utf-8")
            # Confirm ADK routing span locker locks transfer_to_agent clauses cleanly
            routing_locks = lock_adk_routing_spans(
                "prompts/root_instructions.md", root_md
            )
            if not routing_locks:
                raise AssertionError("lock_adk_routing_spans returned 0 routing locks!")
            sandbox_files = {
                "prompts/root_instructions.md": root_md,
                "adk_memory.json": adk_mem,
            }
            target_artifacts = ["adk_memory.json"]
            surface = SurfaceType.ADK_MEMORY_JSON
        elif fw_key == "langgraph_langmem":
            imp_rep = import_langgraph_traces(
                fw_dir / "langsmith_runs.jsonl",
                tools_path=fw_dir / "tools.json",
                rules_path=fw_dir / "eval_rules.yaml",
            )
            sandbox_files = {
                "langmem_store.json": (fw_dir / "langmem_store.json").read_text(
                    encoding="utf-8"
                )
            }
            target_artifacts = ["langmem_store.json"]
            surface = SurfaceType.LANGMEM_STORE_JSON
        elif fw_key == "salesforce_agentforce":
            # Verify BOTH JSONL and CSV STDM import paths work cleanly
            imp_rep = import_agentforce_stdm(
                fw_dir / "stdm_traces.jsonl",
                tools_path=fw_dir / "tools.json",
                rules_path=fw_dir / "eval_rules.yaml",
            )
            imp_csv = import_agentforce_stdm(
                fw_dir / "stdm_traces.csv",
                tools_path=fw_dir / "tools.json",
                rules_path=fw_dir / "eval_rules.yaml",
            )
            if imp_csv.sessions_imported != 120:
                raise AssertionError(
                    f"Agentforce CSV STDM import expected 120 sessions, got {imp_csv.sessions_imported}"
                )
            sandbox_files = {
                "OrderSupport.genAiPlugin-meta.xml": (
                    fw_dir / "OrderSupport.genAiPlugin-meta.xml"
                ).read_text(encoding="utf-8")
            }
            target_artifacts = ["OrderSupport.genAiPlugin-meta.xml"]
            surface = SurfaceType.AGENTFORCE_XML
        else:
            raise ValueError(f"Unknown framework: {fw_key}")

        # 2. Init clean git sandbox & auto-slice campaign
        repo_dir, base_sha = init_git_sandbox(work_dir / "repo", sandbox_files)
        base_audit = AgentAudit.from_artifacts(
            repo_dir,
            target_artifacts,
            surface=surface,
            model_id=live_model,
            equivalence_margin=equivalence_margin,
            allow_uncovered_pruning=True,
        )
        dec_cfg = get_model_decoding_config(live_model)
        eff_max_tokens = int(dec_cfg.get("max_tokens", 512))
        eff_slice_id = (
            "router" if fw_key == "langgraph_langmem" else base_audit.campaign.slice_id
        )
        tuned_camp = base_audit.campaign.model_copy(
            update={
                "slice_id": eff_slice_id,
                "decoding_config": dec_cfg,
                "max_spend_usd": budget_cap,
                "max_workers": max_workers,
            }
        )
        audit = AgentAudit(repo_dir, tuned_camp)

        # 3. Plan (exact cache-aware pre-flight live USD estimate & attainable tier)
        plan_res = audit.plan(
            screen_cps,
            holdout=holdout_cps,
            round_id=f"e3_{fw_key}",
            max_spend_usd=budget_cap,
        )
        in_rate, out_rate = resolve_model_pricing(live_model)
        # Recompute exact USD from models.yaml pricing to handle late-2026 models cleanly
        scr_c = plan_res.screen_cost_estimate
        hld_c = plan_res.holdout_cost_estimate
        est_screen_mid = (
            scr_c.est_input_tokens * in_rate + scr_c.est_output_tokens * out_rate
        ) / 1_000_000.0
        est_holdout_mid = (
            (hld_c.est_input_tokens * in_rate + hld_c.est_output_tokens * out_rate)
            / 1_000_000.0
            if hld_c is not None
            else 0.0
        )
        est_screen_high = (
            scr_c.est_input_tokens * in_rate
            + scr_c.uncached_cells * eff_max_tokens * out_rate
        ) / 1_000_000.0
        est_holdout_high = (
            (
                hld_c.est_input_tokens * in_rate
                + hld_c.uncached_cells * eff_max_tokens * out_rate
            )
            / 1_000_000.0
            if hld_c is not None
            else 0.0
        )

        # 4. Screen -> Confirm -> Zero-LLM Verify-Promotion
        client: Any = (
            Paper3MockClient(model_id=f"mock/{live_model}")
            if mode == "mock"
            else build_live_client(live_model, dec_cfg)
        )
        out_art_dir = work_dir / "audit_out"
        cache_db = cache_dir / f"e3_{fw_key}_cache.sqlite"
        run_start_ts = datetime.now(timezone.utc).isoformat()
        screen_kwargs = filter_supported_kwargs(
            audit.screen,
            {
                "client": client,
                "mock": False,
                "out_dir": out_art_dir,
                "cache_db": cache_db,
                "n_sign_flip": n_sign_flip,
                "max_workers": max_workers,
                "round_id": f"e3_{fw_key}",
                "skip_triage": False,
                "seed": seed,
                "max_spend_usd": budget_cap,
                "spend_tracker": spend_tracker if mode == "live" else None,
            },
        )
        screen_res = audit.screen(screen_cps, **screen_kwargs)
        confirm_kwargs = filter_supported_kwargs(
            audit.confirm,
            {
                "patch": screen_res.patch,
                "base_ref": "HEAD",
                "client": client,
                "mock": False,
                "screen": screen_cps,
                "out_dir": out_art_dir,
                "cache_db": cache_db,
                "max_workers": max_workers,
                "max_spend_usd": budget_cap,
                "spend_tracker": spend_tracker if mode == "live" else None,
            },
        )
        verdict = audit.confirm(holdout_cps, **confirm_kwargs)
        verify_res = audit.verify_promotion(
            verdict,
            screen_res.patch,
            base_ref="HEAD",
            min_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        )

        if verify_res.llm_calls != 0:
            raise AssertionError(
                f"[{fw_key}] verify_promotion made {verify_res.llm_calls} LLM calls (expected 0)!"
            )

        if mode == "live":
            # Inspect the full framework cache (includes resumed cached rows from this uniform run)
            cache_stats = assert_zero_truncation(
                cache_db,
                since_ts=None,
                label=f"E3:{fw_key}",
                max_tool_truncation_rate=0.01,
                allow_prose_truncation=True,
            )
            alias_info = verify_model_version_aliasing(
                cache_db, live_model, since_ts=None, allow_alias=False
            )
        else:
            cache_stats = inspect_sqlite_cache(cache_db, since_ts=run_start_ts)
            alias_info = {
                "returned_model_version": f"mock/{live_model}",
                "aliased": False,
            }

        decisions_summary = {
            fs.factor_id: fs.decision.value for fs in screen_res.summary.factors
        }
        pruned_count = sum(
            1
            for fs in screen_res.summary.factors
            if fs.decision.value in ("SAFE_TO_PRUNE", "REMOVE_HARMFUL")
        )
        actual_cost = (
            0.0
            if mode == "mock"
            else round(
                screen_res.cost_usd + float(verdict.metadata.get("cost_usd", 0.0)), 6
            )
        )
        triage_rho = getattr(screen_res.summary, "rho_empirical", None)

        return {
            "framework": fw_key,
            "model_id": live_model,
            "returned_model_version": alias_info.get("returned_model_version"),
            "model_aliased": bool(alias_info.get("aliased", False)),
            "max_tokens": eff_max_tokens,
            "truncation_count": int(cache_stats.get("truncation_count", 0)),
            "prose_truncation_count": int(cache_stats.get("prose_truncation_count", 0)),
            "tool_truncation_count": int(cache_stats.get("tool_truncation_count", 0)),
            "tool_truncation_rate": float(cache_stats.get("tool_truncation_rate", 0.0)),
            "cache_total_rows": int(cache_stats.get("total_rows", 0)),
            "temperature_omitted": "temperature" not in dec_cfg,
            "rho_empirical": (
                round(float(triage_rho), 4) if triage_rho is not None else None
            ),
            "surface_type": surface.value,
            "source_format": imp_rep.source_format,
            "sessions_imported": imp_rep.sessions_imported,
            "n_screen_sessions": plan_res.n_screen_sessions,
            "n_holdout_sessions": plan_res.n_holdout_sessions,
            "num_factors": plan_res.num_factors,
            "num_locked_spans": len(audit.campaign.immutable_spans),
            "num_screening_arms": plan_res.num_arms,
            "design_plan_id": plan_res.design_plan_id,
            "attainable_tier": (
                plan_res.attainable_tier.value if plan_res.attainable_tier else ""
            ),
            "vertex_status": screen_res.vertex.status,
            "pruned_or_removed_factors": pruned_count,
            "token_delta": verdict.token_delta,
            "quality_delta": round(verdict.quality_delta, 4),
            "gaffke_ni_p": (
                round(float(verdict.noninferiority_p_value), 6)
                if verdict.noninferiority_p_value is not None
                else None
            ),
            "noninferiority_passed": verdict.noninferiority_passed,
            "safety_passed": verdict.safety_passed,
            "evidence_tier": verdict.evidence_tier.value,
            "promotable": verdict.promotable,
            "verified": verify_res.verified,
            "verify_llm_calls": verify_res.llm_calls,
            "base_commit_sha": base_sha[:12],
            "preflight_est_usd_mid": round(est_screen_mid + est_holdout_mid, 4),
            "preflight_est_usd_high": round(est_screen_high + est_holdout_high, 4),
            "actual_spend_usd": actual_cost,
            "factor_decisions": decisions_summary,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_e3(
    *,
    mode: str = "mock",
    config_path: Path | str = DEFAULT_EXPERIMENTS_CONFIG,
    out_dir: Path | None = None,
    max_spend_usd: float | None = None,
) -> dict[str, Any]:
    cfg = load_experiments_config(config_path)
    g = cfg["global"]
    e3_cfg = cfg["experiments"]["e3_frameworks"]
    live_model = str(e3_cfg["live_model"])
    budget_cap = float(
        max_spend_usd if max_spend_usd is not None else e3_cfg["budget_cap_usd"]
    )
    n_sign_flip = int(g["n_sign_flip_mock"] if mode == "mock" else g["n_sign_flip_live"])
    max_workers = int(g["max_workers_mock"] if mode == "mock" else g["max_workers_live"])
    seed = int(g["seed"])
    eq_margin = float(g["equivalence_margin"])

    fw_root = REPO_ROOT / g["generated_data_dir"] / "frameworks"
    if not (fw_root / "salesforce_agentforce" / "holdout.jsonl").is_file():
        generate_all_benchmarks(config_path)

    eff_out = (
        Path(out_dir)
        if out_dir is not None
        else REPO_ROOT / (g["results_dir_mock"] if mode == "mock" else g["results_dir_live"])
    )
    eff_out.mkdir(parents=True, exist_ok=True)
    cache_dir = eff_out / "caches"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fw_models = dict(e3_cfg.get("framework_models") or {})
    shared_spend_tracker = SpendTracker(budget_usd=budget_cap)
    fw_rows: list[dict[str, Any]] = []
    for fw_key in e3_cfg["frameworks"]:
        fw_model = str(fw_models.get(fw_key, live_model))
        fw_rows.append(
            _run_single_framework(
                fw_key,
                fw_root / fw_key,
                mode=mode,
                live_model=fw_model,
                equivalence_margin=eq_margin,
                n_sign_flip=n_sign_flip,
                max_workers=max_workers,
                budget_cap=budget_cap,
                spend_tracker=shared_spend_tracker,
                cache_dir=cache_dir,
                seed=seed,
            )
        )

    # Cross-framework Benjamini-Hochberg adjustment over Gaffke NI p-values (SAP-compliant)
    valid_ni_idx = [i for i, r in enumerate(fw_rows) if r["gaffke_ni_p"] is not None]
    if valid_ni_idx:
        q_vals = _benjamini_hochberg([float(fw_rows[i]["gaffke_ni_p"]) for i in valid_ni_idx])
        for i, qv in zip(valid_ni_idx, q_vals):
            fw_rows[i]["gaffke_ni_q_bh"] = round(float(qv), 6)
    for r in fw_rows:
        r.setdefault("gaffke_ni_q_bh", None)

    total_est_mid = round(sum(r["preflight_est_usd_mid"] for r in fw_rows), 4)
    total_est_high = round(sum(r["preflight_est_usd_high"] for r in fw_rows), 4)
    total_actual = round(sum(r["actual_spend_usd"] for r in fw_rows), 6)
    all_verified = all(r["verified"] and r["verify_llm_calls"] == 0 for r in fw_rows)

    csv_rows = [
        {k: v for k, v in r.items() if k != "factor_decisions"} for r in fw_rows
    ]
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "experiment": "E3_multi_framework_pipeline",
        "mode": mode,
        "live_model": live_model,
        "all_frameworks_verified_zero_llm": all_verified,
        "actual_spend_usd": 0.0 if mode == "mock" else total_actual,
        "preflight_live_estimate": {
            "model_id": live_model,
            "est_usd_mid_total": total_est_mid,
            "est_usd_high_total": total_est_high,
            "within_budget_cap": total_est_mid <= budget_cap,
            "budget_cap_usd": budget_cap,
        },
        "frameworks": fw_rows,
    }
    write_json(eff_out / "e3_frameworks.json", payload)
    write_csv(eff_out / "e3_frameworks.csv", csv_rows)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Paper 3 E3 Multi-Framework Benchmark.")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENTS_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-spend-usd", type=float, default=None)
    args = parser.parse_args(argv)
    res = run_e3(
        mode=args.mode,
        config_path=args.config,
        out_dir=args.out_dir,
        max_spend_usd=args.max_spend_usd,
    )
    summary = ", ".join(
        f"{r['framework']}(verified={r['verified']},llm={r['verify_llm_calls']},p={r['gaffke_ni_p']})"
        for r in res["frameworks"]
    )
    print(
        f"[E3:{args.mode}] {summary} | preflight_live=${res['preflight_live_estimate']['est_usd_mid_total']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
