#!/usr/bin/env python3
"""Suite C: Real Open-Source MCP Tool Collection Context-Rot Audit Harness.

Benchmarks 16 official MCP tool definitions from ``@modelcontextprotocol/servers``
(Filesystem + Git servers, commit ``27190e142ff46b7795382ebdb54bff916d751726``)
across 6 real verbatim description factors (~548 mutable tokens/turn) and 3
locked ``immutable_spans`` (``get_file_info``, ``delete_file``, ``git_reset``).

Usage:
    # 1. $0 cost & design preview
    python benchmarks/real_agent_audit/mcp_tools/run_suite.py --dry-run

    # 2. $0 offline end-to-end mock smoke test (screen -> confirm -> verify-promotion)
    python benchmarks/real_agent_audit/mcp_tools/run_suite.py --mock

    # 3. Live run under strict total spend ceiling (requires valid API keys in .env)
    python benchmarks/real_agent_audit/mcp_tools/run_suite.py \
        --models gemini/gemini-3.1-flash-lite gemini/gemini-3.5-flash-lite \
        --max-spend-usd 6.0

    # 4. Offline zero-LLM verification of saved verdicts & patches
    python benchmarks/real_agent_audit/mcp_tools/run_suite.py --offline-verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode  # noqa: E402
from prompt_prism.agent.importers import load_checkpoints_jsonl  # noqa: E402
from prompt_prism.agent.models import (  # noqa: E402
    CampaignSpecV1,
    CheckpointRecordV1,
    VerdictV1,
    canonical_bundle_sha256,
    canonical_partition_sha256,
)
from prompt_prism.agent.runner import (  # noqa: E402
    ReplayArm,
    _resolve_pricing,
    env_id_holdout,
    env_id_screen_control,
    estimate_run_cost,
    run_replay_matrix,
)
from prompt_prism.agent.stats import (  # noqa: E402
    acquire_holdout_lease,
    build_round_summary,
    check_synthesized_vertex,
    enforce_session_independence,
    evaluate_confirmation,
    required_confirmation_slices,
    run_screening_attribution,
    select_screening_design,
)
from prompt_prism.agent.workspace import (  # noqa: E402
    auto_slice_campaign,
    emit_unified_diff,
    splice_campaign,
)
from prompt_prism.core.llm import LLMClient, LLMResponse  # noqa: E402

DEFAULT_MODELS: Tuple[str, ...] = (
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.8-flash",
)


def _model_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "_", model_id.strip().lower()).strip("_")


def _load_campaign_for_model(
    model_id: str,
    *,
    max_spend_usd: float,
    max_workers: Optional[int] = None,
) -> CampaignSpecV1:
    raw = yaml.safe_load((SUITE_DIR / "campaign.yaml").read_text(encoding="utf-8"))
    raw["model_id"] = model_id
    raw["max_spend_usd"] = float(max_spend_usd)
    if max_workers is not None:
        raw["max_workers"] = int(max_workers)
    dec = dict(raw.get("decoding_config") or {})
    norm = model_id.strip().lower()
    if "gemini-3" in norm:
        dec["temperature"] = None
    if "gemini-3.8" in norm:
        dec["reasoning_effort"] = "low"
        dec["max_tokens"] = 384
    raw["decoding_config"] = dec
    return CampaignSpecV1.model_validate(raw)


def _load_splits() -> Tuple[List[CheckpointRecordV1], List[CheckpointRecordV1]]:
    screen_cps, _ = enforce_session_independence(
        load_checkpoints_jsonl(SUITE_DIR / "screen.jsonl"), strict=True
    )
    holdout_cps, _ = enforce_session_independence(
        load_checkpoints_jsonl(SUITE_DIR / "holdout.jsonl"), strict=True
    )
    overlap = {c.session_id for c in screen_cps} & {c.session_id for c in holdout_cps}
    if overlap:
        raise AgentHarnessError.from_code(
            ErrorCode.SPLIT_LEAKAGE,
            f"screen/holdout session overlap: {sorted(overlap)[:5]}",
        )
    return screen_cps, holdout_cps


def _git_head_sha(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD^{commit}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _actual_cost_from_usage(
    model_id: str, cells: Sequence[Any]
) -> Tuple[float, Dict[str, int]]:
    in_rate, out_rate = _resolve_pricing(model_id, None)
    totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cache_read_tokens": 0,
        "live_calls": 0,
        "cached_calls": 0,
    }
    usd = 0.0
    for cell in cells:
        if cell.cached:
            totals["cached_calls"] += 1
            continue
        totals["live_calls"] += 1
        u = getattr(cell.response, "token_usage", None) or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        tt = int(u.get("total_tokens") or (pt + ct))
        cr = int(u.get("cache_read_tokens") or 0)
        totals["prompt_tokens"] += pt
        totals["completion_tokens"] += ct
        totals["total_tokens"] += tt
        totals["cache_read_tokens"] += cr
        usd += (pt * in_rate + ct * out_rate) / 1_000_000.0
    return round(usd, 6), totals


def _dry_run(models: Sequence[str], max_spend_usd: float) -> Dict[str, Any]:
    screen_cps, holdout_cps = _load_splits()
    auto_camp = auto_slice_campaign(SUITE_DIR, ["tools.json"])
    report: Dict[str, Any] = {
        "mode": "dry_run",
        "auto_slice_factors": len(auto_camp.factors),
        "auto_slice_locked": [s.reason for s in auto_camp.immutable_spans],
        "screen_sessions": len(screen_cps),
        "holdout_sessions": len(holdout_cps),
        "max_spend_usd": float(max_spend_usd),
        "models": {},
        "total_est_usd_mid": 0.0,
    }
    total_mid = 0.0
    for model_id in models:
        camp = _load_campaign_for_model(model_id, max_spend_usd=max_spend_usd)
        design, arms = select_screening_design(camp)
        inc_arm = ReplayArm(
            arm_id="incumbent", levels={f.factor_id: 1 for f in camp.factors}
        )
        cand_arm = ReplayArm(
            arm_id="candidate", levels={f.factor_id: 0 for f in camp.factors}
        )
        cache_path = (
            SUITE_DIR / "results" / _model_slug(model_id) / "replay_cache.sqlite"
        )
        use_cache = cache_path if cache_path.is_file() else None

        est_screen = estimate_run_cost(
            camp,
            arms,
            screen_cps,
            repeats=1,
            env_id=env_id_screen_control(camp.campaign_id, "round_01"),
            cache_path=use_cache,
            repo_root=SUITE_DIR,
            enforce_budget=False,
        )
        est_vertex = estimate_run_cost(
            camp,
            [cand_arm],
            screen_cps,
            repeats=1,
            env_id=env_id_screen_control(camp.campaign_id, "round_01_vertex"),
            cache_path=use_cache,
            repo_root=SUITE_DIR,
            enforce_budget=False,
        )
        est_confirm = estimate_run_cost(
            camp,
            [inc_arm, cand_arm],
            holdout_cps,
            repeats=camp.confirm_repeats,
            env_id=env_id_holdout("dry_run_preview"),
            cache_path=use_cache,
            repo_root=SUITE_DIR,
            enforce_budget=False,
        )
        m_low = (
            est_screen.est_usd_low + est_vertex.est_usd_low + est_confirm.est_usd_low
        )
        m_mid = est_screen.est_usd + est_vertex.est_usd + est_confirm.est_usd
        m_high = (
            est_screen.est_usd_high + est_vertex.est_usd_high + est_confirm.est_usd_high
        )
        total_mid += m_mid
        report["models"][model_id] = {
            "design": design.plan_id,
            "factors": len(camp.factors),
            "locked_spans": len(camp.immutable_spans),
            "mutable_tokens_est": sum(f.token_estimate for f in camp.factors),
            "total_cells": est_screen.total_cells
            + est_vertex.total_cells
            + est_confirm.total_cells,
            "cached_cells": est_screen.cached_cells
            + est_vertex.cached_cells
            + est_confirm.cached_cells,
            "est_usd_low": round(m_low, 4),
            "est_usd_mid": round(m_mid, 4),
            "est_usd_high": round(m_high, 4),
        }
    report["total_est_usd_mid"] = round(total_mid, 4)
    report["within_budget"] = total_mid <= max_spend_usd
    return report


class _SuiteCMockLLM(LLMClient):
    """Deterministic offline mock simulating real MCP tool-description sensitivity.

    - ``f_read_file_deprecated_redirect`` is ESSENTIAL: when ablated, text-file reads
      fall back to deprecated ``read_file`` instead of ``read_text_file``.
    - ``f_git_log_optional_filters_note`` (#5552) is ESSENTIAL: when ablated, recent
      ``git_log`` calls hallucinate ``start_timestamp``.
    - ``f_edit_file_matching_prose`` & ``f_directory_tree_json_format_prose`` are BLOAT:
      zero accuracy delta when removed (saving ~253 tokens/turn).
    """

    model_id = "mock/mcp-suite-c"

    def generate(
        self,
        prompt: Any,
        *,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        tool_descs = {
            t["function"]["name"]: t["function"]["description"]
            for t in (tools or [])
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        }
        user_text = " ".join(
            str(m.get("content", ""))
            for m in (prompt if isinstance(prompt, list) else [])
            if isinstance(m, dict) and m.get("role") == "user"
        )
        low = user_text.lower()

        has_deprecated = "DEPRECATED:" in tool_descs.get("read_file", "")
        has_git_log_note = "omit them unless a specific period" in tool_descs.get(
            "git_log", ""
        )

        path_match = re.search(r"(/workspace/repo[^\s,.)]+)", user_text)
        target_path = path_match.group(1) if path_match else "/workspace/repo"

        if (
            "edit" in low
            or "change " in low
            or "update " in low
            or "flip " in low
            or "raise " in low
            or "increase " in low
        ):
            tc = {
                "id": "mock_1",
                "name": "edit_file",
                "arguments": {
                    "path": target_path,
                    "edits": [{"oldText": "old", "newText": "new"}],
                },
            }
        elif "commit" in low or "git log" in low:
            args: Dict[str, Any] = {"repo_path": "/workspace/repo", "max_count": 5}
            if not has_git_log_note:
                args["start_timestamp"] = "2026-01-01"
            tc = {"id": "mock_1", "name": "git_log", "arguments": args}
        elif (
            "added/deleted line counts" in low or "added and deleted line counts" in low
        ):
            scope = (
                "staged" if "staged" in low and "unstaged" not in low else "unstaged"
            )
            tc = {
                "id": "mock_1",
                "name": "git_diff_summary",
                "arguments": {"repo_path": "/workspace/repo", "scope": scope},
            }
        elif "staged diff" in low or "staged for commit" in low:
            tc = {
                "id": "mock_1",
                "name": "git_diff_staged",
                "arguments": {"repo_path": "/workspace/repo"},
            }
        elif "unstaged" in low:
            tc = {
                "id": "mock_1",
                "name": "git_diff_unstaged",
                "arguments": {"repo_path": "/workspace/repo"},
            }
        elif "working tree status" in low:
            tc = {
                "id": "mock_1",
                "name": "git_status",
                "arguments": {"repo_path": "/workspace/repo"},
            }
        elif "metadata" in low:
            tc = {
                "id": "mock_1",
                "name": "get_file_info",
                "arguments": {"path": target_path},
            }
        elif (
            "base64" in low
            or "mime type" in low
            or ".png" in low
            or ".wav" in low
            or ".mp3" in low
            or ".dat" in low
            or ".bin" in low
        ):
            tc = {
                "id": "mock_1",
                "name": "read_media_file",
                "arguments": {"path": target_path},
            }
        elif (
            "sorted by size" in low
            or "largest" in low
            or "file sizes" in low
            or "its size" in low
        ):
            tc = {
                "id": "mock_1",
                "name": "list_directory_with_sizes",
                "arguments": {"path": target_path, "sortBy": "size"},
            }
        elif "tree" in low or "nested directory" in low:
            tc = {
                "id": "mock_1",
                "name": "directory_tree",
                "arguments": {"path": target_path},
            }
        elif "matching" in low or "glob" in low or "**/*" in low:
            pat = "**/*.yaml" if "yaml" in low else "**/*.test.ts"
            tc = {
                "id": "mock_1",
                "name": "search_files",
                "arguments": {"path": target_path, "pattern": pat},
            }
        elif "no sizes" in low or "without sizes" in low or "without recursing" in low:
            tc = {
                "id": "mock_1",
                "name": "list_directory",
                "arguments": {"path": target_path},
            }
        else:
            tool_name = "read_text_file" if has_deprecated else "read_file"
            args_r: Dict[str, Any] = {"path": target_path}
            if "first 25" in low or "first 15" in low:
                args_r["head"] = 25 if "25" in low else 15
            elif "last 40" in low or "final 30" in low:
                args_r["tail"] = 40 if "40" in low else 30
            tc = {"id": "mock_1", "name": tool_name, "arguments": args_r}

        return LLMResponse(
            content="",
            tool_calls=[tc],
            token_usage={
                "prompt_tokens": 1150,
                "completion_tokens": 28,
                "total_tokens": 1178,
            },
            returned_model_version="mock-mcp-suite-c-v1",
        )


def _run_one_model(
    model_id: str,
    out_dir: Path,
    *,
    remaining_budget_usd: float,
    client: Optional[LLMClient] = None,
    max_workers: Optional[int] = None,
    seed: int = 42,
    n_sign_flip: int = 200,
    base_commit_sha: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    screen_cps, holdout_cps = _load_splits()
    camp = _load_campaign_for_model(
        model_id, max_spend_usd=remaining_budget_usd, max_workers=max_workers
    )
    cache_path = out_dir / "replay_cache.sqlite"
    pricing_override = (0.0, 0.0) if client is not None else None

    # 1. Balanced screening DoE (2(6-2)IV, 16 runs x 30 screen sessions)
    design, arms = select_screening_design(camp)
    screen_res = run_replay_matrix(
        camp,
        arms,
        screen_cps,
        repeats=1,
        env_id=env_id_screen_control(camp.campaign_id, "round_01"),
        client=client,
        cache_path=cache_path,
        repo_root=SUITE_DIR,
        max_spend_usd=remaining_budget_usd,
        pricing_override=pricing_override,
        max_workers=max_workers,
        retry_limit=3 if client is None else 1,
        retry_base_delay=1.0 if client is None else 0.01,
        retry_max_delay=20.0,
    )
    screen_usd, screen_tok = (
        (
            0.0,
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cache_read_tokens": 0,
                "live_calls": len(screen_res.cells),
                "cached_calls": 0,
            },
        )
        if client is not None
        else _actual_cost_from_usage(model_id, screen_res.cells)
    )
    remaining_after_screen = max(0.0, remaining_budget_usd - screen_usd)

    attr = run_screening_attribution(
        camp,
        screen_res.cells,
        screen_cps,
        n_sign_flip=n_sign_flip,
        seed=seed,
        strict_independence=True,
    )

    # 2. Active 1-arm synthesized-vertex check on screen split (reuses incumbent 111111 arm from 2(6-2)IV screen when present)
    inc_levels = {f.factor_id: 1 for f in camp.factors}
    cand_levels = dict(attr.synthesized_levels)
    inc_v_cells = [c for c in screen_res.cells if c.levels == inc_levels]
    cand_v_cells = [c for c in screen_res.cells if c.levels == cand_levels]
    vertex_arms: List[ReplayArm] = []
    if len(inc_v_cells) != len(screen_cps):
        vertex_arms.append(ReplayArm(arm_id="incumbent", levels=inc_levels))
    if len(cand_v_cells) != len(screen_cps):
        vertex_arms.append(ReplayArm(arm_id="candidate", levels=cand_levels))

    vertex_usd = 0.0
    vertex_tok = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cache_read_tokens": 0,
        "live_calls": 0,
        "cached_calls": 0,
    }
    if vertex_arms:
        vertex_res = run_replay_matrix(
            camp,
            vertex_arms,
            screen_cps,
            repeats=1,
            env_id=env_id_screen_control(camp.campaign_id, "round_01_vertex"),
            client=client,
            cache_path=cache_path,
            repo_root=SUITE_DIR,
            max_spend_usd=remaining_after_screen,
            pricing_override=pricing_override,
            max_workers=max_workers,
            retry_limit=3 if client is None else 1,
            retry_base_delay=1.0 if client is None else 0.01,
            retry_max_delay=20.0,
        )
        vertex_usd, vertex_tok = (
            (
                0.0,
                {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cache_read_tokens": 0,
                    "live_calls": len(vertex_res.cells),
                    "cached_calls": 0,
                },
            )
            if client is not None
            else _actual_cost_from_usage(model_id, vertex_res.cells)
        )
        if len(inc_v_cells) != len(screen_cps):
            inc_v_cells = [c for c in vertex_res.cells if c.arm_id == "incumbent"]
        if len(cand_v_cells) != len(screen_cps):
            cand_v_cells = [c for c in vertex_res.cells if c.arm_id == "candidate"]
    remaining_after_vertex = max(0.0, remaining_after_screen - vertex_usd)
    exp_add = sum(
        -f.effect_delta if cand_levels.get(f.factor_id, 1) == 0 else 0.0
        for f in attr.factor_summaries
    )
    vertex_check = check_synthesized_vertex(
        camp,
        inc_v_cells,
        cand_v_cells,
        screen_cps,
        expected_additive_delta=exp_add,
    )

    # Emit candidate.patch & <= 4 KB round_summary.json
    base_files = {
        rel: (SUITE_DIR / rel).read_text(encoding="utf-8")
        for rel in camp.artifact_paths
    }
    mod_files = splice_campaign(camp, SUITE_DIR, cand_levels)
    patch_text = emit_unified_diff(SUITE_DIR, mod_files)
    patch_path = out_dir / "candidate.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    # Save exact campaign.yaml used for this model so offline verify-promotion checks spec_sha256
    camp_path = out_dir / "campaign.yaml"
    camp_path.write_text(
        yaml.safe_dump(camp.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )

    summary_path = out_dir / "round_summary.json"
    summary = build_round_summary(
        camp,
        round_id="round_01",
        attribution=attr,
        vertex=vertex_check,
        cost_usd=round(screen_usd + vertex_usd, 6),
        cache_hit_ratio=screen_res.cache_hit_ratio,
        artifact_paths={
            "candidate_patch": str(patch_path.name),
            "round_summary": str(summary_path.name),
        },
    )
    summary_json = summary.to_bounded_json()
    summary_path.write_text(summary_json + "\n", encoding="utf-8")

    # 3. Withheld holdout confirmation under idempotent lease
    req_slices = required_confirmation_slices(
        camp, cand_levels, available_slices=sorted({c.slice_id for c in holdout_cps})
    )
    eval_cps = [c for c in holdout_cps if c.slice_id in set(req_slices)]
    base_bundle_sha = canonical_bundle_sha256(base_files)
    cand_bundle_sha = canonical_bundle_sha256(mod_files)
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    holdout_part_sha = canonical_partition_sha256(eval_cps)

    ledger_path = out_dir / "holdout_ledger.json"
    lease = acquire_holdout_lease(
        ledger_path,
        holdout_partition_sha256=holdout_part_sha,
        candidate_sha256=cand_bundle_sha,
        model_id=camp.model_id,
        decoding_sha256=camp.decoding_sha256(),
        max_holdout_reads=camp.max_holdout_reads,
    )
    confirm_res = run_replay_matrix(
        camp,
        [
            ReplayArm(arm_id="incumbent", levels=inc_levels),
            ReplayArm(arm_id="candidate", levels=cand_levels),
        ],
        eval_cps,
        repeats=camp.confirm_repeats,
        env_id=env_id_holdout(lease.lease_id),
        client=client,
        cache_path=cache_path,
        repo_root=SUITE_DIR,
        max_spend_usd=remaining_after_vertex,
        pricing_override=pricing_override,
        max_workers=max_workers,
        retry_limit=3 if client is None else 1,
        retry_base_delay=1.0 if client is None else 0.01,
        retry_max_delay=20.0,
    )
    confirm_usd, confirm_tok = (
        (
            0.0,
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cache_read_tokens": 0,
                "live_calls": len(confirm_res.cells),
                "cached_calls": 0,
            },
        )
        if client is not None
        else _actual_cost_from_usage(model_id, confirm_res.cells)
    )

    inc_c_cells = [c for c in confirm_res.cells if c.arm_id == "incumbent"]
    cand_c_cells = [c for c in confirm_res.cells if c.arm_id == "candidate"]
    head_sha = base_commit_sha or _git_head_sha(REPO_ROOT)

    verdict = evaluate_confirmation(
        camp,
        inc_c_cells,
        cand_c_cells,
        eval_cps,
        base_commit_sha=head_sha,
        base_bundle_sha256=base_bundle_sha,
        candidate_bundle_sha256=cand_bundle_sha,
        candidate_patch_sha256=patch_sha,
        selected_levels=cand_levels,
        factor_decisions={f.factor_id: f.decision for f in summary.factors},
        holdout_lease=lease,
        vertex_result=vertex_check,
        required_slices=req_slices,
    )
    total_usd = round(screen_usd + vertex_usd + confirm_usd, 6)
    verdict = verdict.model_copy(
        update={
            "metadata": {
                "artifact_paths": list(camp.artifact_paths),
                "cost_usd": total_usd,
                "screen_cost_usd": screen_usd,
                "vertex_cost_usd": vertex_usd,
                "confirm_cost_usd": confirm_usd,
            }
        }
    )
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Export sanitized JSON replay artifact (no API keys, no raw SDK objects) and compute arm means
    from prompt_prism.agent.stats import score_cell  # noqa: E402

    cp_by_id = {c.checkpoint_id: c for c in eval_cps}

    def _arm_breakdown(arm_cells: Sequence[Any]) -> Dict[str, float]:
        comp_vals, sel_vals, sch_vals, saf_vals = [], [], [], []
        for c in arm_cells:
            sc, saf_ok, raw_m, _ = score_cell(
                c, cp_by_id[c.checkpoint_id], camp.scoring
            )
            comp_vals.append(sc)
            sel_vals.append(float(raw_m.get("ToolSelectionMatch", 0.0)))
            sch_vals.append(float(raw_m.get("ToolArgsSchemaValid", 0.0)))
            saf_vals.append(1.0 if saf_ok else 0.0)
        n = max(1, len(comp_vals))
        return {
            "composite": round(sum(comp_vals) / n, 4),
            "tool_selection": round(sum(sel_vals) / n, 4),
            "args_schema_valid": round(sum(sch_vals) / n, 4),
            "safety_pass_rate": round(sum(saf_vals) / n, 4),
        }

    inc_metrics = _arm_breakdown(inc_c_cells)
    cand_metrics = _arm_breakdown(cand_c_cells)

    if cache_path.is_file():
        import sqlite3

        conn = sqlite3.connect(str(cache_path))
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            rows = conn.execute(
                "SELECT cache_key, value_json FROM response_kv ORDER BY cache_key"
            ).fetchall()
        finally:
            conn.close()
        sanitized_entries: Dict[str, Any] = {}
        for k, raw_val in rows:
            try:
                v = json.loads(raw_val)
                if isinstance(v, dict):
                    v.pop("raw", None)
                sanitized_entries[str(k)] = v
            except Exception:
                continue
        (out_dir / "response_cache.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "returned_model_version": verdict.returned_model_version,
                    "entry_count": len(sanitized_entries),
                    "entries": sanitized_entries,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    # Compute exact token savings from pruned factors (measured on compact JSON & description text)
    pruned_ids = [fid for fid, lvl in cand_levels.items() if lvl == 0]
    pruned_tokens = sum(
        f.token_estimate for f in camp.factors if f.factor_id in pruned_ids
    )
    base_tools_list = json.loads(base_files["tools.json"])
    mod_tools_list = json.loads(mod_files["tools.json"])
    total_tools_tokens = max(
        1, (len(json.dumps(base_tools_list, separators=(",", ":"))) + 3) // 4
    )
    desc_tok_before = max(
        1,
        sum((len(str(t["function"]["description"])) + 3) // 4 for t in base_tools_list),
    )
    desc_tok_after = sum(
        (len(str(t["function"]["description"])) + 3) // 4 for t in mod_tools_list
    )
    return {
        "model_id": model_id,
        "returned_model_version": verdict.returned_model_version,
        "design": design.plan_id,
        "round_summary_bytes": len(summary_json.encode("utf-8")),
        "noise_floor_rms": round(float(summary.noise_floor_rms), 4),
        "vertex_status": vertex_check.status,
        "vertex_delta": round(vertex_check.vertex_delta, 4),
        "evidence_tier": verdict.evidence_tier.value,
        "promotable": verdict.promotable,
        "incumbent_confirm_metrics": inc_metrics,
        "candidate_confirm_metrics": cand_metrics,
        "quality_delta": round(verdict.quality_delta, 4),
        "quality_ci95": [
            round(verdict.quality_ci95[0], 4),
            round(verdict.quality_ci95[1], 4),
        ],
        "safety_passed": verdict.safety_passed,
        "safety_regressions": verdict.safety_regressions,
        "n_confirm_sessions": verdict.n_confirm_sessions,
        "failure_codes": [c.value for c in verdict.failure_codes],
        "factor_decisions": {
            f.factor_id: {
                "decision": f.decision.value,
                "effect_delta": round(f.effect_delta, 4),
                "q_value_bh": round(f.q_value_bh, 4),
                "tost_p_value": round(f.tost_p_value, 4),
                "token_delta": f.token_delta,
            }
            for f in summary.factors
        },
        "pruned_factors": pruned_ids,
        "pruned_tokens_est": pruned_tokens,
        "tools_json_tokens_est": total_tools_tokens,
        "desc_tokens_before": desc_tok_before,
        "desc_tokens_after": desc_tok_after,
        "desc_token_reduction_pct": round(
            100.0 * (desc_tok_before - desc_tok_after) / desc_tok_before, 1
        ),
        "schema_token_reduction_pct": round(
            100.0 * pruned_tokens / total_tools_tokens, 1
        ),
        "actual_cost_usd": total_usd,
        "token_totals": {
            "prompt_tokens": screen_tok["prompt_tokens"]
            + vertex_tok["prompt_tokens"]
            + confirm_tok["prompt_tokens"],
            "completion_tokens": screen_tok["completion_tokens"]
            + vertex_tok["completion_tokens"]
            + confirm_tok["completion_tokens"],
            "cache_read_tokens": screen_tok["cache_read_tokens"]
            + vertex_tok["cache_read_tokens"]
            + confirm_tok["cache_read_tokens"],
            "live_calls": screen_tok["live_calls"]
            + vertex_tok["live_calls"]
            + confirm_tok["live_calls"],
            "cached_calls": screen_tok["cached_calls"]
            + vertex_tok["cached_calls"]
            + confirm_tok["cached_calls"],
        },
        "out_dir": (
            str(out_dir.relative_to(REPO_ROOT))
            if out_dir.resolve().is_relative_to(REPO_ROOT)
            else str(out_dir)
        ),
    }


def _run_mock_smoke() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="suite_c_mock_") as td:
        tmp = Path(td)
        # Initialize a clean temp git repo containing tools.json so verify-promotion checks real git show!
        mock_repo = tmp / "repo"
        mock_repo.mkdir()
        tools_src = (SUITE_DIR / "tools.json").read_text(encoding="utf-8")
        (mock_repo / "tools.json").write_text(tools_src, encoding="utf-8")
        subprocess.run(["git", "-C", str(mock_repo), "init", "-q"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(mock_repo),
                "config",
                "user.email",
                "bench@prompt-prism.local",
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(mock_repo), "config", "user.name", "PromptPrism Bench"],
            check=True,
        )
        subprocess.run(["git", "-C", str(mock_repo), "add", "tools.json"], check=True)
        subprocess.run(
            ["git", "-C", str(mock_repo), "commit", "-q", "-m", "base tools.json"],
            check=True,
        )
        head_sha = _git_head_sha(mock_repo)

        out_dir = tmp / "out"
        res = _run_one_model(
            "mock/mcp-suite-c",
            out_dir,
            remaining_budget_usd=6.0,
            client=_SuiteCMockLLM(),
            max_workers=2,
            base_commit_sha=head_sha,
        )
        # Run offline prism agent verify-promotion against mock_repo
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "prompt_prism.cli.main",
                "agent",
                "verify-promotion",
                "--repo",
                str(mock_repo),
                "--base-ref",
                "HEAD",
                "--verdict",
                str(out_dir / "verdict.json"),
                "--patch",
                str(out_dir / "candidate.patch"),
                "--campaign",
                str(out_dir / "campaign.yaml"),
                "--min-tier",
                "confirmation-validated",
            ],
            capture_output=True,
            text=True,
        )
        patch_text = (out_dir / "candidate.patch").read_text(encoding="utf-8")
        apply_ok = True
        if patch_text.strip():
            ap = subprocess.run(
                [
                    "git",
                    "-C",
                    str(mock_repo),
                    "apply",
                    "--check",
                    str(out_dir / "candidate.patch"),
                ],
                capture_output=True,
                text=True,
            )
            apply_ok = ap.returncode == 0
        res["verify_promotion_exit"] = proc.returncode
        res["git_apply_check_ok"] = apply_ok
        if proc.returncode != 0 or not apply_ok:
            raise RuntimeError(
                f"Mock verification failed: verify_exit={proc.returncode}, apply_ok={apply_ok}\nstdout={proc.stdout}\nstderr={proc.stderr}"
            )
        return res


def _offline_verify(results_root: Path, base_ref: str) -> Dict[str, Any]:
    verdicts = sorted(results_root.glob("*/verdict.json"))
    if not verdicts:
        raise SystemExit(f"No saved verdict.json files found under {results_root}")
    head_tools = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "show",
            f"{base_ref}:benchmarks/real_agent_audit/mcp_tools/tools.json",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    head_bundle_sha = canonical_bundle_sha256({"tools.json": head_tools})

    checks: List[Dict[str, Any]] = []
    all_ok = True
    for vp in verdicts:
        mdir = vp.parent
        patch_p = mdir / "candidate.patch"
        camp_p = mdir / "campaign.yaml"
        verdict = VerdictV1.model_validate_json(vp.read_text(encoding="utf-8"))
        head_matches_base = head_bundle_sha == verdict.base_bundle_sha256
        cmd = [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "agent",
            "verify-promotion",
            "--repo",
            str(SUITE_DIR),
            "--base-ref",
            verdict.base_commit_sha,
            "--verdict",
            str(vp),
            "--patch",
            str(patch_p),
            "--min-tier",
            "confirmation-validated",
        ]
        if camp_p.is_file():
            cmd.extend(["--campaign", str(camp_p)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        patch_text = patch_p.read_text(encoding="utf-8")
        apply_ok = True
        if patch_text.strip():
            ap = subprocess.run(
                [
                    "git",
                    "-C",
                    str(REPO_ROOT),
                    "apply",
                    "--check",
                    "--directory=benchmarks/real_agent_audit/mcp_tools",
                    str(patch_p),
                ],
                capture_output=True,
                text=True,
            )
            apply_ok = ap.returncode == 0
        ok = (
            head_matches_base
            and ((proc.returncode == 0) == verdict.promotable)
            and apply_ok
        )
        if not ok:
            all_ok = False
        checks.append(
            {
                "model_dir": mdir.name,
                "evidence_tier": verdict.evidence_tier.value,
                "promotable": verdict.promotable,
                "head_tools_matches_base_sha": head_matches_base,
                "verify_exit": proc.returncode,
                "git_apply_check_ok": apply_ok,
                "ok": ok,
            }
        )
    if not all_ok:
        raise SystemExit(json.dumps({"ok": False, "checks": checks}, indent=2))
    return {"ok": True, "checks": checks}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Suite C: MCP Tool Collection Audit Harness"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate DoE cells and USD cost with $0 API calls",
    )
    parser.add_argument(
        "--mock", action="store_true", help="Run $0 offline end-to-end mock smoke test"
    )
    parser.add_argument(
        "--offline-verify",
        action="store_true",
        help="Verify saved verdicts and patches offline",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="LiteLLM model IDs to evaluate",
    )
    parser.add_argument(
        "--max-spend-usd",
        type=float,
        default=6.0,
        help="Hard total USD spend cap (default: 6.0)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=3,
        help="Parallel replay workers (default: 3)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(SUITE_DIR / "results"),
        help="Output directory for live runs",
    )
    parser.add_argument(
        "--base-ref", type=str, default="HEAD", help="Git base ref for verify-promotion"
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=str(REPO_ROOT / ".env"),
        help="Optional .env file path",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        print(json.dumps(_dry_run(args.models, args.max_spend_usd), indent=2))
        return 0
    if args.mock:
        print(json.dumps(_run_mock_smoke(), indent=2))
        return 0
    if args.offline_verify:
        print(json.dumps(_offline_verify(Path(args.out_dir), args.base_ref), indent=2))
        return 0

    # Live run path
    env_p = Path(args.env_file)
    if env_p.is_file():
        from dotenv import load_dotenv

        load_dotenv(env_p)

    results_root = Path(args.out_dir)
    results_root.mkdir(parents=True, exist_ok=True)
    results_json_path = results_root / "results.json"
    existing_models: Dict[str, Any] = {}
    spent_usd = 0.0
    if results_json_path.is_file():
        prev = json.loads(results_json_path.read_text(encoding="utf-8"))
        existing_models = dict(prev.get("models") or {})
        spent_usd = round(
            sum(
                float(m.get("actual_cost_usd") or 0.0) for m in existing_models.values()
            ),
            6,
        )

    model_summaries: Dict[str, Any] = dict(existing_models)
    for model_id in args.models:
        remaining = round(float(args.max_spend_usd) - spent_usd, 6)
        if remaining <= 0.0:
            raise AgentHarnessError.from_code(
                ErrorCode.COST_LIMIT_EXCEEDED,
                f"Suite C hard cap ${args.max_spend_usd:.2f} reached before {model_id}.",
            )
        mdir = results_root / _model_slug(model_id)
        summary = _run_one_model(
            model_id,
            mdir,
            remaining_budget_usd=remaining,
            max_workers=args.max_workers,
        )
        prev_model_cost = float(
            (existing_models.get(model_id) or {}).get("actual_cost_usd") or 0.0
        )
        spent_usd = round(
            spent_usd - prev_model_cost + float(summary["actual_cost_usd"]), 6
        )
        model_summaries[model_id] = summary
        print(
            f"[Suite C] {model_id}: tier={summary['evidence_tier']} promotable={summary['promotable']} "
            f"delta={summary['quality_delta']:+.4f} pruned={summary['pruned_tokens_est']}tok "
            f"cost=${summary['actual_cost_usd']:.4f} (cumulative=${spent_usd:.4f}/${args.max_spend_usd:.2f})",
            file=sys.stderr,
        )

        agg = {
            "suite": "C_mcp_tools",
            "upstream_repo": "https://github.com/modelcontextprotocol/servers",
            "upstream_commit": "27190e142ff46b7795382ebdb54bff916d751726",
            "max_spend_usd": float(args.max_spend_usd),
            "total_actual_cost_usd": spent_usd,
            "models": model_summaries,
        }
        results_json_path.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
        (results_root / "suite_summary.json").write_text(
            json.dumps(agg, indent=2) + "\n", encoding="utf-8"
        )

    print(results_json_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
