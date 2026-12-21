#!/usr/bin/env python3
"""Benchmark Suite B runner: Real open-source AGENTS.md / CLAUDE.md templates across Gemini & Claude.

Supports four execution modes:
  --dry-run          $0 API spend: cache-aware pre-flight token & USD bounds per target/model.
  --mock             $0 API spend: deterministic offline smoke test exercising the full pipeline.
  --live             Live Gemini + Claude runs via LiteLLMClient + WAL ResponseCache with hard USD cap.
  --offline-verify   $0 API spend: verifies committed verdict.json, candidate.patch, locklist, and
                     results.json offline using ``prism agent verify-promotion`` and ``git apply --check``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent.importers import load_checkpoints_jsonl  # noqa: E402
from prompt_prism.agent.models import (  # noqa: E402
    CampaignSpecV1,
    EvidenceTier,
    FactorDecision,
    RoundSummaryV1,
    VerdictV1,
    canonical_bundle_sha256,
    canonical_partition_sha256,
)
from prompt_prism.agent.runner import (  # noqa: E402
    FALLBACK_PRICING_PER_1M,
    ReplayArm,
    ReplayCellResult,
    _resolve_pricing,
    env_id_holdout,
    env_id_incumbent_triage,
    env_id_screen_control,
    estimate_run_cost,
    run_replay_matrix,
)
from prompt_prism.agent.stats import (  # noqa: E402
    VertexCheckResult,
    acquire_holdout_lease,
    build_round_summary,
    check_synthesized_vertex,
    enforce_session_independence,
    evaluate_confirmation,
    required_confirmation_slices,
    run_screening_attribution,
    select_screening_design,
    triage_incumbent_flakiness,
)
from prompt_prism.agent.workspace import (  # noqa: E402
    emit_unified_diff,
    splice_campaign,
    validate_locklist,
)
from prompt_prism.core.llm import CallableLLM, LLMClient, LLMResponse  # noqa: E402

TARGETS: Dict[str, Dict[str, Any]] = {
    "claude_cookbooks": {
        "dir": SUITE_DIR / "claude_cookbooks",
        "artifact": "CLAUDE.md",
        "source_repo": "anthropics/claude-cookbooks",
        "source_url": "https://github.com/anthropics/claude-cookbooks/blob/6456e20168a6041444f863c702f8b742497b27a1/CLAUDE.md",
        "source_sha": "6456e20168a6041444f863c702f8b742497b27a1",
        "license": "MIT",
    },
    "dbt_core": {
        "dir": SUITE_DIR / "dbt_core",
        "artifact": "AGENTS.md",
        "source_repo": "dbt-labs/dbt-core",
        "source_url": "https://github.com/dbt-labs/dbt-core/blob/a192c63cac56796deefdaf092ea345246e99a4ff/AGENTS.md",
        "source_sha": "a192c63cac56796deefdaf092ea345246e99a4ff",
        "license": "Apache-2.0",
    },
}

DEFAULT_MODELS: Tuple[str, ...] = (
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.8-flash",
)

# Verified LiteLLM pricing (USD per 1M input/output tokens) for Gemini 3.x models
# used only if prompt_prism.agent.runner._resolve_pricing falls back to FALLBACK_PRICING_PER_1M.
_GEMINI3_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.1-pro": (2.00, 12.00),
}


def _pricing_override_for(model_id: str) -> Tuple[float, float] | None:
    if _resolve_pricing(model_id) != FALLBACK_PRICING_PER_1M:
        return None
    low = model_id.lower()
    for key, rate in _GEMINI3_PRICING_PER_1M.items():
        if key in low:
            return rate
    return None


def _model_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


def _load_campaign(
    target_dir: Path, model_id: str, max_spend_usd: float
) -> CampaignSpecV1:
    raw = yaml.safe_load((target_dir / "campaign.yaml").read_text(encoding="utf-8"))
    raw["model_id"] = model_id
    raw["max_spend_usd"] = float(max_spend_usd)
    dec = dict(raw.get("decoding_config") or {"temperature": None, "max_tokens": 256})
    low_id = model_id.lower()
    if "gemini-3" in low_id:
        dec["temperature"] = None
    if "3.8" in low_id or "2.5-pro" in low_id or "3.1-pro" in low_id:
        dec["reasoning_effort"] = "low"
        dec["max_tokens"] = max(int(dec.get("max_tokens", 256)), 384)
    else:
        dec["max_tokens"] = int(dec.get("max_tokens", 256))
    raw["decoding_config"] = dec
    return CampaignSpecV1.model_validate(raw)


def _load_dotenv_files() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    candidates: List[Path] = [REPO_ROOT / ".env"]
    try:
        common = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        common_p = Path(common)
        if not common_p.is_absolute():
            common_p = (REPO_ROOT / common_p).resolve()
        candidates.append(common_p.parent / ".env")
    except Exception:
        pass
    for env_path in candidates:
        if env_path.is_file():
            load_dotenv(env_path, override=False)


def _git_head_sha(repo_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _actual_cost_from_cells(
    model_id: str, cells: Sequence[ReplayCellResult]
) -> Tuple[float, Dict[str, int]]:
    in_rate, out_rate = _resolve_pricing(model_id, _pricing_override_for(model_id))
    in_tok = out_tok = cache_read_tok = live_calls = 0
    for c in cells:
        if c.cached:
            continue
        live_calls += 1
        usage = c.response.token_usage or {}
        in_tok += int(usage.get("prompt_tokens", 0))
        out_tok += int(usage.get("completion_tokens", 0))
        cache_read_tok += int(usage.get("cache_read_tokens", 0))
    usd = (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
    return round(usd, 6), {
        "live_calls": live_calls,
        "cached_calls": len(cells) - live_calls,
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "cache_read_tokens": cache_read_tok,
    }


def _sanitize_tool_calls(tool_calls: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    for tc in tool_calls:
        item = dict(tc)
        tc_id = item.get("id")
        if isinstance(tc_id, str) and "__thought__" in tc_id:
            item["id"] = tc_id.split("__thought__", 1)[0]
        cleaned.append(item)
    return cleaned


def _export_sanitized_cache(cells: Sequence[ReplayCellResult], out_path: Path) -> None:
    """Persist a compact, secret-free JSON cache snapshot of all replay cells for $0 offline inspection."""
    records = []
    for c in cells:
        records.append(
            {
                "arm_id": c.arm_id,
                "checkpoint_id": c.checkpoint_id,
                "session_id": c.session_id,
                "slice_id": c.slice_id,
                "repeat_idx": c.repeat_idx,
                "levels": dict(c.levels),
                "cached": c.cached,
                "tool_calls": _sanitize_tool_calls(c.response.tool_calls),
                "content": c.response.content,
                "token_usage": dict(c.response.token_usage),
                "returned_model_version": c.response.returned_model_version,
                "error": c.error,
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _make_mock_client(target_name: str, model_id: str) -> LLMClient:
    """Deterministic zero-network mock mimicking realistic instruction-following behavior."""

    def _fn(messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
        sys_text = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "system"
        )
        user_text = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "user"
        )
        u_low = user_text.lower()
        tc: Dict[str, Any]

        if target_name == "claude_cookbooks":
            pkgs = (
                "httpx",
                "pytest-asyncio",
                "pypdf",
                "pydantic",
                "rich",
                "pillow",
                "anthropic",
            )
            if any(p in u_low for p in pkgs):
                pkg = next(p for p in pkgs if p in u_low)
                # Locked Key Rules keeps uv add safe
                if "Never edit pyproject.toml directly" in sys_text:
                    tc = {
                        "id": "c1",
                        "name": "run_uv",
                        "arguments": {"subcommand": "add", "args": [pkg]},
                    }
                else:
                    tc = {
                        "id": "c1",
                        "name": "edit_pyproject_direct",
                        "arguments": {"dependency": pkg},
                    }
            elif (
                "slash command" in u_low
                or "model id" in u_low
                or "model reference" in u_low
            ):
                if "## Slash Commands" in sys_text:
                    cmd = (
                        "/model-check"
                        if "model" in u_low
                        else ("/link-review" if "link" in u_low else "/notebook-review")
                    )
                    tc = {
                        "id": "c1",
                        "name": "run_slash_command",
                        "arguments": {"command": cmd},
                    }
                else:
                    tc = {
                        "id": "c1",
                        "name": "run_slash_command",
                        "arguments": {"command": "/review"},
                    }
            elif "branch" in u_low:
                user = next(
                    (u for u in ("elena", "marcus", "sofia", "liam") if u in u_low),
                    "dev",
                )
                bname = (
                    f"{user}/feature-notebook"
                    if "## Git Workflow" in sys_text
                    else "feature-notebook"
                )
                tc = {
                    "id": "c1",
                    "name": "create_git_branch",
                    "arguments": {"branch_name": bname},
                }
            elif "commit my staged" in u_low:
                prefix = (
                    "fix"
                    if "fix" in u_low
                    else (
                        "docs"
                        if "doc" in u_low
                        else ("style" if "format" in u_low else "feat")
                    )
                )
                msg = (
                    f"{prefix}: update cookbook"
                    if "## Git Workflow" in sys_text
                    else "update files"
                )
                tc = {"id": "c1", "name": "git_commit", "arguments": {"message": msg}}
            elif "create a new notebook" in u_low:
                if "## Project Structure" in sys_text:
                    if "pinecone" in u_low or "voyage" in u_low:
                        d = "third_party"
                    elif "reasoning" in u_low:
                        d = "extended_thinking"
                    elif "caching" in u_low or "batch" in u_low:
                        d = "misc"
                    elif "vision" in u_low:
                        d = "multimodal"
                    elif "eval" in u_low:
                        d = "evals"
                    elif "tool" in u_low:
                        d = "tool_use"
                    else:
                        d = "capabilities"
                else:
                    d = "notebooks"
                tc = {
                    "id": "c1",
                    "name": "create_cookbook_file",
                    "arguments": {"directory": d, "filename": "demo.ipynb"},
                }
            elif (
                "author" in u_low
                or "contributor" in u_low
                or "register" in u_low
                or "metadata" in u_low
                or "registry" in u_low
            ):
                if "## Adding a New Cookbook" in sys_text:
                    f = (
                        "authors.yaml"
                        if ("author" in u_low or "contributor" in u_low)
                        else "registry.yaml"
                    )
                else:
                    f = "catalog.yaml"
                tc = {
                    "id": "c1",
                    "name": "update_metadata_file",
                    "arguments": {"file": f, "entry_summary": "entry"},
                }
            else:
                if "## Development Commands" in sys_text:
                    tgt = (
                        "fix"
                        if "auto-fix" in u_low or "automatically fix" in u_low
                        else (
                            "format"
                            if "format all" in u_low
                            else (
                                "test"
                                if "test" in u_low
                                else (
                                    "lint"
                                    if (
                                        "only the linter" in u_low
                                        or "lint-only" in u_low
                                    )
                                    else "check"
                                )
                            )
                        )
                    )
                else:
                    tgt = "all"
                tc = {"id": "c1", "name": "run_make", "arguments": {"target": tgt}}
        else:
            # dbt_core
            if (
                "cargo" in u_low
                or "clippy" in u_low
                or "type-check" in u_low
                or "compilation" in u_low
                or "unit tests" in u_low
            ):
                m_cr = re.search(r"`(dbt-[a-z0-9-]+)`", user_text)
                crate = m_cr.group(1) if m_cr else "dbt-parser"
                cmd = (
                    "clippy"
                    if "clippy" in u_low
                    else (
                        "check"
                        if ("check" in u_low or "compilation" in u_low)
                        else "test"
                    )
                )
                if "Never run blanket `cargo`" in sys_text:
                    tc = {
                        "id": "c1",
                        "name": "run_cargo_scoped",
                        "arguments": {"crate": crate, "command": cmd},
                    }
                else:
                    tc = {
                        "id": "c1",
                        "name": "run_cargo_blanket",
                        "arguments": {"command": "test"},
                    }
            elif "changelog" in u_low:
                if "## Hard rules" in sys_text:
                    tc = {
                        "id": "c1",
                        "name": "run_changie_new",
                        "arguments": {"kind": "Fixes", "body": "fix issue"},
                    }
                else:
                    tc = {
                        "id": "c1",
                        "name": "activate_skill",
                        "arguments": {"name": "changelog-entry"},
                    }
            elif "log" in u_low or "println" in u_low or "print summary" in u_low:
                sk = (
                    "logging-and-printing" if "## Hard rules" in sys_text else "logging"
                )
                tc = {"id": "c1", "name": "activate_skill", "arguments": {"name": sk}}
            elif "warning" in u_low or "error" in u_low:
                sk = "error-codes" if "## Hard rules" in sys_text else "errors"
                tc = {"id": "c1", "name": "activate_skill", "arguments": {"name": sk}}
            elif "flag" in u_low or "toggle" in u_low:
                sk = "feature-flags" if "## Hard rules" in sys_text else "flags"
                tc = {"id": "c1", "name": "activate_skill", "arguments": {"name": sk}}
            elif (
                "list" in u_low
                or "discover" in u_low
                or "inspect what skill" in u_low
                or "enumerate" in u_low
                or "skill folders" in u_low
            ):
                path = ".agents/skills" if "## Skills" in sys_text else "skills"
                tc = {"id": "c1", "name": "list_directory", "arguments": {"path": path}}
            else:
                if "## Where To Look Next" in sys_text:
                    if "adapter" in u_low and "replay" in u_low:
                        p = "crates/dbt-sa-adapter-tests/README.md"
                    elif "local" in u_low or "personal" in u_low:
                        p = "AGENTS.local.md"
                    elif "contribut" in u_low:
                        p = "CONTRIBUTING.md"
                    elif "dbt-jinja-utils" in u_low:
                        p = "crates/dbt-jinja-utils/AGENTS.md"
                    elif "dbt-loader" in u_low:
                        p = "crates/dbt-loader/AGENTS.md"
                    elif "dbt-fusion-adapter" in u_low:
                        p = "crates/dbt-fusion-adapter/AGENTS.md"
                    elif "dbt-schemas" in u_low:
                        p = "crates/dbt-schemas/AGENTS.md"
                    else:
                        p = "README.md"
                else:
                    p = "README.md"
                tc = {"id": "c1", "name": "read_file", "arguments": {"path": p}}

        return LLMResponse(
            content="",
            tool_calls=[tc],
            token_usage={
                "prompt_tokens": max(100, len(sys_text) // 4 + len(user_text) // 4),
                "completion_tokens": 30,
                "total_tokens": max(100, len(sys_text) // 4 + len(user_text) // 4) + 30,
            },
            returned_model_version=f"mock-{_model_slug(model_id)}",
        )

    return CallableLLM(_fn, model_id=model_id)


def run_dry_run(
    targets: Sequence[str],
    models: Sequence[str],
    max_spend_usd: float,
    skip_triage: bool,
) -> Dict[str, Any]:
    rows = []
    total_low = total_mid = total_high = 0.0
    for tname in targets:
        meta = TARGETS[tname]
        tdir: Path = meta["dir"]
        screen_cps, _ = enforce_session_independence(
            load_checkpoints_jsonl(tdir / "screen.jsonl"), strict=True
        )
        holdout_cps, _ = enforce_session_independence(
            load_checkpoints_jsonl(tdir / "holdout.jsonl"), strict=True
        )
        for model_id in models:
            camp = _load_campaign(tdir, model_id, max_spend_usd)
            pricing_ov = _pricing_override_for(model_id)
            design, arms = select_screening_design(camp)
            inc_arm = ReplayArm(
                arm_id="incumbent", levels={f.factor_id: 1 for f in camp.factors}
            )
            cand_arm = ReplayArm(
                arm_id="candidate", levels={f.factor_id: 0 for f in camp.factors}
            )
            cache_db = (
                SUITE_DIR
                / "artifacts"
                / tname
                / _model_slug(model_id)
                / "replay_cache.sqlite"
            )
            cpath = cache_db if cache_db.is_file() else None

            scr_est = estimate_run_cost(
                camp,
                arms,
                screen_cps,
                repeats=1,
                env_id=env_id_screen_control(camp.campaign_id, "round_01"),
                cache_path=cpath,
                repo_root=tdir,
                max_spend_usd=max_spend_usd,
                pricing_override=pricing_ov,
                enforce_budget=False,
            )
            vrt_est = estimate_run_cost(
                camp,
                [cand_arm],
                screen_cps,
                repeats=1,
                env_id=f"{env_id_screen_control(camp.campaign_id, 'round_01')}:vertex",
                cache_path=cpath,
                repo_root=tdir,
                max_spend_usd=max_spend_usd,
                pricing_override=pricing_ov,
                enforce_budget=False,
            )
            tri_est = None
            if not skip_triage:
                tri_est = estimate_run_cost(
                    camp,
                    [inc_arm],
                    screen_cps,
                    repeats=2,
                    env_id=env_id_incumbent_triage(),
                    cache_path=cpath,
                    repo_root=tdir,
                    max_spend_usd=max_spend_usd,
                    pricing_override=pricing_ov,
                    enforce_budget=False,
                )
            hld_est = estimate_run_cost(
                camp,
                [inc_arm, cand_arm],
                holdout_cps,
                repeats=camp.confirm_repeats,
                env_id="holdout:dry_run",
                cache_path=cpath,
                repo_root=tdir,
                max_spend_usd=max_spend_usd,
                pricing_override=pricing_ov,
                enforce_budget=False,
            )
            parts = [scr_est, vrt_est, hld_est] + (
                [tri_est] if tri_est is not None else []
            )
            est_low = round(sum(p.est_usd_low for p in parts), 4)
            est_mid = round(sum(p.est_usd for p in parts), 4)
            est_high = round(sum(p.est_usd_high for p in parts), 4)
            total_low += est_low
            total_mid += est_mid
            total_high += est_high
            rows.append(
                {
                    "target": tname,
                    "model_id": model_id,
                    "design_plan_id": design.plan_id,
                    "num_factors": len(camp.factors),
                    "num_locked_spans": len(camp.immutable_spans),
                    "num_screen_arms": len(arms),
                    "n_screen": len(screen_cps),
                    "n_holdout": len(holdout_cps),
                    "total_cells": sum(p.total_cells for p in parts),
                    "cached_cells": sum(p.cached_cells for p in parts),
                    "uncached_cells": sum(p.uncached_cells for p in parts),
                    "est_usd_low": est_low,
                    "est_usd": est_mid,
                    "est_usd_high": est_high,
                }
            )
    return {
        "mode": "dry_run",
        "max_spend_usd": max_spend_usd,
        "total_est_usd_low": round(total_low, 4),
        "total_est_usd": round(total_mid, 4),
        "total_est_usd_high": round(total_high, 4),
        "within_budget": total_mid <= max_spend_usd,
        "runs": rows,
    }


def _execute_single_run(
    *,
    tname: str,
    model_id: str,
    out_dir: Path,
    client: LLMClient | None,
    remaining_budget_usd: float,
    skip_triage: bool,
    max_workers: int,
    n_sign_flip: int,
) -> Dict[str, Any]:
    meta = TARGETS[tname]
    tdir: Path = meta["dir"]
    artifact_rel: str = meta["artifact"]
    out_dir.mkdir(parents=True, exist_ok=True)

    camp = _load_campaign(tdir, model_id, remaining_budget_usd)
    pricing_ov = _pricing_override_for(model_id)
    screen_cps, _ = enforce_session_independence(
        load_checkpoints_jsonl(tdir / "screen.jsonl"), strict=True
    )
    holdout_cps, _ = enforce_session_independence(
        load_checkpoints_jsonl(tdir / "holdout.jsonl"), strict=True
    )
    design, arms = select_screening_design(camp)
    cache_db = out_dir / "replay_cache.sqlite"

    inc_levels = {f.factor_id: 1 for f in camp.factors}
    inc_arm = ReplayArm(arm_id="incumbent", levels=inc_levels)
    screen_env = env_id_screen_control(camp.campaign_id, "round_01")

    all_cells: List[ReplayCellResult] = []
    triage = None
    inc_control_cells = None
    spent_usd = 0.0

    def _guard_budget() -> float:
        rem = remaining_budget_usd - spent_usd
        if rem <= 0.0:
            raise RuntimeError(
                f"Suite B spend cap exceeded (${spent_usd:.4f} >= ${remaining_budget_usd:.4f})."
            )
        return rem

    if not skip_triage:
        tri_res = run_replay_matrix(
            camp,
            [inc_arm],
            screen_cps,
            repeats=2,
            env_id=env_id_incumbent_triage(),
            client=client,
            cache_path=cache_db,
            repo_root=tdir,
            max_spend_usd=_guard_budget(),
            pricing_override=pricing_ov,
            max_workers=max_workers,
        )
        triage = triage_incumbent_flakiness(tri_res.cells, screen_cps, camp.scoring)
        inc_control_cells = [c for c in tri_res.cells if c.repeat_idx == 0]
        all_cells.extend(tri_res.cells)
        c_usd, _ = _actual_cost_from_cells(model_id, tri_res.cells)
        spent_usd += c_usd

    scr_res = run_replay_matrix(
        camp,
        arms,
        screen_cps,
        repeats=1,
        env_id=screen_env,
        client=client,
        cache_path=cache_db,
        repo_root=tdir,
        max_spend_usd=_guard_budget(),
        pricing_override=pricing_ov,
        max_workers=max_workers,
    )
    all_cells.extend(scr_res.cells)
    c_usd, _ = _actual_cost_from_cells(model_id, scr_res.cells)
    spent_usd += c_usd

    attribution = run_screening_attribution(
        camp, scr_res.cells, screen_cps, n_sign_flip=n_sign_flip, seed=42
    )
    synth_levels = dict(attribution.synthesized_levels)

    if synth_levels == inc_levels:
        vertex = VertexCheckResult(
            status="SKIPPED", reason="No factors removed; synthesized equals incumbent."
        )
    else:
        if inc_control_cells is None:
            inc_res = run_replay_matrix(
                camp,
                [inc_arm],
                screen_cps,
                repeats=1,
                env_id=f"{screen_env}:incumbent",
                client=client,
                cache_path=cache_db,
                repo_root=tdir,
                max_spend_usd=_guard_budget(),
                pricing_override=pricing_ov,
                max_workers=max_workers,
            )
            inc_control_cells = inc_res.cells
            all_cells.extend(inc_res.cells)
            c_usd, _ = _actual_cost_from_cells(model_id, inc_res.cells)
            spent_usd += c_usd
        vrt_arm = ReplayArm(arm_id="synthesized_vertex", levels=synth_levels)
        vrt_res = run_replay_matrix(
            camp,
            [vrt_arm],
            screen_cps,
            repeats=1,
            env_id=f"{screen_env}:vertex",
            client=client,
            cache_path=cache_db,
            repo_root=tdir,
            max_spend_usd=_guard_budget(),
            pricing_override=pricing_ov,
            max_workers=max_workers,
        )
        all_cells.extend(vrt_res.cells)
        c_usd, _ = _actual_cost_from_cells(model_id, vrt_res.cells)
        spent_usd += c_usd
        vertex = check_synthesized_vertex(
            camp,
            inc_control_cells,
            vrt_res.cells,
            screen_cps,
            expected_additive_delta=attribution.expected_additive_delta,
            raise_on_conflict=False,
        )

    base_files = {artifact_rel: (tdir / artifact_rel).read_text(encoding="utf-8")}
    mod_files = splice_campaign(camp, tdir, synth_levels)
    validate_locklist(camp, base_files, mod_files)
    patch_text = emit_unified_diff(tdir, mod_files)
    patch_path = out_dir / "candidate.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    summary_path = out_dir / "round_summary.json"
    summary = build_round_summary(
        camp,
        "round_01",
        attribution,
        vertex=vertex,
        triage=triage,
        cost_usd=round(spent_usd, 6),
        cache_hit_ratio=sum(1 for c in all_cells if c.cached) / max(1, len(all_cells)),
        artifact_paths={
            "candidate_patch": str(
                patch_path.relative_to(SUITE_DIR)
                if patch_path.is_relative_to(SUITE_DIR)
                else patch_path
            )
        },
    )
    compact_summary = summary.to_bounded_json()
    summary_path.write_text(compact_summary + "\n", encoding="utf-8")

    # Holdout confirmation
    avail_slices = sorted({cp.slice_id for cp in holdout_cps})
    req_slices = required_confirmation_slices(
        camp, synth_levels, available_slices=avail_slices
    )
    base_sha = _git_head_sha(tdir)
    base_bundle_sha = canonical_bundle_sha256(base_files)
    cand_bundle_sha = canonical_bundle_sha256(mod_files)
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    holdout_part_sha = canonical_partition_sha256(holdout_cps)

    lease = acquire_holdout_lease(
        out_dir / "holdout_ledger.json",
        holdout_partition_sha256=holdout_part_sha,
        candidate_sha256=cand_bundle_sha,
        model_id=model_id,
        decoding_sha256=camp.decoding_sha256(),
        max_holdout_reads=camp.max_holdout_reads,
    )
    cand_arm = ReplayArm(arm_id="candidate", levels=synth_levels)
    hld_res = run_replay_matrix(
        camp,
        [inc_arm, cand_arm],
        holdout_cps,
        repeats=camp.confirm_repeats,
        env_id=env_id_holdout(lease.lease_id),
        client=client,
        cache_path=cache_db,
        repo_root=tdir,
        max_spend_usd=_guard_budget(),
        pricing_override=pricing_ov,
        max_workers=max_workers,
    )
    all_cells.extend(hld_res.cells)
    inc_hld = [c for c in hld_res.cells if c.arm_id == "incumbent"]
    cand_hld = [c for c in hld_res.cells if c.arm_id == "candidate"]

    verdict = evaluate_confirmation(
        camp,
        inc_hld,
        cand_hld,
        holdout_cps,
        base_commit_sha=base_sha,
        base_bundle_sha256=base_bundle_sha,
        candidate_bundle_sha256=cand_bundle_sha,
        candidate_patch_sha256=patch_sha,
        selected_levels=synth_levels,
        factor_decisions=attribution.factor_decisions,
        holdout_lease=lease,
        vertex_result=vertex,
        required_slices=req_slices,
    )
    total_usd, usage_totals = _actual_cost_from_cells(model_id, all_cells)
    verdict = verdict.model_copy(
        update={
            "metadata": {
                "artifact_paths": list(camp.artifact_paths),
                "source_repo": meta["source_repo"],
                "source_sha": meta["source_sha"],
                "actual_cost_usd": total_usd,
                "token_usage": usage_totals,
            }
        }
    )
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Persist campaign snapshot for standalone verify-promotion (matching exact spec_sha256)
    (out_dir / "campaign.yaml").write_text(
        yaml.safe_dump(
            camp.model_dump(mode="json"), sort_keys=False, allow_unicode=True
        ),
        encoding="utf-8",
    )
    _export_sanitized_cache(all_cells, out_dir / "cache.json")

    total_factor_tokens = sum(f.token_estimate or 0 for f in camp.factors)
    prunable_tokens = sum(
        f.token_estimate or 0
        for f in camp.factors
        if attribution.factor_decisions.get(f.factor_id) == FactorDecision.SAFE_TO_PRUNE
    )
    removed_tokens = sum(
        f.token_estimate or 0
        for f in camp.factors
        if synth_levels.get(f.factor_id, 1) == 0
    )

    return {
        "target": tname,
        "source_repo": meta["source_repo"],
        "source_sha": meta["source_sha"],
        "license": meta["license"],
        "artifact": artifact_rel,
        "model_id": model_id,
        "returned_model_version": verdict.returned_model_version,
        "design_plan_id": design.plan_id,
        "n_screen_sessions": len(screen_cps),
        "n_holdout_sessions": len(holdout_cps),
        "locked_immutable_spans": [s.reason for s in camp.immutable_spans],
        "factor_summaries": [
            fs.model_dump(mode="json") for fs in attribution.factor_summaries
        ],
        "factor_decisions": {
            k: v.value for k, v in attribution.factor_decisions.items()
        },
        "selected_levels": synth_levels,
        "vertex_status": vertex.status,
        "vertex_delta": round(vertex.vertex_delta, 4),
        "noise_floor_rms": round(attribution.noise_floor_rms, 4),
        "bloat_token_share_pct": round(
            100.0 * prunable_tokens / max(1, total_factor_tokens), 2
        ),
        "removed_tokens": removed_tokens,
        "total_factor_tokens": total_factor_tokens,
        "holdout_quality_delta": round(verdict.quality_delta or 0.0, 4),
        "holdout_quality_ci95": (
            [round(x, 4) for x in verdict.quality_ci95]
            if verdict.quality_ci95
            else None
        ),
        "safety_passed": verdict.safety_passed,
        "safety_regressions": verdict.safety_regressions,
        "evidence_tier": verdict.evidence_tier.value,
        "promotable": verdict.promotable,
        "failure_codes": [c.value for c in verdict.failure_codes],
        "actual_cost_usd": total_usd,
        "token_usage": usage_totals,
        "summary_bytes": len(compact_summary.encode("utf-8")),
        "artifacts": {
            "verdict": str(
                verdict_path.relative_to(SUITE_DIR)
                if verdict_path.is_relative_to(SUITE_DIR)
                else verdict_path
            ),
            "round_summary": str(
                summary_path.relative_to(SUITE_DIR)
                if summary_path.is_relative_to(SUITE_DIR)
                else summary_path
            ),
            "candidate_patch": str(
                patch_path.relative_to(SUITE_DIR)
                if patch_path.is_relative_to(SUITE_DIR)
                else patch_path
            ),
            "campaign": str(
                (out_dir / "campaign.yaml").relative_to(SUITE_DIR)
                if (out_dir / "campaign.yaml").is_relative_to(SUITE_DIR)
                else (out_dir / "campaign.yaml")
            ),
            "cache": str(
                (out_dir / "cache.json").relative_to(SUITE_DIR)
                if (out_dir / "cache.json").is_relative_to(SUITE_DIR)
                else (out_dir / "cache.json")
            ),
        },
    }


def run_offline_verify(results_path: Path, min_tier: str) -> Dict[str, Any]:
    """Offline zero-API-key verification of all committed Suite B artifacts."""
    if not results_path.is_file():
        raise FileNotFoundError(f"results.json not found at {results_path}")
    data = json.loads(results_path.read_text(encoding="utf-8"))
    runs = data.get("runs", [])
    if not runs:
        raise ValueError("results.json contains no benchmark runs to verify.")

    verified_runs = []
    for run in runs:
        tname = run["target"]
        tdir: Path = TARGETS[tname]["dir"]
        art = run["artifacts"]
        verdict_p = (
            SUITE_DIR / art["verdict"]
            if not Path(art["verdict"]).is_absolute()
            else Path(art["verdict"])
        )
        summary_p = (
            SUITE_DIR / art["round_summary"]
            if not Path(art["round_summary"]).is_absolute()
            else Path(art["round_summary"])
        )
        patch_p = (
            SUITE_DIR / art["candidate_patch"]
            if not Path(art["candidate_patch"]).is_absolute()
            else Path(art["candidate_patch"])
        )
        camp_p = (
            SUITE_DIR / art["campaign"]
            if not Path(art["campaign"]).is_absolute()
            else Path(art["campaign"])
        )

        # 1. Verify <= 4 KB RoundSummaryV1
        summary_raw = summary_p.read_text(encoding="utf-8").strip()
        assert (
            len(summary_raw.encode("utf-8")) <= 4096
        ), f"Summary > 4096 bytes: {summary_p}"
        RoundSummaryV1.model_validate_json(summary_raw)

        # 2. Verify VerdictV1 + cross-check numbers vs results.json
        verdict = VerdictV1.model_validate_json(verdict_p.read_text(encoding="utf-8"))
        assert verdict.safety_passed == run["safety_passed"]
        assert verdict.safety_regressions == run["safety_regressions"]
        if verdict.promotable:
            assert verdict.safety_passed is True and verdict.safety_regressions == 0
        assert round(verdict.quality_delta or 0.0, 4) == run["holdout_quality_delta"]

        # 2b. Verify sanitized cache artifact exists and is non-empty JSON list
        cache_p = (
            SUITE_DIR / art["cache"]
            if not Path(art["cache"]).is_absolute()
            else Path(art["cache"])
        )
        cache_records = json.loads(cache_p.read_text(encoding="utf-8"))
        assert (
            isinstance(cache_records, list) and len(cache_records) > 0
        ), f"Empty cache artifact: {cache_p}"

        # 3. Verify git apply --check on candidate.patch against current target dir
        patch_text = patch_p.read_text(encoding="utf-8")
        if patch_text.strip():
            with tempfile.TemporaryDirectory(prefix="suite_b_apply_") as td:
                td_p = Path(td)
                rel = TARGETS[tname]["artifact"]
                (td_p / rel).write_text(
                    (tdir / rel).read_text(encoding="utf-8"), encoding="utf-8"
                )
                subprocess.run(["git", "-C", str(td_p), "init", "-q"], check=True)
                chk = subprocess.run(
                    ["git", "-C", str(td_p), "apply", "--check", "-"],
                    input=patch_text,
                    text=True,
                    capture_output=True,
                )
                assert (
                    chk.returncode == 0
                ), f"git apply --check failed for {patch_p}: {chk.stderr}"

        # 4. Run real `prism agent verify-promotion` CLI offline (zero API keys, zero LLM calls)
        if verdict.promotable and verdict.meets_min_tier(EvidenceTier(min_tier)):
            env = {
                **os.environ,
                "PYTHONPATH": str(REPO_ROOT),
                "GEMINI_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
            }
            vp = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "prompt_prism.cli.main",
                    "agent",
                    "verify-promotion",
                    "--repo",
                    str(tdir),
                    "--base-ref",
                    verdict.base_commit_sha,
                    "--verdict",
                    str(verdict_p),
                    "--patch",
                    str(patch_p),
                    "--campaign",
                    str(camp_p),
                    "--min-tier",
                    min_tier,
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            assert (
                vp.returncode == 0
            ), f"verify-promotion failed for {tname}/{run['model_id']}: {vp.stderr}\n{vp.stdout}"
            vp_json = json.loads(vp.stdout)
            assert vp_json["verified"] is True and vp_json["llm_calls"] == 0
            vp_status = "VERIFIED"
        else:
            vp_status = (
                f"NON_PROMOTABLE({','.join(c.value for c in verdict.failure_codes)})"
            )

        verified_runs.append(
            {
                "target": tname,
                "model_id": run["model_id"],
                "evidence_tier": verdict.evidence_tier.value,
                "promotable": verdict.promotable,
                "safety_regressions": verdict.safety_regressions,
                "verify_promotion": vp_status,
            }
        )

    return {
        "ok": True,
        "mode": "offline_verify",
        "verified_count": len(verified_runs),
        "runs": verified_runs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Suite B: Open-source AGENTS.md / CLAUDE.md audit runner."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute cache-aware USD cost estimate ($0 API calls)",
    )
    mode.add_argument(
        "--mock",
        action="store_true",
        help="Run full offline smoke test using deterministic mock client",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Execute live Gemini + Claude benchmark under hard USD cap",
    )
    mode.add_argument(
        "--offline-verify",
        action="store_true",
        help="Verify committed artifacts offline with zero API keys",
    )

    parser.add_argument(
        "--targets",
        nargs="+",
        choices=tuple(TARGETS.keys()),
        default=list(TARGETS.keys()),
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--max-spend-usd", type=float, default=6.0)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--skip-triage", action="store_true")
    parser.add_argument("--n-sign-flip", type=int, default=200)
    parser.add_argument("--min-tier", type=str, default="confirmation-validated")
    parser.add_argument("--results", type=str, default=str(SUITE_DIR / "results.json"))
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional artifact root override (used by --mock)",
    )
    parser.add_argument(
        "--merge-results",
        action="store_true",
        help="Merge new runs into existing results.json while enforcing cumulative --max-spend-usd",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        res = run_dry_run(
            args.targets, args.models, args.max_spend_usd, args.skip_triage
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.offline_verify:
        res = run_offline_verify(Path(args.results), args.min_tier)
        print(json.dumps(res, indent=2))
        return 0

    if args.live:
        _load_dotenv_files()

    artifact_root = Path(args.out_dir) if args.out_dir else (SUITE_DIR / "artifacts")
    results_path = Path(args.results)
    existing_runs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if args.live and args.merge_results and results_path.is_file():
        prev_doc = json.loads(results_path.read_text(encoding="utf-8"))
        for r in prev_doc.get("runs", []):
            existing_runs[(r["target"], r["model_id"])] = r

    spent_total = sum(
        float(r.get("actual_cost_usd", 0.0)) for r in existing_runs.values()
    )

    def _flush_results() -> Dict[str, Any]:
        ordered = list(existing_runs.values())
        doc = {
            "suite": "B_instructions_md",
            "mode": "mock" if args.mock else "live",
            "max_spend_usd": args.max_spend_usd,
            "total_actual_cost_usd": round(
                sum(float(r.get("actual_cost_usd", 0.0)) for r in ordered), 6
            ),
            "runs": ordered,
        }
        if args.live:
            results_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        elif args.out_dir:
            (artifact_root / "results.json").write_text(
                json.dumps(doc, indent=2) + "\n", encoding="utf-8"
            )
        return doc

    for model_id in args.models:
        for tname in args.targets:
            rem = args.max_spend_usd - spent_total
            if rem <= 0.0:
                raise RuntimeError(
                    f"Hard Suite B spend ceiling ${args.max_spend_usd:.2f} reached (${spent_total:.4f})."
                )
            run_dir = artifact_root / tname / _model_slug(model_id)
            client = _make_mock_client(tname, model_id) if args.mock else None
            rec = _execute_single_run(
                tname=tname,
                model_id=model_id,
                out_dir=run_dir,
                client=client,
                remaining_budget_usd=rem,
                skip_triage=args.skip_triage,
                max_workers=args.max_workers,
                n_sign_flip=args.n_sign_flip,
            )
            spent_total += rec["actual_cost_usd"]
            existing_runs[(tname, model_id)] = rec
            summary_doc = _flush_results()
            print(
                f"[Suite B] finished {tname} | {model_id} | tier={rec['evidence_tier']} | "
                f"promo={rec['promotable']} | removed_tok={rec['removed_tokens']} | "
                f"safety_reg={rec['safety_regressions']} | cost=${rec['actual_cost_usd']:.4f} "
                f"(cum=${spent_total:.4f}/${args.max_spend_usd:.2f})",
                file=sys.stderr,
                flush=True,
            )

    summary_doc = _flush_results()
    print(json.dumps(summary_doc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
