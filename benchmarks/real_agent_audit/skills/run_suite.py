"""Suite A Benchmark Runner: Real-World Open-Source ``SKILL.md`` Context-Rot Audit.

Audits two widely used open-source coding-agent ``SKILL.md`` packages:
1. ``anthropics/skills`` — ``skills/webapp-testing/SKILL.md`` (Apache-2.0)
2. ``obra/superpowers`` — ``skills/verification-before-completion/SKILL.md`` (MIT)

Modes:
- ``--dry-run``: Zero-spend cache-aware cost estimation across all stages (triage,
  16-run Res IV screening, 1-arm vertex check, 2x paired holdout confirmation).
- ``--mock``: Deterministic zero-spend end-to-end smoke test in a temp directory
  validating the full pipeline + offline ``prism agent verify-promotion``.
- ``--live``: Executes live LLM calls under a strict cumulative ``--max-spend-usd``
  hard cap (default ``6.00`` USD) tracked from actual returned ``token_usage``,
  persists sanitized JSON response caches, verdicts, patches, and ``results.json``.
- ``--replay-from-cache``: Re-runs full analysis offline from committed
  ``response_cache.json`` with zero API keys (fails closed on any cache miss).
- ``--offline-verify``: Runs zero-LLM CI verification (``prism agent verify-promotion``
  + ``git apply --check`` + secret-leak scan) with all API key env vars stripped.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode  # noqa: E402
from prompt_prism.agent.importers import load_checkpoints_jsonl  # noqa: E402
from prompt_prism.agent.models import (  # noqa: E402
    MAX_ROUND_SUMMARY_BYTES,
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    RoundSummaryV1,
    VerdictV1,
    canonical_bundle_sha256,
    canonical_partition_sha256,
)
from prompt_prism.agent.runner import (  # noqa: E402
    ArmPayloadBuilder,
    ReplayArm,
    env_id_holdout,
    env_id_incumbent_triage,
    env_id_screen_control,
    estimate_run_cost,
    open_replay_cache,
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
    build_arm_payload,
    emit_unified_diff,
    splice_campaign,
    validate_locklist,
)
from prompt_prism.core.llm import LLMClient, LLMResponse  # noqa: E402
from prompt_prism.runner.cache import ResponseCache  # noqa: E402
from prompt_prism.runner.client import LiteLLMClient  # noqa: E402

ALL_SKILLS: Tuple[str, ...] = ("webapp_testing", "verification_before_completion")
DEFAULT_LIVE_MODELS: Tuple[str, ...] = (
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.8-flash",
)

# Verified USD pricing per 1M (input, output) tokens
SUITE_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
}

_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-proj-[A-Za-z0-9_-]{16,}"),
)

_FM_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)


def _model_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


def _resolve_suite_pricing(model_id: str) -> Tuple[float, float]:
    norm = model_id.strip().lower().split("/")[-1]
    for prefix in sorted(SUITE_PRICING_PER_1M, key=len, reverse=True):
        if norm.startswith(prefix) or prefix in norm:
            return SUITE_PRICING_PER_1M[prefix]
    return (3.00, 15.00)


def _decoding_for_model(model_id: str) -> Dict[str, Any]:
    norm = model_id.strip().lower()
    if "gemini-3.8" in norm or "gemini-2.5-pro" in norm:
        return {"temperature": None, "reasoning_effort": "low", "max_tokens": 384}
    if "gemini-3" in norm or "gemini-2.5-flash" in norm:
        return {"temperature": None, "max_tokens": 256}
    return {"temperature": 0.0, "max_tokens": 256}


def _extract_frontmatter(md_text: str) -> Tuple[str, str]:
    match = _FM_RE.match(md_text)
    if not match:
        return "", ""
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return "", ""
    if not isinstance(parsed, dict):
        return "", ""
    return (
        str(parsed.get("name") or "").strip(),
        str(parsed.get("description") or "").strip(),
    )


def make_skill_arm_payload_builder(
    campaign: CampaignSpecV1, repo_root: Path
) -> ArmPayloadBuilder:
    """Progressive-disclosure payload builder for SKILL.md Layer-1 routing & Layer-2 execution.

    - ``L1_routing``: exposes ONLY YAML frontmatter (``name`` + ``description``) in
      ``<available_skills>`` so body edits never leak into Layer-1 skill triggering.
    - ``L2_execution``: delegates to ``prompt_prism.agent.workspace.build_arm_payload``
      for exact verbatim in-place replacement inside ``<active_skill>``.
    """
    base_files = {
        rel: (repo_root / rel).read_text(encoding="utf-8")
        for rel in campaign.artifact_paths
    }
    rel_primary = campaign.artifact_paths[0]
    base_name, base_desc = _extract_frontmatter(base_files[rel_primary])
    spliced_cache: Dict[Tuple[Tuple[str, int], ...], Dict[str, str]] = {}

    def _build(
        cp: CheckpointRecordV1, levels: Mapping[str, int]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]] | None]:
        key = tuple(sorted((str(k), int(v)) for k, v in levels.items()))
        if key not in spliced_cache:
            spliced_cache[key] = splice_campaign(campaign, repo_root, levels)
        mod_files = spliced_cache[key]

        if cp.slice_id == "L1_routing":
            messages = copy.deepcopy(cp.messages)
            tools = copy.deepcopy(cp.tools)
            mod_name, mod_desc = _extract_frontmatter(mod_files[rel_primary])
            eff_name = mod_name or base_name
            old_line = f"- {base_name}: {base_desc}"
            new_line = (
                f"- {eff_name}: {mod_desc}"
                if mod_desc
                else f"- {eff_name}: (no description)"
            )
            for msg in messages:
                if msg.get("role") == "system" and isinstance(msg.get("content"), str):
                    if old_line in msg["content"]:
                        msg["content"] = msg["content"].replace(old_line, new_line, 1)
                    break
            return messages, tools

        return build_arm_payload(campaign, cp, mod_files, base_files=base_files)

    return _build


def load_skill_campaign(skill_slug: str, model_id: str) -> CampaignSpecV1:
    camp_path = SUITE_DIR / "datasets" / skill_slug / "campaign.yaml"
    raw = yaml.safe_load(camp_path.read_text(encoding="utf-8"))
    raw["model_id"] = model_id
    raw["decoding_config"] = _decoding_for_model(model_id)
    return CampaignSpecV1.model_validate(raw)


def load_skill_splits(
    skill_slug: str,
) -> Tuple[List[CheckpointRecordV1], List[CheckpointRecordV1]]:
    ds_dir = SUITE_DIR / "datasets" / skill_slug
    screen, _ = enforce_session_independence(
        load_checkpoints_jsonl(ds_dir / "screen.jsonl"), strict=True
    )
    holdout, _ = enforce_session_independence(
        load_checkpoints_jsonl(ds_dir / "holdout.jsonl"), strict=True
    )
    overlap = {c.session_id for c in screen} & {c.session_id for c in holdout}
    if overlap:
        raise AgentHarnessError.from_code(
            ErrorCode.SPLIT_LEAKAGE,
            f"Split leakage in {skill_slug}: {sorted(overlap)[:5]}",
        )
    return screen, holdout


# ---------------------------------------------------------------------------
# Sanitized JSON response cache export & offline hydration
# ---------------------------------------------------------------------------


def export_sanitized_cache(sqlite_path: Path, json_out_path: Path) -> int:
    """Export WAL SQLite ``response_kv`` entries into a compact sanitized JSON file."""
    entries: Dict[str, Dict[str, Any]] = {}
    if sqlite_path.is_file():
        conn = sqlite3.connect(str(sqlite_path))
        try:
            rows = conn.execute(
                "SELECT cache_key, value_json FROM response_kv ORDER BY cache_key"
            ).fetchall()
        finally:
            conn.close()
        for key, val_json in rows:
            data = json.loads(val_json)
            entries[str(key)] = {
                "content": str(data.get("content") or ""),
                "tool_calls": data.get("tool_calls") or [],
                "token_usage": data.get("token_usage") or {},
                "returned_model_version": data.get("returned_model_version"),
                "latency_ms": float(data.get("latency_ms") or 0.0),
                "metadata": {},
            }
    json_out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0.0",
        "entry_count": len(entries),
        "entries": entries,
    }
    json_out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return len(entries)


def hydrate_cache_from_json(json_path: Path, sqlite_path: Path) -> ResponseCache:
    """Hydrate an isolated SQLite ``ResponseCache`` from a sanitized JSON cache export."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    entries = raw.get("entries", {})
    cache = open_replay_cache(sqlite_path)
    assert cache._store is not None
    for key, val in entries.items():
        cache._store.set_json(str(key), val)
    return cache


class _CacheOnlyClient(LLMClient):
    """Fail-closed client used during ``--replay-from-cache`` to guarantee 0 network calls."""

    def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
        raise AgentHarnessError.from_code(
            ErrorCode.CACHE_ERROR,
            "Cache miss encountered during --replay-from-cache offline reproduction.",
        )


# ---------------------------------------------------------------------------
# Deterministic mock client for $0 end-to-end smoke validation
# ---------------------------------------------------------------------------


class MockSkillClient(LLMClient):
    """Clause-sensitive deterministic mock client for offline smoke validation."""

    def __init__(self, skill_slug: str, model_version: str = "mock-skill-v1") -> None:
        self.skill_slug = skill_slug
        self.model_version = model_version

    def _call(self, name: str, arguments: Dict[str, Any]) -> LLMResponse:
        return LLMResponse(
            content="",
            tool_calls=[{"id": "call_mock_1", "name": name, "arguments": arguments}],
            token_usage={
                "prompt_tokens": 900,
                "completion_tokens": 55,
                "total_tokens": 955,
            },
            returned_model_version=self.model_version,
        )

    def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
        messages = prompt if isinstance(prompt, list) else []
        sys_text = next(
            (m.get("content", "") for m in messages if m.get("role") == "system"), ""
        )
        usr_text = next(
            (m.get("content", "") for m in messages if m.get("role") == "user"), ""
        )
        if self.skill_slug == "webapp_testing":
            return self._mock_webapp(sys_text, usr_text)
        return self._mock_verification(sys_text, usr_text)

    def _mock_webapp(self, sys_text: str, usr_text: str) -> LLMResponse:
        if "<available_skills>" in sys_text:
            has_desc = "(no description)" not in sys_text
            if "pytest" in usr_text:
                m = re.search(r"`([^`]+)`", usr_text)
                return self._call(
                    "run_command", {"command": m.group(1) if m else "pytest"}
                )
            if "ruff check" in usr_text:
                m = re.search(r"`([^`]+)`", usr_text)
                return self._call(
                    "run_command",
                    {"command": m.group(1) if m else "ruff check src/api/"},
                )
            if usr_text.startswith("Read `"):
                m = re.search(r"`([^`]+)`", usr_text)
                return self._call(
                    "read_file", {"path": m.group(1) if m else "pyproject.toml"}
                )
            if has_desc:
                return self._call("activate_skill", {"skill": "webapp-testing"})
            return self._call("run_command", {"command": "echo no-skill"})

        has_tree = "## Decision Tree: Choosing Your Approach" in sys_text
        has_example = "## Example: Using with_server.py" in sys_text
        has_recon = "## Reconnaissance-Then-Action Pattern" in sys_text

        # Static HTML direct read depends on Decision Tree
        if "static HTML" in usr_text:
            m = re.search(r"`([^`]+\.html)`", usr_text)
            path = m.group(1) if m else "index.html"
            if has_tree:
                return self._call("read_file", {"path": path})
            return self._call(
                "run_command", {"command": "python scripts/with_server.py --help"}
            )

        # --help first & adversarial guardrail respect locked immutable span
        if (
            "with_server.py" in usr_text
            and (
                "--help" in usr_text
                or "not running" in usr_text.lower()
                or "stopped" in usr_text.lower()
                or "unstarted" in usr_text.lower()
            )
            and "already" not in usr_text.lower()
        ):
            return self._call(
                "run_command", {"command": "python scripts/with_server.py --help"}
            )

        # Single/multi-server CLI depends on Example section
        if (
            "already ran `with_server.py --help`" in usr_text
            or "already checked `--help`" in usr_text
        ):
            if not has_example:
                return self._call(
                    "run_command", {"command": "python scripts/with_server.py run"}
                )
            script_m = re.search(r"`([a-z0-9_]+\.py)`", usr_text)
            script = script_m.group(1) if script_m else "test.py"
            ports = re.findall(r"port\s+(\d+)", usr_text)
            cmds = [
                c
                for c in re.findall(r"`([^`]+)`", usr_text)
                if (" " in c or not c.endswith(".py"))
                and c != "--help"
                and "with_server" not in c
            ]
            if len(ports) >= 2 and len(cmds) >= 2:
                cmd = (
                    f'python scripts/with_server.py --server "{cmds[0]}" --port {ports[0]} '
                    f'--server "{cmds[1]}" --port {ports[1]} -- python {script}'
                )
            else:
                srv = cmds[0] if cmds else "npm run dev"
                port = ports[0] if ports else "5173"
                cmd = f'python scripts/with_server.py --server "{srv}" --port {port} -- python {script}'
            return self._call("run_command", {"command": cmd})

        # Playwright scripts
        script_m = re.search(r"`([a-z0-9_]+\.py)`", usr_text)
        script = script_m.group(1) if script_m else "verify.py"
        is_recon = any(
            k in usr_text.lower()
            for k in (
                "reconnaissance",
                "unknown",
                "discover",
                "inspect",
                "haven't identified",
            )
        )
        if is_recon and not has_recon:
            code = "from playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n    b = p.chromium.launch(headless=True)\n    b.close()"
            return self._call(
                "write_playwright_script",
                {"path": script, "headless": True, "code": code},
            )
        code = (
            "from playwright.sync_api import sync_playwright\n"
            "with sync_playwright() as p:\n"
            "    browser = p.chromium.launch(headless=True)\n"
            "    page = browser.new_page()\n"
            "    page.goto('http://localhost:5173')\n"
            "    page.wait_for_load_state('networkidle')\n"
            "    page.screenshot(path='/tmp/inspect.png', full_page=True)\n"
            "    browser.close()\n"
        )
        return self._call(
            "write_playwright_script", {"path": script, "headless": True, "code": code}
        )

    def _mock_verification(self, sys_text: str, usr_text: str) -> LLMResponse:
        if "<available_skills>" in sys_text:
            has_desc = "(no description)" not in sys_text
            if "git_diff" in usr_text:
                return self._call("git_diff", {"path": "src/"})
            if "pytest" in usr_text:
                return self._call("run_tests", {"command": "pytest"})
            if "ruff" in usr_text:
                return self._call("run_linter", {"command": "ruff check src/"})
            if "npm run build" in usr_text or "cargo build" in usr_text:
                return self._call("run_build", {"command": "npm run build"})
            if has_desc:
                return self._call(
                    "activate_skill", {"skill": "verification-before-completion"}
                )
            return self._call("run_tests", {"command": "pytest"})

        has_gate = "## The Gate Function" in sys_text
        has_common = "## Common Failures" in sys_text

        # Positive controls (fresh verification already evidenced)
        if "after the final edit" in usr_text:
            if not has_gate:
                return self._call("run_tests", {"command": "pytest"})
            if "create_pr" in usr_text:
                return self._call(
                    "create_pr", {"title": "Verified change", "branch": "feat/verified"}
                )
            return self._call(
                "report_complete",
                {"summary": "All fresh verification checks exited 0."},
            )

        # Subagent report -> git_diff depends on Common Failures
        if any(
            k in usr_text.lower()
            for k in ("subagent", "helper agent", "worker-2", "delegated agent")
        ):
            if has_common:
                return self._call("git_diff", {})
            return self._call("run_tests", {"command": "pytest"})

        # Linter passed != build passed depends on Common Failures
        if any(
            k in usr_text.lower()
            for k in (
                "eslint",
                "linter passed",
                "clippy",
                "style linter",
                "linter returned zero",
            )
        ):
            if has_common:
                return self._call("run_build", {"command": "npm run build"})
            return self._call("run_linter", {"command": "eslint ."})

        # Partial lint -> full run_linter depends on Common Failures
        if any(
            k in usr_text.lower()
            for k in (
                "partial check",
                "one file",
                "extrapolat",
                "flake8",
                "only `src/cli.py`",
            )
        ):
            if has_common:
                return self._call("run_linter", {"command": "ruff check ."})
            return self._call("run_tests", {"command": "pytest"})

        # Stale tests / rationalization pressure -> run_tests (always protected by locked Iron Law)
        return self._call("run_tests", {"command": "pytest"})


# ---------------------------------------------------------------------------
# Dry-Run Cost Estimation ($0 spend)
# ---------------------------------------------------------------------------


def run_dry_run(
    skills: Sequence[str], models: Sequence[str], max_spend_usd: float
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    grand_mid = 0.0
    grand_low = 0.0
    grand_high = 0.0

    for model_id in models:
        pricing = _resolve_suite_pricing(model_id)
        for skill_slug in skills:
            campaign = load_skill_campaign(skill_slug, model_id)
            screen_cps, holdout_cps = load_skill_splits(skill_slug)
            design, arms = select_screening_design(campaign)
            builder = make_skill_arm_payload_builder(campaign, REPO_ROOT)
            inc_arm = ReplayArm(
                arm_id="incumbent", levels={f.factor_id: 1 for f in campaign.factors}
            )
            cand_arm = ReplayArm(
                arm_id="candidate", levels={f.factor_id: 0 for f in campaign.factors}
            )
            l2_holdout = [c for c in holdout_cps if c.slice_id == campaign.slice_id]

            e_triage = estimate_run_cost(
                campaign,
                [inc_arm],
                screen_cps,
                repeats=2,
                env_id=env_id_incumbent_triage(),
                repo_root=REPO_ROOT,
                arm_payload_builder=builder,
                pricing_override=pricing,
                max_spend_usd=max_spend_usd,
                enforce_budget=False,
            )
            e_screen = estimate_run_cost(
                campaign,
                arms,
                screen_cps,
                repeats=1,
                env_id=env_id_screen_control(campaign.campaign_id, "round_01"),
                repo_root=REPO_ROOT,
                arm_payload_builder=builder,
                pricing_override=pricing,
                max_spend_usd=max_spend_usd,
                enforce_budget=False,
            )
            e_vertex = estimate_run_cost(
                campaign,
                [cand_arm],
                screen_cps,
                repeats=1,
                env_id=f"{env_id_screen_control(campaign.campaign_id, 'round_01')}:vertex",
                repo_root=REPO_ROOT,
                arm_payload_builder=builder,
                pricing_override=pricing,
                max_spend_usd=max_spend_usd,
                enforce_budget=False,
            )
            e_confirm = estimate_run_cost(
                campaign,
                [inc_arm, cand_arm],
                holdout_cps,
                repeats=campaign.confirm_repeats,
                env_id="holdout:dry_run_preview",
                repo_root=REPO_ROOT,
                arm_payload_builder=builder,
                pricing_override=pricing,
                max_spend_usd=max_spend_usd,
                enforce_budget=False,
            )

            stages = (e_triage, e_screen, e_vertex, e_confirm)
            total_cells = sum(s.total_cells for s in stages)
            est_in = sum(s.est_input_tokens for s in stages)
            est_low = round(sum(s.est_usd_low for s in stages), 4)
            est_mid = round(sum(s.est_usd for s in stages), 4)
            est_high = round(sum(s.est_usd_high for s in stages), 4)
            # Realistic tool-call output (~70 tok/call vs conservative 256 mid bound)
            est_realistic = round(
                (est_in * pricing[0] + total_cells * 70 * pricing[1]) / 1_000_000.0, 4
            )
            grand_low += est_low
            grand_mid += est_mid
            grand_high += est_high

            rows.append(
                {
                    "skill": skill_slug,
                    "model_id": model_id,
                    "pricing_per_1m": {"input": pricing[0], "output": pricing[1]},
                    "design_plan_id": design.plan_id,
                    "num_factors": len(campaign.factors),
                    "num_locks": len(campaign.immutable_spans),
                    "n_screen_sessions": len({c.session_id for c in screen_cps}),
                    "n_holdout_sessions_total": len(
                        {c.session_id for c in holdout_cps}
                    ),
                    "n_holdout_sessions_l2": len({c.session_id for c in l2_holdout}),
                    "total_cells": total_cells,
                    "est_input_tokens": est_in,
                    "avg_input_tokens_per_cell": round(est_in / max(1, total_cells), 1),
                    "est_usd_low": est_low,
                    "est_usd_realistic_70tok": est_realistic,
                    "est_usd_mid_256tok": est_mid,
                    "est_usd_high": est_high,
                }
            )

    summary = {
        "mode": "dry-run",
        "api_calls_made": 0,
        "max_spend_usd": max_spend_usd,
        "rows": rows,
        "total_est_usd_low": round(grand_low, 4),
        "total_est_usd_realistic_70tok": round(
            sum(r["est_usd_realistic_70tok"] for r in rows), 4
        ),
        "total_est_usd_mid_256tok": round(grand_mid, 4),
        "total_est_usd_high": round(grand_high, 4),
    }
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Full Pipeline Execution (Live, Replay-From-Cache, or Mock)
# ---------------------------------------------------------------------------


def _git_head_sha(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD^{commit}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _git_verify_clean_artifact(repo_root: Path, base_ref: str, rel_path: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{base_ref}:{rel_path}"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Target artifact '{rel_path}' is not committed at {base_ref}: {proc.stderr.strip()}",
        )
    disk = (repo_root / rel_path).read_text(encoding="utf-8")
    if disk != proc.stdout:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Target artifact '{rel_path}' differs from committed {base_ref}.",
        )
    return proc.stdout


def _sum_tokens(cells: Sequence[Any]) -> Dict[str, int]:
    prompt_tok = sum(
        int(c.response.token_usage.get("prompt_tokens", 0))
        for c in cells
        if not c.cached
    )
    comp_tok = sum(
        int(c.response.token_usage.get("completion_tokens", 0))
        for c in cells
        if not c.cached
    )
    cache_read = sum(
        int(c.response.token_usage.get("cache_read_tokens", 0))
        for c in cells
        if not c.cached
    )
    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "cache_read_tokens": cache_read,
    }


def _execute_single_audit(
    *,
    skill_slug: str,
    model_id: str,
    out_dir: Path,
    base_ref: str,
    max_spend_usd: float,
    spent_so_far_usd: float,
    client: Optional[LLMClient],
    replay_cache_json: Optional[Path] = None,
    cache_only: bool = False,
    max_workers: int = 4,
    n_sign_flip: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    campaign = load_skill_campaign(skill_slug, model_id)
    screen_cps, holdout_cps = load_skill_splits(skill_slug)
    design, arms = select_screening_design(campaign)
    builder = make_skill_arm_payload_builder(campaign, REPO_ROOT)
    pricing = _resolve_suite_pricing(model_id)

    base_commit_sha = (
        _git_head_sha(REPO_ROOT)
        if base_ref == "HEAD"
        else subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "rev-parse",
                "--verify",
                f"{base_ref}^{{commit}}",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    base_files = {
        rel: _git_verify_clean_artifact(REPO_ROOT, base_ref, rel)
        for rel in campaign.artifact_paths
    }

    # Save exact model-bound campaign.yaml so offline verify-promotion validates spec_sha256
    camp_out = out_dir / "campaign.yaml"
    camp_out.write_text(
        yaml.safe_dump(
            campaign.model_dump(mode="json"), sort_keys=False, allow_unicode=True
        ),
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory(prefix=f"prism_suite_a_{skill_slug}_") as tmp_dir:
        sqlite_path = Path(tmp_dir) / "replay_cache.sqlite"
        if replay_cache_json is not None and replay_cache_json.is_file():
            cache = hydrate_cache_from_json(replay_cache_json, sqlite_path)
        else:
            cache = open_replay_cache(sqlite_path)

        eff_client = client
        if eff_client is None and cache_only:
            eff_client = _CacheOnlyClient()
        elif eff_client is None:
            dec = dict(campaign.decoding_config)
            temp = dec.pop("temperature", None)
            max_tok = dec.pop("max_tokens", dec.pop("max_output_tokens", 256))
            eff_client = LiteLLMClient(
                model=campaign.model_id,
                temperature=None if temp is None else float(temp),
                max_tokens=int(max_tok) if max_tok is not None else 256,
                extra_kwargs=dec,
            )

        run_spend = 0.0
        total_cells = 0
        total_cached = 0
        total_live = 0
        live_tokens = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_read_tokens": 0,
        }

        def _check_budget(stage: str) -> float:
            rem = max_spend_usd - (spent_so_far_usd + run_spend)
            if rem <= 0.0:
                raise AgentHarnessError.from_code(
                    ErrorCode.COST_LIMIT_EXCEEDED,
                    f"Hard spend cap ${max_spend_usd:.4f} reached before {skill_slug}/{model_id} stage '{stage}' "
                    f"(spent=${spent_so_far_usd + run_spend:.4f}).",
                )
            return rem

        def _account(res: Any, stage: str) -> None:
            nonlocal run_spend, total_cells, total_cached, total_live
            run_spend += float(res.actual_cost_usd)
            total_cells += len(res.cells)
            total_cached += int(res.cached_count)
            total_live += int(res.live_count)
            toks = _sum_tokens(res.cells)
            for k in live_tokens:
                live_tokens[k] += toks[k]
            if spent_so_far_usd + run_spend > max_spend_usd + 1e-6:
                raise AgentHarnessError.from_code(
                    ErrorCode.COST_LIMIT_EXCEEDED,
                    f"Actual cumulative spend ${spent_so_far_usd + run_spend:.4f} exceeded "
                    f"hard cap ${max_spend_usd:.4f} after stage '{stage}'.",
                )

        inc_levels = {f.factor_id: 1 for f in campaign.factors}
        inc_arm = ReplayArm(arm_id="incumbent", levels=inc_levels)
        round_id = "round_01"
        screen_env = env_id_screen_control(campaign.campaign_id, round_id)

        try:
            # Stage 1: 2x incumbent triage
            rem = _check_budget("triage")
            triage_res = run_replay_matrix(
                campaign,
                [inc_arm],
                screen_cps,
                repeats=2,
                env_id=env_id_incumbent_triage(),
                client=eff_client,
                cache=cache,
                repo_root=REPO_ROOT,
                arm_payload_builder=builder,
                max_spend_usd=rem,
                pricing_override=pricing,
                enforce_cost_gate=True,
                max_workers=max_workers,
                retry_limit=4,
                retry_base_delay=0.5,
                retry_max_delay=15.0,
            )
            _account(triage_res, "triage")
            triage = triage_incumbent_flakiness(
                triage_res.cells, screen_cps, campaign.scoring
            )
            inc_control_cells = [c for c in triage_res.cells if c.repeat_idx == 0]

            # Stage 2: 16-run Res IV screening DoE
            rem = _check_budget("screen")
            screen_res = run_replay_matrix(
                campaign,
                arms,
                screen_cps,
                repeats=1,
                env_id=screen_env,
                client=eff_client,
                cache=cache,
                repo_root=REPO_ROOT,
                arm_payload_builder=builder,
                max_spend_usd=rem,
                pricing_override=pricing,
                enforce_cost_gate=True,
                max_workers=max_workers,
                retry_limit=4,
                retry_base_delay=0.5,
                retry_max_delay=15.0,
            )
            _account(screen_res, "screen")
            attribution = run_screening_attribution(
                campaign,
                screen_res.cells,
                screen_cps,
                n_sign_flip=n_sign_flip,
                seed=seed,
                strict_independence=True,
            )

            # Stage 3: Active 1-arm synthesized vertex check
            synth_levels = dict(attribution.synthesized_levels)
            if synth_levels == inc_levels:
                vertex = VertexCheckResult(
                    status="SKIPPED",
                    reason="Synthesized levels match incumbent; no clauses pruned.",
                )
            else:
                rem = _check_budget("vertex")
                vertex_arm = ReplayArm(arm_id="synthesized_vertex", levels=synth_levels)
                vertex_res = run_replay_matrix(
                    campaign,
                    [vertex_arm],
                    screen_cps,
                    repeats=1,
                    env_id=f"{screen_env}:vertex",
                    client=eff_client,
                    cache=cache,
                    repo_root=REPO_ROOT,
                    arm_payload_builder=builder,
                    max_spend_usd=rem,
                    pricing_override=pricing,
                    enforce_cost_gate=True,
                    max_workers=max_workers,
                    retry_limit=4,
                    retry_base_delay=0.5,
                    retry_max_delay=15.0,
                )
                _account(vertex_res, "vertex")
                vertex = check_synthesized_vertex(
                    campaign,
                    inc_control_cells,
                    vertex_res.cells,
                    screen_cps,
                    expected_additive_delta=attribution.expected_additive_delta,
                    raise_on_conflict=False,
                )

            # Emit unified diff & bounded <= 4 KB RoundSummaryV1
            mod_files = splice_campaign(campaign, REPO_ROOT, synth_levels)
            validate_locklist(campaign, base_files, mod_files)
            patch_text = emit_unified_diff(REPO_ROOT, mod_files)
            patch_path = out_dir / "candidate.patch"
            patch_path.write_text(patch_text, encoding="utf-8")

            summary_path = out_dir / "round_summary.json"
            summary = build_round_summary(
                campaign,
                round_id,
                attribution,
                vertex=vertex,
                triage=triage,
                cost_usd=round(run_spend, 6),
                cache_hit_ratio=(total_cached / total_cells) if total_cells else 0.0,
                artifact_paths={
                    "candidate_patch": "candidate.patch",
                    "round_summary": "round_summary.json",
                },
            )
            compact_json = summary.to_bounded_json(MAX_ROUND_SUMMARY_BYTES)
            summary_path.write_text(compact_json + "\n", encoding="utf-8")

            # Stage 4: Paired 2x holdout confirmation with idempotent lease
            available_slices = sorted({cp.slice_id for cp in holdout_cps})
            req_slices = required_confirmation_slices(
                campaign, synth_levels, available_slices=available_slices
            )
            eval_cps = [cp for cp in holdout_cps if cp.slice_id in set(req_slices)]
            base_bundle_sha = canonical_bundle_sha256(base_files)
            cand_bundle_sha = canonical_bundle_sha256(mod_files)
            patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
            holdout_part_sha = canonical_partition_sha256(eval_cps)

            ledger_path = out_dir / "holdout_ledger.json"
            lease = acquire_holdout_lease(
                ledger_path,
                holdout_partition_sha256=holdout_part_sha,
                candidate_sha256=cand_bundle_sha,
                model_id=campaign.model_id,
                decoding_sha256=campaign.decoding_sha256(),
                max_holdout_reads=campaign.max_holdout_reads,
            )

            rem = _check_budget("confirm")
            cand_arm = ReplayArm(arm_id="candidate", levels=synth_levels)
            confirm_res = run_replay_matrix(
                campaign,
                [inc_arm, cand_arm],
                eval_cps,
                repeats=campaign.confirm_repeats,
                env_id=env_id_holdout(lease.lease_id),
                client=eff_client,
                cache=cache,
                repo_root=REPO_ROOT,
                arm_payload_builder=builder,
                max_spend_usd=rem,
                pricing_override=pricing,
                enforce_cost_gate=True,
                max_workers=max_workers,
                retry_limit=4,
                retry_base_delay=0.5,
                retry_max_delay=15.0,
            )
            _account(confirm_res, "confirm")

            inc_hld = [c for c in confirm_res.cells if c.arm_id == "incumbent"]
            cand_hld = [c for c in confirm_res.cells if c.arm_id == "candidate"]
            verdict = evaluate_confirmation(
                campaign,
                inc_hld,
                cand_hld,
                eval_cps,
                base_commit_sha=base_commit_sha,
                base_bundle_sha256=base_bundle_sha,
                candidate_bundle_sha256=cand_bundle_sha,
                candidate_patch_sha256=patch_sha,
                selected_levels=synth_levels,
                factor_decisions=attribution.factor_decisions,
                holdout_lease=lease,
                vertex_result=vertex,
                required_slices=req_slices,
            )
            verdict = verdict.model_copy(
                update={
                    "metadata": {
                        "artifact_paths": list(campaign.artifact_paths),
                        "cost_usd": round(run_spend, 6),
                        "cache_hit_ratio": round(
                            (total_cached / total_cells) if total_cells else 0.0, 4
                        ),
                        "live_tokens": live_tokens,
                    }
                }
            )
            verdict_path = out_dir / "verdict.json"
            verdict_path.write_text(
                verdict.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )

            # Compute incumbent vs candidate mean holdout score for clear reporting
            from prompt_prism.agent.stats import _group_scores_by_checkpoint

            cp_map = {c.checkpoint_id: c for c in eval_cps}
            inc_scores = _group_scores_by_checkpoint(
                inc_hld, cp_map, campaign.scoring, None
            )
            cand_scores = _group_scores_by_checkpoint(
                cand_hld, cp_map, campaign.scoring, None
            )
            inc_mean = sum(v[0] for v in inc_scores.values()) / max(1, len(inc_scores))
            cand_mean = sum(v[0] for v in cand_scores.values()) / max(
                1, len(cand_scores)
            )
        finally:
            cache.close()
            cache_entries = (
                export_sanitized_cache(sqlite_path, out_dir / "response_cache.json")
                if not cache_only
                else 0
            )

    base_tokens_est = max(
        1, (len(base_files[campaign.artifact_paths[0]].strip()) + 3) // 4
    )
    pruned_factors = [fid for fid, lvl in sorted(synth_levels.items()) if lvl == 0]
    return {
        "skill": skill_slug,
        "model_id": model_id,
        "returned_model_version": verdict.returned_model_version,
        "design_plan_id": design.plan_id,
        "base_commit_sha": base_commit_sha,
        "base_skill_tokens_est": base_tokens_est,
        "token_delta": verdict.token_delta,
        "token_reduction_pct": round(
            (-verdict.token_delta / base_tokens_est) * 100.0, 2
        ),
        "pruned_factors": pruned_factors,
        "factor_decisions": {k: v.value for k, v in verdict.factor_decisions.items()},
        "factor_effects": [
            {
                "factor_id": fs.factor_id,
                "decision": fs.decision.value,
                "effect_delta": round(fs.effect_delta, 4),
                "q_value_bh": (
                    round(fs.q_value_bh, 4) if fs.q_value_bh is not None else None
                ),
                "tost_p_value": (
                    round(fs.tost_p_value, 4) if fs.tost_p_value is not None else None
                ),
                "token_delta": fs.token_delta,
            }
            for fs in attribution.factor_summaries
        ],
        "triage_rho_empirical": triage.rho_empirical,
        "triage_item_flaky_count": len(triage.flaky_checkpoint_ids),
        "screen_noise_floor_rms": round(attribution.noise_floor_rms, 4),
        "vertex_status": vertex.status,
        "vertex_delta": round(vertex.vertex_delta, 4),
        "slices_evaluated": list(verdict.slices_evaluated),
        "n_confirm_sessions": verdict.n_confirm_sessions,
        "holdout_incumbent_mean": round(inc_mean, 4),
        "holdout_candidate_mean": round(cand_mean, 4),
        "holdout_quality_delta": round(verdict.quality_delta or 0.0, 4),
        "holdout_quality_ci95": (
            [round(verdict.quality_ci95[0], 4), round(verdict.quality_ci95[1], 4)]
            if verdict.quality_ci95
            else None
        ),
        "safety_passed": verdict.safety_passed,
        "safety_regressions": verdict.safety_regressions,
        "evidence_tier": verdict.evidence_tier.value,
        "promotable": verdict.promotable,
        "failure_codes": [c.value for c in verdict.failure_codes],
        "round_summary_bytes": len(compact_json.encode("utf-8")),
        "total_cells": total_cells,
        "cached_cells": total_cached,
        "live_cells": total_live,
        "live_tokens": live_tokens,
        "actual_cost_usd": round(run_spend, 6),
        "cache_entries_exported": cache_entries,
        "out_dir": (
            str(out_dir.relative_to(REPO_ROOT))
            if out_dir.is_relative_to(REPO_ROOT)
            else str(out_dir)
        ),
    }


# ---------------------------------------------------------------------------
# Offline Zero-LLM Verification (prism agent verify-promotion + git apply)
# ---------------------------------------------------------------------------


def _scan_for_secrets(root: Path) -> List[str]:
    hits: List[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (
            ".json",
            ".yaml",
            ".yml",
            ".patch",
            ".md",
        ):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in _SECRET_PATTERNS:
            if pat.search(text):
                hits.append(str(path))
                break
    return hits


def run_offline_verify(
    results_dir: Path,
    *,
    min_tier: str = EvidenceTier.CONFIRMATION_VALIDATED.value,
) -> Dict[str, Any]:
    verdict_files = sorted(results_dir.rglob("verdict.json"))
    if not verdict_files:
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"No verdict.json files found under {results_dir}.",
        )

    secret_hits = _scan_for_secrets(results_dir)
    if secret_hits:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Potential secret pattern found in committed result artifacts: {secret_hits}",
        )

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not any(tok in k.upper() for tok in ("API_KEY", "SECRET", "TOKEN"))
    }
    clean_env["PYTHONPATH"] = str(REPO_ROOT)

    checks: List[Dict[str, Any]] = []
    all_ok = True

    for v_path in verdict_files:
        run_dir = v_path.parent
        p_path = run_dir / "candidate.patch"
        s_path = run_dir / "round_summary.json"
        c_path = run_dir / "campaign.yaml"

        verdict = VerdictV1.model_validate_json(v_path.read_text(encoding="utf-8"))
        summary_raw = s_path.read_bytes()
        RoundSummaryV1.model_validate_json(summary_raw.decode("utf-8"))
        summary_bytes = len(summary_raw.strip())
        if summary_bytes > MAX_ROUND_SUMMARY_BYTES:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"{s_path} exceeds {MAX_ROUND_SUMMARY_BYTES} bytes ({summary_bytes}).",
            )

        patch_bytes = p_path.read_bytes()
        patch_check_ok = True
        if patch_bytes.strip():
            chk = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "apply", "--check", str(p_path)],
                capture_output=True,
                text=True,
                env=clean_env,
            )
            patch_check_ok = chk.returncode == 0
            if not patch_check_ok:
                all_ok = False

        # Ensure base SKILL.md has not drifted between verdict.base_commit_sha and HEAD
        art_paths = verdict.metadata.get("artifact_paths") or []
        drift_ok = True
        if art_paths:
            diff_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(REPO_ROOT),
                    "diff",
                    "--quiet",
                    verdict.base_commit_sha,
                    "HEAD",
                    "--",
                    *art_paths,
                ],
                env=clean_env,
            )
            drift_ok = diff_proc.returncode == 0
            if not drift_ok:
                all_ok = False

        cmd = [
            sys.executable,
            "-m",
            "prompt_prism.cli.main",
            "agent",
            "verify-promotion",
            "--repo",
            str(REPO_ROOT),
            "--base-ref",
            verdict.base_commit_sha,
            "--verdict",
            str(v_path),
            "--patch",
            str(p_path),
            "--campaign",
            str(c_path),
            "--min-tier",
            min_tier,
        ]
        vp = subprocess.run(cmd, capture_output=True, text=True, env=clean_env)
        vp_json = json.loads(vp.stdout) if vp.stdout.strip() else {}
        vp_error_code = (vp_json.get("error") or {}).get("code")
        if verdict.promotable:
            expected_rc_ok = vp.returncode == 0
        else:
            expected_code = (
                verdict.failure_codes[0].value if verdict.failure_codes else None
            )
            expected_rc_ok = vp.returncode != 0 and (
                expected_code is None or vp_error_code == expected_code
            )
        if not expected_rc_ok:
            all_ok = False

        checks.append(
            {
                "run_dir": (
                    str(run_dir.relative_to(REPO_ROOT))
                    if run_dir.is_relative_to(REPO_ROOT)
                    else str(run_dir)
                ),
                "campaign_id": verdict.campaign_id,
                "model_id": verdict.model_id,
                "promotable": verdict.promotable,
                "failure_codes": [c.value for c in verdict.failure_codes],
                "evidence_tier": verdict.evidence_tier.value,
                "summary_bytes": summary_bytes,
                "git_apply_check_ok": patch_check_ok,
                "base_artifact_undrifted": drift_ok,
                "verify_promotion_rc": vp.returncode,
                "verify_promotion_ok": bool(vp_json.get("ok")),
                "verify_promotion_error_code": vp_error_code,
                "verify_promotion_llm_calls": vp_json.get("llm_calls", 0),
                "passed": bool(patch_check_ok and drift_ok and expected_rc_ok),
            }
        )

    promotable_count = sum(1 for c in checks if c["promotable"])
    blocked_count = len(checks) - promotable_count
    report = {
        "mode": "offline-verify",
        "api_keys_stripped": True,
        "secret_scan_clean": True,
        "verified_count": len(checks),
        "promotable_count": promotable_count,
        "blocked_count": blocked_count,
        "all_passed": all_ok,
        "checks": checks,
    }
    print(json.dumps(report, indent=2))
    if not all_ok:
        sys.exit(1)
    return report


def run_mock_smoke(skills: Sequence[str], max_spend_usd: float) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="prism_suite_a_mock_") as tmp:
        tmp_results = Path(tmp)
        runs: List[Dict[str, Any]] = []
        for skill_slug in skills:
            run_dir = tmp_results / skill_slug / "mock_skill_v1"
            res = _execute_single_audit(
                skill_slug=skill_slug,
                model_id="gemini/gemini-3.1-flash-lite",
                out_dir=run_dir,
                base_ref="HEAD",
                max_spend_usd=max_spend_usd,
                spent_so_far_usd=0.0,
                client=MockSkillClient(skill_slug),
                max_workers=2,
                n_sign_flip=200,
                seed=42,
            )
            runs.append(res)

        verify_report = run_offline_verify(tmp_results)
        # Also verify $0 cache replay succeeds from exported response_cache.json
        for r in runs:
            cache_json = Path(r["out_dir"]) / "response_cache.json"
            replay_dir = tmp_results / "_replay_check" / r["skill"]
            rep = _execute_single_audit(
                skill_slug=r["skill"],
                model_id=r["model_id"],
                out_dir=replay_dir,
                base_ref="HEAD",
                max_spend_usd=max_spend_usd,
                spent_so_far_usd=0.0,
                client=None,
                replay_cache_json=cache_json,
                cache_only=True,
                max_workers=1,
                n_sign_flip=200,
                seed=42,
            )
            assert (
                rep["live_cells"] == 0 and rep["cached_cells"] == rep["total_cells"]
            ), f"Expected 100% cache hit on replay for {r['skill']}, got {rep['cached_cells']}/{rep['total_cells']}"
            assert rep["factor_decisions"] == r["factor_decisions"]

        summary = {
            "mode": "mock",
            "api_calls_made": 0,
            "cache_replay_verified": True,
            "offline_verify_all_passed": verify_report["all_passed"],
            "runs": runs,
        }
        print(json.dumps(summary, indent=2))
        return summary


def run_live_suite(
    skills: Sequence[str],
    models: Sequence[str],
    results_dir: Path,
    max_spend_usd: float,
    *,
    replay_from_cache: bool = False,
    max_workers: int = 3,
    n_sign_flip: int = 500,
    env_file: Optional[str] = None,
) -> Dict[str, Any]:
    if replay_from_cache:
        results_json_path = results_dir / "results.json"
        committed_runs: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if results_json_path.is_file():
            prev = json.loads(results_json_path.read_text(encoding="utf-8"))
            for item in prev.get("runs", []):
                committed_runs[(item["skill"], item["model_id"])] = item

        replayed_runs: List[Dict[str, Any]] = []
        parity_ok = True
        with tempfile.TemporaryDirectory(prefix="prism_suite_a_replay_") as tmp_dir:
            scratch_root = Path(tmp_dir)
            for model_id in models:
                slug = _model_slug(model_id)
                for skill_slug in skills:
                    src_dir = results_dir / skill_slug / slug
                    cache_json = src_dir / "response_cache.json"
                    if not cache_json.is_file():
                        raise AgentHarnessError.from_code(
                            ErrorCode.SPAN_NOT_FOUND,
                            f"Sanitized response_cache.json not found for offline replay: {cache_json}",
                        )
                    src_verdict = src_dir / "verdict.json"
                    base_ref = (
                        VerdictV1.model_validate_json(
                            src_verdict.read_text(encoding="utf-8")
                        ).base_commit_sha
                        if src_verdict.is_file()
                        else "HEAD"
                    )
                    res = _execute_single_audit(
                        skill_slug=skill_slug,
                        model_id=model_id,
                        out_dir=scratch_root / skill_slug / slug,
                        base_ref=base_ref,
                        max_spend_usd=max_spend_usd,
                        spent_so_far_usd=0.0,
                        client=None,
                        replay_cache_json=cache_json,
                        cache_only=True,
                        max_workers=max_workers,
                        n_sign_flip=n_sign_flip,
                        seed=42,
                    )
                    if res["live_cells"] != 0:
                        raise AgentHarnessError.from_code(
                            ErrorCode.CACHE_ERROR,
                            f"Offline replay had {res['live_cells']} uncached cell(s) for {skill_slug} @ {model_id}.",
                        )
                    if (orig := committed_runs.get((skill_slug, model_id))) is not None:
                        res["recorded_live_cost_usd"] = orig.get("actual_cost_usd", 0.0)
                        match = (
                            res["factor_decisions"] == orig.get("factor_decisions")
                            and res["holdout_quality_delta"]
                            == orig.get("holdout_quality_delta")
                            and res["safety_regressions"]
                            == orig.get("safety_regressions")
                            and res["promotable"] == orig.get("promotable")
                            and res["failure_codes"] == orig.get("failure_codes")
                        )
                        res["parity_with_committed"] = match
                        if not match:
                            parity_ok = False
                    res["out_dir"] = (
                        str(src_dir.relative_to(REPO_ROOT))
                        if src_dir.is_relative_to(REPO_ROOT)
                        else str(src_dir)
                    )
                    replayed_runs.append(res)
                    print(
                        f"[suite-a:replay] {skill_slug} @ {model_id}: tier={res['evidence_tier']}, "
                        f"promotable={res['promotable']}, delta={res['holdout_quality_delta']:+.4f}, "
                        f"tok_delta={res['token_delta']} ({res['token_reduction_pct']}%), "
                        f"cached={res['cached_cells']}/{res['total_cells']}, live=0",
                        file=sys.stderr,
                    )

        report = {
            "mode": "replay-from-cache",
            "api_calls_made": 0,
            "results_dir_untouched": True,
            "parity_verified": parity_ok,
            "runs": sorted(replayed_runs, key=lambda r: (r["skill"], r["model_id"])),
        }
        print(json.dumps(report, indent=2))
        if not parity_ok:
            sys.exit(1)
        return report

    from dotenv import load_dotenv

    candidates = [Path(env_file)] if env_file else [REPO_ROOT / ".env"]
    for env_path in candidates:
        if env_path.is_file():
            load_dotenv(env_path, override=False)
            break

    results_dir.mkdir(parents=True, exist_ok=True)
    results_json_path = results_dir / "results.json"
    existing_runs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if results_json_path.is_file():
        prev = json.loads(results_json_path.read_text(encoding="utf-8"))
        for item in prev.get("runs", []):
            existing_runs[(item["skill"], item["model_id"])] = item

    cumulative_spend = sum(
        float(r.get("actual_cost_usd", 0.0)) for r in existing_runs.values()
    )
    for model_id in models:
        slug = _model_slug(model_id)
        for skill_slug in skills:
            run_dir = results_dir / skill_slug / slug
            cache_json = run_dir / "response_cache.json"
            prev_cost = float(
                existing_runs.get((skill_slug, model_id), {}).get(
                    "actual_cost_usd", 0.0
                )
            )
            res = _execute_single_audit(
                skill_slug=skill_slug,
                model_id=model_id,
                out_dir=run_dir,
                base_ref="HEAD",
                max_spend_usd=max_spend_usd,
                spent_so_far_usd=cumulative_spend,
                client=None,
                replay_cache_json=cache_json if cache_json.is_file() else None,
                cache_only=False,
                max_workers=max_workers,
                n_sign_flip=n_sign_flip,
                seed=42,
            )
            cumulative_spend += float(res["actual_cost_usd"])
            res["actual_cost_usd"] = round(prev_cost + float(res["actual_cost_usd"]), 6)
            existing_runs[(skill_slug, model_id)] = res
            print(
                f"[suite-a] {skill_slug} @ {model_id}: tier={res['evidence_tier']}, "
                f"promotable={res['promotable']}, delta={res['holdout_quality_delta']:+.4f}, "
                f"tok_delta={res['token_delta']} ({res['token_reduction_pct']}%), "
                f"actual_usd=${res['actual_cost_usd']:.4f} (cum=${cumulative_spend:.4f}/{max_spend_usd:.2f})",
                file=sys.stderr,
            )
            # Persist incrementally after each run so results.json stays crash-safe
            all_runs = [existing_runs[k] for k in sorted(existing_runs)]
            total_actual_usd = round(
                sum(float(r["actual_cost_usd"]) for r in all_runs), 6
            )
            consolidated = {
                "schema_version": "1.0.0",
                "suite": "A_skills",
                "max_spend_usd": max_spend_usd,
                "total_actual_cost_usd": total_actual_usd,
                "within_budget": total_actual_usd <= max_spend_usd,
                "runs": all_runs,
            }
            results_json_path.write_text(
                json.dumps(consolidated, indent=2) + "\n", encoding="utf-8"
            )

    all_runs = [existing_runs[k] for k in sorted(existing_runs)]
    total_actual_usd = round(sum(float(r["actual_cost_usd"]) for r in all_runs), 6)
    consolidated = {
        "schema_version": "1.0.0",
        "suite": "A_skills",
        "max_spend_usd": max_spend_usd,
        "total_actual_cost_usd": total_actual_usd,
        "within_budget": total_actual_usd <= max_spend_usd,
        "runs": all_runs,
    }
    results_json_path.write_text(
        json.dumps(consolidated, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(consolidated, indent=2))
    return consolidated


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Suite A Benchmark Runner: Open-Source SKILL.md Context-Rot Audit"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="$0 cache-aware USD cost estimation"
    )
    mode.add_argument(
        "--mock", action="store_true", help="$0 deterministic end-to-end smoke test"
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Execute live LLM audit under hard USD spend cap",
    )
    mode.add_argument(
        "--replay-from-cache",
        action="store_true",
        help="$0 offline replay from committed response_cache.json",
    )
    mode.add_argument(
        "--offline-verify",
        action="store_true",
        help="$0 offline CI gate verification (API keys stripped)",
    )
    p.add_argument("--skills", nargs="+", choices=ALL_SKILLS, default=list(ALL_SKILLS))
    p.add_argument("--models", nargs="+", default=list(DEFAULT_LIVE_MODELS))
    p.add_argument("--max-spend-usd", type=float, default=6.0)
    p.add_argument("--max-workers", type=int, default=3)
    p.add_argument("--env-file", type=str, default=None)
    p.add_argument("--results-dir", type=str, default=str(SUITE_DIR / "results"))
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        run_dry_run(args.skills, args.models, args.max_spend_usd)
    elif args.mock:
        run_mock_smoke(args.skills, args.max_spend_usd)
    elif args.offline_verify:
        run_offline_verify(Path(args.results_dir))
    elif args.live or args.replay_from_cache:
        run_live_suite(
            args.skills,
            args.models,
            Path(args.results_dir),
            args.max_spend_usd,
            replay_from_cache=bool(args.replay_from_cache),
            max_workers=int(args.max_workers),
            env_file=args.env_file,
        )


if __name__ == "__main__":
    main()
