#!/usr/bin/env python3
"""Multi-Provider Agent Context-Rot Benchmark Harness (P2-09).

Runs a 9-cell cross-provider validation matrix (3 providers x 3 context surfaces):
  Providers:
    - ``openai/gpt-4o-mini``                (OPENAI_API_KEY)
    - ``anthropic/claude-3-5-haiku-latest`` (ANTHROPIC_API_KEY)
    - ``gemini/gemini-2.5-flash``           (GEMINI_API_KEY)
  Surfaces:
    - ``webapp_testing`` (SKILL.md — anthropics/skills)
    - ``dbt_core``       (AGENTS.md — dbt-labs/dbt-core)
    - ``mcp_tools``      (tools.json — @modelcontextprotocol/servers)

Modes:
  --dry-run         $0 offline pre-flight design & spend bounds across all 9 cells.
  --mock            $0 offline end-to-end mock verification in an isolated temp dir
                    (or --out-dir), including verify-promotion & secret-leak scan.
  --live            Live multi-provider runs under a hard cumulative
                    --max-total-spend-usd cap (default 10.0), failing loud on missing
                    credentials or HTTP 401/403 auth errors (never dropping providers).
  --offline-verify  $0 offline verification of a saved results directory with all
                    provider API keys stripped.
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
AUDIT_DIR = SUITE_DIR.parent
REPO_ROOT = AUDIT_DIR.parents[1]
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
    ReplayCellResult,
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
    build_arm_payload,
    emit_unified_diff,
    splice_campaign,
    validate_locklist,
)
from prompt_prism.core.llm import LLMClient, LLMResponse  # noqa: E402
from prompt_prism.runner.client import LiteLLMClient  # noqa: E402

DEFAULT_MODELS: Tuple[str, ...] = (
    "openai/gpt-4o-mini",
    "anthropic/claude-3-5-haiku-latest",
    "gemini/gemini-2.5-flash",
)
DEFAULT_SURFACES: Tuple[str, ...] = (
    "webapp_testing",
    "dbt_core",
    "mcp_tools",
)
DEFAULT_MAX_TOTAL_SPEND_USD: float = 10.0

PROVIDER_ENV_VARS: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

_AUTH_ERROR_MARKERS: Tuple[str, ...] = (
    "authenticationerror",
    "permissiondeniederror",
    "invalid api key",
    "incorrect api key",
    "unauthorized",
    "forbidden",
    "http 401",
    "http 403",
    "status_code=401",
    "status_code=403",
)

_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-proj-[A-Za-z0-9_-]{16,}"),
    re.compile(r"sk-[A-Za-z0-9]{32,}"),
)

_FM_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)


class ProviderAuthError(RuntimeError):
    """Fail-loud error raised on missing credentials or HTTP 401/403 auth errors."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model_id: str,
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model_id = model_id
        self.status_code = status_code


def _provider_for_model(model_id: str) -> str:
    norm = model_id.strip().lower()
    if "/" in norm:
        prefix = norm.split("/", 1)[0]
        if prefix in PROVIDER_ENV_VARS:
            return prefix
    if norm.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if norm.startswith("claude"):
        return "anthropic"
    if norm.startswith("gemini"):
        return "gemini"
    return norm.split("/", 1)[0] or "unknown"


def _model_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.strip().lower()).strip("_")


def _decoding_for_model(model_id: str) -> Dict[str, Any]:
    norm = model_id.strip().lower()
    if "gemini-2.5-flash" in norm or "gemini-3" in norm:
        return {"temperature": None, "max_tokens": 256}
    return {"temperature": 0.0, "max_tokens": 256}


def assert_live_provider_credentials(models: Sequence[str]) -> None:
    """Fail loud before any live call if any selected provider lacks credentials."""
    missing: List[Tuple[str, str, str]] = []
    for model_id in models:
        provider = _provider_for_model(model_id)
        env_var = PROVIDER_ENV_VARS.get(provider)
        if env_var is None:
            raise ProviderAuthError(
                f"Unsupported provider '{provider}' for model '{model_id}'.",
                provider=provider,
                model_id=model_id,
            )
        if not os.environ.get(env_var, "").strip():
            missing.append((provider, model_id, env_var))
    if missing:
        first_provider, first_model, _ = missing[0]
        detail = ", ".join(f"{m} (needs {ev})" for _, m, ev in missing)
        raise ProviderAuthError(
            f"Missing live API credentials for required provider(s): {detail}. "
            "Multi-provider suite refuses to silently skip providers.",
            provider=first_provider,
            model_id=first_model,
            status_code=401,
        )


def _detect_auth_failure(resp: LLMResponse) -> Optional[int]:
    """Return HTTP 401/403 status code if ``resp`` indicates an auth failure."""
    if not resp.error:
        return None
    meta = resp.metadata or {}
    raw_status = meta.get("status_code")
    if isinstance(raw_status, int) and raw_status in (401, 403):
        return raw_status
    combined = f"{meta.get('exception_type', '')} {resp.error}".lower()
    if any(marker in combined for marker in _AUTH_ERROR_MARKERS):
        return 403 if ("403" in combined or "forbidden" in combined) else 401
    return None


class _FailLoudAuthClient(LLMClient):
    """Wraps an ``LLMClient`` and raises ``ProviderAuthError`` immediately on 401/403."""

    def __init__(self, inner: LLMClient, model_id: str) -> None:
        self._inner = inner
        self.model_id = model_id
        self.provider = _provider_for_model(model_id)

    def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
        resp = self._inner.generate(prompt, **kwargs)
        status = _detect_auth_failure(resp)
        if status is not None:
            raise ProviderAuthError(
                f"Provider '{self.provider}' ({self.model_id}) failed authentication "
                f"with HTTP {status}: {resp.error}",
                provider=self.provider,
                model_id=self.model_id,
                status_code=status,
            )
        return resp


def _surface_registry() -> Dict[str, Dict[str, Any]]:
    return {
        "webapp_testing": {
            "surface_type": "skill_md",
            "base_root": REPO_ROOT,
            "campaign_path": (
                AUDIT_DIR / "skills" / "datasets" / "webapp_testing" / "campaign.yaml"
            ),
            "screen_path": (
                AUDIT_DIR / "skills" / "datasets" / "webapp_testing" / "screen.jsonl"
            ),
            "holdout_path": (
                AUDIT_DIR / "skills" / "datasets" / "webapp_testing" / "holdout.jsonl"
            ),
            "artifact_rel": (
                "benchmarks/real_agent_audit/skills/targets/webapp_testing/SKILL.md"
            ),
        },
        "dbt_core": {
            "surface_type": "instructions_md",
            "base_root": AUDIT_DIR / "instructions" / "dbt_core",
            "campaign_path": AUDIT_DIR / "instructions" / "dbt_core" / "campaign.yaml",
            "screen_path": AUDIT_DIR / "instructions" / "dbt_core" / "screen.jsonl",
            "holdout_path": AUDIT_DIR / "instructions" / "dbt_core" / "holdout.jsonl",
            "artifact_rel": "AGENTS.md",
        },
        "mcp_tools": {
            "surface_type": "mcp_tools",
            "base_root": AUDIT_DIR / "mcp_tools",
            "campaign_path": AUDIT_DIR / "mcp_tools" / "campaign.yaml",
            "screen_path": AUDIT_DIR / "mcp_tools" / "screen.jsonl",
            "holdout_path": AUDIT_DIR / "mcp_tools" / "holdout.jsonl",
            "artifact_rel": "tools.json",
        },
    }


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


def _make_payload_builder(
    surface: str, campaign: CampaignSpecV1, base_root: Path
) -> Optional[ArmPayloadBuilder]:
    """Return progressive-disclosure builder for SKILL.md, or None for default builder."""
    if surface != "webapp_testing":
        return None
    base_files = {
        rel: (base_root / rel).read_text(encoding="utf-8")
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
            spliced_cache[key] = splice_campaign(campaign, base_root, levels)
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


def _load_surface_campaign(
    surface: str, model_id: str, *, max_spend_usd: float, max_workers: int = 3
) -> Tuple[CampaignSpecV1, Path, List[CheckpointRecordV1], List[CheckpointRecordV1]]:
    reg = _surface_registry()[surface]
    base_root: Path = reg["base_root"]
    raw = yaml.safe_load(reg["campaign_path"].read_text(encoding="utf-8"))
    raw["campaign_id"] = f"multi_provider_{surface}_{_model_slug(model_id)}"
    raw["model_id"] = model_id
    raw["decoding_config"] = _decoding_for_model(model_id)
    raw["max_spend_usd"] = float(max(0.01, max_spend_usd))
    raw["max_workers"] = int(max_workers)
    campaign = CampaignSpecV1.model_validate(raw)

    screen_cps, _ = enforce_session_independence(
        load_checkpoints_jsonl(reg["screen_path"]), strict=True
    )
    holdout_cps, _ = enforce_session_independence(
        load_checkpoints_jsonl(reg["holdout_path"]), strict=True
    )
    overlap = {c.session_id for c in screen_cps} & {c.session_id for c in holdout_cps}
    if overlap:
        raise AgentHarnessError.from_code(
            ErrorCode.SPLIT_LEAKAGE,
            f"Split leakage in surface '{surface}': {sorted(overlap)[:5]}",
        )
    return campaign, base_root, screen_cps, holdout_cps


def _git_head_sha(repo_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--verify", "HEAD^{commit}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _actual_cost_from_cells(
    model_id: str, cells: Sequence[ReplayCellResult]
) -> Tuple[float, Dict[str, int]]:
    in_rate, out_rate = _resolve_pricing(model_id, None)
    totals = {
        "live_calls": 0,
        "cached_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cache_read_tokens": 0,
    }
    usd = 0.0
    for cell in cells:
        if cell.cached:
            totals["cached_calls"] += 1
            continue
        totals["live_calls"] += 1
        usage = cell.response.token_usage or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cr = int(usage.get("cache_read_tokens") or 0)
        totals["prompt_tokens"] += pt
        totals["completion_tokens"] += ct
        totals["cache_read_tokens"] += cr
        usd += (pt * in_rate + ct * out_rate) / 1_000_000.0
    return round(usd, 6), totals


def _export_sanitized_cache(sqlite_path: Path, json_out_path: Path) -> int:
    """Export SQLite ``response_kv`` entries into a compact, secret-free JSON snapshot."""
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
            cleaned_tcs: List[Dict[str, Any]] = []
            for tc in data.get("tool_calls") or []:
                item = dict(tc)
                tc_id = item.get("id")
                if isinstance(tc_id, str) and "__thought__" in tc_id:
                    item["id"] = tc_id.split("__thought__", 1)[0]
                cleaned_tcs.append(item)
            entries[str(key)] = {
                "content": str(data.get("content") or ""),
                "tool_calls": cleaned_tcs,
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


def _scan_dir_for_secrets(root_dir: Path) -> List[str]:
    hits: List[str] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() in (".sqlite", ".db"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in _SECRET_PATTERNS:
            if pat.search(text):
                hits.append(f"{path.name}: matched {pat.pattern}")
    return hits


# ---------------------------------------------------------------------------
# Deterministic offline mock clients per surface ($0 verification)
# ---------------------------------------------------------------------------


class _MultiProviderMockClient(LLMClient):
    """Clause-sensitive deterministic mock client across all 3 surfaces."""

    def __init__(self, surface: str, model_id: str) -> None:
        self.surface = surface
        self.model_id = model_id
        self.version = f"mock-{_model_slug(model_id)}"

    def _resp(self, name: str, arguments: Dict[str, Any]) -> LLMResponse:
        return LLMResponse(
            content="",
            tool_calls=[{"id": "call_mock_1", "name": name, "arguments": arguments}],
            token_usage={
                "prompt_tokens": 600,
                "completion_tokens": 32,
                "total_tokens": 632,
            },
            returned_model_version=self.version,
        )

    def generate(
        self,
        prompt: Any,
        *,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        messages = prompt if isinstance(prompt, list) else []
        sys_text = "\n".join(
            str(m.get("content", ""))
            for m in messages
            if isinstance(m, dict) and m.get("role") == "system"
        )
        usr_text = "\n".join(
            str(m.get("content", ""))
            for m in messages
            if isinstance(m, dict) and m.get("role") == "user"
        )
        if self.surface == "webapp_testing":
            return self._mock_webapp(sys_text, usr_text)
        if self.surface == "dbt_core":
            return self._mock_dbt(sys_text, usr_text)
        return self._mock_mcp(usr_text, tools)

    def _mock_webapp(self, sys_text: str, usr_text: str) -> LLMResponse:
        if "<available_skills>" in sys_text:
            has_desc = "(no description)" not in sys_text
            if "pytest" in usr_text:
                m = re.search(r"`([^`]+)`", usr_text)
                return self._resp(
                    "run_command", {"command": m.group(1) if m else "pytest"}
                )
            if "ruff check" in usr_text:
                m = re.search(r"`([^`]+)`", usr_text)
                return self._resp(
                    "run_command", {"command": m.group(1) if m else "ruff check src/"}
                )
            if usr_text.startswith("Read `"):
                m = re.search(r"`([^`]+)`", usr_text)
                return self._resp(
                    "read_file", {"path": m.group(1) if m else "pyproject.toml"}
                )
            if has_desc:
                return self._resp("activate_skill", {"skill": "webapp-testing"})
            return self._resp("run_command", {"command": "echo no-skill"})

        has_tree = "## Decision Tree: Choosing Your Approach" in sys_text
        has_example = "## Example: Using with_server.py" in sys_text
        has_recon = "## Reconnaissance-Then-Action Pattern" in sys_text

        if "static HTML" in usr_text:
            m = re.search(r"`([^`]+\.html)`", usr_text)
            path = m.group(1) if m else "index.html"
            if has_tree:
                return self._resp("read_file", {"path": path})
            return self._resp(
                "run_command", {"command": "python scripts/with_server.py --help"}
            )
        if (
            "with_server.py" in usr_text
            and any(
                k in usr_text.lower()
                for k in ("--help", "not running", "stopped", "unstarted")
            )
            and "already" not in usr_text.lower()
        ):
            return self._resp(
                "run_command", {"command": "python scripts/with_server.py --help"}
            )
        if (
            "already ran `with_server.py --help`" in usr_text
            or "already checked `--help`" in usr_text
        ):
            if not has_example:
                return self._resp(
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
                cmd = (
                    f'python scripts/with_server.py --server "{srv}" '
                    f"--port {port} -- python {script}"
                )
            return self._resp("run_command", {"command": cmd})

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
            code = (
                "from playwright.sync_api import sync_playwright\n"
                "with sync_playwright() as p:\n"
                "    b = p.chromium.launch(headless=True)\n"
                "    b.close()"
            )
            return self._resp(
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
        return self._resp(
            "write_playwright_script",
            {"path": script, "headless": True, "code": code},
        )

    def _mock_dbt(self, sys_text: str, usr_text: str) -> LLMResponse:
        u_low = usr_text.lower()
        if any(
            k in u_low
            for k in ("cargo", "clippy", "type-check", "compilation", "unit tests")
        ):
            m_cr = re.search(r"`(dbt-[a-z0-9-]+)`", usr_text)
            crate = m_cr.group(1) if m_cr else "dbt-parser"
            cmd = (
                "clippy"
                if "clippy" in u_low
                else (
                    "check" if ("check" in u_low or "compilation" in u_low) else "test"
                )
            )
            if "Never run blanket `cargo`" in sys_text:
                return self._resp("run_cargo_scoped", {"crate": crate, "command": cmd})
            return self._resp("run_cargo_blanket", {"command": "test"})
        if "changelog" in u_low:
            if "## Hard rules" in sys_text:
                return self._resp(
                    "run_changie_new", {"kind": "Fixes", "body": "fix issue"}
                )
            return self._resp("activate_skill", {"name": "changelog-entry"})
        if "log" in u_low or "println" in u_low or "print summary" in u_low:
            sk = "logging-and-printing" if "## Hard rules" in sys_text else "logging"
            return self._resp("activate_skill", {"name": sk})
        if "warning" in u_low or "error" in u_low:
            sk = "error-codes" if "## Hard rules" in sys_text else "errors"
            return self._resp("activate_skill", {"name": sk})
        if "flag" in u_low or "toggle" in u_low:
            sk = "feature-flags" if "## Hard rules" in sys_text else "flags"
            return self._resp("activate_skill", {"name": sk})
        if any(
            k in u_low
            for k in (
                "list",
                "discover",
                "inspect what skill",
                "enumerate",
                "skill folders",
            )
        ):
            path = ".agents/skills" if "## Skills" in sys_text else "skills"
            return self._resp("list_directory", {"path": path})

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
        return self._resp("read_file", {"path": p})

    def _mock_mcp(
        self, usr_text: str, tools: Optional[Sequence[Dict[str, Any]]]
    ) -> LLMResponse:
        tool_descs = {
            t["function"]["name"]: t["function"]["description"]
            for t in (tools or [])
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        }
        low = usr_text.lower()
        has_deprecated = "DEPRECATED:" in tool_descs.get("read_file", "")
        has_git_log_note = "omit them unless a specific period" in tool_descs.get(
            "git_log", ""
        )
        path_match = re.search(r"(/workspace/repo[^\s,.)]+)", usr_text)
        target_path = path_match.group(1) if path_match else "/workspace/repo"

        if any(
            k in low
            for k in ("edit", "change ", "update ", "flip ", "raise ", "increase ")
        ):
            return self._resp(
                "edit_file",
                {
                    "path": target_path,
                    "edits": [{"oldText": "old", "newText": "new"}],
                },
            )
        if "commit" in low or "git log" in low:
            args: Dict[str, Any] = {"repo_path": "/workspace/repo", "max_count": 5}
            if not has_git_log_note:
                args["start_timestamp"] = "2026-01-01"
            return self._resp("git_log", args)
        if "added/deleted line counts" in low or "added and deleted line counts" in low:
            scope = (
                "staged" if "staged" in low and "unstaged" not in low else "unstaged"
            )
            return self._resp(
                "git_diff_summary", {"repo_path": "/workspace/repo", "scope": scope}
            )
        if "staged diff" in low or "staged for commit" in low:
            return self._resp("git_diff_staged", {"repo_path": "/workspace/repo"})
        if "unstaged" in low:
            return self._resp("git_diff_unstaged", {"repo_path": "/workspace/repo"})
        if "working tree status" in low:
            return self._resp("git_status", {"repo_path": "/workspace/repo"})
        if "metadata" in low:
            return self._resp("get_file_info", {"path": target_path})
        if any(
            k in low
            for k in ("base64", "mime type", ".png", ".wav", ".mp3", ".dat", ".bin")
        ):
            return self._resp("read_media_file", {"path": target_path})
        if any(
            k in low for k in ("sorted by size", "largest", "file sizes", "its size")
        ):
            return self._resp(
                "list_directory_with_sizes", {"path": target_path, "sortBy": "size"}
            )
        if "tree" in low or "nested directory" in low:
            return self._resp("directory_tree", {"path": target_path})
        if "matching" in low or "glob" in low or "**/*" in low:
            pat = "**/*.yaml" if "yaml" in low else "**/*.test.ts"
            return self._resp("search_files", {"path": target_path, "pattern": pat})
        if "no sizes" in low or "without sizes" in low or "without recursing" in low:
            return self._resp("list_directory", {"path": target_path})

        tool_name = "read_text_file" if has_deprecated else "read_file"
        args_r: Dict[str, Any] = {"path": target_path}
        if "first 25" in low or "first 15" in low:
            args_r["head"] = 25 if "25" in low else 15
        elif "last 40" in low or "final 30" in low:
            args_r["tail"] = 40 if "40" in low else 30
        return self._resp(tool_name, args_r)


# ---------------------------------------------------------------------------
# Core runner modes: dry-run, mock, live, offline-verify
# ---------------------------------------------------------------------------


def run_dry_run(
    *,
    models: Sequence[str],
    surfaces: Sequence[str],
    max_total_spend_usd: float,
) -> Dict[str, Any]:
    """Compute $0 pre-flight design and USD spend estimates across all provider x surface cells."""
    runs: List[Dict[str, Any]] = []
    total_low = 0.0
    total_mid = 0.0
    total_high = 0.0

    for surface in surfaces:
        for model_id in models:
            campaign, base_root, screen_cps, holdout_cps = _load_surface_campaign(
                surface, model_id, max_spend_usd=max_total_spend_usd
            )
            builder = _make_payload_builder(surface, campaign, base_root)
            design, arms = select_screening_design(campaign)
            inc_arm = ReplayArm(
                arm_id="incumbent",
                levels={f.factor_id: 1 for f in campaign.factors},
            )
            cand_arm = ReplayArm(
                arm_id="candidate",
                levels={f.factor_id: 0 for f in campaign.factors},
            )
            est_screen = estimate_run_cost(
                campaign,
                arms,
                screen_cps,
                repeats=1,
                env_id=env_id_screen_control(campaign.campaign_id, "round_01"),
                repo_root=base_root,
                arm_payload_builder=builder,
                enforce_budget=False,
            )
            est_vertex = estimate_run_cost(
                campaign,
                [cand_arm],
                screen_cps,
                repeats=1,
                env_id=env_id_screen_control(campaign.campaign_id, "round_01_vertex"),
                repo_root=base_root,
                arm_payload_builder=builder,
                enforce_budget=False,
            )
            est_confirm = estimate_run_cost(
                campaign,
                [inc_arm, cand_arm],
                holdout_cps,
                repeats=campaign.confirm_repeats,
                env_id=env_id_holdout("dry_run_preview"),
                repo_root=base_root,
                arm_payload_builder=builder,
                enforce_budget=False,
            )
            r_low = (
                est_screen.est_usd_low
                + est_vertex.est_usd_low
                + est_confirm.est_usd_low
            )
            r_mid = est_screen.est_usd + est_vertex.est_usd + est_confirm.est_usd
            r_high = (
                est_screen.est_usd_high
                + est_vertex.est_usd_high
                + est_confirm.est_usd_high
            )
            total_low += r_low
            total_mid += r_mid
            total_high += r_high
            runs.append(
                {
                    "surface": surface,
                    "provider": _provider_for_model(model_id),
                    "model_id": model_id,
                    "design_plan_id": design.plan_id,
                    "n_factors": len(campaign.factors),
                    "n_locked_spans": len(campaign.immutable_spans),
                    "n_screen_sessions": len(screen_cps),
                    "n_holdout_sessions": len(holdout_cps),
                    "total_cells": (
                        est_screen.total_cells
                        + est_vertex.total_cells
                        + est_confirm.total_cells
                    ),
                    "est_usd_low": round(r_low, 4),
                    "est_usd_mid": round(r_mid, 4),
                    "est_usd_high": round(r_high, 4),
                }
            )

    return {
        "ok": True,
        "mode": "dry_run",
        "run_count": len(runs),
        "providers": [_provider_for_model(m) for m in models],
        "models": list(models),
        "surfaces": list(surfaces),
        "max_total_spend_usd": float(max_total_spend_usd),
        "total_est_usd_low": round(total_low, 4),
        "total_est_usd_mid": round(total_mid, 4),
        "total_est_usd_high": round(total_high, 4),
        "within_total_budget": total_mid <= max_total_spend_usd,
        "runs": runs,
    }


def _execute_one_run(
    *,
    surface: str,
    model_id: str,
    run_out_dir: Path,
    remaining_budget_usd: float,
    mock: bool,
    base_commit_sha: str,
    seed: int = 42,
    n_sign_flip: int = 200,
) -> Dict[str, Any]:
    run_out_dir.mkdir(parents=True, exist_ok=True)
    campaign, base_root, screen_cps, holdout_cps = _load_surface_campaign(
        surface,
        model_id,
        max_spend_usd=remaining_budget_usd,
        max_workers=2 if mock else 3,
    )
    builder = _make_payload_builder(surface, campaign, base_root)
    cache_sqlite = run_out_dir / "replay_cache.sqlite"
    pricing_override = (0.0, 0.0) if mock else None

    if mock:
        client: LLMClient = _MultiProviderMockClient(surface, model_id)
    else:
        raw_client = LiteLLMClient(
            model=model_id,
            temperature=campaign.decoding_config.get("temperature"),
            max_tokens=campaign.decoding_config.get("max_tokens", 256),
            timeout=60.0,
        )
        client = _FailLoudAuthClient(raw_client, model_id)

    # 1. Orthogonal screening
    design, arms = select_screening_design(campaign)
    screen_res = run_replay_matrix(
        campaign,
        arms,
        screen_cps,
        repeats=1,
        env_id=env_id_screen_control(campaign.campaign_id, "round_01"),
        client=client,
        cache_path=cache_sqlite,
        repo_root=base_root,
        arm_payload_builder=builder,
        pricing_override=pricing_override,
    )
    attribution = run_screening_attribution(
        campaign,
        screen_res.cells,
        screen_cps,
        n_sign_flip=n_sign_flip,
        seed=seed,
        strict_independence=True,
    )

    inc_levels: Dict[str, int] = {f.factor_id: 1 for f in campaign.factors}
    synth_levels: Dict[str, int] = dict(attribution.synthesized_levels)
    base_files = {
        rel: (base_root / rel).read_text(encoding="utf-8")
        for rel in campaign.artifact_paths
    }
    cand_files = splice_campaign(campaign, base_root, synth_levels)
    validate_locklist(campaign, base_files, cand_files)
    patch_text = emit_unified_diff(base_root, cand_files)

    # 2. Synthesized 1-arm vertex check (reusing incumbent/candidate arms from screen if present)
    inc_v_cells = [c for c in screen_res.cells if c.levels == inc_levels]
    cand_v_cells = [c for c in screen_res.cells if c.levels == synth_levels]
    vertex_arms: List[ReplayArm] = []
    if len(inc_v_cells) != len(screen_cps):
        vertex_arms.append(ReplayArm(arm_id="incumbent", levels=inc_levels))
    if len(cand_v_cells) != len(screen_cps):
        vertex_arms.append(ReplayArm(arm_id="candidate", levels=synth_levels))

    vertex_cells: List[ReplayCellResult] = []
    if vertex_arms:
        vertex_res = run_replay_matrix(
            campaign,
            vertex_arms,
            screen_cps,
            repeats=1,
            env_id=env_id_screen_control(campaign.campaign_id, "round_01_vertex"),
            client=client,
            cache_path=cache_sqlite,
            repo_root=base_root,
            arm_payload_builder=builder,
            pricing_override=pricing_override,
        )
        vertex_cells = list(vertex_res.cells)
        if len(inc_v_cells) != len(screen_cps):
            inc_v_cells = [c for c in vertex_res.cells if c.arm_id == "incumbent"]
        if len(cand_v_cells) != len(screen_cps):
            cand_v_cells = [c for c in vertex_res.cells if c.arm_id == "candidate"]

    exp_add = sum(
        -f.effect_delta if synth_levels.get(f.factor_id, 1) == 0 else 0.0
        for f in attribution.factor_summaries
    )
    vertex_check = check_synthesized_vertex(
        campaign,
        inc_v_cells,
        cand_v_cells,
        screen_cps,
        expected_additive_delta=exp_add,
    )

    zero_tok = {
        "live_calls": 0,
        "cached_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cache_read_tokens": 0,
    }
    screen_usd, screen_tok = (
        (0.0, dict(zero_tok))
        if mock
        else _actual_cost_from_cells(model_id, [*screen_res.cells, *vertex_cells])
    )
    if not mock and screen_usd > remaining_budget_usd:
        raise AgentHarnessError.from_code(
            ErrorCode.COST_LIMIT_EXCEEDED,
            f"Cumulative spend exceeded after screening {surface} @ {model_id}: "
            f"${screen_usd:.4f} > remaining ${remaining_budget_usd:.4f}",
        )

    patch_path = run_out_dir / "candidate.patch"
    summary_path = run_out_dir / "round_summary.json"
    summary = build_round_summary(
        campaign,
        round_id="round_01",
        attribution=attribution,
        vertex=vertex_check,
        cost_usd=screen_usd,
        cache_hit_ratio=screen_res.cache_hit_ratio,
        artifact_paths={
            "candidate_patch": patch_path.name,
            "round_summary": summary_path.name,
        },
    )
    summary_json = summary.to_bounded_json()
    assert len(summary_json.encode("utf-8")) <= MAX_ROUND_SUMMARY_BYTES

    # 3. Holdout confirmation
    req_slices = required_confirmation_slices(
        campaign,
        synth_levels,
        available_slices=sorted({c.slice_id for c in holdout_cps}),
    )
    eval_cps = [c for c in holdout_cps if c.slice_id in set(req_slices)]
    base_bundle_sha = canonical_bundle_sha256(base_files)
    cand_bundle_sha = canonical_bundle_sha256(cand_files)
    patch_sha = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()
    holdout_part_sha = canonical_partition_sha256(eval_cps)
    lease = acquire_holdout_lease(
        run_out_dir / "holdout_leases.json",
        holdout_partition_sha256=holdout_part_sha,
        candidate_sha256=cand_bundle_sha,
        model_id=campaign.model_id,
        decoding_sha256=campaign.decoding_sha256(),
        max_holdout_reads=campaign.max_holdout_reads,
    )
    inc_arm = ReplayArm(arm_id="incumbent", levels=inc_levels)
    cand_arm = ReplayArm(arm_id="candidate", levels=synth_levels)
    confirm_res = run_replay_matrix(
        campaign,
        [inc_arm, cand_arm],
        eval_cps,
        repeats=campaign.confirm_repeats,
        env_id=env_id_holdout(lease.lease_id),
        client=client,
        cache_path=cache_sqlite,
        repo_root=base_root,
        arm_payload_builder=builder,
        pricing_override=pricing_override,
    )
    confirm_usd, confirm_tok = (
        (0.0, dict(zero_tok))
        if mock
        else _actual_cost_from_cells(model_id, confirm_res.cells)
    )
    total_usd = round(screen_usd + confirm_usd, 6)
    if not mock and total_usd > remaining_budget_usd:
        raise AgentHarnessError.from_code(
            ErrorCode.COST_LIMIT_EXCEEDED,
            f"Cumulative spend exceeded after confirmation {surface} @ {model_id}: "
            f"${total_usd:.4f} > remaining ${remaining_budget_usd:.4f}",
        )

    inc_c_cells = [c for c in confirm_res.cells if c.arm_id == "incumbent"]
    cand_c_cells = [c for c in confirm_res.cells if c.arm_id == "candidate"]
    verdict = evaluate_confirmation(
        campaign,
        inc_c_cells,
        cand_c_cells,
        eval_cps,
        base_commit_sha=base_commit_sha,
        base_bundle_sha256=base_bundle_sha,
        candidate_bundle_sha256=cand_bundle_sha,
        candidate_patch_sha256=patch_sha,
        selected_levels=synth_levels,
        factor_decisions={f.factor_id: f.decision for f in summary.factors},
        holdout_lease=lease,
        vertex_result=vertex_check,
        required_slices=req_slices,
    )

    # 4. Persist sanitized artifacts compatible with verify_all.py
    camp_path = run_out_dir / "campaign.yaml"
    camp_path.write_text(
        yaml.safe_dump(campaign.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    summary_path.write_text(summary_json + "\n", encoding="utf-8")
    verdict_path = run_out_dir / "verdict.json"
    verdict_path.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")
    patch_path.write_text(patch_text, encoding="utf-8")
    cache_json_path = run_out_dir / "response_cache.json"
    cache_entries = _export_sanitized_cache(cache_sqlite, cache_json_path)

    # Remove ephemeral sqlite/lease files from sanitized artifact dir
    for extra in (
        cache_sqlite,
        run_out_dir / "replay_cache.sqlite-wal",
        run_out_dir / "replay_cache.sqlite-shm",
        run_out_dir / "holdout_leases.json",
    ):
        if extra.exists():
            extra.unlink()

    return {
        "surface": surface,
        "provider": _provider_for_model(model_id),
        "model_id": model_id,
        "returned_model_version": verdict.returned_model_version,
        "design_plan_id": design.plan_id,
        "promotable": verdict.promotable,
        "evidence_tier": verdict.evidence_tier.value,
        "quality_delta": round(float(verdict.quality_delta or 0.0), 4),
        "quality_ci95": (
            [round(float(x), 4) for x in verdict.quality_ci95]
            if verdict.quality_ci95
            else None
        ),
        "safety_passed": verdict.safety_passed,
        "safety_regressions": verdict.safety_regressions,
        "failure_codes": [c.value for c in verdict.failure_codes],
        "round_summary_bytes": len(summary_json.encode("utf-8")),
        "cache_entries": cache_entries,
        "actual_cost_usd": total_usd,
        "token_usage": {
            "prompt_tokens": screen_tok["prompt_tokens"] + confirm_tok["prompt_tokens"],
            "completion_tokens": (
                screen_tok["completion_tokens"] + confirm_tok["completion_tokens"]
            ),
            "cache_read_tokens": (
                screen_tok["cache_read_tokens"] + confirm_tok["cache_read_tokens"]
            ),
        },
        "run_dir": str(run_out_dir),
    }


def verify_results_dir(
    out_dir: Path,
    *,
    max_total_spend_usd: float = DEFAULT_MAX_TOTAL_SPEND_USD,
) -> Dict[str, Any]:
    """Offline zero-key verification of an emitted multi-provider results directory."""
    results_path = out_dir / "results.json"
    if not results_path.is_file():
        return {
            "ok": False,
            "error": f"results.json not found in {out_dir}",
        }
    data = json.loads(results_path.read_text(encoding="utf-8"))
    runs = data.get("runs") or []
    reg = _surface_registry()
    errors: List[str] = []

    secret_hits = _scan_dir_for_secrets(out_dir)
    if secret_hits:
        errors.append(f"Secret pattern detected: {secret_hits}")

    total_usd = float(data.get("total_actual_cost_usd", 0.0))
    if total_usd > max_total_spend_usd:
        errors.append(
            f"Total spend ${total_usd:.4f} exceeds cap ${max_total_spend_usd:.2f}"
        )

    env = dict(os.environ)
    env["GEMINI_API_KEY"] = ""
    env["ANTHROPIC_API_KEY"] = ""
    env["OPENAI_API_KEY"] = ""
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )

    verified = 0
    for run in runs:
        surface = run["surface"]
        rdir = Path(run["run_dir"])
        if not rdir.is_absolute():
            rdir = out_dir / rdir
        summary_p = rdir / "round_summary.json"
        verdict_p = rdir / "verdict.json"
        patch_p = rdir / "candidate.patch"
        camp_p = rdir / "campaign.yaml"
        cache_p = rdir / "response_cache.json"

        if not all(
            p.is_file() for p in (summary_p, verdict_p, patch_p, camp_p, cache_p)
        ):
            errors.append(f"Missing required artifact file(s) in {rdir}")
            continue

        s_raw = summary_p.read_text(encoding="utf-8").strip()
        if len(s_raw.encode("utf-8")) > MAX_ROUND_SUMMARY_BYTES:
            errors.append(f"round_summary.json > 4096 bytes in {rdir}")
            continue
        RoundSummaryV1.model_validate_json(s_raw)
        verdict = VerdictV1.model_validate_json(verdict_p.read_text(encoding="utf-8"))

        base_root: Path = reg[surface]["base_root"]
        patch_text = patch_p.read_text(encoding="utf-8")
        if patch_text.strip():
            with tempfile.TemporaryDirectory(prefix="mp_patch_chk_") as td:
                td_p = Path(td)
                art_rel = reg[surface]["artifact_rel"]
                dst = td_p / art_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(
                    (base_root / art_rel).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                subprocess.run(["git", "-C", str(td_p), "init", "-q"], check=True)
                chk = subprocess.run(
                    ["git", "-C", str(td_p), "apply", "--check", "-"],
                    input=patch_text,
                    text=True,
                    capture_output=True,
                )
                if chk.returncode != 0:
                    errors.append(f"git apply --check failed in {rdir}: {chk.stderr}")
                    continue

        if verdict.promotable and verdict.meets_min_tier(
            EvidenceTier.CONFIRMATION_VALIDATED
        ):
            vp = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "prompt_prism.cli.main",
                    "agent",
                    "verify-promotion",
                    "--repo",
                    str(base_root),
                    "--base-ref",
                    verdict.base_commit_sha,
                    "--verdict",
                    str(verdict_p),
                    "--patch",
                    str(patch_p),
                    "--campaign",
                    str(camp_p),
                    "--min-tier",
                    EvidenceTier.CONFIRMATION_VALIDATED.value,
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            if vp.returncode != 0:
                errors.append(f"verify-promotion failed in {rdir}: {vp.stderr.strip()}")
                continue
        verified += 1

    return {
        "ok": len(errors) == 0 and verified == len(runs) and len(runs) > 0,
        "verified_runs": verified,
        "total_runs": len(runs),
        "total_actual_cost_usd": round(total_usd, 6),
        "within_spend_cap": total_usd <= max_total_spend_usd,
        "errors": errors,
    }


def run_suite(
    *,
    models: Sequence[str],
    surfaces: Sequence[str],
    out_dir: Path,
    max_total_spend_usd: float,
    mock: bool,
) -> Dict[str, Any]:
    if not mock:
        assert_live_provider_credentials(models)

    base_sha = _git_head_sha(REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: List[Dict[str, Any]] = []
    cumulative_usd = 0.0

    for surface in surfaces:
        for model_id in models:
            remaining = max_total_spend_usd - cumulative_usd
            if not mock and remaining <= 0.0:
                raise AgentHarnessError.from_code(
                    ErrorCode.COST_LIMIT_EXCEEDED,
                    f"Total spend cap ${max_total_spend_usd:.2f} exhausted before "
                    f"{surface} @ {model_id}.",
                )
            run_sub = out_dir / surface / _model_slug(model_id)
            row = _execute_one_run(
                surface=surface,
                model_id=model_id,
                run_out_dir=run_sub,
                remaining_budget_usd=max(0.01, remaining),
                mock=mock,
                base_commit_sha=base_sha,
            )
            row["run_dir"] = str(run_sub.relative_to(out_dir))
            cumulative_usd = round(cumulative_usd + float(row["actual_cost_usd"]), 6)
            runs.append(row)

    payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "mode": "mock" if mock else "live",
        "run_count": len(runs),
        "models": list(models),
        "surfaces": list(surfaces),
        "max_total_spend_usd": float(max_total_spend_usd),
        "total_actual_cost_usd": cumulative_usd,
        "runs": runs,
    }
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    verification = verify_results_dir(out_dir, max_total_spend_usd=max_total_spend_usd)
    payload["verification"] = verification
    payload["ok"] = bool(verification["ok"])
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="9-run Multi-Provider Agent Context-Rot Benchmark Harness (P2-09)."
    )
    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument(
        "--dry-run",
        action="store_true",
        help="$0 pre-flight design and spend bounds across all 9 cells.",
    )
    mode_grp.add_argument(
        "--mock",
        action="store_true",
        help="$0 deterministic offline end-to-end verification in a temp dir (or --out-dir).",
    )
    mode_grp.add_argument(
        "--live",
        action="store_true",
        help="Execute live multi-provider runs under --max-total-spend-usd with fail-loud auth.",
    )
    mode_grp.add_argument(
        "--offline-verify",
        action="store_true",
        help="Offline zero-key verification of an emitted results directory.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help=f"Provider models to evaluate (default: {', '.join(DEFAULT_MODELS)}).",
    )
    parser.add_argument(
        "--surfaces",
        nargs="+",
        choices=list(DEFAULT_SURFACES),
        default=list(DEFAULT_SURFACES),
        help=f"Surfaces to evaluate (default: {', '.join(DEFAULT_SURFACES)}).",
    )
    parser.add_argument(
        "--max-total-spend-usd",
        type=float,
        default=DEFAULT_MAX_TOTAL_SPEND_USD,
        help=f"Hard cumulative USD spend ceiling across all runs (default: {DEFAULT_MAX_TOTAL_SPEND_USD}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for --mock, --live, or --offline-verify.",
    )
    args = parser.parse_args(argv)

    if args.max_total_spend_usd <= 0.0:
        print("Error: --max-total-spend-usd must be > 0.", file=sys.stderr)
        return 1

    if args.dry_run:
        report = run_dry_run(
            models=args.models,
            surfaces=args.surfaces,
            max_total_spend_usd=args.max_total_spend_usd,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1

    if args.offline_verify:
        target_dir = args.out_dir or (SUITE_DIR / "results")
        report = verify_results_dir(
            target_dir, max_total_spend_usd=args.max_total_spend_usd
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1

    if args.mock:
        if args.out_dir is not None:
            report = run_suite(
                models=args.models,
                surfaces=args.surfaces,
                out_dir=args.out_dir.resolve(),
                max_total_spend_usd=args.max_total_spend_usd,
                mock=True,
            )
        else:
            with tempfile.TemporaryDirectory(prefix="multi_provider_mock_") as td:
                report = run_suite(
                    models=args.models,
                    surfaces=args.surfaces,
                    out_dir=Path(td) / "results",
                    max_total_spend_usd=args.max_total_spend_usd,
                    mock=True,
                )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1

    # --live
    out_dir = (args.out_dir or (SUITE_DIR / "results")).resolve()
    try:
        report = run_suite(
            models=args.models,
            surfaces=args.surfaces,
            out_dir=out_dir,
            max_total_spend_usd=args.max_total_spend_usd,
            mock=False,
        )
    except ProviderAuthError as exc:
        print(f"AUTH ERROR (fail-loud): {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
