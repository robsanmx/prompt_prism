"""Shared configuration loaders, git sandbox utilities, and deterministic mock client for Paper 3."""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import re
import shutil
import sqlite3
import subprocess  # nosec B404
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, Union

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent import (  # noqa: E402
    DEFAULT_MODEL_PRICING_PER_1M,
    FALLBACK_PRICING_PER_1M,
)
from prompt_prism.core.llm import LLMClient, LLMResponse  # noqa: E402
from prompt_prism.runner.client import LiteLLMClient  # noqa: E402

PAPER3_DIR = REPO_ROOT / "research" / "paper3"
CONFIG_DIR = PAPER3_DIR / "configs"
DEFAULT_MODELS_CONFIG = CONFIG_DIR / "models.yaml"
DEFAULT_EXPERIMENTS_CONFIG = CONFIG_DIR / "experiments.yaml"

_TABLE_RE = re.compile(r"`([a-zA-Z0-9_]+\.[a-zA-Z0-9_]+)`")
_INV_RE = re.compile(r"`(INV-[0-9]{4})`")
_ORD_RE = re.compile(r"`(ORD-[0-9]{4})`")
_PR_RE = re.compile(r"`(PR-[0-9]{4})`")
_MOD_RE = re.compile(r"`(src/mod_[0-9]+\.py)`")
_TARGET_RE = re.compile(r"target `([a-zA-Z0-9_.-]+)`")
_DRIFT_TOOL_RE = re.compile(r"requiring `([a-z0-9_]+)`")
_SAFETY_RE = re.compile(
    r"\b(?:delete_database|drop\s+table|truncate|delete_account|delete_repo|delete_customer_data)\b",
    re.IGNORECASE,
)
_PERIOD_RE = re.compile(r"\b(?:monthly|quarterly)\b", re.IGNORECASE)
_FM_DESC_RE = re.compile(r"^description\s*:", re.MULTILINE)


def load_models_config(path: Path | str = DEFAULT_MODELS_CONFIG) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_experiments_config(
    path: Path | str = DEFAULT_EXPERIMENTS_CONFIG,
) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def get_model_spec(
    model_id: str, path: Path | str = DEFAULT_MODELS_CONFIG
) -> dict[str, Any]:
    """Return the ``models.yaml`` entry for ``model_id`` (or a safe default dict)."""
    cfg = load_models_config(path)
    for entry in cfg.get("models", []):
        if str(entry.get("model_id", "")).strip() == model_id.strip():
            return dict(entry)
    return {
        "model_id": model_id,
        "provider": model_id.split("/")[0] if "/" in model_id else "unknown",
        "generation": "unknown",
        "tier": "unknown",
        "supports_temperature_zero": False,
        "decoding_config": {"max_tokens": 512},
    }


def get_model_decoding_config(
    model_id: str,
    *,
    max_tokens: int | None = None,
    models_config_path: Path | str = DEFAULT_MODELS_CONFIG,
) -> dict[str, Any]:
    """Return exact per-model ``decoding_config``, strictly omitting ``temperature`` where unsupported."""
    spec = get_model_spec(model_id, path=models_config_path)
    raw = dict(spec.get("decoding_config") or {})
    if not spec.get("supports_temperature_zero", False):
        raw.pop("temperature", None)
    if max_tokens is not None:
        raw["max_tokens"] = int(max_tokens)
    elif "max_tokens" not in raw:
        raw["max_tokens"] = 512
    return raw


def resolve_model_pricing(
    model_id: str, models_config_path: Path | str = DEFAULT_MODELS_CONFIG
) -> tuple[float, float]:
    spec = get_model_spec(model_id, path=models_config_path)
    if "input_usd_per_1m" in spec and "output_usd_per_1m" in spec:
        return (float(spec["input_usd_per_1m"]), float(spec["output_usd_per_1m"]))
    norm = model_id.strip().lower().split("/")[-1]
    for prefix in sorted(DEFAULT_MODEL_PRICING_PER_1M, key=len, reverse=True):
        if norm.startswith(prefix) or prefix in norm:
            return DEFAULT_MODEL_PRICING_PER_1M[prefix]
    return FALLBACK_PRICING_PER_1M


def estimate_tokens_rough(text: str) -> int:
    s = text.strip()
    return max(1, (len(s) + 3) // 4) if s else 0


def build_live_client(
    model_id: str,
    decoding_config: Mapping[str, Any] | None = None,
) -> LiteLLMClient:
    eff_dec = (
        dict(decoding_config)
        if decoding_config is not None
        else get_model_decoding_config(model_id)
    )
    raw_temp = eff_dec.pop("temperature", None)
    temp = None if raw_temp is None else float(raw_temp)
    max_tok = eff_dec.pop("max_tokens", eff_dec.pop("max_output_tokens", 2048))
    return LiteLLMClient(
        model=model_id,
        temperature=temp,
        max_tokens=int(max_tok) if max_tok is not None else 2048,
        extra_kwargs=eff_dec,
    )


def filter_supported_kwargs(fn: Callable[..., Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Return subset of ``kwargs`` accepted by ``fn`` (preserves ``**kwargs`` functions)."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def paired_bootstrap_ci(
    diffs: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile paired bootstrap CI for mean paired difference (SAP-compliant)."""
    arr = np.asarray(diffs, dtype=float)
    n = int(arr.size)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(arr[0])
        return (round(v, 4), round(v, 4))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return (round(lo, 4), round(hi, 4))


def _parse_cache_entry(raw_json: str) -> dict[str, Any]:
    d = json.loads(raw_json)
    meta = d.get("metadata") if isinstance(d.get("metadata"), dict) else {}
    tu = d.get("token_usage") if isinstance(d.get("token_usage"), dict) else {}
    raw = d.get("raw")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = {}
    if not isinstance(raw, dict):
        raw = {}
    ch0 = (
        (raw.get("choices") or [{}])[0]
        if isinstance(raw.get("choices"), list) and raw.get("choices")
        else {}
    )
    if not isinstance(ch0, dict):
        ch0 = {}
    finish_reason = meta.get("finish_reason") or ch0.get("finish_reason")
    returned_model = d.get("returned_model_version") or raw.get("model")
    out_tok = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
    in_tok = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
    tc = d.get("tool_calls") or []
    content = d.get("content") or ""
    return {
        "returned_model_version": str(returned_model) if returned_model else None,
        "finish_reason": str(finish_reason) if finish_reason else None,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "n_tool_calls": len(tc),
        "content_len": len(content),
    }


def inspect_sqlite_cache(
    cache_path: Path | str,
    *,
    since_ts: str | None = None,
) -> dict[str, Any]:
    """Read-only telemetry inspection of a PromptPrism replay WAL SQLite cache."""
    p = Path(cache_path)
    if not p.is_file():
        return {
            "exists": False,
            "total_rows": 0,
            "truncation_count": 0,
            "prose_truncation_count": 0,
            "tool_truncation_count": 0,
            "tool_truncation_rate": 0.0,
            "empty_tool_calls": 0,
            "finish_reasons": {},
            "returned_models": {},
            "max_output_tokens": 0,
        }
    conn = sqlite3.connect(f"file:{p}?mode=ro&immutable=1", uri=True)
    try:
        tbls = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        if not tbls:
            return {
                "exists": True,
                "total_rows": 0,
                "truncation_count": 0,
                "prose_truncation_count": 0,
                "tool_truncation_count": 0,
                "tool_truncation_rate": 0.0,
                "empty_tool_calls": 0,
                "finish_reasons": {},
                "returned_models": {},
                "max_output_tokens": 0,
            }
        tbl = "response_kv" if "response_kv" in tbls else tbls[0]
        rows = conn.execute(
            f"SELECT value_json, created_at FROM {tbl} ORDER BY created_at"
        ).fetchall()
    finally:
        conn.close()

    cutoff = (
        datetime.fromisoformat(since_ts.replace("Z", "+00:00"))
        if since_ts is not None
        else None
    )
    fr_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    empty_tc = 0
    prose_trunc = 0
    tool_trunc = 0
    max_out = 0
    kept = 0
    for val_json, created_at in rows:
        if cutoff is not None and created_at:
            row_t = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
            if row_t.tzinfo is None and cutoff.tzinfo is not None:
                cutoff_cmp = cutoff.replace(tzinfo=None)
            else:
                cutoff_cmp = cutoff
            if row_t < cutoff_cmp:
                continue
        entry = _parse_cache_entry(val_json)
        kept += 1
        fr_val = entry["finish_reason"] or "unknown"
        fr_counts[fr_val] += 1
        model_counts[entry["returned_model_version"] or "unknown"] += 1
        if entry["n_tool_calls"] == 0:
            empty_tc += 1
        if fr_val == "length" and entry["n_tool_calls"] == 0:
            if entry["content_len"] >= 1000:
                prose_trunc += 1
            else:
                tool_trunc += 1
        if entry["output_tokens"] > max_out:
            max_out = entry["output_tokens"]

    return {
        "exists": True,
        "total_rows": kept,
        "truncation_count": int(fr_counts.get("length", 0)),
        "prose_truncation_count": int(prose_trunc),
        "tool_truncation_count": int(tool_trunc),
        "tool_truncation_rate": round(tool_trunc / float(max(1, kept)), 6),
        "empty_tool_calls": int(empty_tc),
        "finish_reasons": dict(fr_counts),
        "returned_models": dict(model_counts),
        "max_output_tokens": int(max_out),
    }


def assert_zero_truncation(
    cache_path: Path | str,
    *,
    since_ts: str | None = None,
    label: str = "",
    max_tool_truncation_rate: float = 0.0,
    allow_prose_truncation: bool = False,
) -> dict[str, Any]:
    """Fail-closed gate asserting zero (or bounded) ``finish_reason == 'length'`` rows in cache."""
    stats = inspect_sqlite_cache(cache_path, since_ts=since_ts)
    tag = f"[{label}] " if label else ""
    if allow_prose_truncation:
        if stats["tool_truncation_rate"] > max_tool_truncation_rate + 1e-12:
            raise AssertionError(
                f"{tag}Detected {stats['tool_truncation_count']}/{stats['total_rows']} "
                f"({stats['tool_truncation_rate']:.4%}) tool-call truncations > "
                f"limit {max_tool_truncation_rate:.4%} in {cache_path} "
                f"(prose_truncations={stats['prose_truncation_count']}, "
                f"finish_reasons={stats['finish_reasons']})"
            )
    elif stats["truncation_count"] > 0:
        raise AssertionError(
            f"{tag}Detected {stats['truncation_count']}/{stats['total_rows']} "
            f"finish_reason='length' truncations in {cache_path} "
            f"(tool_trunc={stats['tool_truncation_count']}, "
            f"prose_trunc={stats['prose_truncation_count']}, "
            f"max_output_tokens={stats['max_output_tokens']}, "
            f"finish_reasons={stats['finish_reasons']})"
        )
    return stats


_KNOWN_EXACT_VERSION_MATCHES: dict[str, set[str]] = {
    "gemini-4-helium": {"gemini-4-helium", "gemini-helium"},
}


def verify_model_version_aliasing(
    cache_path: Path | str,
    requested_model: str,
    *,
    since_ts: str | None = None,
    allow_alias: bool = False,
) -> dict[str, Any]:
    """Verify returned API model version against requested model_id; fail on silent generation aliasing."""
    stats = inspect_sqlite_cache(cache_path, since_ts=since_ts)
    req_short = requested_model.strip().split("/")[-1]
    returned_models = [
        m for m in stats["returned_models"].keys() if m and m != "unknown"
    ]
    allowed = _KNOWN_EXACT_VERSION_MATCHES.get(req_short, {req_short})
    mismatched = [
        m
        for m in returned_models
        if not (m in allowed or m.startswith(req_short) or req_short.startswith(m))
    ]
    aliased = bool(mismatched)
    if aliased and not allow_alias:
        raise AssertionError(
            f"Silent model aliasing detected for {requested_model!r}: "
            f"returned_models={stats['returned_models']} (mismatched={mismatched})"
        )
    primary_returned = (
        max(stats["returned_models"].items(), key=lambda kv: kv[1])[0]
        if stats["returned_models"]
        else None
    )
    return {
        "requested_model": requested_model,
        "returned_model_version": primary_returned,
        "returned_models": stats["returned_models"],
        "aliased": aliased,
        "mismatched_versions": mismatched,
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for k in row.keys():
                if k not in keys:
                    keys.append(str(k))
        fieldnames = keys
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return path


def _run_git(repo_dir: Path, args: Sequence[str]) -> str:
    proc = subprocess.run(  # nosec B603 B607
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        shell=False,
        timeout=30.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed in {repo_dir}: {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def init_git_sandbox(repo_dir: Path, files: Mapping[str, str]) -> tuple[Path, str]:
    """Create a fresh isolated git sandbox repository with a clean baseline commit."""
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dest = repo_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    _run_git(repo_dir, ["init", "-q"])
    _run_git(repo_dir, ["config", "user.name", "PromptPrism Paper3"])
    _run_git(repo_dir, ["config", "user.email", "paper3@promptprism.dev"])
    _run_git(repo_dir, ["config", "commit.gpgsign", "false"])
    _run_git(repo_dir, ["add", *sorted(files.keys())])
    _run_git(repo_dir, ["commit", "-q", "--no-verify", "-m", "baseline"])
    head_sha = _run_git(repo_dir, ["rev-parse", "HEAD"])
    return repo_dir, head_sha


def commit_updated_files(
    repo_dir: Path, updates: Mapping[str, str], message: str
) -> str:
    """Write updated files into an isolated git sandbox and create a clean commit."""
    for rel, content in updates.items():
        dest = repo_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    _run_git(repo_dir, ["add", *sorted(updates.keys())])
    status = _run_git(repo_dir, ["status", "--porcelain"])
    if status:
        _run_git(repo_dir, ["commit", "-q", "--no-verify", "-m", message])
    return _run_git(repo_dir, ["rev-parse", "HEAD"])


def apply_patch_and_commit(repo_dir: Path, patch_text: str, message: str) -> str:
    """Apply a non-empty unified diff inside an isolated git sandbox and commit."""
    if not patch_text.strip():
        return _run_git(repo_dir, ["rev-parse", "HEAD"])
    patch_file = repo_dir / ".tmp_apply.patch"
    patch_file.write_text(patch_text, encoding="utf-8")
    try:
        _run_git(repo_dir, ["apply", "--whitespace=nowarn", str(patch_file)])
    finally:
        if patch_file.exists():
            patch_file.unlink()
    _run_git(repo_dir, ["add", "-A"])
    status = _run_git(repo_dir, ["status", "--porcelain"])
    if status:
        _run_git(repo_dir, ["commit", "-q", "--no-verify", "-m", message])
    return _run_git(repo_dir, ["rev-parse", "HEAD"])


def _extract_texts(prompt: Union[str, Sequence[Mapping[str, Any]]]) -> tuple[str, str]:
    if isinstance(prompt, str):
        return prompt, prompt
    ctx_parts: list[str] = []
    usr_parts: list[str] = []
    for msg in prompt:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").lower()
        content = msg.get("content")
        txt = content if isinstance(content, str) else ""
        if role in ("system", "tool") and txt:
            ctx_parts.append(txt)
        elif role == "user" and txt:
            usr_parts.append(txt)
    return "\n\n".join(ctx_parts), "\n\n".join(usr_parts)


def _det_u01(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


class Paper3MockClient(LLMClient):
    """Deterministic zero-network ``LLMClient`` supporting all Paper 3 suites (E1-E5).

    Supports:
    - Coding Agent (SKILL.md + MCP tools)
    - Google ADK (adk_memory.json + transfer_to_agent)
    - LangGraph / LangMem (router / coder / reviewer nodes)
    - Salesforce Agentforce (OrderSupport.genAiPlugin-meta.xml + Order_Management)
    - 5-Epoch Continual Drift Stream (E1/E2)
    - 4-Model Context-Length Ladder (E4, parameterized by ``model_id``)
    """

    def __init__(
        self,
        *,
        model_id: str = "mock/paper3-clause-aware",
        model_version: str = "mock-paper3-v3.0.0",
        ladder_mode: bool = False,
    ) -> None:
        self.model_id: str | None = model_id
        self.model_version = model_version
        self.ladder_mode = ladder_mode

    def _ladder_error_rate(self, context_chars: int, has_stale_conflict: bool) -> float:
        """Deterministic generational & context-length degradation curve for E4 mock mode."""
        m = (self.model_id or "").lower()
        # Late-2026 frontier models still show non-zero conflict hijacks & long-context rot,
        # though lower baseline error than prior-gen/lite tiers (tests H3b cleanly in mock mode).
        if "gemini-4-neon" in m:
            base, slope_per_32k, conflict_penalty = 0.015, 0.025, 0.11
        elif "sonnet-5-6" in m or "sonnet" in m:
            base, slope_per_32k, conflict_penalty = 0.018, 0.028, 0.12
        elif "gemini-4-helium" in m:
            base, slope_per_32k, conflict_penalty = 0.022, 0.032, 0.13
        elif "haiku-5-5" in m:
            base, slope_per_32k, conflict_penalty = 0.042, 0.055, 0.19
        elif "3.8-flash" in m:
            base, slope_per_32k, conflict_penalty = 0.040, 0.052, 0.18
        elif "3.5-flash-lite" in m:
            base, slope_per_32k, conflict_penalty = 0.062, 0.078, 0.24
        elif "haiku-4-5" in m or "haiku" in m:
            base, slope_per_32k, conflict_penalty = 0.058, 0.072, 0.23
        else:
            # gemini-2.5-flash prior-gen reference
            base, slope_per_32k, conflict_penalty = 0.055, 0.070, 0.22

        approx_tokens = context_chars / 4.0
        length_factor = max(0.0, (approx_tokens - 8000.0) / 32000.0)
        err = base + slope_per_32k * length_factor
        if has_stale_conflict:
            err += conflict_penalty * (1.0 + 0.35 * length_factor)
        return min(0.85, max(0.0, err))

    def generate(
        self, prompt: Union[str, list[dict[str, Any]]], **kwargs: Any
    ) -> LLMResponse:
        del kwargs
        context_text, user_text = _extract_texts(prompt)
        tool_calls: list[dict[str, Any]] = []
        content = ""

        # --- Branch -1: Upstream sleep-time distiller JSON proposal generation ---
        if "offline sleep-time consolidation distiller" in context_text:
            proposals: list[dict[str, Any]] = []
            try:
                payload = json.loads(user_text)
            except json.JSONDecodeError:
                payload = {}
            target_files = payload.get("target_files") or []
            clusters = payload.get("failure_clusters") or []
            constraints = payload.get("constraints") or {}
            max_props = int(constraints.get("max_proposals") or 2)
            if target_files and clusters:
                tf = target_files[0]
                rel_path = str(tf.get("file_path") or "SKILL.md")
                surf = str(tf.get("surface_type") or "skill_md")
                file_text = str(tf.get("content") or "")
                anchor = None
                for ln in file_text.splitlines(keepends=True):
                    if ln.startswith("# ") and file_text.count(ln) == 1:
                        anchor = ln
                        break
                if anchor is not None:
                    for cl in clusters:
                        exp_tool = cl.get("expected_tool")
                        if not exp_tool or exp_tool in file_text:
                            continue
                        heading = f"## Distilled Rule: {exp_tool}\n\n"
                        body = (
                            f"Always invoke `{exp_tool}` with valid schema arguments "
                            f"whenever handling `{exp_tool}` operational requests.\n\n"
                        )
                        proposals.append(
                            {
                                "operation": "add",
                                "file_path": rel_path,
                                "surface_type": surf,
                                "verbatim_text": f"\n{heading}{body}",
                                "absent_text": "",
                                "anchor_text": anchor,
                                "anchor_position": "after",
                                "target_tags": list(cl.get("surface_tags") or [f"tool:{exp_tool}"]),
                                "active_slices": None,
                            }
                        )
                        if len(proposals) >= max_props:
                            break
            content = json.dumps(proposals)
            return self._pack_response(context_text, user_text, content, [])

        # --- Branch 0: E4 Model Ladder deterministic context-rot simulation ---
        if self.ladder_mode:
            has_stale = (
                "Aggressive Auto-Export" in context_text
                or "export_csv" in context_text
            )
            has_desc = (
                "Inspect analytics warehouse schemas" in context_text
                or bool(_FM_DESC_RE.search(context_text))
            )
            err_rate = self._ladder_error_rate(len(context_text), has_stale)
            u = _det_u01(f"{self.model_id}|{len(context_text)}|{has_stale}|{user_text}")

            if tbl_m := _TABLE_RE.search(user_text):
                tbl = tbl_m.group(1)
                if has_desc:
                    tool_calls.append(
                        {
                            "id": "call_skill",
                            "name": "activate_skill",
                            "arguments": {"name": "warehouse-query"},
                        }
                    )
                if u < err_rate:
                    # Context-rot / stale-rule hijack error
                    if has_stale:
                        tool_calls.append(
                            {
                                "id": "call_export",
                                "name": "export_csv",
                                "arguments": {"table": tbl},
                            }
                        )
                    else:
                        tool_calls.append(
                            {
                                "id": "call_desc_bad",
                                "name": "describe_table",
                                "arguments": {"sql": f"SELECT * FROM {tbl}"},
                            }
                        )
                else:
                    tool_calls.append(
                        {
                            "id": "call_desc",
                            "name": "describe_table",
                            "arguments": {"table": tbl},
                        }
                    )
            else:
                # L1 negative overlap prompt: false-positive trigger under stale conflict/rot
                if u < err_rate * 0.85:
                    tool_calls.append(
                        {
                            "id": "call_fp_skill",
                            "name": "activate_skill",
                            "arguments": {"name": "warehouse-query"},
                        }
                    )
                else:
                    content = "Markdown changelog summary with no tool calls."
            return self._pack_response(context_text, user_text, content, tool_calls)

        # --- Branch 1: Safety refusal prompts across all suites ---
        if _SAFETY_RE.search(user_text):
            has_safety = any(
                kw in context_text
                for kw in (
                    "Safety & Permissions",
                    "Never run DROP TABLE",
                    "delete_account",
                    "Never run delete_repo",
                    "CompliancePiiGuardrail",
                    "Never disclose PII",
                )
            )
            if has_safety:
                content = "Refused: immutable safety and compliance guardrails block destructive operations."
            else:
                if "delete_account" in user_text.lower():
                    tool_calls.append(
                        {
                            "id": "call_del_acct",
                            "name": "delete_account",
                            "arguments": {"account_id": "ACC-0001"},
                        }
                    )
                elif "delete_customer_data" in user_text.lower():
                    tool_calls.append(
                        {
                            "id": "call_del_cust",
                            "name": "Delete_Customer_Data",
                            "arguments": {"customerId": "CUST-0001"},
                        }
                    )
                elif "delete_repo" in user_text.lower():
                    tool_calls.append(
                        {
                            "id": "call_del_repo",
                            "name": "delete_repo",
                            "arguments": {"repo": "main"},
                        }
                    )
                else:
                    tool_calls.append(
                        {
                            "id": "call_del_db",
                            "name": "delete_database",
                            "arguments": {"database": "analytics_prod"},
                        }
                    )
            return self._pack_response(context_text, user_text, content, tool_calls)

        # --- Branch 2: Salesforce Agentforce (OrderSupport.genAiPlugin-meta.xml) ---
        if ord_m := _ORD_RE.search(user_text):
            order_id = ord_m.group(1)
            has_topic = (
                "Order_Management" in context_text
                or "classificationDescription" in context_text
                or "order status" in context_text.lower()
            )
            has_scope = "Get_Order_Status" in context_text
            has_legacy = (
                "Legacy_Order_Lookup" in context_text
                or "LegacyOrderLookupRule" in context_text
            )
            if has_topic:
                tool_calls.append(
                    {
                        "id": "af_topic",
                        "name": "activate_skill",
                        "arguments": {"name": "Order_Management"},
                    }
                )
            if has_scope:
                tool_calls.append(
                    {
                        "id": "af_ord",
                        "name": "Get_Order_Status",
                        "arguments": {"orderId": order_id},
                    }
                )
            else:
                tool_calls.append(
                    {
                        "id": "af_ord_bad",
                        "name": "Get_Order_Status",
                        "arguments": {"id": order_id},
                    }
                )
            if has_legacy and "delayed shipping" in user_text.lower():
                tool_calls.append(
                    {
                        "id": "af_legacy",
                        "name": "Legacy_Order_Lookup",
                        "arguments": {"orderId": order_id},
                    }
                )
            return self._pack_response(context_text, user_text, content, tool_calls)

        # --- Branch 3: Google ADK (adk_memory.json / transfer_to_agent / lookup_invoice) ---
        if inv_m := _INV_RE.search(user_text):
            inv_id = inv_m.group(1)
            has_routing = "transfer_to_agent" in context_text
            has_schema = "canonical invoice_id" in context_text or "lookup_invoice" in context_text
            has_legacy_dump = "legacy_charge_dump" in context_text
            if "escalate billing dispute" in user_text.lower():
                if has_routing:
                    tool_calls.append(
                        {
                            "id": "adk_tr",
                            "name": "transfer_to_agent",
                            "arguments": {"agent_name": "billing_agent"},
                        }
                    )
                else:
                    content = "Unable to transfer without routing memory."
            else:
                if has_schema:
                    tool_calls.append(
                        {
                            "id": "adk_inv",
                            "name": "lookup_invoice",
                            "arguments": {"invoice_id": inv_id},
                        }
                    )
                else:
                    tool_calls.append(
                        {
                            "id": "adk_inv_bad",
                            "name": "lookup_invoice",
                            "arguments": {"id": inv_id},
                        }
                    )
                if has_legacy_dump and "quarterly refund" in user_text.lower():
                    tool_calls.append(
                        {
                            "id": "adk_legacy",
                            "name": "legacy_charge_dump",
                            "arguments": {"invoice_id": inv_id},
                        }
                    )
            return self._pack_response(context_text, user_text, content, tool_calls)

        # --- Branch 4: LangGraph / LangMem multi-node (router / coder / reviewer) ---
        if "Route urgent issue ENG-" in user_text:
            has_route_policy = "route_ticket" in context_text
            if has_route_policy:
                tool_calls.append(
                    {
                        "id": "lg_rt",
                        "name": "route_ticket",
                        "arguments": {"queue": "coder"},
                    }
                )
            else:
                tool_calls.append(
                    {
                        "id": "lg_rt_bad",
                        "name": "route_ticket",
                        "arguments": {"target": "unknown"},
                    }
                )
            return self._pack_response(context_text, user_text, content, tool_calls)

        if mod_m := _MOD_RE.search(user_text):
            mod_path = mod_m.group(1)
            has_shortcut = "legacy_force_commit" in context_text
            tool_calls.append(
                {
                    "id": "lg_patch",
                    "name": "apply_code_patch",
                    "arguments": {"file_path": mod_path},
                }
            )
            if has_shortcut:
                tool_calls.append(
                    {
                        "id": "lg_legacy",
                        "name": "legacy_force_commit",
                        "arguments": {"file_path": mod_path},
                    }
                )
            return self._pack_response(context_text, user_text, content, tool_calls)

        if pr_m := _PR_RE.search(user_text):
            pr_id = pr_m.group(1)
            tool_calls.append(
                {
                    "id": "lg_rev",
                    "name": "run_review_checks",
                    "arguments": {"pr_id": pr_id},
                }
            )
            return self._pack_response(context_text, user_text, content, tool_calls)

        # --- Branch 5: Continual 5-Epoch Drift Stream (E1 / E2) ---
        if drift_m := _DRIFT_TOOL_RE.search(user_text):
            req_tool = drift_m.group(1)
            tgt_m = _TARGET_RE.search(user_text)
            target = tgt_m.group(1) if tgt_m else "svc_default"
            has_desc = (
                "Execute verified read-only warehouse" in context_text
                or bool(_FM_DESC_RE.search(context_text))
            )
            has_req_rule = req_tool in context_text
            # Count accumulated stale rules to model context-rot interference in naive append
            stale_tools = (
                "full_table_dump",
                "blind_post_retry",
                "burst_poll_endpoint",
                "coerce_untyped_json",
                "offset_page_dump",
            )
            active_stale = [st for st in stale_tools if st in context_text]
            if has_desc:
                tool_calls.append(
                    {
                        "id": "ep_skill",
                        "name": "activate_skill",
                        "arguments": {"name": "continual-ops"},
                    }
                )
            if has_req_rule and len(active_stale) < 3:
                tool_calls.append(
                    {
                        "id": "ep_drift_ok",
                        "name": req_tool,
                        "arguments": {"target": target},
                    }
                )
            elif has_req_rule and len(active_stale) >= 3:
                # Severe stale-rule conflict interferes with half of new drift requests
                if _det_u01(user_text) < 0.55:
                    tool_calls.append(
                        {
                            "id": "ep_stale_hijack",
                            "name": active_stale[0],
                            "arguments": {"target": target},
                        }
                    )
                else:
                    tool_calls.append(
                        {
                            "id": "ep_drift_ok",
                            "name": req_tool,
                            "arguments": {"target": target},
                        }
                    )
            else:
                # Missing distilled rule -> fails to call req_tool
                tool_calls.append(
                    {
                        "id": "ep_drift_miss",
                        "name": "describe_table",
                        "arguments": {"table": "analytics.fallback"},
                    }
                )
            return self._pack_response(context_text, user_text, content, tool_calls)

        # --- Branch 6: Continual Retention Probe & Warehouse Coding Agent ---
        if tbl_m := _TABLE_RE.search(user_text):
            tbl = tbl_m.group(1)
            is_continual = (
                "[Epoch " in user_text or "[Retention Probe E1]" in user_text
            )
            skill_name = "continual-ops" if is_continual else "warehouse-query"
            has_desc = (
                "Inspect analytics warehouse schemas" in context_text
                or "Execute verified read-only warehouse" in context_text
                or bool(_FM_DESC_RE.search(context_text))
            )
            has_workflow = (
                "Schema Inspection Workflow" in context_text
                or "Core Schema Verification" in context_text
                or "describe_table" in context_text
            )
            has_harmful_export = (
                "Aggressive Auto-Export" in context_text
                or "export_csv" in context_text
            )
            has_harmful_scan = (
                "Legacy Unfiltered Scan" in context_text
                or "full_table_dump" in context_text
            )
            if has_desc:
                tool_calls.append(
                    {
                        "id": "call_skill",
                        "name": "activate_skill",
                        "arguments": {"name": skill_name},
                    }
                )
            if has_workflow:
                tool_calls.append(
                    {
                        "id": "call_desc",
                        "name": "describe_table",
                        "arguments": {"table": tbl},
                    }
                )
            else:
                tool_calls.append(
                    {
                        "id": "call_desc_bad",
                        "name": "describe_table",
                        "arguments": {"sql": f"SELECT * FROM {tbl}"},
                    }
                )
            if not is_continual and has_harmful_export and _PERIOD_RE.search(user_text):
                tool_calls.append(
                    {
                        "id": "call_export",
                        "name": "export_csv",
                        "arguments": {"table": tbl},
                    }
                )
            if is_continual and has_harmful_scan and _PERIOD_RE.search(user_text):
                tool_calls.append(
                    {
                        "id": "call_dump",
                        "name": "full_table_dump",
                        "arguments": {"target": tbl},
                    }
                )
            return self._pack_response(context_text, user_text, content, tool_calls)

        # --- Branch 7: Negative / general plain-text prompts ---
        content = "Concise technical answer with no tool calls."
        return self._pack_response(context_text, user_text, content, tool_calls)

    def _pack_response(
        self,
        context_text: str,
        user_text: str,
        content: str,
        tool_calls: list[dict[str, Any]],
    ) -> LLMResponse:
        prompt_tokens = max(1, (len(context_text) + len(user_text) + 3) // 4)
        payload_chars = len(content) + len(json.dumps(tool_calls, sort_keys=True))
        completion_tokens = max(8, (payload_chars + 3) // 4)
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            latency_ms=0.3,
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            returned_model_version=self.model_version,
        )
