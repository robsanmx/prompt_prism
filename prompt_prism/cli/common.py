"""Shared CLI helpers (stdlib-only top-level imports for fast, pure CLI startup)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NoReturn, Optional, Sequence, Union

from ..core.exit_codes import ExitCode

if TYPE_CHECKING:
    import pandas as pd

DEFAULT_DECODING_CONFIG: Dict[str, Any] = {
    "temperature": 0.0,
    "max_output_tokens": 512,
    "seed": 42,
}

KNOWN_METRIC_COLUMNS: frozenset[str] = frozenset(
    {
        "exact_match",
        "f1_score",
        "json_validity",
        "attribute_overlap",
        "levenshtein_sim",
        "levenshtein_similarity",
        "regex_match",
        "check_suite",
        "custom_metric",
        "tool_selection_match",
        "tool_args_schema_valid",
        "forbidden_tool_guard",
        "skill_triggered",
        "agent_composite_score",
        "ToolSelectionMatch",
        "ToolArgsSchemaValid",
        "ForbiddenToolGuard",
        "SkillTriggered",
    }
)

METADATA_EXCLUDE_COLUMNS: frozenset[str] = frozenset(
    {
        "run_id",
        "sample_id",
        "group_id",
        "env_id",
        "trial_id",
        "error",
        "latency_ms",
        "combination",
        "targets_factors",
        "intended_factor",
        "tagger_factors",
        "tagger_agrees",
        "kind",
        "split",
        "source",
        "review",
        "returned_model_version",
        "session_id",
        "checkpoint_id",
        "slice_id",
        "arm_id",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
    }
)


def emit_json(payload: Any, *, compact: bool = False) -> None:
    """Emit structured machine-readable JSON exclusively to stdout."""
    if compact:
        print(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def exit_error(message: str, code: int = int(ExitCode.INVALID_SCHEMA)) -> NoReturn:
    """Print an error message to stderr and exit with a unified ``ExitCode``."""
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(int(code))


def ensure_parent_dir(path: Union[str, Path]) -> Path:
    """Ensure parent directories for ``path`` exist, exiting cleanly on OS errors."""
    out_p = Path(path)
    try:
        out_p.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        exit_error(
            f"Cannot create parent directory for '{out_p}': {exc}",
            code=ExitCode.PROVIDER_OR_RUNTIME_ERROR,
        )
    return out_p


def write_text_utf8(path: Union[str, Path], content: str) -> Path:
    """Write UTF-8 text to ``path``, creating parent directories automatically."""
    out_p = ensure_parent_dir(path)
    try:
        out_p.write_text(content, encoding="utf-8")
    except OSError as exc:
        exit_error(
            f"Failed to write file '{out_p}': {exc}",
            code=ExitCode.PROVIDER_OR_RUNTIME_ERROR,
        )
    return out_p


def load_tabular(path: Union[str, Path]) -> pd.DataFrame:
    """Load a CSV or JSONL/NDJSON file into a DataFrame, failing cleanly to stderr."""
    import pandas as pd

    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        exit_error(
            f"file '{file_path}' not found.",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )

    if file_path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows: List[Dict[str, Any]] = []
        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            exit_error(
                f"Failed to read JSONL file '{file_path}': {exc}",
                code=ExitCode.SPLIT_OR_DATA_ERROR,
            )
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                exit_error(
                    f"Failed to parse JSONL file '{file_path}' on line {lineno}: {exc}",
                    code=ExitCode.SPLIT_OR_DATA_ERROR,
                )
            if not isinstance(obj, dict):
                exit_error(
                    f"Invalid JSONL entry in '{file_path}' on line {lineno}: "
                    f"expected JSON object, got {type(obj).__name__}.",
                    code=ExitCode.SPLIT_OR_DATA_ERROR,
                )
            rows.append(obj)
        return pd.DataFrame(rows)

    try:
        return pd.read_csv(file_path)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as exc:
        exit_error(
            f"Failed to parse CSV file '{file_path}': {exc}",
            code=ExitCode.SPLIT_OR_DATA_ERROR,
        )


def auto_detect_binary_factors(
    df: pd.DataFrame,
    target_col: str,
    extra_exclude: Optional[Sequence[str]] = None,
) -> List[str]:
    """Auto-detect binary numeric DoE factor columns (``{0, 1}`` or ``{-1, +1}``).

    Requires exactly 2 distinct non-null numeric values (never selects constant
    ``{0}`` or ``{1}`` columns) and excludes ``target_col``, known built-in/DeepEval
    metric columns, and trial/TestSet metadata columns.
    """
    import numpy as np
    import pandas as pd

    exclude = set(METADATA_EXCLUDE_COLUMNS) | set(KNOWN_METRIC_COLUMNS) | {target_col}
    if extra_exclude:
        exclude.update(str(x) for x in extra_exclude if x)

    detected: List[str] = []
    for col in df.columns:
        col_name = str(col)
        if (
            col_name in exclude
            or col_name.startswith("deepeval_")
            or col_name.startswith("metric.")
            or col_name.startswith("metadata.")
        ):
            continue
        if pd.api.types.is_bool_dtype(df[col]):
            continue
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        try:
            unique_vals = set(non_null.unique())
        except TypeError:
            # Unhashable cells (e.g. list-valued metadata columns) are never binary factors
            continue
        if any(isinstance(v, (bool, np.bool_)) for v in unique_vals):
            continue
        if len(unique_vals) != 2:
            continue
        if unique_vals == {0, 1} or unique_vals == {-1, 1}:
            detected.append(col)
    return detected


def parse_token_costs(spec: Optional[str]) -> Optional[Dict[str, int]]:
    """Parse ``KEY=INT,KEY2=INT`` token costs, rejecting non-int and negative values."""
    if not spec:
        return None
    out: Dict[str, int] = {}
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            exit_error(
                f"invalid --token-costs entry '{pair}'. "
                "Expected KEY=INT (e.g. A=120,B=450)."
            )
        raw_k, raw_v = pair.split("=", 1)
        k = raw_k.strip()
        v = raw_v.strip()
        if not k:
            exit_error(f"invalid --token-costs entry '{pair}': missing factor name.")
        try:
            cost = int(v)
        except ValueError:
            exit_error(
                f"invalid --token-costs value '{v}' for factor '{k}': "
                "expected a non-negative integer."
            )
        if cost < 0:
            exit_error(
                f"invalid --token-costs value {cost} for factor '{k}': "
                "token cost must be >= 0."
            )
        out[k] = cost
    return out or None


def parse_decoding_json(raw: Optional[str]) -> Dict[str, Any]:
    """Parse ``--decoding-json`` or return a fresh copy of the fail-closed default config."""
    if raw is None:
        return dict(DEFAULT_DECODING_CONFIG)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        exit_error(f"Invalid --decoding-json: {exc}")
    if not isinstance(parsed, dict):
        exit_error(
            f"Invalid --decoding-json: expected a JSON object, got {type(parsed).__name__}."
        )
    return parsed


# Backward-compatible underscore aliases used by existing tests / internal callers
_exit_error = exit_error
_load_tabular = load_tabular
_auto_detect_binary_factors = auto_detect_binary_factors
_parse_token_costs = parse_token_costs

__all__ = [
    "DEFAULT_DECODING_CONFIG",
    "KNOWN_METRIC_COLUMNS",
    "METADATA_EXCLUDE_COLUMNS",
    "auto_detect_binary_factors",
    "emit_json",
    "ensure_parent_dir",
    "exit_error",
    "load_tabular",
    "parse_decoding_json",
    "parse_token_costs",
    "write_text_utf8",
    "_auto_detect_binary_factors",
    "_exit_error",
    "_load_tabular",
    "_parse_token_costs",
]
