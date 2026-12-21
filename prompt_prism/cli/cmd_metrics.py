"""CLI subcommand for listing introspected evaluation metrics and DeepEval status."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import re
from typing import Any, List, Optional, Tuple

from .._version import __version__
from .common import emit_json

_MIN_DEEPEVAL_VERSION: Tuple[int, int, int] = (4, 2, 0)


def register_subcommands(subparsers: Any) -> None:
    """Register ``list-metrics`` subcommand."""
    metrics_parser = subparsers.add_parser(
        "list-metrics",
        help="List built-in deterministic metrics, composite/custom metrics, and DeepEval judge metrics",
    )
    metrics_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit introspected metrics catalog and DeepEval status as machine-readable JSON on stdout",
    )
    metrics_parser.set_defaults(_handler=handle_list_metrics)


def _parse_version_tuple(version_str: str) -> Optional[Tuple[int, int, int]]:
    match = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(version_str))
    if not match:
        return None
    return (
        int(match.group(1)),
        int(match.group(2) or 0),
        int(match.group(3) or 0),
    )


def _deepeval_status_line() -> str:
    """Inspect installed ``deepeval`` metadata against the >= 4.2.0 requirement."""
    try:
        ver_str = importlib.metadata.version("deepeval")
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED (requires: pip install 'prompt-prism[deepeval]')"

    parsed = _parse_version_tuple(ver_str)
    if parsed is None or parsed < _MIN_DEEPEVAL_VERSION:
        return (
            f"UNSUPPORTED VERSION {ver_str} "
            "(requires deepeval >= 4.2.0: pip install -U 'prompt-prism[deepeval]')"
        )
    return f"AVAILABLE (deepeval {ver_str} >= 4.2.0)"


def _default_metric_name(cls: type, fallback: str) -> str:
    try:
        sig = inspect.signature(cls)
        param = sig.parameters.get("name")
        if (
            param is not None
            and param.default is not inspect.Parameter.empty
            and isinstance(param.default, str)
        ):
            return param.default
    except (TypeError, ValueError):
        pass
    attr_name = getattr(cls, "name", None)
    if isinstance(attr_name, str) and attr_name != "metric":
        return attr_name
    return fallback


def _first_doc_line(cls: type) -> str:
    doc = inspect.getdoc(cls) or ""
    for line in doc.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return ""


def _introspect_builtin_metrics() -> (
    Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]
):
    """Introspect metric classes from ``prompt_prism.evaluation.metrics`` & ``check_suite``."""
    from ..evaluation import metrics as metrics_mod
    from ..evaluation.check_suite import CheckSuiteMetric

    deterministic: List[Tuple[str, str, str]] = []
    composite_or_custom: List[Tuple[str, str, str]] = []

    for _, obj in inspect.getmembers(metrics_mod, inspect.isclass):
        if (
            obj.__module__ != metrics_mod.__name__
            or not issubclass(obj, metrics_mod.Metric)
            or obj is metrics_mod.Metric
        ):
            continue
        if obj is metrics_mod.CustomMetric:
            composite_or_custom.append(
                (
                    _default_metric_name(obj, "custom_metric"),
                    obj.__name__,
                    _first_doc_line(obj),
                )
            )
        else:
            deterministic.append(
                (
                    _default_metric_name(obj, obj.__name__.lower()),
                    obj.__name__,
                    _first_doc_line(obj),
                )
            )

    # Place CheckSuiteMetric first in composite/user-defined bucket
    composite_or_custom.insert(
        0,
        (
            _default_metric_name(CheckSuiteMetric, "check_suite"),
            CheckSuiteMetric.__name__,
            "Per-item TestSet CheckSpec suite (deterministic checks + optional LLM judge).",
        ),
    )
    deterministic.sort(key=lambda item: item[0])
    return deterministic, composite_or_custom


def handle_list_metrics(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism list-metrics``."""
    from ..evaluation.deepeval_metrics import DEEPEVAL_METRIC_SPECS

    deterministic, composite_or_custom = _introspect_builtin_metrics()
    deepeval_status = _deepeval_status_line()

    if getattr(args, "as_json", False):
        emit_json(
            {
                "version": __version__,
                "deterministic": [
                    {"name": col_name, "class_name": cls_name, "summary": summary}
                    for col_name, cls_name, summary in deterministic
                ],
                "composite_or_custom": [
                    {"name": col_name, "class_name": cls_name, "summary": summary}
                    for col_name, cls_name, summary in composite_or_custom
                ],
                "deepeval": [
                    {
                        "kind": kind,
                        "default_name": str(spec["default_name"]),
                        "class_name": str(spec["class_name"]),
                        "higher_is_better": bool(spec["higher_is_better"]),
                    }
                    for kind, spec in DEEPEVAL_METRIC_SPECS.items()
                ],
                "deepeval_status": deepeval_status,
            }
        )
        return

    print("\n" + "=" * 78)
    print(f" PROMPTPRISM v{__version__} EVALUATION METRICS")
    print("=" * 78)

    print("\n1. Built-in Deterministic Metrics (Zero-Cost / Offline)")
    print("   " + "-" * 54)
    for col_name, cls_name, summary in deterministic:
        print(f"   - {col_name:<22} ({cls_name}): {summary}")

    print("\n2. Composite & User-Defined Metrics (Deterministic or Judge-Backed)")
    print("   " + "-" * 65)
    for col_name, cls_name, summary in composite_or_custom:
        print(f"   - {col_name:<22} ({cls_name}): {summary}")

    print("\n3. DeepEval LLM-as-a-Judge Metrics (deepeval_metric(kind=...))")
    print("   " + "-" * 60)
    print(
        f"   {'kind':<22}  {'Metric.name / column':<30}  {'DeepEval class & direction'}"
    )
    print("   " + "-" * 74)
    for kind, spec in DEEPEVAL_METRIC_SPECS.items():
        col_name = str(spec["default_name"])
        cls_name = str(spec["class_name"])
        direction = (
            "higher is better" if spec["higher_is_better"] else "lower is better"
        )
        print(f"   - {kind:<20}  {col_name:<30}  {cls_name} ({direction})")

    print(f"\nDeepEval Status: {deepeval_status}")
    print(
        "Judge Cache:     Opt-in SQLite JudgeCache "
        "(pass cache=JudgeCache(...) to deepeval_metric() or CheckSuiteMetric)\n"
    )


__all__ = ["handle_list_metrics", "register_subcommands"]
