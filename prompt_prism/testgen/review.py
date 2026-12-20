"""
CSV review export/import (with spreadsheet formula neutralization) and coverage
statistics for PromptPrism TestSets.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from .models import SplitSelector, TestCase, TestSet

ReviewFormat = Literal["csv"]

REVIEW_CSV_COLUMNS: List[str] = [
    "id",
    "split",
    "kind",
    "intended_factor",
    "intended_factor_name",
    "tagger_factors",
    "tagger_agrees",
    "inputs",
    "checks",
    "reference_pass",
    "reference_fail",
    "review",
    "accept",
]

_ACCEPT_TRUE_TOKENS = frozenset({"yes", "y", "true", "1", "accept", "accepted"})
_ACCEPT_FALSE_TOKENS = frozenset({"no", "n", "false", "0", "reject", "rejected"})
_ACCEPT_PENDING_TOKENS = frozenset({"", "pending"})
_VALID_REVIEW_STATUSES = frozenset({"pending", "accepted", "rejected"})
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _neutralize_csv_cell(value: str) -> str:
    """Prefix leading spreadsheet formula triggers (even after whitespace) with `'`."""
    if not value:
        return value
    if value[0] in _CSV_FORMULA_PREFIXES:
        return "'" + value
    stripped = value.lstrip(" \t\r\n")
    if stripped and stripped[0] in _CSV_FORMULA_PREFIXES:
        return "'" + value
    return value


def _validate_review_format(fmt: Optional[str]) -> ReviewFormat:
    resolved = "csv" if fmt is None else str(fmt).strip().lower()
    if resolved != "csv":
        raise ValueError(f"Unsupported review format {fmt!r}; only 'csv' is supported.")
    return "csv"


def sort_cases_for_review(cases: Sequence[TestCase]) -> List[TestCase]:
    """Sort cases so tagger-disagreed and untagged targeted items appear first."""

    def _key(c: TestCase) -> Tuple[int, str, str, str]:
        if c.tagger_agrees is False:
            prio = 0
        elif c.kind == "targeted" and c.tagger_agrees is None:
            prio = 1
        elif c.kind == "targeted":
            prio = 2
        else:
            prio = 3
        return (prio, c.split or "", c.intended_factor or "", c.id)

    return sorted(cases, key=_key)


def _default_accept_token(review_status: str) -> str:
    if review_status == "accepted":
        return "yes"
    if review_status == "rejected":
        return "no"
    return ""


def export_review(
    test_set: TestSet,
    out_path: Union[str, Path],
    *,
    fmt: Optional[ReviewFormat] = None,
    split: SplitSelector = "all",
    only_disagreed: bool = False,
) -> Dict[str, Any]:
    """Export test cases for human or agent review in CSV format with formula neutralization."""
    resolved_fmt = _validate_review_format(fmt)
    target_path = Path(out_path)

    selected = test_set.cases_for_split(split=split, include_rejected=True)
    if only_disagreed:
        selected = [
            c
            for c in selected
            if c.tagger_agrees is False
            or (c.kind == "targeted" and c.tagger_agrees is None)
        ]

    ordered = sort_cases_for_review(selected)
    id_to_name = dict(test_set.manifest.factor_id_to_name)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with target_path.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(
            out_f, fieldnames=REVIEW_CSV_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        for c in ordered:
            intended_name = (
                id_to_name.get(c.intended_factor, "") if c.intended_factor else ""
            )
            writer.writerow(
                {
                    "id": _neutralize_csv_cell(c.id),
                    "split": _neutralize_csv_cell(c.split or ""),
                    "kind": _neutralize_csv_cell(c.kind),
                    "intended_factor": _neutralize_csv_cell(c.intended_factor or ""),
                    "intended_factor_name": _neutralize_csv_cell(intended_name),
                    "tagger_factors": _neutralize_csv_cell(
                        json.dumps(c.tagger_factors, ensure_ascii=False)
                    ),
                    "tagger_agrees": (
                        "" if c.tagger_agrees is None else str(c.tagger_agrees)
                    ),
                    "inputs": _neutralize_csv_cell(
                        json.dumps(c.inputs, sort_keys=True, ensure_ascii=False)
                    ),
                    "checks": _neutralize_csv_cell(
                        json.dumps(
                            [chk.model_dump(mode="json") for chk in c.checks],
                            sort_keys=True,
                            ensure_ascii=False,
                        )
                    ),
                    "reference_pass": _neutralize_csv_cell(
                        "" if c.reference_pass is None else c.reference_pass
                    ),
                    "reference_fail": _neutralize_csv_cell(
                        "" if c.reference_fail is None else c.reference_fail
                    ),
                    "review": c.review,
                    "accept": _default_accept_token(c.review),
                }
            )

    n_disagreed = sum(1 for c in ordered if c.tagger_agrees is False)
    return {
        "path": str(target_path),
        "format": resolved_fmt,
        "exported": len(ordered),
        "disagreed": n_disagreed,
    }


def parse_review_decision(
    accept_val: Any,
    review_val: Any,
    current_review: str,
    *,
    case_id: str,
) -> Literal["pending", "accepted", "rejected"]:
    """Resolve a reviewer's `accept` / `review` fields into a valid review status."""
    acc = ("" if accept_val is None else str(accept_val)).strip().lower()
    rev = ("" if review_val is None else str(review_val)).strip().lower()

    acc_target: Optional[Literal["pending", "accepted", "rejected"]]
    if acc in _ACCEPT_TRUE_TOKENS:
        acc_target = "accepted"
    elif acc in _ACCEPT_FALSE_TOKENS:
        acc_target = "rejected"
    elif acc == "pending":
        acc_target = "pending"
    elif acc in _ACCEPT_PENDING_TOKENS:
        acc_target = None
    else:
        raise ValueError(
            f"Invalid accept value {accept_val!r} for case {case_id!r}. "
            "Use yes/accept, no/reject, or blank/pending."
        )

    rev_target: Optional[Literal["pending", "accepted", "rejected"]] = None
    if rev:
        if rev not in _VALID_REVIEW_STATUSES:
            raise ValueError(
                f"Invalid review status {review_val!r} for case {case_id!r}; "
                f"expected one of {sorted(_VALID_REVIEW_STATUSES)}."
            )
        rev_target = rev  # type: ignore[assignment]

    acc_changed = acc_target is not None and acc_target != current_review
    rev_changed = rev_target is not None and rev_target != current_review

    if acc_changed and rev_changed and acc_target != rev_target:
        raise ValueError(
            f"Conflicting review edits for case {case_id!r}: "
            f"accept={accept_val!r} (-> {acc_target}) vs review={review_val!r} (-> {rev_target})."
        )
    if acc_changed and acc_target is not None:
        return acc_target
    if rev_changed and rev_target is not None:
        return rev_target
    return current_review  # type: ignore[return-value]


def _parse_csv_review(text: str) -> List[Tuple[str, str, str]]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV review file must contain an 'id' column.")
    cleaned_fields = [f.strip().lstrip("\ufeff") for f in reader.fieldnames]
    reader.fieldnames = cleaned_fields
    if "id" not in cleaned_fields:
        raise ValueError("CSV review file must contain an 'id' column.")
    if "accept" not in cleaned_fields and "review" not in cleaned_fields:
        raise ValueError(
            "CSV review file must contain an 'accept' and/or 'review' column."
        )
    rows: List[Tuple[str, str, str]] = []
    for row in reader:
        raw_id = row.get("id")
        cid = ("" if raw_id is None else str(raw_id)).strip()
        if not cid:
            continue
        raw_acc = row.get("accept")
        raw_rev = row.get("review")
        rows.append(
            (
                cid,
                "" if raw_acc is None else str(raw_acc),
                "" if raw_rev is None else str(raw_rev),
            )
        )
    return rows


def import_review(
    test_set: TestSet,
    review_path: Union[str, Path],
    *,
    fmt: Optional[ReviewFormat] = None,
    freeze: bool = True,
) -> Dict[str, Any]:
    """Import review decisions from CSV, keep rejected rows, and re-freeze.

    Only updates ``review`` and ``targets_factors`` on rows whose review decision
    actually changed so manual ``targets_factors`` on untouched rows are preserved.
    Handles valid 0-row CSV review files cleanly without crashing.
    """
    resolved_fmt = _validate_review_format(fmt)
    src_path = Path(review_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Review file not found: {src_path}")

    text = src_path.read_text(encoding="utf-8-sig")
    parsed_rows = _parse_csv_review(text)

    by_id: Dict[str, TestCase] = {c.id: c for c in test_set.cases}
    seen_ids: set[str] = set()
    updates: List[Tuple[TestCase, Literal["pending", "accepted", "rejected"]]] = []

    for cid, acc_raw, rev_raw in parsed_rows:
        resolved_id = cid
        if (
            resolved_id not in by_id
            and resolved_id.startswith("'")
            and resolved_id[1:] in by_id
        ):
            resolved_id = resolved_id[1:]
        if resolved_id in seen_ids:
            raise ValueError(
                f"Duplicate case ID {resolved_id!r} in review file '{src_path}'."
            )
        seen_ids.add(resolved_id)
        case = by_id.get(resolved_id)
        if case is None:
            raise ValueError(
                f"Unknown case ID {cid!r} in review file '{src_path}' (not in TestSet)."
            )
        new_status = parse_review_decision(
            acc_raw, rev_raw, case.review, case_id=resolved_id
        )
        updates.append((case, new_status))

    changed = 0
    for case, new_status in updates:
        if case.review != new_status:
            changed += 1
            case.review = new_status
            # Sync effective targets_factors ONLY on rows whose review status changed
            # so untouched rows preserve any existing targets_factors.
            case.targets_factors = case.effective_targets_factors(
                require_tag_agreement=True
            )

    if freeze:
        test_set.freeze(force=True)
    else:
        test_set.manifest.frozen_at = None
        test_set.recompute_metadata()

    n_accepted = sum(1 for c in test_set.cases if c.review == "accepted")
    n_rejected = sum(1 for c in test_set.cases if c.review == "rejected")
    n_pending = sum(1 for c in test_set.cases if c.review == "pending")

    return {
        "format": resolved_fmt,
        "rows_read": len(parsed_rows),
        "updated": changed,
        "accepted": n_accepted,
        "rejected": n_rejected,
        "pending": n_pending,
        "frozen": test_set.is_frozen,
        "cases_sha256": test_set.manifest.cases_sha256,
        "active_cases_sha256": test_set.manifest.active_cases_sha256,
    }


def compute_testset_stats(
    test_set: TestSet, *, min_targeted_items: int = 20
) -> Dict[str, Any]:
    """Compute per-split, per-factor, clause-role, and judge-share statistics + warnings.

    Delegates canonical active/split/factor/judge counts to ``TestSet.recompute_counts()``.
    """
    base = test_set.recompute_counts()
    by_split_counts: Dict[str, int] = base["by_split"]
    by_factor_split: Dict[str, Dict[str, int]] = base["by_factor_split"]

    n_accepted = 0
    n_pending = 0
    split_extra: Dict[str, Dict[str, int]] = {
        s: {"baseline": 0, "targeted": 0, "judge_items": 0}
        for s in ("discovery", "confirmation", "unassigned")
    }
    factor_extra: Dict[str, Dict[str, int]] = {}

    def _f_extra(fid: str) -> Dict[str, int]:
        return factor_extra.setdefault(
            fid,
            {
                "discovery_intended": 0,
                "confirmation_intended": 0,
                "tagger_disagreed": 0,
                "tagger_untagged": 0,
            },
        )

    for c in test_set.cases:
        if c.review == "rejected":
            continue
        if c.review == "accepted":
            n_accepted += 1
        elif c.review == "pending":
            n_pending += 1

        s_key = c.split or "unassigned"
        split_extra[s_key][c.kind] += 1
        if any(chk.kind == "llm_judge" for chk in c.checks):
            split_extra[s_key]["judge_items"] += 1

        if c.kind == "targeted" and c.intended_factor:
            fid = test_set._canonical_factor_key(c.intended_factor, key_by="id")
            fe = _f_extra(fid)
            if c.split == "discovery":
                fe["discovery_intended"] += 1
            elif c.split == "confirmation":
                fe["confirmation_intended"] += 1
            if c.tagger_agrees is False and c.review != "accepted":
                fe["tagger_disagreed"] += 1
            elif c.tagger_agrees is None:
                fe["tagger_untagged"] += 1

    splits_summary: Dict[str, Dict[str, Any]] = {}
    for s_name in ("discovery", "confirmation", "unassigned"):
        n_tot = by_split_counts.get(s_name, 0)
        if s_name == "unassigned" and n_tot == 0:
            continue
        ex = split_extra[s_name]
        splits_summary[s_name] = {
            "total": n_tot,
            "baseline": ex["baseline"],
            "targeted": ex["targeted"],
            "judge_items": ex["judge_items"],
            "judge_fraction": float(ex["judge_items"] / n_tot) if n_tot > 0 else 0.0,
        }

    active_n = base["active"]
    judge_fractions = {
        "all": float(base["judge_check_items"] / active_n) if active_n > 0 else 0.0,
        "discovery": splits_summary["discovery"]["judge_fraction"],
        "confirmation": splits_summary["confirmation"]["judge_fraction"],
    }

    factor_ids: List[str] = list(
        dict.fromkeys(
            (
                *test_set.manifest.factor_id_to_name.keys(),
                *by_factor_split.keys(),
                *factor_extra.keys(),
            )
        )
    )
    has_discovery = by_split_counts.get("discovery", 0) > 0
    per_factor: List[Dict[str, Any]] = []
    for fid in factor_ids:
        cov_s = by_factor_split.get(fid, {})
        disc_cov = cov_s.get("discovery", 0)
        conf_cov = cov_s.get("confirmation", 0)
        unass_cov = cov_s.get("unassigned", 0)
        fe = factor_extra.get(fid, {})
        eff_n = disc_cov if has_discovery else (disc_cov + unass_cov)
        per_factor.append(
            {
                "factor_id": fid,
                "factor_name": test_set.manifest.factor_id_to_name.get(fid, fid),
                "clause_role": test_set.manifest.factor_roles.get(fid, "unknown"),
                "discovery_covered": disc_cov,
                "confirmation_covered": conf_cov,
                "unassigned_covered": unass_cov,
                "discovery_intended": fe.get("discovery_intended", 0),
                "confirmation_intended": fe.get("confirmation_intended", 0),
                "tagger_disagreed": fe.get("tagger_disagreed", 0),
                "tagger_untagged": fe.get("tagger_untagged", 0),
                "thin_discovery": eff_n < min_targeted_items,
            }
        )

    warnings_list: List[str] = []
    if not test_set.is_frozen:
        warnings_list.append(
            "TestSet is unfrozen (draft). Run `prism tests freeze <dir>` before running diagnose."
        )
    if by_split_counts.get("unassigned", 0) > 0:
        warnings_list.append(
            f"{by_split_counts['unassigned']} active item(s) have no split assignment (split=None); "
            "call split_cases() before running discovery/confirmation experiments."
        )
    for row in per_factor:
        cov_n = (
            row["discovery_covered"]
            if has_discovery
            else (row["discovery_covered"] + row["unassigned_covered"])
        )
        if cov_n == 0:
            warnings_list.append(
                f"Factor '{row['factor_id']}' ({row['factor_name']}) has 0 effective covered items "
                "in discovery -> diagnose will mark it UNTESTED (or CONFLICT_REVIEW if baseline-harmful)."
            )
        elif cov_n < min_targeted_items:
            warnings_list.append(
                f"Factor '{row['factor_id']}' ({row['factor_name']}) has only {cov_n} effective "
                f"covered items in discovery (< min_targeted_items={min_targeted_items}) -> "
                "cannot reach SAFE_TO_PRUNE or unguarded REMOVE_HARMFUL."
            )

    total_disagreed = sum(r["tagger_disagreed"] for r in per_factor)
    if total_disagreed > 0:
        warnings_list.append(
            f"{total_disagreed} active targeted item(s) have pending tagger disagreements "
            "(excluded from strict coverage until accepted). Run `prism tests review export` to inspect."
        )
    total_untagged = sum(r["tagger_untagged"] for r in per_factor)
    if total_untagged > 0:
        warnings_list.append(
            f"{total_untagged} active targeted item(s) were not tagged by the blind tagger (tagger_agrees=None)."
        )
    if judge_fractions["discovery"] > 0.5:
        warnings_list.append(
            f"High LLM-judge share in discovery ({judge_fractions['discovery']:.0%}): "
            "prefer deterministic checks where possible to minimize judge cost and variance."
        )

    gen_meta = test_set.manifest.generator or {}
    if gen_meta.get("shortfalls"):
        warnings_list.append(
            f"Generator recorded post-filter shortfalls during creation: {gen_meta['shortfalls']}"
        )
    if gen_meta.get("confirmation_shortfalls"):
        warnings_list.append(
            "Generator recorded post-filter shortfalls during confirmation refresh: "
            f"{gen_meta['confirmation_shortfalls']}"
        )

    return {
        "status": "frozen" if test_set.is_frozen else "draft",
        "frozen_at": test_set.manifest.frozen_at,
        "cases_sha256": test_set.manifest.cases_sha256,
        "active_cases_sha256": test_set.manifest.active_cases_sha256,
        "provenance": test_set.provenance,
        "generator_model_id": gen_meta.get("model_id"),
        "tagger_model_id": gen_meta.get("tagger_model_id"),
        "min_targeted_items": min_targeted_items,
        "counts": {
            "total": base["total"],
            "active": active_n,
            "accepted": n_accepted,
            "pending": n_pending,
            "rejected": base["rejected"],
        },
        "judge_scored_fraction": judge_fractions,
        "splits": splits_summary,
        "factors": per_factor,
        "warnings": warnings_list,
    }


def _format_markdown_table(
    headers: Sequence[str], rows: Sequence[Sequence[Any]]
) -> str:
    """Render a plain fixed-width Markdown table with zero third-party table dependencies."""
    str_headers = [str(h) for h in headers]
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [
        max([len(str_headers[i])] + [len(r[i]) for r in str_rows if i < len(r)])
        for i in range(len(str_headers))
    ]

    def _fmt_row(cells: Sequence[str]) -> str:
        padded = [
            cells[i].ljust(widths[i]) if i < len(cells) else " " * widths[i]
            for i in range(len(widths))
        ]
        return "| " + " | ".join(padded) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([_fmt_row(str_headers), sep, *(_fmt_row(r) for r in str_rows)])


def format_testset_stats(test_set: TestSet, *, min_targeted_items: int = 20) -> str:
    """Render a concise human-readable statistics report for `prism tests stats`."""
    stats = compute_testset_stats(test_set, min_targeted_items=min_targeted_items)
    cnt = stats["counts"]
    lines: List[str] = [
        "=== PromptPrism TestSet Stats ===",
        f"Status:              {stats['status']}"
        + (f" ({stats['frozen_at']})" if stats["frozen_at"] else ""),
        f"Provenance:          {stats['provenance']}",
        f"Generator / Tagger:  {stats['generator_model_id'] or 'unknown'} / "
        f"{stats['tagger_model_id'] or 'unknown'}",
        f"Cases:               {cnt['active']} active ({cnt['accepted']} accepted, "
        f"{cnt['pending']} pending) / {cnt['rejected']} rejected / {cnt['total']} total",
        f"Judge-Scored Share:  all={stats['judge_scored_fraction']['all']:.1%}, "
        f"discovery={stats['judge_scored_fraction']['discovery']:.1%}, "
        f"confirmation={stats['judge_scored_fraction']['confirmation']:.1%}",
        f"cases_sha256:        {stats['cases_sha256']}",
        f"active_cases_sha256: {stats['active_cases_sha256']}",
        "",
        "Splits:",
    ]

    split_rows = [
        [
            s_name,
            s_info["total"],
            s_info["baseline"],
            s_info["targeted"],
            f"{s_info['judge_items']} ({s_info['judge_fraction']:.1%})",
        ]
        for s_name, s_info in stats["splits"].items()
    ]
    lines.append(
        _format_markdown_table(
            ["Split", "Active", "Baseline", "Targeted", "Judge Items"],
            split_rows,
        )
    )

    if stats["factors"]:
        lines.extend(
            ["", f"Per-Factor Coverage (min_targeted_items={min_targeted_items}):"]
        )
        has_unassigned = any(f["unassigned_covered"] > 0 for f in stats["factors"])
        factor_rows = []
        for f in stats["factors"]:
            status_str = "THIN" if f["thin_discovery"] else "OK"
            row = [
                f["factor_id"],
                f["factor_name"],
                f["clause_role"],
                f["discovery_covered"],
                f["confirmation_covered"],
            ]
            if has_unassigned:
                row.append(f["unassigned_covered"])
            row.extend([f["tagger_disagreed"], status_str])
            factor_rows.append(row)
        headers = [
            "ID",
            "Name",
            "Clause Role",
            "Disc. Covered",
            "Conf. Covered",
        ]
        if has_unassigned:
            headers.append("Unassigned")
        headers.extend(["Disagreed", "Gate Ready"])
        lines.append(_format_markdown_table(headers, factor_rows))

    if stats["warnings"]:
        lines.extend(["", "Warnings:"])
        for w in stats["warnings"]:
            lines.append(f"  - WARNING: {w}")

    return "\n".join(lines)
