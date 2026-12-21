"""
Deterministic $0 Offline Recomputation & Verification of Paper 2 Stability Tables.

Recomputes every perturbation stability certificate from the committed per-item
`research/results/dspy_benchmark/*/confirmation_scores.json` files under exact
Bonferroni-Gaffke bounded-mean inference (`CERTIFICATION_ALGORITHM_VERSION =
"promptprism_cert_v2.2.1"`, `epsilon_stability=0.02`, `alpha=0.05`,
`bounded_unit_interval=True`).

In `--check` mode, verifies that `docs/paper/main.tex` (Tables 4 & 5 plus the
Table 3 zero-prune identity clarification) and `docs/banking77_benchmark.md`
match every recomputed `U95_sim` within `1e-4` and every `PASS`/`FAIL` status
identically (optionally also checking `paper_hf/paper2_pruning_stability.tex`
when present or requested via `--paper-tex`).

Usage:
    python research/analysis/regenerate_paper2_tables.py
    python research/analysis/regenerate_paper2_tables.py --check
    python research/analysis/regenerate_paper2_tables.py --out /tmp/paper2_certs.json --print-latex
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.analysis.selection import (  # noqa: E402
    CERTIFICATION_ALGORITHM_VERSION,
    evaluate_simultaneous_perturbation_certificate,
)
from prompt_prism.core.models import OperatingEnvelopeSpec  # noqa: E402


@dataclass(frozen=True)
class RecomputedCertRow:
    """Single deterministic certificate entry recomputed from archived per-item JSON."""

    variant_id: str
    table: str  # "tab:p2_dspy" | "tab:p2_native"
    task: str
    label: str
    suite: str
    source_json: str
    score_key: str
    n_items: int
    reference_mean: float
    max_drop_est: float
    worst_env_id: str
    u95_sim: float
    status: str
    recommended_min_n: Optional[int]
    diagnostic_kind: str  # "PASS" | "FAIL (genuine)" | "FAIL (prec.)"


# Canonical mapping from archived per-item confirmation_scores.json entries to Paper 2 rows
_VARIANT_SPECS: Tuple[Tuple[str, str, str, str, str, str, str], ...] = (
    # (variant_id, table, task, label, suite, relative_json_path, score_key)
    (
        "banking77/flat_prism",
        "tab:p2_dspy",
        "banking77",
        "Real-v4 Flat PromptPrism (E=0)",
        "outer",
        "banking77_intent/confirmation_scores.json",
        "promptprism_scores_by_env",
    ),
    (
        "banking77/dspy",
        "tab:p2_dspy",
        "banking77",
        "DSPy MIPROv2 Full",
        "inner",
        "banking77_intent/confirmation_scores.json",
        "dspy_scores_by_env",
    ),
    (
        "banking77/dspy_pruned",
        "tab:p2_dspy",
        "banking77",
        "DSPy -> PromptPrism Pruned (-3/5)",
        "inner",
        "banking77_intent/confirmation_scores.json",
        "dspy_pruned_scores_by_env",
    ),
    (
        "squad2/flat_prism",
        "tab:p2_dspy",
        "squad2",
        "Real-v4 Flat PromptPrism (E=0)",
        "outer",
        "squad2_grounded_qa/confirmation_scores.json",
        "promptprism_scores_by_env",
    ),
    (
        "squad2/dspy",
        "tab:p2_dspy",
        "squad2",
        "DSPy MIPROv2 Full",
        "inner",
        "squad2_grounded_qa/confirmation_scores.json",
        "dspy_scores_by_env",
    ),
    (
        "squad2/dspy_pruned",
        "tab:p2_dspy",
        "squad2",
        "DSPy -> PromptPrism Pruned (-4/5)",
        "inner",
        "squad2_grounded_qa/confirmation_scores.json",
        "dspy_pruned_scores_by_env",
    ),
    (
        "gsm8k/flat_prism",
        "tab:p2_dspy",
        "gsm8k",
        "Real-v4 Flat PromptPrism",
        "outer",
        "gsm8k_math/confirmation_scores.json",
        "promptprism_scores_by_env",
    ),
    (
        "gsm8k/dspy",
        "tab:p2_dspy",
        "gsm8k",
        "DSPy MIPROv2 Full (0 demos)",
        "inner",
        "gsm8k_math/confirmation_scores.json",
        "dspy_scores_by_env",
    ),
    (
        "squad2_prism_stabilized/inner",
        "tab:p2_native",
        "squad2",
        "Unconstrained (strict, d1)",
        "Inner-field",
        "squad2_prism_stabilized/confirmation_scores.json",
        "inner_scores_by_env",
    ),
    (
        "squad2_prism_stabilized/outer",
        "tab:p2_native",
        "squad2",
        "Unconstrained (strict, d1)",
        "Outer-shell",
        "squad2_prism_stabilized/confirmation_scores.json",
        "outer_scores_by_env",
    ),
    (
        "gsm8k_prism_stabilized/inner",
        "tab:p2_native",
        "gsm8k",
        "Unconstrained (None, 0/6 unseen)",
        "Inner-field",
        "gsm8k_prism_stabilized/confirmation_scores.json",
        "inner_scores_by_env",
    ),
    (
        "gsm8k_prism_stabilized/outer",
        "tab:p2_native",
        "gsm8k",
        "Unconstrained (None, 0/6 unseen)",
        "Outer-shell",
        "gsm8k_prism_stabilized/confirmation_scores.json",
        "outer_scores_by_env",
    ),
)


def recompute_all_certificates(
    results_dir: Path,
    *,
    epsilon_stability: float = 0.02,
    alpha: float = 0.05,
) -> Dict[str, RecomputedCertRow]:
    """Recompute all archived Paper 2 certificates deterministically offline."""
    out: Dict[str, RecomputedCertRow] = {}
    json_cache: Dict[Path, dict] = {}

    for variant_id, table, task, label, suite, rel_path, score_key in _VARIANT_SPECS:
        src_path = results_dir / rel_path
        if not src_path.is_file():
            raise FileNotFoundError(
                f"Required confirmation_scores.json not found: {src_path}"
            )
        if src_path not in json_cache:
            json_cache[src_path] = json.loads(src_path.read_text(encoding="utf-8"))
        payload = json_cache[src_path]
        scores_by_env = payload[score_key]
        group_ids = payload.get("group_ids")
        ref_scores = scores_by_env["ref"]
        pert_scores = {k: v for k, v in scores_by_env.items() if k != "ref"}

        env = OperatingEnvelopeSpec(
            task_id=task,
            model_id="gemini-2.5-flash",
            model_version="gemini-2.5-flash",
            dataset_partition_hash=f"paper2_{variant_id}",
            parser_hash="paper2_v2",
            perturbation_env_ids=sorted(pert_scores.keys()),
            maximize=True,
        )
        cert = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=ref_scores,
            perturbation_scores_by_env=pert_scores,
            group_ids=group_ids,
            maximize=True,
            epsilon_stability=epsilon_stability,
            alpha=alpha,
            bounded_unit_interval=True,
        )
        assert cert.reference_mean is not None
        assert cert.d_stability_estimate is not None
        assert cert.d_stability_upper_95_sim is not None
        assert cert.worst_env_id is not None

        if cert.status == "PASS":
            diag_kind = "PASS"
        elif cert.d_stability_estimate >= epsilon_stability:
            diag_kind = "FAIL (genuine)"
        else:
            diag_kind = "FAIL (prec.)"

        out[variant_id] = RecomputedCertRow(
            variant_id=variant_id,
            table=table,
            task=task,
            label=label,
            suite=suite,
            source_json=rel_path,
            score_key=score_key,
            n_items=cert.n_items,
            reference_mean=float(cert.reference_mean),
            max_drop_est=float(cert.d_stability_estimate),
            worst_env_id=str(cert.worst_env_id),
            u95_sim=float(cert.d_stability_upper_95_sim),
            status=str(cert.status),
            recommended_min_n=cert.recommended_min_n,
            diagnostic_kind=diag_kind,
        )
    return out


def _extract_latex_table_block(tex_text: str, label_name: str) -> str:
    """Return the exact LaTeX table environment containing `\\label{<label_name>}`."""
    target = f"\\label{{{label_name}}}"
    for match in re.finditer(
        r"\\begin\{table\*?\}.*?\\end\{table\*?\}",
        tex_text,
        re.DOTALL,
    ):
        block = match.group(0)
        if target in block:
            return block
    raise ValueError(f"Could not locate table with {target}")


def _extract_tabular_lines(table_block: str) -> List[str]:
    """Extract data rows inside `\\begin{tabular}...\\end{tabular}`."""
    m = re.search(
        r"\\begin\{tabular\}.*?\\end\{tabular\}",
        table_block,
        re.DOTALL,
    )
    if m is None:
        raise ValueError("Could not locate tabular body inside table block")
    out: List[str] = []
    for raw_ln in m.group(0).splitlines():
        ln = raw_ln.strip()
        if (
            not ln
            or ln.startswith("%")
            or ln.startswith("\\begin")
            or ln.startswith("\\end")
        ):
            continue
        if ln.startswith(("\\toprule", "\\midrule", "\\bottomrule", "\\cmidrule")):
            continue
        if re.search(r"(?<!\\)&", ln):
            out.append(ln)
    return out


def _split_latex_cells(row_text: str) -> List[str]:
    cleaned = row_text.strip()
    if cleaned.endswith("\\\\"):
        cleaned = cleaned[:-2]
    return [c.strip() for c in re.split(r"(?<!\\)&", cleaned)]


def _parse_latex_u95_and_cert(
    row_text: str, u95_col_idx: int, cert_col_idx: int
) -> Tuple[float, str]:
    """Parse `(u95_sim, PASS|FAIL)` from a LaTeX `&`-separated row."""
    cells = _split_latex_cells(row_text)
    if len(cells) <= max(u95_col_idx, cert_col_idx):
        raise ValueError(f"Malformed LaTeX table row: {row_text!r}")

    u95_match = re.search(r"([0-9]+\.[0-9]+)", cells[u95_col_idx])
    if u95_match is None:
        raise ValueError(
            f"Could not parse U95_sim float from cell {cells[u95_col_idx]!r}"
        )
    u95_val = float(u95_match.group(1))

    cert_match = re.search(r"\b(PASS|FAIL)\b", cells[cert_col_idx])
    if cert_match is None:
        raise ValueError(f"Could not parse PASS/FAIL from cell {cells[cert_col_idx]!r}")
    return u95_val, cert_match.group(1)


def verify_paper_tex(
    tex_path: Path,
    computed: Dict[str, RecomputedCertRow],
    *,
    tol: float = 1e-4,
) -> List[str]:
    """Verify Paper 2 LaTeX Tables 3, 4, and 5 against recomputed certificates."""
    errors: List[str] = []
    tex_text = tex_path.read_text(encoding="utf-8")

    # 1. Verify Table 3 zero-prune identity clarification
    try:
        t3_block = _extract_latex_table_block(tex_text, "tab:p2_testgen")
        if "0/6" not in t3_block or "1/3" not in t3_block:
            errors.append(
                f"{tex_path}: Table 3 (tab:p2_testgen) missing zero-prune identity "
                "clarification ('0/6' factors pruned and '1/3' real significant baseline signs matched)."
            )
    except ValueError as exc:
        errors.append(f"{tex_path}: {exc}")

    # 2. Verify Table 4 (tab:p2_dspy) — all 8 rows
    try:
        t4_block = _extract_latex_table_block(tex_text, "tab:p2_dspy")
        t4_lines = [
            ln for ln in _extract_tabular_lines(t4_block) if "\\textbf{Task}" not in ln
        ]
        # Match rows sequentially by task block
        current_task = ""
        matched_t4: Dict[str, Tuple[float, str]] = {}
        for ln in t4_lines:
            cells = _split_latex_cells(ln)
            if len(cells) < 6:
                continue
            first_cell, second_cell = cells[0], cells[1]
            if "\\texttt{banking77}" in first_cell:
                current_task = "banking77"
            elif "\\texttt{squad2}" in first_cell:
                current_task = "squad2"
            elif "\\texttt{gsm8k}" in first_cell:
                current_task = "gsm8k"

            variant_id: Optional[str] = None
            if "Real-v4 Flat" in second_cell:
                variant_id = f"{current_task}/flat_prism"
            elif "Pruned" in second_cell:
                variant_id = f"{current_task}/dspy_pruned"
            elif "MIPROv2" in second_cell:
                variant_id = f"{current_task}/dspy"

            if variant_id is not None:
                matched_t4[variant_id] = _parse_latex_u95_and_cert(
                    ln, u95_col_idx=4, cert_col_idx=5
                )

        for vid, row in computed.items():
            if row.table != "tab:p2_dspy":
                continue
            if vid not in matched_t4:
                errors.append(f"{tex_path}: missing Table 4 row for {vid!r}")
                continue
            tex_u95, tex_status = matched_t4[vid]
            if abs(tex_u95 - row.u95_sim) > tol:
                errors.append(
                    f"{tex_path} [{vid}]: U95_sim mismatch: doc={tex_u95:.4f} vs computed={row.u95_sim:.4f}"
                )
            if tex_status != row.status:
                errors.append(
                    f"{tex_path} [{vid}]: Cert status mismatch: doc={tex_status} vs computed={row.status}"
                )
    except ValueError as exc:
        errors.append(f"{tex_path}: {exc}")

    # 3. Verify Table 5 (tab:p2_native) — 4 rows with committed confirmation_scores.json
    try:
        t5_block = _extract_latex_table_block(tex_text, "tab:p2_native")
        t5_lines = [
            ln for ln in _extract_tabular_lines(t5_block) if "\\textbf{Task}" not in ln
        ]
        current_task = ""
        current_recipe = ""
        matched_t5: Dict[str, Tuple[float, str]] = {}
        for ln in t5_lines:
            cells = _split_latex_cells(ln)
            if len(cells) < 7:
                continue
            if "\\texttt{banking77}" in cells[0]:
                current_task = "banking77"
            elif "\\texttt{squad2}" in cells[0]:
                current_task = "squad2"
            elif "\\texttt{gsm8k}" in cells[0]:
                current_task = "gsm8k"
            if cells[1]:
                current_recipe = cells[1]
            suite_cell = cells[2]

            if "Unconstrained" in current_recipe and current_task in (
                "squad2",
                "gsm8k",
            ):
                if "Inner-field" in suite_cell:
                    vid = f"{current_task}_prism_stabilized/inner"
                    matched_t5[vid] = _parse_latex_u95_and_cert(
                        ln, u95_col_idx=5, cert_col_idx=6
                    )
                elif "Outer-shell" in suite_cell:
                    vid = f"{current_task}_prism_stabilized/outer"
                    matched_t5[vid] = _parse_latex_u95_and_cert(
                        ln, u95_col_idx=5, cert_col_idx=6
                    )

        for vid, row in computed.items():
            if row.table != "tab:p2_native":
                continue
            if vid not in matched_t5:
                errors.append(f"{tex_path}: missing Table 5 row for {vid!r}")
                continue
            tex_u95, tex_status = matched_t5[vid]
            if abs(tex_u95 - row.u95_sim) > tol:
                errors.append(
                    f"{tex_path} [{vid}]: U95_sim mismatch: doc={tex_u95:.4f} vs computed={row.u95_sim:.4f}"
                )
            if tex_status != row.status:
                errors.append(
                    f"{tex_path} [{vid}]: Cert status mismatch: doc={tex_status} vs computed={row.status}"
                )
    except ValueError as exc:
        errors.append(f"{tex_path}: {exc}")

    return errors


def verify_banking77_markdown(
    md_path: Path,
    computed: Dict[str, RecomputedCertRow],
    *,
    tol: float = 1e-4,
) -> List[str]:
    """Verify `docs/banking77_benchmark.md` table rows against recomputed certificates."""
    errors: List[str] = []
    md_text = md_path.read_text(encoding="utf-8")

    md_row_map: Dict[str, Tuple[str, str]] = {
        "banking77/flat_prism": ("**Banking77**", "Flat single-user PromptPrism"),
        "banking77/dspy": ("**Banking77**", "DSPy `MIPROv2` Full"),
        "banking77/dspy_pruned": ("**Banking77**", "DSPy → PromptPrism Pruned"),
        "squad2/dspy": ("**SQuAD 2.0**", "DSPy `MIPROv2` Full"),
        "squad2/dspy_pruned": ("**SQuAD 2.0**", "DSPy → PromptPrism Pruned"),
        "gsm8k/dspy": ("**GSM8K**", "DSPy `MIPROv2` Full"),
    }

    table_lines = [
        ln.strip() for ln in md_text.splitlines() if ln.strip().startswith("|")
    ]
    found: Dict[str, Tuple[float, str]] = {}
    for ln in table_lines:
        parts = [p.strip() for p in ln.strip("|").split("|")]
        if len(parts) < 6:
            continue
        task_cell, var_cell, _clean, _drop, u95_cell, cert_cell = parts[:6]
        for vid, (task_tok, var_tok) in md_row_map.items():
            if task_tok in task_cell and var_tok in var_cell:
                m_u = re.search(r"([0-9]+\.[0-9]+)", u95_cell)
                m_c = re.search(r"\b(PASS|FAIL)\b", cert_cell)
                if m_u is None or m_c is None:
                    errors.append(
                        f"{md_path} [{vid}]: could not parse U95_sim/Cert from {ln!r}"
                    )
                else:
                    found[vid] = (float(m_u.group(1)), m_c.group(1))

    for vid in md_row_map:
        row = computed[vid]
        if vid not in found:
            errors.append(f"{md_path}: missing benchmark table row for {vid!r}")
            continue
        md_u95, md_status = found[vid]
        if abs(md_u95 - row.u95_sim) > tol:
            errors.append(
                f"{md_path} [{vid}]: U95_sim mismatch: doc={md_u95:.4f} vs computed={row.u95_sim:.4f}"
            )
        if md_status != row.status:
            errors.append(
                f"{md_path} [{vid}]: Cert status mismatch: doc={md_status} vs computed={row.status}"
            )

    return errors


def _format_summary(computed: Dict[str, RecomputedCertRow]) -> str:
    lines = [
        f"Paper 2 Offline Certificate Recomputation ({CERTIFICATION_ALGORITHM_VERSION})",
        "=" * 78,
        f"{'Variant':<34} {'Clean':>7} {'MaxDrop':>8} {'U95_sim':>8} {'Cert':<15} {'Rec N':>6}",
        "-" * 78,
    ]
    for row in computed.values():
        rec_str = (
            str(row.recommended_min_n) if row.recommended_min_n is not None else "-"
        )
        lines.append(
            f"{row.variant_id:<34} {row.reference_mean * 100.0:>6.2f}% "
            f"{row.max_drop_est * 100.0:>6.2f}pp {row.u95_sim:>8.4f} "
            f"{row.diagnostic_kind:<15} {rec_str:>6}"
        )
    return "\n".join(lines)


def _format_latex_rows(computed: Dict[str, RecomputedCertRow]) -> str:
    lines = ["% Recomputed LaTeX rows under " + CERTIFICATION_ALGORITHM_VERSION]
    for row in computed.values():
        rec_note = (
            f", $N{{\\ge}}{row.recommended_min_n}$"
            if row.diagnostic_kind == "FAIL (prec.)"
            and row.recommended_min_n is not None
            else ""
        )
        lines.append(
            f"% [{row.table}] {row.variant_id}: ref={row.reference_mean * 100.0:.2f}%, "
            f"max_drop={row.max_drop_est * 100.0:.2f}pp ({row.worst_env_id}), "
            f"U95_sim={row.u95_sim:.4f}, {row.diagnostic_kind}{rec_note}"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministically recompute Paper 2 stability certificates ($0 offline) "
            "from committed confirmation_scores.json under promptprism_cert_v2.2.1."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "research" / "results" / "dspy_benchmark",
        help="Path to research/results/dspy_benchmark directory",
    )
    parser.add_argument(
        "--paper-tex",
        type=Path,
        action="append",
        default=None,
        help=(
            "LaTeX manuscript path(s) to verify in --check mode "
            "(default: docs/paper/main.tex, plus paper_hf/paper2_pruning_stability.tex if present)"
        ),
    )
    parser.add_argument(
        "--benchmark-md",
        type=Path,
        default=REPO_ROOT / "docs" / "banking77_benchmark.md",
        help="Path to docs/banking77_benchmark.md to verify in --check mode",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Numeric tolerance for U95_sim verification (default: 1e-4)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify LaTeX tables and benchmark docs match computed U95_sim and PASS/FAIL",
    )
    parser.add_argument(
        "--print-latex",
        action="store_true",
        help="Print formatted LaTeX summary comments for Tables 4-5",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path for recomputed certificate summaries",
    )
    args = parser.parse_args(argv)

    computed = recompute_all_certificates(args.results_dir)
    print(_format_summary(computed))
    if args.print_latex:
        print("\n" + _format_latex_rows(computed))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm_version": CERTIFICATION_ALGORITHM_VERSION,
            "epsilon_stability": 0.02,
            "alpha": 0.05,
            "variants": {k: asdict(v) for k, v in computed.items()},
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote recomputed summary JSON to {args.out}")

    if args.check:
        tex_paths: List[Path]
        if args.paper_tex:
            tex_paths = list(args.paper_tex)
        else:
            tex_paths = [REPO_ROOT / "docs" / "paper" / "main.tex"]
            legacy_hf = REPO_ROOT / "paper_hf" / "paper2_pruning_stability.tex"
            if legacy_hf.is_file():
                tex_paths.append(legacy_hf)

        all_errors: List[str] = []
        for tex_p in tex_paths:
            if not tex_p.is_file():
                all_errors.append(f"Paper TeX file not found: {tex_p}")
                continue
            all_errors.extend(verify_paper_tex(tex_p, computed, tol=args.tol))

        if not args.benchmark_md.is_file():
            all_errors.append(f"Benchmark Markdown file not found: {args.benchmark_md}")
        else:
            all_errors.extend(
                verify_banking77_markdown(args.benchmark_md, computed, tol=args.tol)
            )

        if all_errors:
            print("\nCHECK FAILED:", file=sys.stderr)
            for err in all_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

        checked_targets = [str(p) for p in tex_paths] + [str(args.benchmark_md)]
        print(
            f"\nCHECK PASSED ({len(computed)} variants verified within tol={args.tol:g}): "
            + ", ".join(checked_targets)
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
