"""
End-to-End Tutorial: Optimizing an E-commerce Extraction Prompt using
Fractional Factorial DoE and Calibrated Clause Attribution (PromptPrism).

Demonstrates:
- Defining 5 binary prompt factors and a Resolution V 2^(5-1)V design (16 runs).
- Running item-specific catalog extraction across N=20 diverse e-commerce products.
- Primary calibrated attribution & TOST pruning via ``exp.diagnose()`` and
  static prompt compilation via ``exp.build_prompt_template(audit)``.
- Saving diagnostic plots (``plot_main_effects``, ``plot_pareto_effects``) into a
  temporary directory (or an explicit ``--output-dir``) so CWD is never dirtied.
- Optional secondary exploratory ANOVA when ``prompt-prism[legacy]`` is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import prompt_prism
from prompt_prism import (
    ExactMatch,
    Experiment,
    F1Score,
    Factor,
    KeyValuesExtractionOverlap,
    MockLLM,
    PromptComposer,
    generate_ascii_pareto,
    plot_main_effects,
    plot_pareto_effects,
)
from prompt_prism.core.models import RunConfig


def _build_catalog_dataset() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, str]]]:
    """Build N=20 diverse e-commerce products with structured target JSON attributes."""
    raw_products: List[Tuple[str, str, Dict[str, str]]] = [
        (
            "Notebook Lenovo Ideapad 1 4GB 128GB SSD 14 Intel Celeron Silver",
            "Lenovo laptop for daily work. 14 inch HD display, 4GB RAM, 128GB SSD storage, Silver finish.",
            {
                "brand": "Lenovo",
                "model": "Ideapad 1",
                "ram": "4GB",
                "storage": "128GB",
                "color": "Silver",
            },
        ),
        (
            "Zapatillas Nike Air Max 90 White Black Men Size 42",
            "Original Nike sneakers with air cushion sole, White Black colorway, size 42.",
            {
                "brand": "Nike",
                "model": "Air Max 90",
                "color": "White Black",
                "size": "42",
            },
        ),
        (
            "Smart TV Samsung 55 UHD 4K Crystal HDR10+",
            "55 inch Samsung 4K UHD television with Crystal processor and HDR10+.",
            {
                "brand": "Samsung",
                "screen_size": "55 inch",
                "resolution": "4K UHD",
                "series": "Crystal",
            },
        ),
        (
            "Breville Barista Express BES870XL Espresso Machine Brushed Stainless Steel",
            "Breville espresso maker model BES870XL with conical burr grinder in Brushed Stainless Steel.",
            {
                "brand": "Breville",
                "model": "BES870XL",
                "category": "Espresso Machine",
                "color": "Brushed Stainless Steel",
            },
        ),
        (
            "Sony WH-1000XM5 Wireless Noise Cancelling Headphones Midnight Blue",
            "Sony WH-1000XM5 over-ear Bluetooth headphones with 30h battery in Midnight Blue.",
            {
                "brand": "Sony",
                "model": "WH-1000XM5",
                "connectivity": "Bluetooth",
                "color": "Midnight Blue",
            },
        ),
        (
            "Garmin Forerunner 265 GPS Running Smartwatch 46mm Black",
            "Garmin Forerunner 265 AMOLED GPS running watch, 46mm case in Black.",
            {
                "brand": "Garmin",
                "model": "Forerunner 265",
                "case_size": "46mm",
                "color": "Black",
            },
        ),
        (
            "Osprey Farpoint 40 Travel Backpack Carry-On Tunnel Vision Grey",
            "Osprey Farpoint 40 liter carry-on travel pack in Tunnel Vision Grey.",
            {
                "brand": "Osprey",
                "model": "Farpoint 40",
                "capacity": "40L",
                "color": "Tunnel Vision Grey",
            },
        ),
        (
            "Dell UltraSharp U2723QE 27 inch 4K USB-C Hub Monitor",
            "Dell UltraSharp U2723QE 27 inch IPS Black 4K monitor with 90W USB-C hub.",
            {
                "brand": "Dell",
                "model": "U2723QE",
                "screen_size": "27 inch",
                "resolution": "4K",
            },
        ),
        (
            "Fujifilm X-T5 Mirrorless Digital Camera Body 40MP Silver",
            "Fujifilm X-T5 APS-C mirrorless camera with 40MP sensor in Silver finish.",
            {
                "brand": "Fujifilm",
                "model": "X-T5",
                "resolution": "40MP",
                "color": "Silver",
            },
        ),
        (
            "Brooks Ghost 15 Neutral Running Shoes Men Navy Orange Size 43",
            "Brooks Ghost 15 cushioned road running shoes in Navy Orange, EU size 43.",
            {
                "brand": "Brooks",
                "model": "Ghost 15",
                "color": "Navy Orange",
                "size": "43",
            },
        ),
        (
            "Vitamix Explorian E310 Countertop Blender 48oz Black",
            "Vitamix E310 variable speed blender with 48oz container in Black.",
            {"brand": "Vitamix", "model": "E310", "capacity": "48oz", "color": "Black"},
        ),
        (
            "Keychron Q1 Pro Wireless Mechanical Keyboard 75% Carbon Black",
            "Keychron Q1 Pro aluminum 75% Bluetooth mechanical keyboard in Carbon Black.",
            {
                "brand": "Keychron",
                "model": "Q1 Pro",
                "layout": "75%",
                "color": "Carbon Black",
            },
        ),
        (
            "ASUS RT-AX86U Pro Dual Band WiFi 6 Gaming Router AX5700",
            "ASUS RT-AX86U Pro WiFi 6 router rated AX5700 with 2.5G WAN port.",
            {
                "brand": "ASUS",
                "model": "RT-AX86U Pro",
                "standard": "WiFi 6",
                "speed": "AX5700",
            },
        ),
        (
            "Trek Domane AL 2 Rim Road Bike 56cm Gloss Mulsanne Blue",
            "Trek Domane AL 2 aluminum endurance road bicycle, 56cm frame in Gloss Mulsanne Blue.",
            {
                "brand": "Trek",
                "model": "Domane AL 2",
                "frame_size": "56cm",
                "color": "Gloss Mulsanne Blue",
            },
        ),
        (
            "Shure SM7B Cardioid Dynamic Vocal Microphone XLR Black",
            "Shure SM7B studio broadcast dynamic microphone with XLR output in Black.",
            {
                "brand": "Shure",
                "model": "SM7B",
                "connectivity": "XLR",
                "color": "Black",
            },
        ),
        (
            "Patagonia Torrentshell 3L Waterproof Rain Jacket Men Pine Green Large",
            "Patagonia Torrentshell 3L H2No waterproof shell jacket in Pine Green, size Large.",
            {
                "brand": "Patagonia",
                "model": "Torrentshell 3L",
                "color": "Pine Green",
                "size": "Large",
            },
        ),
        (
            "Apple iPad Air 11 inch M2 256GB WiFi Starlight",
            "Apple iPad Air 11 inch tablet with M2 chip, 256GB storage, Starlight finish.",
            {
                "brand": "Apple",
                "model": "iPad Air M2",
                "storage": "256GB",
                "color": "Starlight",
            },
        ),
        (
            "Sonos Era 100 Wireless Smart Speaker WiFi Bluetooth Matte White",
            "Sonos Era 100 compact stereo smart speaker with WiFi and Bluetooth in Matte White.",
            {
                "brand": "Sonos",
                "model": "Era 100",
                "connectivity": "WiFi Bluetooth",
                "color": "Matte White",
            },
        ),
        (
            "Uplift V2 Standing Desk 60x30 Bamboo Top Black Frame",
            "Uplift V2 height-adjustable electric standing desk, 60x30 inch Bamboo desktop with Black frame.",
            {
                "brand": "Uplift",
                "model": "V2",
                "dimensions": "60x30",
                "material": "Bamboo",
            },
        ),
        (
            "Coway Airmega 200M True HEPA Air Purifier 361 sq ft White",
            "Coway Airmega 200M 4-stage True HEPA air purifier covering 361 sq ft in White.",
            {
                "brand": "Coway",
                "model": "Airmega 200M",
                "coverage": "361 sq ft",
                "color": "White",
            },
        ),
    ]

    dataset: List[Dict[str, Any]] = []
    catalog_lookup: Dict[str, Dict[str, str]] = {}
    for idx, (title, desc, attrs) in enumerate(raw_products, start=1):
        dataset.append(
            {
                "id": idx,
                "title": title,
                "description": desc,
                "target": json.dumps(attrs),
            }
        )
        catalog_lookup[title] = attrs
    return dataset, catalog_lookup


def _flatten_prompt(prompt: Union[str, Sequence[Dict[str, str]]]) -> str:
    if isinstance(prompt, str):
        return prompt
    return "\n\n".join(str(msg.get("content", "")) for msg in prompt)


def _item_unit_hash(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / float(2**32)


def _has_optional_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def main(output_dir: Optional[str] = None) -> Dict[str, Any]:
    print("=" * 74)
    print(
        f"PROMPT OPTIMIZATION VIA FRACTIONAL FACTORIAL DESIGN "
        f"(PromptPrism {prompt_prism.__version__})"
    )
    print("=" * 74)

    # Step 1: Define the 5 Candidate Factors
    factors = [
        Factor.binary(
            name="persona",
            level_0_content="",
            level_1_content=(
                "You are a senior product taxonomy specialist at a leading "
                "e-commerce marketplace."
            ),
            description="Expert persona instruction (low-impact filler)",
        ),
        Factor.binary(
            name="few_shot_examples",
            level_0_content="",
            level_1_content=(
                "Example 1:\nInput: Notebook Lenovo Ideapad 1 4GB 128GB\n"
                'Output: {"brand": "Lenovo", "model": "Ideapad 1", "ram": "4GB", "storage": "128GB"}'
            ),
            description="Few-shot exemplar demonstration",
        ),
        Factor.binary(
            name="chain_of_thought",
            level_0_content="",
            level_1_content=(
                "Write an extended step-by-step taxonomy justification paragraph "
                "before listing any attributes."
            ),
            description="Verbose chain-of-thought reasoning (hurts clean JSON extraction)",
        ),
        Factor.binary(
            name="strict_json_format",
            level_0_content="Output: key: value pairs.",
            level_1_content=(
                "OUTPUT FORMAT: Return ONLY a valid JSON object matching {attribute_id: value}."
            ),
            description="JSON formatting instruction",
        ),
        Factor.binary(
            name="negative_constraints",
            level_0_content="",
            level_1_content=(
                "Strict Rule: Never extrapolate or hallucinate attributes not "
                "explicitly present in the text."
            ),
            description="Hallucination guardrail constraint",
        ),
    ]

    # Step 2: Initialize Experiment with 2^(5-1)V design (16 runs, Resolution V)
    exp = Experiment.from_factors(
        factors=factors,
        design="2(5-1)V",
        system_prompt="Your task is to extract structured catalog attributes from product offer text.",
        data_template="Product Title: {{ title }}\nDescription: {{ description }}",
        metrics=[KeyValuesExtractionOverlap(), ExactMatch(), F1Score()],
        target_metric="attribute_overlap",
        title="Catalog Attribute Extraction DoE",
    )

    print(
        f"\nCreated Design: {exp.design.plan_id} with {exp.design.num_runs} prompt runs "
        f"across {exp.design.num_factors} factors."
    )
    print("Design Matrix Preview:")
    print(exp.design.to_dataframe().head(8).to_string(index=False))

    # Step 3: E-commerce Benchmark Dataset (N=20 diverse items)
    dataset, catalog_lookup = _build_catalog_dataset()

    # Step 4: Realistic per-item Simulated LLM (responds per product, never hardcoded)
    def simulated_llm(
        prompt: Union[str, List[Dict[str, str]]], _kwargs: Dict[str, Any]
    ) -> str:
        p = _flatten_prompt(prompt)
        has_persona = "senior product taxonomy specialist" in p
        has_few_shot = "Example 1:" in p
        has_cot = "extended step-by-step taxonomy justification" in p
        has_json = "valid JSON object" in p
        has_neg_guard = "Never extrapolate or hallucinate attributes" in p

        title_match = re.search(r"Product Title:\s*(.+)", p)
        title = title_match.group(1).strip() if title_match else ""
        true_attrs = dict(catalog_lookup.get(title, {}))
        if not true_attrs:
            first_word = title.split()[0] if title.split() else "Unknown"
            true_attrs = {"brand": first_word}

        u = _item_unit_hash(title)
        keys = list(true_attrs.keys())

        # Few-shot exemplars teach complete extraction of secondary attributes
        if has_few_shot:
            extracted = dict(true_attrs)
        elif u < 0.75:
            extracted = {k: true_attrs[k] for k in keys[: max(2, len(keys) - 2)]}
        else:
            extracted = {k: true_attrs[k] for k in keys[: max(2, len(keys) - 1)]}

        # Without negative constraints, model hallucinates extra unlisted attributes
        if not has_neg_guard and u > 0.25:
            extracted["warranty"] = "24 months"
            extracted["origin"] = "Imported"

        # Persona has negligible balanced variance across items (dead bloat -> SAFE_TO_PRUNE)
        if has_persona and title.startswith("Notebook Lenovo"):
            extracted = {**extracted, "sku_hint": "retail"}
        elif not has_persona and title.startswith("Zapatillas Nike"):
            extracted = {**extracted, "sku_hint": "retail"}

        # Strict JSON contract vs loose plain-text formatting
        if has_json:
            payload = json.dumps(extracted)
        elif u < 0.70:
            # Plain key: value list misses JSON structure (KeyValuesExtractionOverlap expects JSON)
            payload = ", ".join(f"{k}: {v}" for k, v in extracted.items())
        else:
            payload = json.dumps(extracted)

        # Verbose chain-of-thought injects unstructured prose and bogus key-like colons
        if has_cot and u < 0.65:
            return (
                f"Taxonomy Note: Evaluating product '{title}'. "
                f"Primary brand candidate appears to be {extracted.get('brand', 'unknown')}. "
                "See catalog schema guidelines before finalizing."
            )
        return payload

    client = MockLLM(
        response_generator=simulated_llm,
        latency_ms=0.0,
        model_id="mock-catalog-v1",
    )

    # Step 5: Execute Trials
    print(
        f"\nRunning {len(exp.design.runs)} experimental prompt variants across "
        f"N={len(dataset)} catalog items..."
    )
    results = exp.run(dataset=dataset, client=client, max_workers=4)
    print(f"Completed {len(results.trials)} trials.")

    # Step 6: Primary Calibrated Attribution & TOST Pruning Audit (v2.1)
    print("\n" + "=" * 74)
    print("CALIBRATED CLAUSE ATTRIBUTION & TOKEN-PRUNING AUDIT")
    print("=" * 74)
    # N=20 >= N_min(0.05, 0.18) = 16 so dead clauses pass exact Gaffke TOST
    audit = exp.diagnose(equivalence_margin=0.18)
    print(audit.to_markdown())
    print("\n" + generate_ascii_pareto(audit))

    # Step 7: Export Diagnostic Plots to temp dir (or explicit --output-dir), NEVER CWD
    saved_plots: List[str] = []
    with tempfile.TemporaryDirectory(prefix="prompt_prism_tutorial_") as tmp_dir_str:
        plot_dir = Path(output_dir) if output_dir else Path(tmp_dir_str)
        plot_dir.mkdir(parents=True, exist_ok=True)

        main_plot_path = plot_dir / "main_effects_plot.png"
        pareto_plot_path = plot_dir / "pareto_effects_plot.png"
        fig_main = plot_main_effects(audit, save_path=main_plot_path)
        fig_pareto = plot_pareto_effects(audit, save_path=pareto_plot_path)
        if fig_main is not None:
            saved_plots.append(str(main_plot_path))
        if fig_pareto is not None:
            saved_plots.append(str(pareto_plot_path))

        if saved_plots:
            location_note = (
                str(plot_dir)
                if output_dir
                else "temporary directory (pass --output-dir to persist PNGs)"
            )
            print(
                f"\nGenerated {len(saved_plots)} diagnostic plot(s) in {location_note}."
            )

    # Step 8: Optional Secondary Exploratory Legacy ANOVA (only if [legacy] is installed)
    legacy_report = None
    if _has_optional_module("statsmodels"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            legacy_report = exp.analyze()
        print(
            f"\n[Secondary Legacy Exploratory ANOVA] R^2="
            f"{legacy_report.anova_result.r_squared:.4f}"
        )

    # Step 9: Compile Production-Ready Pruned Static Prompt Template
    pruned_template = exp.build_prompt_template(audit)
    sample_composed = PromptComposer(template=pruned_template).compose(
        run_config=RunConfig(run_id=1),
        data=dataset[1],  # Nike sneakers example
    )
    print("\n" + "=" * 74)
    print("FINAL PRUNED PRODUCTION PROMPT RECIPE (sample item: Nike sneakers):")
    print("=" * 74)
    print(_flatten_prompt(sample_composed))
    print("=" * 74)

    return {
        "experiment": exp,
        "results": results,
        "audit": audit,
        "pruned_template": pruned_template,
        "legacy_report": legacy_report,
        "saved_plots": saved_plots,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the e-commerce catalog extraction prompt optimization tutorial."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to persist diagnostic PNG plots (defaults to a temporary directory).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = _parse_args()
    main(output_dir=cli_args.output_dir)
