"""
Tutorial: Optimizing LLM Prompts with DeepEval LLM-as-a-Judge and Golden Datasets
(PromptPrism).

Demonstrates:
1. Reference-based G-Eval (``evaluation_steps`` + explicit ``evaluation_params``)
   and reference-free Answer Relevancy with a SQLite ``JudgeCache`` stored in a
   temporary directory (or ``--output-dir``) so CWD is never dirtied.
2. Offline fallback scoring actual generated prediction quality against the
   golden targets (producing genuine non-zero factor variance and zero warnings).
3. Clean core-only fallback to ``CustomMetric`` whenever the optional ``[deepeval]``
   extra is not installed.
4. Calibrated attribution & pruning via ``exp.diagnose()`` on N=20 golden policy
   Q&A items, followed by ``exp.build_prompt_template(audit)``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import prompt_prism
from prompt_prism import (
    CustomMetric,
    Experiment,
    Factor,
    MockLLM,
    PromptComposer,
    generate_ascii_pareto,
)
from prompt_prism.core.models import RunConfig

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "for",
        "of",
        "to",
        "in",
        "on",
        "if",
        "or",
        "and",
        "by",
        "be",
        "with",
        "from",
        "per",
        "after",
        "within",
        "can",
        "do",
        "does",
        "what",
        "how",
    }
)


def _is_deepeval_available() -> bool:
    """Safely check whether the optional `deepeval` package is importable."""
    try:
        if importlib.util.find_spec("deepeval") is None:
            return False
        importlib.import_module("deepeval")
    except (ImportError, ValueError):
        return False
    return True


def _has_optional_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _tokenize_content(text: str) -> List[str]:
    tokens = re.findall(r"\$?\d+(?:\.\d+)?%?|clause\s+\d+\.\d+|[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def _extract_numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"\$?\d+(?:\.\d+)?%?", text.lower()))


def score_factual_accuracy(actual_output: str, expected_output: Optional[str]) -> float:
    """Offline factual-alignment scorer comparing actual prediction against golden target."""
    pred = ("" if actual_output is None else str(actual_output)).strip()
    gold = ("" if expected_output is None else str(expected_output)).strip()
    if not pred or not gold:
        return 0.0

    pred_tokens = set(_tokenize_content(pred))
    gold_tokens = set(_tokenize_content(gold))
    if not gold_tokens:
        return 0.0

    overlap = len(pred_tokens & gold_tokens)
    precision = overlap / max(1, len(pred_tokens))
    recall = overlap / max(1, len(gold_tokens))
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall)
        else 0.0
    )

    # Check exact preservation of numeric policy figures ($50, 14, 99.99%, etc.)
    gold_nums = _extract_numeric_tokens(gold)
    pred_nums = _extract_numeric_tokens(pred)
    num_score = len(gold_nums & pred_nums) / len(gold_nums) if gold_nums else 1.0

    score = 0.65 * f1 + 0.35 * num_score
    if "surcharge rider" in pred.lower() or "unverified" in pred.lower():
        score -= 0.22
    if len(pred.split()) > 45:
        score -= 0.12
    return float(max(0.0, min(1.0, score)))


def score_answer_relevancy(actual_output: str, query_text: str) -> float:
    """Offline reference-free relevancy scorer based on directness and query alignment."""
    pred = ("" if actual_output is None else str(actual_output)).strip()
    query = ("" if query_text is None else str(query_text)).strip()
    if not pred:
        return 0.0
    q_tokens = set(_tokenize_content(query))
    p_tokens = set(_tokenize_content(pred))
    coverage = len(q_tokens & p_tokens) / max(1, len(q_tokens))
    conciseness_bonus = 0.25 if len(pred.split()) <= 30 else 0.05
    hallucination_pen = 0.20 if "surcharge rider" in pred.lower() else 0.0
    return float(
        max(
            0.0,
            min(1.0, 0.45 + 0.35 * coverage + conciseness_bonus - hallucination_pen),
        )
    )


def build_live_deepeval_metrics(judge_cache: Any) -> List[Any]:
    """Construct live DeepEval G-Eval (non-conflicting evaluation_steps) + Answer Relevancy."""
    from prompt_prism import deepeval_metric

    factual_geval = deepeval_metric(
        "g_eval",
        name="factual_accuracy_geval",
        evaluation_steps=[
            "Check if all key policy numbers, terms, and constraints from the expected output are preserved.",
            "Penalize if the actual output contradicts the expected output or fabricates extra clauses.",
            "Ignore stylistic or phrasing differences if the core facts are identical.",
        ],
        evaluation_params=["INPUT", "ACTUAL_OUTPUT", "EXPECTED_OUTPUT"],
        cache=judge_cache,
    )
    relevancy_metric = deepeval_metric(
        "answer_relevancy",
        threshold=0.7,
        cache=judge_cache,
    )
    return [factual_geval, relevancy_metric]


def _build_golden_dataset() -> List[Dict[str, Any]]:
    """Build N=20 enterprise policy Q&A golden items."""
    specs: List[Tuple[str, str, str, str]] = [
        (
            "case_01",
            "What is the fee for late contract cancellation?",
            "$50 cancellation fee if cancelled within 14 days; non-refundable thereafter.",
            "Clause 4.1: Cancellation within 14 days incurs a $50 administrative fee. After 14 days, fees are non-refundable.",
        ),
        (
            "case_02",
            "Does the warranty cover accidental liquid damage?",
            "No, accidental liquid damage is excluded from the 12-month standard warranty.",
            "Clause 8.3: Standard 12-month warranty covers manufacturing defects. Accidental liquid or physical damage is excluded.",
        ),
        (
            "case_03",
            "Can enterprise accounts request custom SLA terms?",
            "Yes, enterprise accounts spending over $100k may negotiate custom 99.99% uptime SLAs.",
            "Clause 12.0: Enterprise customers with annual spend over $100k may negotiate bespoke 99.99% uptime SLA terms.",
        ),
        (
            "case_04",
            "What is the return window for hardware peripherals?",
            "Hardware peripherals have a 14-day return window from delivery date.",
            "Clause 6.2: Return window for hardware accessories and peripherals is 14 calendar days from delivery.",
        ),
        (
            "case_05",
            "How much notice is required before an annual subscription renewal?",
            "Customers must provide 30 days written notice before the annual renewal date.",
            "Clause 3.4: Annual subscriptions auto-renew unless written cancellation notice is received 30 days prior.",
        ),
        (
            "case_06",
            "What is the late invoice interest rate?",
            "Overdue invoices accrue 1.5% monthly interest after 30 days net.",
            "Clause 5.1: Invoices are due net 30 days; overdue balances accrue 1.5% monthly interest.",
        ),
        (
            "case_07",
            "How long are deleted audit logs retained in cold storage?",
            "Deleted audit logs remain archived in immutable cold storage for 365 days.",
            "Clause 9.2: Audit logs are retained in immutable cold storage for 365 days before permanent purge.",
        ),
        (
            "case_08",
            "What is the maximum single-transaction refund without supervisor approval?",
            "Support agents can approve refunds up to $250 without supervisor sign-off.",
            "Clause 7.1: Tier-1 agents may authorize refunds up to $250; higher amounts require supervisor approval.",
        ),
        (
            "case_09",
            "Are opened software license keys eligible for a refund?",
            "No, activated or opened software license keys are strictly non-refundable.",
            "Clause 6.5: Software license keys are non-refundable once revealed or activated.",
        ),
        (
            "case_10",
            "What is the response time SLA for Severity-1 production outages?",
            "Severity-1 production outages receive an initial engineering response within 15 minutes.",
            "Clause 12.4: Severity-1 production incidents carry a 15-minute initial engineering response SLA.",
        ),
        (
            "case_11",
            "How many free sandbox seats are included with Pro plans?",
            "Pro plans include 5 free sandbox seats for staging and QA testing.",
            "Clause 2.3: Each Pro plan includes 5 complimentary sandbox seats restricted to non-production testing.",
        ),
        (
            "case_12",
            "When are SOC 2 compliance reports shared with customers?",
            "SOC 2 Type II reports are shared within 5 business days after signing an NDA.",
            "Clause 10.1: Customers under mutual NDA receive our SOC 2 Type II report within 5 business days.",
        ),
        (
            "case_13",
            "What restocking fee applies to opened enterprise routers?",
            "Opened enterprise routers incur a 15% restocking fee when returned within 21 days.",
            "Clause 6.8: Opened enterprise routers returned within 21 days incur a 15% inspection and restocking fee.",
        ),
        (
            "case_14",
            "Can unused monthly API credits roll over to the next billing cycle?",
            "No, unused monthly API credits expire at the end of each billing cycle.",
            "Clause 5.6: Included monthly API credits do not roll over and expire on the billing reset date.",
        ),
        (
            "case_15",
            "What encryption standard protects customer data at rest?",
            "Customer data at rest is encrypted using AES-256 with quarterly key rotation.",
            "Clause 9.5: All production customer data at rest uses AES-256 encryption with quarterly key rotation.",
        ),
        (
            "case_16",
            "How soon must security breaches be reported to affected tenants?",
            "Confirmed security breaches are disclosed to affected tenants within 48 hours.",
            "Clause 10.4: Confirmed data breaches impacting tenant records are notified within 48 hours of verification.",
        ),
        (
            "case_17",
            "What discount applies to multi-year prepaid enterprise contracts?",
            "Two-year prepaid enterprise contracts qualify for a 12% annual list discount.",
            "Clause 2.8: Enterprise contracts prepaid for 24 months receive a 12% discount off annual list pricing.",
        ),
        (
            "case_18",
            "How many days does a customer have to dispute a billing charge?",
            "Billing disputes must be submitted in writing within 60 days of the invoice date.",
            "Clause 5.9: Written billing disputes must be filed within 60 calendar days of invoice issuance.",
        ),
        (
            "case_19",
            "Are third-party marketplace plugins covered by platform support?",
            "No, third-party marketplace plugins are supported directly by their external vendors.",
            "Clause 11.2: Platform support covers core features only; third-party marketplace plugins are vendor-supported.",
        ),
        (
            "case_20",
            "What is the data export window after account termination?",
            "Terminated accounts retain read-only export access for 30 days before deletion.",
            "Clause 9.8: Following termination, tenants have 30 days of read-only access to export all workspace data.",
        ),
    ]
    return [
        {"id": cid, "query": q, "target": tgt, "policy_text": pol}
        for cid, q, tgt, pol in specs
    ]


def _flatten_prompt(prompt: Union[str, Sequence[Dict[str, str]]]) -> str:
    if isinstance(prompt, str):
        return prompt
    return "\n\n".join(str(msg.get("content", "")) for msg in prompt)


def _item_unit_hash(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / float(2**32)


def main(output_dir: Optional[str] = None) -> Dict[str, Any]:
    print("=" * 80)
    print(
        f" PromptPrism {prompt_prism.__version__} Tutorial: "
        "DeepEval LLM Judge with Golden Datasets"
    )
    print("=" * 80)

    # -----------------------------------------------------------------------
    # Step 1: Define Candidate Prompt Factors
    # -----------------------------------------------------------------------
    factors = [
        Factor.binary(
            name="expert_persona",
            level_0_content="",
            level_1_content="You are a Senior Compliance Auditor and Legal Specialist.",
            description="Role / persona specification",
        ),
        Factor.binary(
            name="few_shot_exemplars",
            level_0_content="",
            level_1_content=(
                "Example 1:\nQuery: Can I get a refund after 40 days?\n"
                "Answer: No, the maximum refund window is 30 days.\n"
            ),
            description="Few-shot demonstration",
        ),
        Factor.binary(
            name="reasoning_cot",
            level_0_content="State the final answer directly.",
            level_1_content=(
                "Write a thorough multi-step legal monologue exploring hypothetical "
                "exceptions before giving your final answer."
            ),
            description="Verbose chain-of-thought monologue (dilutes direct answers)",
        ),
        Factor.binary(
            name="hallucination_guardrail",
            level_0_content="",
            level_1_content=(
                "Strict Rule: Never state terms, surcharges, or fees not explicitly "
                "in the policy context."
            ),
            description="Anti-hallucination guardrail",
        ),
        Factor.binary(
            name="conciseness_constraint",
            level_0_content="",
            level_1_content="Maintain clear, polite business phrasing throughout.",
            description="Low-impact phrasing reminder (token bloat)",
        ),
    ]

    # -----------------------------------------------------------------------
    # Step 2: Prepare Golden Dataset (N=20 Reference Inputs + Expected Targets)
    # -----------------------------------------------------------------------
    golden_dataset = _build_golden_dataset()

    # -----------------------------------------------------------------------
    # Step 3: Configure DeepEval Judge Metrics (or CustomMetric Core Fallback)
    # -----------------------------------------------------------------------
    deepeval_installed = _is_deepeval_available()
    has_openai_key = bool(os.environ.get("OPENAI_API_KEY")) and deepeval_installed

    with tempfile.TemporaryDirectory(prefix="prompt_prism_deepeval_") as tmp_dir_str:
        cache_dir = Path(output_dir) if output_dir else Path(tmp_dir_str)
        cache_dir.mkdir(parents=True, exist_ok=True)
        judge_cache = None

        try:
            if has_openai_key:
                from prompt_prism import JudgeCache

                judge_cache = JudgeCache(db_path=cache_dir / "judge_cache.db")
                metrics: List[Any] = build_live_deepeval_metrics(judge_cache)
                mode_label = "live DeepEval (OpenAI API + SQLite JudgeCache)"
            elif deepeval_installed:
                from prompt_prism import DeepEvalMetric, JudgeCache

                judge_cache = JudgeCache(db_path=cache_dir / "judge_cache.db")

                # Offline DeepEval judge scoring ACTUAL generated prediction quality
                class SimulatedGEvalJudge:
                    def __init__(self) -> None:
                        self.score = 0.0
                        self.reason = ""

                    def measure(self, test_case: Any) -> float:
                        self.score = score_factual_accuracy(
                            test_case.actual_output,
                            test_case.expected_output,
                        )
                        self.reason = (
                            f"Offline factual alignment score={self.score:.3f} "
                            "computed from actual_output vs expected_output."
                        )
                        return self.score

                class SimulatedRelevancyJudge:
                    def __init__(self) -> None:
                        self.score = 0.0
                        self.reason = ""

                    def measure(self, test_case: Any) -> float:
                        self.score = score_answer_relevancy(
                            test_case.actual_output,
                            test_case.input,
                        )
                        self.reason = (
                            f"Offline relevancy score={self.score:.3f} "
                            "computed from actual_output vs input query."
                        )
                        return self.score

                metrics = [
                    DeepEvalMetric(
                        metric_factory=SimulatedGEvalJudge,
                        name="factual_accuracy_geval",
                        cache=judge_cache,
                    ),
                    DeepEvalMetric(
                        metric_factory=SimulatedRelevancyJudge,
                        name="deepeval_answer_relevancy",
                        cache=judge_cache,
                    ),
                ]
                mode_label = (
                    "offline DeepEvalMetric (simulated judge + SQLite JudgeCache)"
                )
            else:
                # Core-only fallback when optional [deepeval] extra is not installed
                metrics = [
                    CustomMetric(
                        fn=lambda pred, target: score_factual_accuracy(pred, target),
                        name="factual_accuracy_geval",
                    ),
                    CustomMetric(
                        fn=lambda pred, _target, row: score_answer_relevancy(
                            pred, str((row or {}).get("query", ""))
                        ),
                        name="deepeval_answer_relevancy",
                    ),
                ]
                mode_label = (
                    "offline core-only CustomMetric fallback (deepeval not installed)"
                )

            print(f"\nEvaluation mode: {mode_label}")

            # -----------------------------------------------------------------------
            # Step 4: Setup the PromptPrism Experiment Orchestrator (2^(5-1)V)
            # -----------------------------------------------------------------------
            exp = Experiment.from_factors(
                factors=factors,
                design="2(5-1)V",
                system_prompt="You are an enterprise policy Q&A assistant.",
                data_template=(
                    "Policy Context:\n{{ policy_text }}\n\n"
                    "Customer Question:\n{{ query }}"
                ),
                metrics=metrics,
                target_metric="factual_accuracy_geval",
                title="Enterprise Policy Q&A Prompt Optimization",
            )

            # -----------------------------------------------------------------------
            # Step 5: Simulated Policy LLM Reflecting Active Prompt Clauses per Item
            # -----------------------------------------------------------------------
            def policy_llm(
                prompt: Union[str, List[Dict[str, str]]], _kwargs: Dict[str, Any]
            ) -> str:
                p = _flatten_prompt(prompt)
                has_persona = "Senior Compliance Auditor" in p
                has_few_shot = "Example 1:" in p
                has_cot = "multi-step legal monologue" in p
                has_guardrail = "Never state terms, surcharges, or fees" in p
                has_concise = "clear, polite business phrasing" in p

                pol_match = re.search(
                    r"Policy Context:\s*([\s\S]*?)\s*Customer Question:", p
                )
                q_match = re.search(r"Customer Question:\s*([\s\S]+)$", p)
                policy_text = pol_match.group(1).strip() if pol_match else ""
                query = q_match.group(1).strip() if q_match else ""

                # Strip leading "Clause X.Y: " to build a direct grounded response
                clean_policy = re.sub(
                    r"^Clause\s+\d+\.\d+:\s*", "", policy_text
                ).strip()
                u = _item_unit_hash(query)

                # Expert persona preserves exact numeric terms; without it, numbers drop on ~60% of items
                if not has_persona and u < 0.65:
                    body = re.sub(
                        r"\$?\d+(?:\.\d+)?%?",
                        "the standard policy figure",
                        clean_policy,
                    )
                else:
                    body = clean_policy

                # Few-shot exemplars keep answers crisp and directly matched to the question
                if has_few_shot:
                    answer = body
                elif u < 0.70:
                    answer = f"Regarding your inquiry, policy guidance notes: {body.split('.')[0]}."
                else:
                    answer = body

                # Anti-hallucination guardrail prevents fabricating extra surcharge riders
                if not has_guardrail and u > 0.30:
                    answer = (
                        f"{answer} Note: subject to an unverified $99 surcharge rider."
                    )

                # Tiny symmetric wording variance for conciseness_constraint (net delta ~ 0)
                if has_concise and "late contract cancellation" in query.lower():
                    answer = f"Policy summary: {answer}"
                elif not has_concise and "hardware peripherals" in query.lower():
                    answer = f"Policy summary: {answer}"

                # Verbose CoT monologue hurts conciseness and precision
                if has_cot:
                    answer = (
                        "Step 1: Let us examine hypothetical edge cases across regional "
                        "jurisdictions and historical contract revisions before drawing a "
                        "preliminary interpretation. Step 2: Consider alternative customer "
                        "scenarios and potential escalation paths in detail. Final conclusion: "
                        f"{answer}"
                    )

                return answer

            client = MockLLM(
                response_generator=policy_llm,
                latency_ms=0.0,
                model_id="mock-policy-v1",
            )

            print(
                f"Running {len(exp.design.runs)} experimental runs across "
                f"N={len(golden_dataset)} golden cases..."
            )
            if deepeval_installed:
                print(
                    f"Estimated judge calls: {exp.estimate_judge_calls(golden_dataset)} "
                    "(cached in SQLite temp store)"
                )

            results = exp.run(dataset=golden_dataset, client=client, max_workers=4)
            print(f"Completed {len(results.trials)} trials successfully.")

            # -----------------------------------------------------------------------
            # Step 6: Primary Calibrated Attribution & TOST Pruning Audit (v2.1)
            # -----------------------------------------------------------------------
            # N=20 >= N_min(0.05, 0.18) = 16 so dead clauses pass exact Gaffke TOST
            audit = exp.diagnose(equivalence_margin=0.18)
            print("\n" + audit.to_markdown())
            print("\n" + generate_ascii_pareto(audit))

            # Optional secondary legacy ANOVA (only if [legacy] is installed)
            legacy_report = None
            if _has_optional_module("statsmodels"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    legacy_report = exp.analyze(block_by="sample_id")
                print(
                    f"\n[Secondary Legacy Exploratory ANOVA] R^2="
                    f"{legacy_report.anova_result.r_squared:.4f}"
                )

            # -----------------------------------------------------------------------
            # Step 7: Compile Production-Ready Pruned Static Prompt Template
            # -----------------------------------------------------------------------
            pruned_template = exp.build_prompt_template(audit)
            sample_prompt = PromptComposer(template=pruned_template).compose(
                run_config=RunConfig(run_id=1),
                data={
                    "policy_text": "Clause 5: Returns accepted within 30 days.",
                    "query": "Can I return an item?",
                },
            )

            print("\nProduction-Ready Pruned Prompt:")
            print("-" * 50)
            print(_flatten_prompt(sample_prompt))
            print("-" * 50)
        finally:
            if judge_cache is not None:
                judge_cache.close()

    return {
        "experiment": exp,
        "results": results,
        "audit": audit,
        "pruned_template": pruned_template,
        "deepeval_installed": deepeval_installed,
        "legacy_report": legacy_report,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the DeepEval Golden Dataset prompt optimization tutorial."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory for the SQLite JudgeCache (defaults to a temporary directory).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = _parse_args()
    main(output_dir=cli_args.output_dir)
