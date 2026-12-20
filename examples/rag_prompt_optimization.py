"""
Tutorial: Optimizing a Retrieval-Augmented Generation (RAG) Prompt with
Fractional Factorial DoE and Calibrated Clause Attribution (PromptPrism).

Demonstrates:
- Jinja2 interpolation of retrieved context (``{{ context }}`` and ``{{ question }}``)
  so every rendered prompt contains real retrieved document text.
- Resolution IV 2^(6-2)IV fractional factorial screening (16 runs instead of 64)
  across N=20 RAG benchmark items (including unanswerable out-of-context items).
- Primary calibrated attribution and TOST pruning via ``exp.diagnose()`` and
  static prompt materialization via ``exp.build_prompt_template(audit)``.
- Optional secondary legacy exploratory ANOVA (only when ``prompt-prism[legacy]``
  is installed) and DeepEval judge call estimation (only when ``prompt-prism[deepeval]``
  is installed), with zero files written to CWD.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import warnings
from typing import Any, Dict, List, Sequence, Tuple, Union

import prompt_prism
from prompt_prism import (
    ExactMatch,
    Experiment,
    F1Score,
    Factor,
    MockLLM,
    PromptComposer,
    generate_ascii_pareto,
)
from prompt_prism.core.models import RunConfig


def _build_rag_dataset() -> List[Dict[str, Any]]:
    """Build N=20 enterprise RAG items (16 answerable + 4 unanswerable refusal items)."""
    answerable: List[Tuple[str, str, str, str]] = [
        (
            "Doc 1: Project Apollo was founded in 2021. Doc 2: Apollo budget was $5M.",
            "When was Apollo founded and what was its budget?",
            "Project Apollo was founded in 2021. Apollo budget was $5M [Doc 1] [Doc 2].",
            "founded",
        ),
        (
            "Doc 1: Python was created by Guido van Rossum in 1991. Doc 2: Python 3.0 shipped in 2008.",
            "Who created Python and when did Python 3.0 ship?",
            "Python was created by Guido van Rossum in 1991. Python 3.0 shipped in 2008 [Doc 1] [Doc 2].",
            "created",
        ),
        (
            "Doc 1: Kubernetes was open-sourced by Google in 2014. Doc 2: CNCF adopted Kubernetes in 2015.",
            "Who open-sourced Kubernetes and when did CNCF adopt it?",
            "Kubernetes was open-sourced by Google in 2014. CNCF adopted Kubernetes in 2015 [Doc 1] [Doc 2].",
            "open-sourced",
        ),
        (
            "Doc 1: Rust 1.0 was released in May 2015. Doc 2: Rust enforces memory safety without garbage collection.",
            "When was Rust 1.0 released and how does it ensure memory safety?",
            "Rust 1.0 was released in May 2015. Rust enforces memory safety without garbage collection [Doc 1] [Doc 2].",
            "released",
        ),
        (
            "Doc 1: SQLite was designed by Richard Hipp in 2000. Doc 2: SQLite stores a full database in one file.",
            "Who designed SQLite and how does it store data?",
            "SQLite was designed by Richard Hipp in 2000. SQLite stores a full database in one file [Doc 1] [Doc 2].",
            "designed",
        ),
        (
            "Doc 1: PostgreSQL evolved from the POSTGRES project at UC Berkeley. Doc 2: It uses the permissive PostgreSQL License.",
            "Where did PostgreSQL originate and what license does it use?",
            "PostgreSQL evolved from the POSTGRES project at UC Berkeley. It uses the permissive PostgreSQL License [Doc 1] [Doc 2].",
            "originate",
        ),
        (
            "Doc 1: Git was created by Linus Torvalds in 2005. Doc 2: Git uses content-addressed SHA hashes for commits.",
            "Who created Git and how are commits addressed?",
            "Git was created by Linus Torvalds in 2005. Git uses content-addressed SHA hashes for commits [Doc 1] [Doc 2].",
            "created",
        ),
        (
            "Doc 1: HTTP/3 runs over QUIC instead of TCP. Doc 2: RFC 9114 standardized HTTP/3 in 2022.",
            "What transport does HTTP/3 use and which RFC standardized it?",
            "HTTP/3 runs over QUIC instead of TCP. RFC 9114 standardized HTTP/3 in 2022 [Doc 1] [Doc 2].",
            "transport",
        ),
        (
            "Doc 1: Apache Kafka was originally built at LinkedIn in 2011. Doc 2: Kafka persists streams in partitioned commit logs.",
            "Where was Kafka built and how does it persist streams?",
            "Apache Kafka was originally built at LinkedIn in 2011. Kafka persists streams in partitioned commit logs [Doc 1] [Doc 2].",
            "built",
        ),
        (
            "Doc 1: Redis was authored by Salvatore Sanfilippo in 2009. Doc 2: Redis operates as an in-memory data structure store.",
            "Who authored Redis and how does it operate?",
            "Redis was authored by Salvatore Sanfilippo in 2009. Redis operates as an in-memory data structure store [Doc 1] [Doc 2].",
            "authored",
        ),
        (
            "Doc 1: Prometheus began at SoundCloud in 2012. Doc 2: Prometheus scrapes time-series metrics over HTTP.",
            "Where did Prometheus begin and how does it collect metrics?",
            "Prometheus began at SoundCloud in 2012. Prometheus scrapes time-series metrics over HTTP [Doc 1] [Doc 2].",
            "begin",
        ),
        (
            "Doc 1: Terraform was released by HashiCorp in 2014. Doc 2: Terraform configurations are written in HCL.",
            "Who released Terraform and what configuration language does it use?",
            "Terraform was released by HashiCorp in 2014. Terraform configurations are written in HCL [Doc 1] [Doc 2].",
            "released",
        ),
        (
            "Doc 1: GraphQL was developed at Facebook in 2012. Doc 2: GraphQL was publicly released in 2015.",
            "Where was GraphQL developed and when was it publicly released?",
            "GraphQL was developed at Facebook in 2012. GraphQL was publicly released in 2015 [Doc 1] [Doc 2].",
            "developed",
        ),
        (
            "Doc 1: WebAssembly became a W3C recommendation in 2019. Doc 2: WebAssembly compiles to a compact binary bytecode.",
            "When did WebAssembly become a W3C recommendation and what format does it use?",
            "WebAssembly became a W3C recommendation in 2019. WebAssembly compiles to a compact binary bytecode [Doc 1] [Doc 2].",
            "recommendation",
        ),
        (
            "Doc 1: OpenTelemetry merged OpenTracing and OpenCensus in 2019. Doc 2: It standardizes traces, metrics, and logs.",
            "Which projects merged into OpenTelemetry and what signals does it standardize?",
            "OpenTelemetry merged OpenTracing and OpenCensus in 2019. It standardizes traces, metrics, and logs [Doc 1] [Doc 2].",
            "merged",
        ),
        (
            "Doc 1: DuckDB was created at CWI in Amsterdam in 2019. Doc 2: DuckDB executes vectorized columnar OLAP queries in-process.",
            "Where was DuckDB created and how does it execute queries?",
            "DuckDB was created at CWI in Amsterdam in 2019. DuckDB executes vectorized columnar OLAP queries in-process [Doc 1] [Doc 2].",
            "created",
        ),
    ]

    unanswerable: List[Tuple[str, str]] = [
        (
            "Doc 1: Project Atlas deploys regional caching nodes across Europe.",
            "What was Project Atlas's Q4 2025 quarterly revenue?",
        ),
        (
            "Doc 1: Service Mesh Gateway routes internal gRPC traffic using mTLS.",
            "Who is the Chief Financial Officer of Gateway Corp?",
        ),
        (
            "Doc 1: Aurora Backup archives encrypted snapshots every six hours.",
            "What is the retail pricing tier for Aurora Backup Enterprise?",
        ),
        (
            "Doc 1: Horizon Indexer parses PDF invoices into Parquet tables.",
            "What city hosts Horizon Indexer's annual user summit?",
        ),
    ]

    dataset: List[Dict[str, Any]] = []
    idx = 1
    for ctx, question, target, _ in answerable:
        docs = [part.strip() for part in re.split(r"Doc \d+:\s*", ctx) if part.strip()]
        dataset.append(
            {
                "id": idx,
                "context": ctx,
                "retrieval_context": docs,
                "question": question,
                "target": target,
            }
        )
        idx += 1

    for ctx, question in unanswerable:
        docs = [part.strip() for part in re.split(r"Doc \d+:\s*", ctx) if part.strip()]
        dataset.append(
            {
                "id": idx,
                "context": ctx,
                "retrieval_context": docs,
                "question": question,
                "target": "I cannot find that in the documents.",
            }
        )
        idx += 1

    return dataset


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


def main() -> Dict[str, Any]:
    print("=" * 74)
    print(
        f"RAG PROMPT OPTIMIZATION VIA FRACTIONAL FACTORIAL DoE "
        f"(PromptPrism {prompt_prism.__version__})"
    )
    print("=" * 74)

    # 1. Define 6 RAG Prompt Factors
    factors = [
        Factor.binary(
            name="system_role",
            level_0_content="You are a helpful assistant.",
            level_1_content=(
                "You are a rigorous enterprise research assistant adhering strictly "
                "to source truth."
            ),
            description="System persona guidance",
        ),
        Factor.binary(
            name="citation_rule",
            level_0_content="",
            level_1_content=(
                "Mandatory: Every factual claim must cite its source bracketed like [Doc 1]."
            ),
            description="Citation requirement",
        ),
        Factor.binary(
            name="refusal_policy",
            level_0_content="",
            level_1_content=(
                "If the retrieved context does not contain the answer, reply: "
                "'I cannot find that in the documents.'"
            ),
            description="Out-of-context refusal constraint",
        ),
        Factor.binary(
            name="reasoning_cot",
            level_0_content="",
            level_1_content=(
                "Write a detailed multi-paragraph chain-of-thought breakdown before "
                "stating your final answer."
            ),
            description="Verbose chain-of-thought reasoning (hurts concise F1)",
        ),
        Factor.binary(
            name="xml_framing",
            level_0_content="Documents are provided in plain text below.",
            level_1_content=(
                "Treat retrieved documents delimited with <documents> tags as the sole "
                "source of truth and synthesize every document."
            ),
            description="XML tags framing instruction",
        ),
        Factor.binary(
            name="conciseness",
            level_0_content="",
            level_1_content=(
                "Maintain a crisp, clear tone and avoid unnecessary tangential commentary."
            ),
            description="Style reminder (low-impact filler)",
        ),
    ]

    # 2. Setup Experiment using 2^(6-2)IV (16 runs instead of 64 runs, Resolution IV)
    exp = Experiment.from_factors(
        factors=factors,
        design="2(6-2)IV",
        system_prompt="Answer the user question using only the retrieved documents.",
        data_template=(
            "<documents>\n{{ context }}\n</documents>\n\n"
            "User Question: {{ question }}"
        ),
        metrics=[F1Score(), ExactMatch()],
        target_metric="f1_score",
        title="Enterprise RAG Prompt Optimization",
    )

    print(
        f"\nCreated Design: {exp.design.plan_id} with {exp.design.num_runs} runs "
        f"across {exp.design.num_factors} factors."
    )

    # 3. Test Dataset (N=20 items with real retrieved context)
    dataset = _build_rag_dataset()

    # Verify rendered prompt contains actual document text (zero literal {context})
    preview_prompt = _flatten_prompt(
        exp.composer.compose(exp.design.runs[0], data=dataset[0])
    )
    assert "{context}" not in preview_prompt and "{{ context }}" not in preview_prompt
    assert "Doc 1: Project Apollo was founded in 2021." in preview_prompt

    # 4. Simulated RAG LLM reading the actual rendered retrieved documents
    def rag_llm(
        prompt: Union[str, List[Dict[str, str]]], _kwargs: Dict[str, Any]
    ) -> str:
        p = _flatten_prompt(prompt)
        has_xml = "delimited with <documents> tags" in p
        has_cite = "Every factual claim must cite" in p
        has_refusal = "I cannot find that in the documents." in p
        has_cot = "multi-paragraph chain-of-thought breakdown" in p
        has_role = "rigorous enterprise research assistant" in p
        has_concise = "avoid unnecessary tangential commentary" in p

        doc_match = re.search(r"<documents>\s*([\s\S]*?)\s*</documents>", p)
        ctx = doc_match.group(1).strip() if doc_match else ""
        q_match = re.search(r"User Question:\s*(.+)", p)
        question = q_match.group(1).strip() if q_match else ""

        doc1_match = re.search(r"Doc 1:\s*([^\n]+?)(?=\s+Doc 2:|$)", ctx)
        doc2_match = re.search(r"Doc 2:\s*([^\n]+)$", ctx)
        doc1 = doc1_match.group(1).strip().rstrip(".") if doc1_match else ""
        doc2 = doc2_match.group(1).strip().rstrip(".") if doc2_match else ""

        u = _item_unit_hash(question)

        # Out-of-context unanswerable questions have only Doc 1 and ask about missing facts
        is_unanswerable = not doc2 and any(
            kw in question.lower()
            for kw in ("revenue", "financial officer", "pricing tier", "summit")
        )
        if is_unanswerable:
            if has_refusal:
                answer = "I cannot find that in the documents."
            else:
                answer = f"Based on {doc1}, the requested figure is likely available internally."
        else:
            # Synthesize retrieved docs; xml_framing ensures Doc 2 is not dropped on multi-doc items
            include_doc2 = bool(doc2) and (has_xml or u > 0.72)
            parts: List[str] = []
            if doc1:
                parts.append(f"{doc1}.")
            if include_doc2:
                parts.append(f"{doc2}")
            elif doc1:
                parts[-1] = doc1

            body = " ".join(parts).strip()
            if has_cite:
                cite_str = "[Doc 1] [Doc 2]" if include_doc2 else "[Doc 1]"
                answer = f"{body} {cite_str}."
            else:
                answer = f"{body}."

            if has_role and u < 0.25 and not include_doc2 and doc2:
                answer = f"{doc1}. {doc2}."

        # Tiny balanced variance from conciseness on two symmetric items (net delta ~ 0)
        if has_concise and "Kubernetes" in question:
            answer = f"Summary: {answer}"
        elif not has_concise and "SQLite" in question:
            answer = f"Summary: {answer}"

        if has_cot:
            # Verbose scratchpad hurts token-level F1 precision across items
            prefix = (
                "Step 1: Inspect the retrieved source passages and verify entity alignment "
                "across all candidate sentences before drafting a response. "
                "Step 2: Cross-check terminology and dates carefully. Final Answer: "
            )
            answer = f"{prefix}{answer}"

        return answer

    client = MockLLM(
        response_generator=rag_llm,
        latency_ms=0.0,
        model_id="mock-rag-v1",
    )

    # 5. Run Experiment & Primary Calibrated Attribution Audit (v2.1 default)
    results = exp.run(dataset=dataset, client=client, max_workers=4)
    print(
        f"Finished running {len(results.trials)} trials across N={len(dataset)} items."
    )

    audit = exp.diagnose(equivalence_margin=0.05)
    print("\n" + audit.to_markdown())
    print("\n" + generate_ascii_pareto(audit))

    # Materialize pruned static prompt from the calibrated audit
    pruned_template = exp.build_prompt_template(audit)
    sample_pruned = PromptComposer(template=pruned_template).compose(
        run_config=RunConfig(run_id=1),
        data=dataset[0],
    )
    print(
        f"\nCompiled pruned static RAG prompt ({len(pruned_template.sections)} sections, "
        f"sha256={pruned_template.template_sha256()[:12]}...)."
    )
    assert "{context}" not in _flatten_prompt(sample_pruned)

    # 6. Secondary Exploratory Output: Legacy ANOVA (only if [legacy] is installed)
    legacy_report = None
    if _has_optional_module("statsmodels"):
        print("\n" + "-" * 74)
        print("Secondary Exploratory Output: Legacy RCBD ANOVA ([legacy] installed)")
        print("-" * 74)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            legacy_report = exp.analyze()
        print(
            f"Legacy ANOVA R^2={legacy_report.anova_result.r_squared:.4f} "
            f"(secondary exploratory only; use exp.diagnose() for pruning decisions)."
        )

    # 7. Optional DeepEval Judge budget preview (in-memory JudgeCache, zero files in CWD)
    if _has_optional_module("deepeval"):
        from prompt_prism.evaluation.deepeval_metrics import deepeval_metric
        from prompt_prism.evaluation.judge_cache import JudgeCache

        print("\n" + "=" * 74)
        print("DEEPEVAL LLM JUDGE BUDGET PREVIEW (Faithfulness & Answer Relevancy)")
        print("=" * 74)

        judge_cache = JudgeCache()
        try:
            faith_metric = deepeval_metric("faithfulness", cache=judge_cache)
            rel_metric = deepeval_metric("answer_relevancy", cache=judge_cache)

            deepeval_exp = Experiment.from_factors(
                factors=factors,
                design="2(6-2)IV",
                system_prompt="Answer the user question using only the retrieved documents.",
                data_template=(
                    "<documents>\n{{ context }}\n</documents>\n\n"
                    "User Question: {{ question }}"
                ),
                metrics=[faith_metric, rel_metric, F1Score()],
                target_metric="deepeval_faithfulness",
                title="Enterprise RAG - DeepEval Judge Optimization",
            )
            print(
                f"Estimated Judge calls: {deepeval_exp.estimate_judge_calls(dataset)}"
            )
        finally:
            judge_cache.close()
    else:
        print(
            "\n[Note] DeepEval not installed. Install with "
            "`pip install 'prompt-prism[deepeval]'` to enable LLM-as-judge metrics."
        )

    return {
        "experiment": exp,
        "results": results,
        "audit": audit,
        "pruned_template": pruned_template,
        "legacy_report": legacy_report,
    }


if __name__ == "__main__":
    main()
