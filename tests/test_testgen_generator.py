"""
Offline MockLLM tests for PR 3: TestSetGenerator, clause-role classification,
validation/security/sanity/dedup filters, blind independent coverage tagging,
stratified splitting, confirmation refresh, and end-to-end diagnose loop.
"""

from __future__ import annotations

import json
import re
import warnings
from typing import Dict, List

import pytest

from prompt_prism import (
    CheckSpec,
    CheckSuiteMetric,
    Experiment,
    Factor,
    FactorType,
    MockLLM,
    PromptTemplate,
    TestCase,
    TestSetGenerator,
)
from prompt_prism.testgen import (
    GENERATOR_PROMPT_HASH,
    CaseFilterPipeline,
    check_deterministic_sanity,
    is_safe_regex,
    token_jaccard,
    tokenize_for_jaccard,
)
from prompt_prism.testgen.generator import _extract_json_payload

# ---------------------------------------------------------------------------
# 1. Filters: ReDoS, sanity (including not_contains), dedup, and pipeline
# ---------------------------------------------------------------------------


def test_is_safe_regex_and_jaccard():
    assert is_safe_regex(r"^\d{4}-\d{2}-\d{2}$")[0] is True
    # Valid character classes containing literal '+' or '-' must NOT false-positive
    assert is_safe_regex(r"([0-9+\-])+")[0] is True
    assert is_safe_regex(r"[unclosed")[0] is False
    assert is_safe_regex("a" * 600)[0] is False
    assert is_safe_regex(r"^a+$", sample_input="a" * 20_000)[0] is False
    assert is_safe_regex("")[0] is False

    t1 = tokenize_for_jaccard("The quick brown fox jumps over the lazy dog today")
    t2 = tokenize_for_jaccard("the quick brown fox jumps over the lazy dog")
    assert token_jaccard(t1, t2) >= 0.88


def test_deterministic_sanity_passable_failable_and_not_contains():
    # Good positive check: passes reference_pass, fails reference_fail, "", and echo
    tc_ok = TestCase(
        inputs={"text": "Invoice dated Jan 5, 2026"},
        target="2026-01-05",
        checks=[CheckSpec(kind="regex", value=r"^\d{4}-\d{2}-\d{2}$")],
        reference_pass="2026-01-05",
        reference_fail="January 5th",
        kind="baseline",
    )
    assert check_deterministic_sanity(tc_ok)[0] is True

    # Unpassable check: reference_pass violates regex -> dropped
    tc_unpassable = TestCase(
        inputs={"text": "Invoice"},
        checks=[CheckSpec(kind="regex", value=r"^\d{4}-\d{2}-\d{2}$")],
        reference_pass="not-a-date",
        reference_fail="bad",
        kind="baseline",
    )
    ok, reason = check_deterministic_sanity(tc_unpassable)
    assert ok is False and "reference_pass failed" in reason

    # Unfailable check: `.*` passes empty string "" -> dropped
    tc_trivial = TestCase(
        inputs={"text": "Invoice"},
        checks=[CheckSpec(kind="regex", value=r".*")],
        reference_pass="anything",
        reference_fail="wrong",
        kind="baseline",
    )
    ok, reason = check_deterministic_sanity(tc_trivial)
    assert ok is False

    # Pure `not_contains` check: MUST survive even though "" passes `not_contains`,
    # validated via reference_pass + reference_fail!
    tc_neg = TestCase(
        inputs={"text": "Return raw JSON without markdown fences."},
        checks=[CheckSpec(kind="not_contains", value="```")],
        reference_pass='{"status": "ok"}',
        reference_fail='```json\n{"status": "ok"}\n```',
        kind="targeted",
        intended_factor="B",
    )
    assert check_deterministic_sanity(tc_neg)[0] is True

    # Pure `not_contains` WITHOUT reference_fail cannot prove failability -> dropped
    tc_neg_no_fail = TestCase(
        inputs={"text": "Return raw JSON"},
        checks=[CheckSpec(kind="not_contains", value="```")],
        reference_pass='{"status": "ok"}',
        kind="targeted",
        intended_factor="B",
    )
    ok, reason = check_deterministic_sanity(tc_neg_no_fail)
    assert ok is False and "requires reference_fail" in reason

    # Pure llm_judge item skips deterministic probing without calling any judge
    tc_judge = TestCase(
        inputs={"text": "Write a calm apology."},
        checks=[CheckSpec(kind="llm_judge", value="Tone is calm and empathetic.")],
        kind="baseline",
    )
    assert check_deterministic_sanity(tc_judge)[0] is True


def test_case_filter_pipeline_drops_invalid_security_sanity_and_duplicates():
    pipe = CaseFilterPipeline(
        required_vars=["text"],
        judge_fallback=False,
        dedup_jaccard_threshold=0.9,
    )

    valid_raw = {
        "inputs": {
            "text": "Customer reported a stolen debit card while traveling abroad today"
        },
        "target": "lost_or_stolen_card",
        "checks": [{"kind": "exact", "value": "lost_or_stolen_card"}],
        "reference_pass": "lost_or_stolen_card",
        "reference_fail": "card_arrival",
    }
    first = pipe.filter_candidate(valid_raw, kind="baseline")
    assert first is not None

    # Exact duplicate dropped
    assert pipe.filter_candidate(valid_raw, kind="baseline") is None

    # Near-duplicate (10/11 shared tokens -> Jaccard ~0.91 >= 0.90) dropped
    near_dup = dict(valid_raw)
    near_dup["inputs"] = {
        "text": "Customer reported a stolen debit card while traveling abroad!"
    }
    assert pipe.filter_candidate(near_dup, kind="baseline") is None

    # Missing required var dropped
    assert (
        pipe.filter_candidate(
            {
                "inputs": {"wrong_var": "hi"},
                "target": "ok",
                "reference_pass": "ok",
                "reference_fail": "bad",
            },
            kind="baseline",
        )
        is None
    )

    # Synthetic custom check dropped
    assert (
        pipe.filter_candidate(
            {
                "inputs": {"text": "completely unique input alpha"},
                "checks": [{"kind": "custom", "value": "os:system"}],
                "reference_pass": "ok",
                "reference_fail": "bad",
            },
            kind="baseline",
        )
        is None
    )

    # llm_judge dropped when judge_fallback=False
    assert (
        pipe.filter_candidate(
            {
                "inputs": {"text": "completely unique input beta"},
                "checks": [{"kind": "llm_judge", "value": "Check tone."}],
            },
            kind="baseline",
        )
        is None
    )

    # Overlong regex pattern dropped under security cap
    assert (
        pipe.filter_candidate(
            {
                "inputs": {"text": "completely unique input gamma"},
                "checks": [{"kind": "regex", "value": "a" * 600}],
                "reference_pass": "aaa",
                "reference_fail": "bbb",
            },
            kind="baseline",
        )
        is None
    )

    # Valid regex with '+'/'-' inside a character class passes cleanly
    phone_case = pipe.filter_candidate(
        {
            "inputs": {"text": "completely unique phone contact delta"},
            "checks": [{"kind": "regex", "value": r"^([0-9+\-])+$"}],
            "reference_pass": "+1-555-0199",
            "reference_fail": "not a phone",
        },
        kind="baseline",
    )
    assert phone_case is not None

    # Falsy target=0 survives sanity and pipeline cleanly
    zero_case = pipe.filter_candidate(
        {
            "inputs": {"text": "completely unique count query epsilon"},
            "target": 0,
            "checks": [{"kind": "exact", "value": None}],
            "reference_fail": "1",
        },
        kind="baseline",
    )
    assert zero_case is not None
    assert zero_case.target == 0

    assert pipe.stats.accepted == 3
    assert pipe.stats.dropped_duplicate == 2
    assert pipe.stats.dropped_template_vars == 1
    assert pipe.stats.dropped_security == 2
    assert pipe.stats.dropped_judge_disabled == 1

    # allow_empty_inputs=False (default) drops empty input; True allows empty guardrail case
    empty_raw = {
        "inputs": {"text": ""},
        "target": "EMPTY_INPUT",
        "checks": [{"kind": "exact", "value": "EMPTY_INPUT"}],
        "reference_pass": "EMPTY_INPUT",
        "reference_fail": "ok",
    }
    assert (
        pipe.filter_candidate(empty_raw, kind="targeted", intended_factor="A") is None
    )

    pipe_empty_ok = CaseFilterPipeline(required_vars=["text"], allow_empty_inputs=True)
    accepted_empty = pipe_empty_ok.filter_candidate(
        empty_raw, kind="targeted", intended_factor="A"
    )
    assert accepted_empty is not None
    assert accepted_empty.inputs == {"text": ""}


def test_extract_json_payload_handles_fences_and_prose():
    assert _extract_json_payload('Here you go:\n```json\n{"cases": [1, 2]}\n```') == {
        "cases": [1, 2]
    }
    assert _extract_json_payload('Sure! Result is {"a": {"b": 1}} done.') == {
        "a": {"b": 1}
    }
    assert _extract_json_payload("List: [1, 2, 3] trailing") == [1, 2, 3]
    # Embedded triple-backticks inside JSON string values (e.g. anti-fence reference_fail)
    # must not be misread as outer markdown code fences.
    raw_with_embedded_fence = json.dumps(
        {"cases": [{"reference_fail": '```json\n{"status": "ok"}\n```'}]}
    )
    assert _extract_json_payload(raw_with_embedded_fence) == {
        "cases": [{"reference_fail": '```json\n{"status": "ok"}\n```'}]
    }
    # Lone invalid regex backslashes (e.g. `\s`, `\.`) are safely repaired without altering valid escapes
    raw_with_regex_escape = (
        r'{"pattern": "(?i)FINAL_ANSWER:\s*1774\.?\s*$", "already": "\\s"}'
    )
    assert _extract_json_payload(raw_with_regex_escape) == {
        "pattern": r"(?i)FINAL_ANSWER:\s*1774\.?\s*$",
        "already": r"\s",
    }


# ---------------------------------------------------------------------------
# 2. Factor validation & clause-role classification
# ---------------------------------------------------------------------------


def test_generator_validates_binary_non_param_factors():
    gen = TestSetGenerator(
        MockLLM(default_response="{}", latency_ms=0.0),
        tagger_client=MockLLM(default_response="{}", latency_ms=0.0),
    )
    tmpl = PromptTemplate.from_factors([], data_template="{{ text }}")

    with pytest.raises(ValueError, match="at least one Factor"):
        gen.generate([], tmpl)

    param_f = Factor.binary(
        "temp", level_0_content=0.0, level_1_content=0.7, factor_type=FactorType.PARAM
    )
    with pytest.raises(ValueError, match="factor_type=PARAM"):
        gen.generate([param_f], tmpl)

    multi_f = Factor(name="tone", levels=["formal", "casual", "brief"])
    with pytest.raises(ValueError, match="binary"):
        gen.generate([multi_f], tmpl)


def test_clause_role_classification_precedence_and_fallback():
    factors = [
        Factor.binary(
            "specialist_persona",
            level_0_content="",
            level_1_content="You are an expert analyst.",
        ),
        Factor.binary(
            "brief_reasoning",
            level_0_content="",
            level_1_content="Explain briefly before answering.",
            metadata={"clause_role": "global_scaffold"},
        ),
        Factor.binary(
            "null_date_rule",
            level_0_content="",
            level_1_content="If no date is mentioned, return null.",
        ),
        Factor.binary(
            "custom_clause",
            level_0_content="",
            level_1_content="Do X.",
        ),
    ]

    # LLM classifies custom_clause as global_scaffold, omits others -> heuristic fills rest
    def role_llm(prompt, kwargs):
        return json.dumps({"roles": {"D": "global_scaffold"}})

    gen = TestSetGenerator(
        MockLLM(response_generator=role_llm, latency_ms=0.0),
        tagger_client=MockLLM(default_response="{}", latency_ms=0.0),
    )
    fset = gen._validate_factors(factors)
    with pytest.warns(UserWarning, match="deterministic heuristic"):
        roles = gen.classify_factor_roles(
            fset,
            explicit_roles={"null_date_rule": "conditional_rule"},
        )
    assert roles == {
        "A": "global_scaffold",  # heuristic
        "B": "global_scaffold",  # Factor.metadata["clause_role"]
        "C": "conditional_rule",  # explicit override
        "D": "global_scaffold",  # LLM pre-pass
    }


# ---------------------------------------------------------------------------
# 3. Full offline MockLLM generation, oversampling, blind tagging, split & refresh
# ---------------------------------------------------------------------------


def _build_mock_gen_and_tagger(
    *,
    inject_bad_candidates: bool = True,
    disagree_on_first_b: bool = False,
):
    """Build deterministic offline mock generator & blind tagger clients."""
    counter = {"base": 0, "A": 0, "B": 0}
    seen_gen_prompts: List[str] = []
    seen_tagger_prompts: List[str] = []

    def gen_fn(prompt, kwargs):
        p = str(prompt)
        seen_gen_prompts.append(p)
        if "[PROMPTPRISM_TASK:CLASSIFY_ROLES]" in p:
            return json.dumps(
                {"roles": {"A": "global_scaffold", "B": "conditional_rule"}}
            )

        m_n = re.search(r"Generate (\d+) ", p)
        n_req = int(m_n.group(1)) if m_n else 5
        cases = []

        if "[PROMPTPRISM_TASK:GENERATE_BASELINE]" in p:
            if inject_bad_candidates and counter["base"] == 0:
                # Inject bad candidates to verify filtering + oversampling recovery
                cases.append({"inputs": {"wrong": "x"}, "target": "ok"})
                cases.append(
                    {
                        "inputs": {"text": "Bad custom check"},
                        "checks": [{"kind": "custom", "value": "os:system"}],
                        "reference_pass": "ok",
                        "reference_fail": "no",
                    }
                )
            for _ in range(n_req):
                idx = counter["base"]
                counter["base"] += 1
                day = (idx % 28) + 1
                date_str = f"2026-04-{day:02d}"
                cases.append(
                    {
                        "inputs": {
                            "text": f"Baseline record alpha{idx} scheduled for {date_str} in sector {idx * 7}"
                        },
                        "target": date_str,
                        "checks": [{"kind": "exact", "value": date_str}],
                        "reference_pass": date_str,
                        "reference_fail": "unknown",
                    }
                )
            return json.dumps({"cases": cases})

        if "[PROMPTPRISM_TASK:GENERATE_TARGETED_SCAFFOLD]" in p:
            # Global scaffold A: hard dated inputs scored on task correctness
            for _ in range(n_req):
                idx = counter["A"]
                counter["A"] += 1
                day = (idx % 28) + 1
                date_str = f"2026-05-{day:02d}"
                cases.append(
                    {
                        "inputs": {
                            "text": f"Hard scaffold item beta{idx} ambiguous note dated {date_str} ref {idx * 13}"
                        },
                        "target": date_str,
                        "checks": [{"kind": "exact", "value": date_str}],
                        "reference_pass": date_str,
                        "reference_fail": "wrong_date",
                    }
                )
            return json.dumps({"cases": cases})

        if "[PROMPTPRISM_TASK:GENERATE_TARGETED_RULE]" in p:
            # Conditional rule B: undated items requiring "null"
            for _ in range(n_req):
                idx = counter["B"]
                counter["B"] += 1
                tag_word = (
                    "DISAGREE_ITEM" if (disagree_on_first_b and idx == 0) else "UNDATED"
                )
                cases.append(
                    {
                        "inputs": {
                            "text": f"{tag_word} memo gamma{idx} with zero calendar info ref {idx * 17}"
                        },
                        "target": "null",
                        "checks": [{"kind": "exact", "value": "null"}],
                        "reference_pass": "null",
                        "reference_fail": "2026-01-01",
                    }
                )
            return json.dumps({"cases": cases})

        return json.dumps({"cases": []})

    def tagger_fn(prompt, kwargs):
        p = str(prompt)
        seen_tagger_prompts.append(p)
        # Extract JSON array after "Cases:\n"
        raw_json = p.split("Cases:\n", 1)[1].strip()
        items = json.loads(raw_json)
        tags: Dict[str, List[str]] = {}
        for item in items:
            txt = str(item["inputs"].get("text", ""))
            matched: List[str] = []
            if "Baseline" in txt or "Hard scaffold" in txt:
                matched.append("A")
            if "UNDATED" in txt:
                matched.append("B")
            # DISAGREE_ITEM intentionally gets [] so tagger_agrees becomes False!
            tags[item["id"]] = matched
        return json.dumps({"tags": tags})

    gen_client = MockLLM(
        response_generator=gen_fn, latency_ms=0.0, model_id="mock-gen-v1"
    )
    tagger_client = MockLLM(
        response_generator=tagger_fn, latency_ms=0.0, model_id="mock-tagger-v1"
    )
    return gen_client, tagger_client, seen_gen_prompts, seen_tagger_prompts


def test_generator_full_pipeline_blind_tagging_and_e2e_diagnose():
    factors = [
        Factor.binary(
            "specialist_persona",
            level_0_content="",
            level_1_content="You are an expert date extraction specialist.",
        ),
        Factor.binary(
            "null_date_rule",
            level_0_content="",
            level_1_content="If no date is present, return null.",
        ),
    ]
    tmpl = PromptTemplate.from_factors(
        factors, system_prompt="Extract date.", data_template="Input: {{ text }}"
    )

    gen_client, tagger_client, gen_prompts, tagger_prompts = _build_mock_gen_and_tagger(
        inject_bad_candidates=True,
        disagree_on_first_b=True,
    )

    generator = TestSetGenerator(
        gen_client,
        tagger_client=tagger_client,
        n_baseline_discovery=20,
        n_baseline_confirmation=6,
        n_per_factor_discovery=21,
        n_per_factor_confirmation=6,
        batch_size=10,
        seed=42,
    )
    ts = generator.generate(
        factors,
        tmpl,
        task_description="Extract ISO dates from short texts.",
        seed_examples=[{"text": "Order placed 2026-01-15"}],
        freeze=True,
    )

    # 1. Clause-role branching verified in prompts
    assert any(
        "[PROMPTPRISM_TASK:GENERATE_TARGETED_SCAFFOLD]" in p for p in gen_prompts
    )
    assert any("[PROMPTPRISM_TASK:GENERATE_TARGETED_RULE]" in p for p in gen_prompts)
    assert ts.manifest.factor_roles == {
        "A": "global_scaffold",
        "B": "conditional_rule",
    }

    # 2. Tagger received strictly blind payloads (never saw `intended_factor`, `kind`, or `check_descriptions`)
    assert len(tagger_prompts) >= 1
    for tp in tagger_prompts:
        assert "intended_factor" not in tp
        assert '"kind"' not in tp
        assert "check_descriptions" not in tp

    # 3. Manifest provenance, oversampling recovery, and split counts
    assert ts.is_frozen
    ts.verify_integrity()
    assert ts.manifest.generator["model_id"] == "mock-gen-v1"
    assert ts.manifest.generator["tagger_model_id"] == "mock-tagger-v1"
    assert ts.manifest.generator["prompt_hash"] == GENERATOR_PROMPT_HASH
    assert ts.manifest.generator["filter_stats"]["dropped_template_vars"] == 1
    assert ts.manifest.generator["filter_stats"]["dropped_security"] == 1

    assert len(ts.baseline_sample_ids("discovery") or set()) == 20
    assert len(ts.baseline_sample_ids("confirmation") or set()) == 6

    # Tagger disagreed with 1 targeted case for B -> excluded from strict coverage!
    disagreed = [c for c in ts.cases if c.tagger_agrees is False]
    assert len(disagreed) == 1
    assert disagreed[0].intended_factor == "B"
    assert "B" not in disagreed[0].effective_targets_factors(require_tag_agreement=True)
    # Tagger also tagged baseline items as covering global scaffold A (free coverage!)
    disc_cov = ts.coverage("discovery", require_tag_agreement=True)
    assert len(disc_cov["A"]) == 20 + 21  # 20 baseline + 21 targeted scaffold
    assert len(disc_cov["B"]) >= 20

    # 4. End-to-end: run Experiment on the generated TestSet and diagnose!
    def sut_fn(prompt, kwargs):
        p = str(prompt)
        m = re.search(r"2026-\d{2}-\d{2}", p)
        if m:
            return m.group(0)
        return "null" if "If no date is present, return null." in p else "missing"

    sut_client = MockLLM(response_generator=sut_fn, latency_ms=0.0, model_id="mock-sut")
    exp = Experiment(
        factors=factors,
        template=tmpl,
        evaluator=[CheckSuiteMetric()],
        target_metric="check_suite",
    )
    exp.run(ts, client=sut_client, max_workers=2)
    audit = exp.diagnose(
        overlap_policy="warn",
        min_targeted_items=20,
        equivalence_margin=0.15,
        n_sign_flip=100,
    )
    by_f = {f.factor_id: f for f in audit.factors}
    assert by_f["A"].pruning_verdict == "SAFE_TO_PRUNE"
    assert by_f["B"].pruning_verdict == "KEEP_TARGETED"
    assert audit.evidence_tier == "predicted (synthetic tests)"
    assert not any("Generator model" in w for w in audit.warnings)  # distinct models!


def test_refresh_confirmation_preserves_discovery_and_deduplicates():
    factors = [
        Factor.binary("persona", level_0_content="", level_1_content="Expert."),
        Factor.binary("null_rule", level_0_content="", level_1_content="Return null."),
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="Input: {{ text }}")

    gen_client, tagger_client, _, _ = _build_mock_gen_and_tagger(
        inject_bad_candidates=False
    )
    generator = TestSetGenerator(
        gen_client,
        tagger_client=tagger_client,
        n_baseline_discovery=6,
        n_baseline_confirmation=4,
        n_per_factor_discovery=4,
        n_per_factor_confirmation=3,
        seed=10,
    )
    ts1 = generator.generate(factors, tmpl, freeze=True)
    disc_before = sorted(
        [c.model_dump(mode="json") for c in ts1.cases if c.split == "discovery"],
        key=lambda d: d["id"],
    )
    conf_ids_before = {c.id for c in ts1.cases if c.split == "confirmation"}

    ts2 = generator.refresh_confirmation(ts1, factors, tmpl, seed_offset=5, freeze=True)
    disc_after = sorted(
        [c.model_dump(mode="json") for c in ts2.cases if c.split == "discovery"],
        key=lambda d: d["id"],
    )
    conf_ids_after = {c.id for c in ts2.cases if c.split == "confirmation"}
    disc_ids = {d["id"] for d in disc_after}

    assert disc_after == disc_before  # discovery split preserved bit-for-bit
    assert len(conf_ids_after) == 4 + 3 + 3  # 4 baseline + 3*2 targeted
    assert conf_ids_after.isdisjoint(disc_ids)  # zero overlap with discovery
    assert conf_ids_after.isdisjoint(
        conf_ids_before
    )  # genuinely fresh confirmation items
    assert ts2.is_frozen
    assert ts2.manifest.cases_sha256 != ts1.manifest.cases_sha256
    assert "confirmation_refreshed_at" in ts2.manifest.generator


def test_generator_shortfall_warns_and_preserves_confirmation_share():
    factors = [
        Factor.binary("null_rule", level_0_content="", level_1_content="Return null.")
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="{{ text }}")

    # Client emits only 4 unique items per prompt, then repeats (causing dedup exhaustion)
    def stingy_client(prompt, kwargs):
        p = str(prompt)
        if "[PROMPTPRISM_TASK:CLASSIFY_ROLES]" in p:
            return json.dumps({"roles": {"A": "conditional_rule"}})
        if "[PROMPTPRISM_TASK:TAG_COVERAGE]" in p:
            items = json.loads(p.split("Cases:\n", 1)[1].strip())
            return json.dumps({"tags": {it["id"]: ["A"] for it in items}})
        prefix = "base" if "GENERATE_BASELINE" in p else "targ"
        return json.dumps(
            {
                "cases": [
                    {
                        "inputs": {"text": f"{prefix} unique item {i}"},
                        "target": "ok",
                        "checks": [{"kind": "exact", "value": "ok"}],
                        "reference_pass": "ok",
                        "reference_fail": "bad",
                    }
                    for i in range(4)
                ]
            }
        )

    gen = TestSetGenerator(
        MockLLM(response_generator=stingy_client, latency_ms=0.0),
        tagger_client=MockLLM(response_generator=stingy_client, latency_ms=0.0),
        n_baseline_discovery=10,
        n_baseline_confirmation=10,
        n_per_factor_discovery=10,
        n_per_factor_confirmation=10,
        seed=0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ts = gen.generate(factors, tmpl, freeze=True)

    assert any("fell short" in str(w.message) for w in caught)
    assert "shortfalls" in ts.manifest.generator
    # Despite shortfall (4 instead of 20), 50/50 split preserves 2 discovery & 2 confirmation!
    assert len(ts.baseline_sample_ids("discovery") or set()) == 2
    assert len(ts.baseline_sample_ids("confirmation") or set()) == 2
    assert len(ts.coverage("discovery")["A"]) == 4  # 2 baseline + 2 targeted
    assert len(ts.coverage("confirmation")["A"]) == 4


def test_pr3_review_hardening_json_ref_tagger_retry_heuristic_and_refresh_guards():
    from prompt_prism.testgen.generator import _heuristic_clause_role

    # 1. Dict/list reference_pass & reference_fail stay valid JSON for json_schema checks
    pipe = CaseFilterPipeline(required_vars=["text"])
    schema_case = pipe.filter_candidate(
        {
            "inputs": {"text": "Acme paid $50 on 2026-01-01"},
            "target": {"buyer": "Acme", "date": "2026-01-01"},
            "checks": [
                {
                    "kind": "json_schema",
                    "value": {
                        "type": "object",
                        "properties": {
                            "buyer": {"type": "string"},
                            "date": {"type": ["string", "null"]},
                        },
                        "required": ["buyer", "date"],
                    },
                }
            ],
            "reference_pass": {"buyer": "Acme", "date": "2026-01-01"},
            "reference_fail": {"buyer": 123},
        },
        kind="baseline",
    )
    assert schema_case is not None
    assert json.loads(schema_case.reference_pass or "") == {
        "buyer": "Acme",
        "date": "2026-01-01",
    }

    # 2. Heuristic role keeps scaffold names as global_scaffold even when body mentions JSON/format
    verif_factor = Factor.binary(
        "verification_pass",
        level_0_content="",
        level_1_content="Before finalizing, cross-check against source text for correct JSON formatting.",
    )
    few_shot_factor = Factor.binary(
        "few_shot_demos",
        level_0_content="",
        level_1_content='Example 1: {"date": null}',
    )
    assert _heuristic_clause_role(verif_factor) == "global_scaffold"
    assert _heuristic_clause_role(few_shot_factor) == "global_scaffold"

    # 3. Tagger retry recovers transient failure; permanent failure leaves tagger_agrees=None (NOT False!)
    factors = [
        Factor.binary("null_rule", level_0_content="", level_1_content="Return null.")
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="{{ text }}")
    gen_client, _, _, _ = _build_mock_gen_and_tagger(inject_bad_candidates=False)

    # 3a. Flaky tagger fails first attempt, succeeds on retry
    flaky_calls = {"n": 0}

    def flaky_tagger(prompt, kwargs):
        flaky_calls["n"] += 1
        if flaky_calls["n"] == 1:
            return "not valid json"
        items = json.loads(str(prompt).split("Cases:\n", 1)[1].strip())
        return json.dumps({"tags": {it["id"]: ["A"] for it in items}})

    gen_retry = TestSetGenerator(
        gen_client,
        tagger_client=MockLLM(
            response_generator=flaky_tagger, latency_ms=0.0, model_id=None
        ),
        n_baseline_discovery=2,
        n_baseline_confirmation=1,
        n_per_factor_discovery=2,
        n_per_factor_confirmation=1,
        seed=1,
    )
    ts_retry = gen_retry.generate(factors, tmpl, freeze=True)
    assert flaky_calls["n"] >= 2
    assert all(c.tagger_agrees is True for c in ts_retry.cases if c.kind == "targeted")
    # Distinct tagger client with model_id=None must report "unknown", NOT generator's model_id!
    assert ts_retry.manifest.generator["model_id"] == "mock-gen-v1"
    assert ts_retry.manifest.generator["tagger_model_id"] == "unknown"

    # 3b. Permanently failing tagger warns and leaves tagger_agrees=None (does not wipe coverage!)
    gen_fail_tagger = TestSetGenerator(
        gen_client,
        tagger_client=MockLLM(default_response="garbage", latency_ms=0.0),
        n_baseline_discovery=2,
        n_baseline_confirmation=1,
        n_per_factor_discovery=2,
        n_per_factor_confirmation=1,
        seed=2,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ts_untagged = gen_fail_tagger.generate(factors, tmpl, freeze=True)
    assert any("tagger failed or omitted" in str(w.message) for w in caught)
    assert ts_untagged.manifest.generator["tagger_untagged_cases"] == 6
    assert all(c.tagger_agrees is None for c in ts_untagged.cases)
    # Fail closed on tagger_agrees=None when require_tag_agreement=True;
    # callers can still opt into intended_factor via require_tag_agreement=False.
    assert len(ts_untagged.coverage("discovery")["A"]) == 0
    assert len(ts_untagged.coverage("discovery", require_tag_agreement=False)["A"]) == 2

    # 4. refresh_confirmation rejects changed factors/template and deduplicates retired confirmation items
    changed_factors = [
        Factor.binary(
            "null_rule", level_0_content="", level_1_content="CHANGED CLAUSE TEXT."
        )
    ]
    with pytest.raises(ValueError, match="factors_sha256"):
        gen_retry.refresh_confirmation(ts_retry, changed_factors, tmpl)

    changed_tmpl = PromptTemplate.from_factors(factors, data_template="NEW: {{ text }}")
    with pytest.raises(ValueError, match="template_sha256"):
        gen_retry.refresh_confirmation(ts_retry, factors, changed_tmpl)

    # Refresh with a generator that tries to replay the exact retired confirmation items:
    # retired items must be rejected as duplicates!
    retired_conf_inputs = [
        c.inputs["text"] for c in ts_retry.cases if c.split == "confirmation"
    ]

    def replay_then_fresh(prompt, kwargs):
        p = str(prompt)
        if "[PROMPTPRISM_TASK:TAG_COVERAGE]" in p:
            items = json.loads(p.split("Cases:\n", 1)[1].strip())
            return json.dumps({"tags": {it["id"]: ["A"] for it in items}})
        cases_out = [
            {
                "inputs": {"text": txt},
                "target": "ok",
                "checks": [{"kind": "exact", "value": "ok"}],
                "reference_pass": "ok",
                "reference_fail": "bad",
            }
            for txt in retired_conf_inputs
        ]
        # Plus fresh items
        prefix = "freshbase" if "GENERATE_BASELINE" in p else "freshtarg"
        for i in range(4):
            cases_out.append(
                {
                    "inputs": {"text": f"{prefix} completely novel item omega{i}"},
                    "target": "ok",
                    "checks": [{"kind": "exact", "value": "ok"}],
                    "reference_pass": "ok",
                    "reference_fail": "bad",
                }
            )
        return json.dumps({"cases": cases_out})

    gen_refresh = TestSetGenerator(
        MockLLM(response_generator=replay_then_fresh, latency_ms=0.0),
        tagger_client=MockLLM(response_generator=replay_then_fresh, latency_ms=0.0),
        n_baseline_discovery=2,
        n_baseline_confirmation=1,
        n_per_factor_discovery=2,
        n_per_factor_confirmation=1,
        seed=1,
    )
    ts_refreshed = gen_refresh.refresh_confirmation(
        ts_retry, factors, tmpl, freeze=True
    )
    new_conf_texts = {
        c.inputs["text"] for c in ts_refreshed.cases if c.split == "confirmation"
    }
    assert new_conf_texts.isdisjoint(set(retired_conf_inputs))
    assert ts_refreshed.manifest.generator["confirmation_filter_stats"][
        "dropped_duplicate"
    ] >= len(retired_conf_inputs)


# ---------------------------------------------------------------------------
# 4. Phase 6 Task 6.1 & CheckSuite retry hardening regression tests
# ---------------------------------------------------------------------------


def test_embedded_prompts_resolve_all_four_contradictions():
    factors = [
        Factor.binary(
            "persona",
            level_0_content="",
            level_1_content="You are an expert.",
            metadata={"clause_role": "global_scaffold"},
        ),
        Factor.binary(
            "null_rule",
            level_0_content="",
            level_1_content="If no date is present, return null.",
            metadata={"clause_role": "conditional_rule"},
        ),
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="Input: {{ text }}")

    for judge_fallback in (True, False):
        gen_client, tagger_client, gen_prompts, tagger_prompts = (
            _build_mock_gen_and_tagger(inject_bad_candidates=False)
        )
        gen = TestSetGenerator(
            gen_client,
            tagger_client=tagger_client,
            n_baseline_discovery=1,
            n_baseline_confirmation=1,
            n_per_factor_discovery=1,
            n_per_factor_confirmation=1,
            judge_fallback=judge_fallback,
            seed=7,
        )
        gen.generate(factors, tmpl, task_description="Extract dates.", freeze=True)

        base_p = next(
            p for p in gen_prompts if "[PROMPTPRISM_TASK:GENERATE_BASELINE]" in p
        )
        rule_p = next(
            p for p in gen_prompts if "[PROMPTPRISM_TASK:GENERATE_TARGETED_RULE]" in p
        )
        scaf_p = next(
            p
            for p in gen_prompts
            if "[PROMPTPRISM_TASK:GENERATE_TARGETED_SCAFFOLD]" in p
        )
        tag_p = tagger_prompts[0]

        for p in (base_p, rule_p, scaf_p):
            # (a) json_schema requires JSON Schema object {...}, not string
            assert "JSON Schema object" in p
            assert "NEVER a JSON-encoded string" in p
            # (c) dynamic allowed kinds matches judge_fallback without contradiction
            assert "ONLY these 5 kinds" not in p
            if judge_fallback:
                assert (
                    '"exact", "regex", "contains", "not_contains", "json_schema", "llm_judge"'
                    in p
                )
                assert "|llm_judge" in p
            else:
                assert (
                    '"exact", "regex", "contains", "not_contains", "json_schema"' in p
                )
                assert "|llm_judge" not in p
                assert 'Do NOT use "llm_judge"' in p
            # Case-insensitive matching & reserved keys guidance present
            assert "case-insensitive" in p.lower()
            assert "reserved keys" in p.lower()

        # (b) Targeted rule template excludes near-misses that don't change the output
        assert "Do NOT include near-misses" in rule_p
        assert "near-misses that look relevant" not in rule_p

        # (d) Tagger prompt requires emitting EVERY case_id (with []) and focuses on trigger applicability
        assert "EVERY input `case_id`" in tag_p
        assert "[]" in tag_p
        assert "clause-trigger applicability" in tag_p
        assert "or task accuracy" not in tag_p


def test_reserved_template_vars_precheck_fails_before_llm_calls():
    calls = {"n": 0}

    def spy_llm(prompt):
        calls["n"] += 1
        return "{}"

    factors = [
        Factor.binary("null_rule", level_0_content="", level_1_content="Return null.")
    ]
    bad_tmpl = PromptTemplate.from_factors(
        factors, data_template="Review: {{ review }}\nSource: {{ source }}"
    )
    gen = TestSetGenerator(
        spy_llm,
        tagger_client=spy_llm,
        n_baseline_discovery=2,
        n_baseline_confirmation=1,
        n_per_factor_discovery=2,
        n_per_factor_confirmation=1,
    )
    with pytest.raises(ValueError, match="RESERVED_TEST_CASE_KEYS"):
        gen.generate(factors, bad_tmpl)
    assert calls["n"] == 0

    # Also verified upfront in refresh_confirmation before any LLM calls
    from prompt_prism import TestSet

    existing = TestSet.create([], factors=factors, template=bad_tmpl, freeze=True)
    with pytest.raises(ValueError, match="RESERVED_TEST_CASE_KEYS"):
        gen.refresh_confirmation(existing, factors, bad_tmpl)
    assert calls["n"] == 0


def test_extract_json_payload_scans_all_fences_and_uses_raw_decode():
    multi_fence = (
        "Here is a sample note:\n"
        "```text\n"
        "not json at all\n"
        "```\n"
        "And here is the actual payload:\n"
        "```json\n"
        '{"cases": [{"inputs": {"text": "ok"}}]}\n'
        "```\n"
    )
    assert _extract_json_payload(multi_fence) == {"cases": [{"inputs": {"text": "ok"}}]}

    # Broken brace in leading prose skipped cleanly by JSONDecoder.raw_decode
    prose_with_noise = 'Ignore {not valid json} -> {"cases": [{"a": 1}]} done.'
    assert _extract_json_payload(prose_with_noise) == {"cases": [{"a": 1}]}

    # Embedded triple-backticks inside a fenced JSON payload
    fenced_embedded = (
        "Result:\n```json\n"
        + json.dumps({"cases": [{"reference_fail": '```json\n{"ok": true}\n```'}]})
        + "\n```\n"
    )
    assert _extract_json_payload(fenced_embedded) == {
        "cases": [{"reference_fail": '```json\n{"ok": true}\n```'}]
    }


def test_generator_retry_budget_accounting_warnings_and_check_descriptions():
    from prompt_prism.core.llm import LLMClient, LLMResponse

    # 1. Self-tagging warning when tagger_client=None
    with warnings.catch_warnings(record=True) as init_warn:
        warnings.simplefilter("always")
        TestSetGenerator(MockLLM(default_response="{}", latency_ms=0.0))
    assert any("tagger_client" in str(w.message) for w in init_warn)

    # 2. _validate_factors aligns error message with predicate (TEMPLATE passes, PARAM fails)
    tmpl_factor = Factor.binary(
        "tmpl_clause",
        level_0_content="",
        level_1_content="Be brief.",
        factor_type=FactorType.TEMPLATE,
    )
    fset_ok = TestSetGenerator._validate_factors([tmpl_factor])
    assert len(fset_ok) == 1

    # 3. Heuristic fallback in classify_factor_roles emits actionable UserWarning
    factors = [
        Factor.binary(
            "null_rule", level_0_content="", level_1_content="Return null if missing."
        )
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="{{ text }}")
    gen_heur = TestSetGenerator(
        MockLLM(default_response="not valid json", latency_ms=0.0),
        tagger_client=MockLLM(default_response="{}", latency_ms=0.0),
        retry_base_delay=0.0,
    )
    with warnings.catch_warnings(record=True) as role_warn:
        warnings.simplefilter("always")
        roles = gen_heur.classify_factor_roles(gen_heur._validate_factors(factors))
    assert roles == {"A": "conditional_rule"}
    assert any("deterministic heuristic" in str(w.message) for w in role_warn)

    # 4. Transport errors retry via call_with_retry AND do not burn oversample budget
    class _TransientThenOkClient(LLMClient):
        model_id = "flaky-gen"

        def __init__(self) -> None:
            self.calls = 0
            self.gen_idx = 0

        def generate(self, prompt, **kwargs):
            self.calls += 1
            p = str(prompt)
            if "[PROMPTPRISM_TASK:CLASSIFY_ROLES]" in p:
                if self.calls == 1:
                    err = RuntimeError("HTTP 429 rate limited")
                    err.status_code = 429  # type: ignore[attr-defined]
                    raise err
                return LLMResponse(
                    content=json.dumps({"roles": {"A": "conditional_rule"}})
                )
            if self.calls == 3:
                return LLMResponse(
                    content="",
                    error="HTTP 503 temporary",
                    metadata={"status_code": 503},
                )
            m_n = re.search(r"Generate (\d+) ", p)
            n = int(m_n.group(1)) if m_n else 2
            out = []
            for _ in range(n):
                self.gen_idx += 1
                out.append(
                    {
                        "inputs": {
                            "text": f"Unique transient item number {self.gen_idx}"
                        },
                        "target": "ok",
                        "checks": [
                            {
                                "kind": "exact",
                                "value": "ok",
                                "description": "SECRET_CHECK_HINT",
                            }
                        ],
                        "reference_pass": "ok",
                        "reference_fail": "bad",
                    }
                )
            return LLMResponse(content=json.dumps({"cases": out}))

    seen_tag_prompts: List[str] = []

    def spy_tagger(prompt, kwargs):
        p = str(prompt)
        seen_tag_prompts.append(p)
        items = json.loads(p.split("Cases:\n", 1)[1].strip())
        return json.dumps({"tags": {it["id"]: ["A"] for it in items}})

    flaky_client = _TransientThenOkClient()
    tag_client = MockLLM(
        response_generator=spy_tagger, latency_ms=0.0, model_id="tag-v1"
    )
    gen = TestSetGenerator(
        flaky_client,
        tagger_client=tag_client,
        n_baseline_discovery=2,
        n_baseline_confirmation=0,
        n_per_factor_discovery=2,
        n_per_factor_confirmation=0,
        max_oversample_factor=1.0,  # strict budget: transport failure MUST NOT burn budget!
        max_retries=2,
        retry_base_delay=0.0,
        seed=0,
    )
    ts = gen.generate(factors, tmpl, freeze=True)
    assert len(ts.cases) == 4
    assert flaky_client.calls >= 5  # retried 429 on classify + 503 on generate
    # Default blind tagging omits check_descriptions
    assert all("SECRET_CHECK_HINT" not in tp for tp in seen_tag_prompts)
    assert all("check_descriptions" not in tp for tp in seen_tag_prompts)

    # Opt-in include_check_descriptions=True includes them
    seen_tag_prompts.clear()
    gen.tag_cases(
        ts.cases, gen._validate_factors(factors), include_check_descriptions=True
    )
    assert any("SECRET_CHECK_HINT" in tp for tp in seen_tag_prompts)

    # 5. Permanent 401 exception fast-fails in 1 call (no retries)
    perm_calls = {"n": 0}

    class _Permanent401Client(LLMClient):
        def generate(self, prompt, **kwargs):
            perm_calls["n"] += 1
            err = RuntimeError("Unauthorized")
            err.status_code = 401  # type: ignore[attr-defined]
            raise err

    gen_401 = TestSetGenerator(
        _Permanent401Client(),
        tagger_client=tag_client,
        n_baseline_discovery=1,
        n_baseline_confirmation=0,
        n_per_factor_discovery=0,
        n_per_factor_confirmation=0,
        max_retries=3,
        retry_base_delay=0.0,
    )
    with pytest.raises(RuntimeError, match="Unauthorized"):
        gen_401.generate(
            factors,
            tmpl,
            factor_roles={"A": "conditional_rule"},
            freeze=True,
        )
    assert perm_calls["n"] == 1

    # 6. Shortfall warning surfaces dominant drop reasons from filter_pipeline.stats
    def dup_only_client(prompt, kwargs):
        return json.dumps(
            {
                "cases": [
                    {
                        "inputs": {"text": "always the exact same text"},
                        "target": "ok",
                        "checks": [{"kind": "exact", "value": "ok"}],
                        "reference_pass": "ok",
                        "reference_fail": "bad",
                    }
                    for _ in range(3)
                ]
            }
        )

    gen_short = TestSetGenerator(
        MockLLM(response_generator=dup_only_client, latency_ms=0.0),
        tagger_client=tag_client,
        n_baseline_discovery=5,
        n_baseline_confirmation=0,
        n_per_factor_discovery=0,
        n_per_factor_confirmation=0,
        retry_base_delay=0.0,
    )
    with warnings.catch_warnings(record=True) as short_warn:
        warnings.simplefilter("always")
        gen_short.generate(
            factors, tmpl, factor_roles={"A": "conditional_rule"}, freeze=True
        )
    short_msgs = [str(w.message) for w in short_warn if "fell short" in str(w.message)]
    assert len(short_msgs) == 1
    assert "dropped_duplicate=" in short_msgs[0]
    assert "top reasons:" in short_msgs[0]


def test_stratified_split_on_intended_factor_and_tagger_agrees():
    from prompt_prism import TestSet

    factors = [
        Factor.binary("null_rule", level_0_content="", level_1_content="Return null.")
    ]
    cases: List[TestCase] = []
    # 6 agreed, 4 disagreed, 2 untagged (total 12 targeted cases for A)
    for i in range(6):
        cases.append(
            TestCase(
                inputs={"text": f"agreed case {i}"},
                target="null",
                checks=[CheckSpec(kind="exact", value="null")],
                kind="targeted",
                intended_factor="A",
                tagger_factors=["A"],
                tagger_agrees=True,
            )
        )
    for i in range(4):
        cases.append(
            TestCase(
                inputs={"text": f"disagreed case {i}"},
                target="null",
                checks=[CheckSpec(kind="exact", value="null")],
                kind="targeted",
                intended_factor="A",
                tagger_factors=[],
                tagger_agrees=False,
            )
        )
    for i in range(2):
        cases.append(
            TestCase(
                inputs={"text": f"untagged case {i}"},
                target="null",
                checks=[CheckSpec(kind="exact", value="null")],
                kind="targeted",
                intended_factor="A",
                tagger_factors=[],
                tagger_agrees=None,
            )
        )

    # 1. TestSet.split_cases() 50/50 split balances every tagger_agrees stratum
    ts = TestSet.create(cases, factors=factors, freeze=False)
    ts.split_cases(discovery_ratio=0.5, seed=7)
    for split_name in ("discovery", "confirmation"):
        sub = [c for c in ts.cases if c.split == split_name]
        assert len(sub) == 6
        assert sum(1 for c in sub if c.tagger_agrees is True) == 3
        assert sum(1 for c in sub if c.tagger_agrees is False) == 2
        assert sum(1 for c in sub if c.tagger_agrees is None) == 1

    # 2. TestSetGenerator._split_generated_cases() with explicit (n_disc=6, n_conf=6)
    ts2 = TestSet.create(
        [c.model_copy(update={"split": None}) for c in cases],
        factors=factors,
        freeze=False,
    )
    gen = TestSetGenerator(
        MockLLM(default_response="{}", latency_ms=0.0),
        tagger_client=MockLLM(default_response="{}", latency_ms=0.0),
    )
    gen._split_generated_cases(
        ts2,
        n_baseline_disc=0,
        n_baseline_conf=0,
        n_factor_disc=6,
        n_factor_conf=6,
        seed=11,
    )
    for split_name in ("discovery", "confirmation"):
        sub = [c for c in ts2.cases if c.split == split_name]
        assert len(sub) == 6
        assert sum(1 for c in sub if c.tagger_agrees is True) == 3
        assert sum(1 for c in sub if c.tagger_agrees is False) == 2
        assert sum(1 for c in sub if c.tagger_agrees is None) == 1


def test_refresh_confirmation_preserves_split_none_and_updates_manifest():
    from prompt_prism import TestSet

    factors = [
        Factor.binary("null_rule", level_0_content="", level_1_content="Return null.")
    ]
    tmpl = PromptTemplate.from_factors(factors, data_template="Input: {{ text }}")

    c_disc = TestCase(
        inputs={"text": "existing discovery item"},
        target="ok",
        checks=[CheckSpec(kind="exact", value="ok")],
        kind="baseline",
        split="discovery",
    )
    c_unassigned = TestCase(
        inputs={"text": "existing unassigned item"},
        target="ok",
        checks=[CheckSpec(kind="exact", value="ok")],
        kind="baseline",
        split=None,
    )
    c_old_conf = TestCase(
        inputs={"text": "old confirmation item"},
        target="ok",
        checks=[CheckSpec(kind="exact", value="ok")],
        kind="baseline",
        split="confirmation",
    )
    existing = TestSet.create(
        [c_disc, c_unassigned, c_old_conf],
        factors=factors,
        template=tmpl,
        factor_roles={"A": "conditional_rule"},
        generator={
            "model_id": "old-gen-model",
            "tagger_model_id": "old-tagger-model",
            "prompt_hash": "stale_hash",
        },
        freeze=True,
    )

    gen_client, tagger_client, _, _ = _build_mock_gen_and_tagger(
        inject_bad_candidates=False
    )
    gen_client.model_id = "new-gen-v2"
    tagger_client.model_id = "new-tagger-v2"

    gen = TestSetGenerator(
        gen_client,
        tagger_client=tagger_client,
        n_baseline_discovery=1,
        n_baseline_confirmation=2,
        n_per_factor_discovery=1,
        n_per_factor_confirmation=1,
        seed=5,
    )
    refreshed = gen.refresh_confirmation(existing, factors, tmpl, freeze=True)

    ids_by_split = {
        "discovery": {c.id for c in refreshed.cases if c.split == "discovery"},
        "unassigned": {c.id for c in refreshed.cases if c.split is None},
        "confirmation": {c.id for c in refreshed.cases if c.split == "confirmation"},
    }
    assert ids_by_split["discovery"] == {c_disc.id}
    assert ids_by_split["unassigned"] == {c_unassigned.id}
    assert c_old_conf.id not in ids_by_split["confirmation"]
    assert len(ids_by_split["confirmation"]) == 3  # 2 baseline + 1 targeted
    assert refreshed.manifest.generator["model_id"] == "new-gen-v2"
    assert refreshed.manifest.generator["tagger_model_id"] == "new-tagger-v2"
    assert refreshed.manifest.generator["prompt_hash"] == GENERATOR_PROMPT_HASH


def test_check_suite_llm_judge_retries_transient_errors_and_fast_fails_4xx(monkeypatch):
    import sys
    import types

    from prompt_prism.core.llm import LLMClient, LLMResponse

    # 1. Judge client raising transient 429 / returning 503 retries and recovers
    class _FlakyJudgeClient(LLMClient):
        model_id = "flaky-judge"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt, **kwargs):
            self.calls += 1
            if self.calls == 1:
                exc = RuntimeError("Rate limit exceeded")
                exc.status_code = 429  # type: ignore[attr-defined]
                exc.retry_after = 0.0  # type: ignore[attr-defined]
                raise exc
            if self.calls == 2:
                return LLMResponse(
                    content="", error="HTTP 503", metadata={"status_code": 503}
                )
            return LLMResponse(content='{"score": 0.92, "reason": "Recovered cleanly"}')

    flaky_judge = _FlakyJudgeClient()
    metric = CheckSuiteMetric(judge_client=flaky_judge)
    ctx = {
        "q": "hello",
        "checks": [{"kind": "llm_judge", "value": "Output is helpful."}],
    }
    score = metric.compute("Helpful answer", input_data=ctx)
    assert score == pytest.approx(0.92)
    assert metric.pop_reason() == "Recovered cleanly"
    assert flaky_judge.calls == 3

    # 2. Permanent 401 fast-fails in 1 call (no retry storm)
    class _UnauthorizedJudgeClient(LLMClient):
        model_id = "unauth-judge"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt, **kwargs):
            self.calls += 1
            return LLMResponse(
                content="", error="HTTP 401 Unauthorized", metadata={"status_code": 401}
            )

    unauth_judge = _UnauthorizedJudgeClient()
    metric_401 = CheckSuiteMetric(judge_client=unauth_judge, raise_on_error=True)
    with pytest.raises(RuntimeError, match="401"):
        metric_401.compute("answer", input_data=ctx)
    assert unauth_judge.calls == 1

    # 3. DeepEval judge path retries transient 503 via call_with_retry
    import prompt_prism.evaluation.check_suite as cs_mod

    de_calls = {"n": 0}

    class _FlakyDeepEvalMetric:
        def compute(self, prediction, target=None, input_data=None):
            de_calls["n"] += 1
            if de_calls["n"] == 1:
                exc = RuntimeError("HTTP 503 backend overloaded")
                exc.status_code = 503  # type: ignore[attr-defined]
                exc.retry_after = 0.0  # type: ignore[attr-defined]
                raise exc
            return 0.88

        def pop_reason(self):
            return "DeepEval recovered"

    fake_deepeval = types.ModuleType("deepeval")
    fake_tc = types.ModuleType("deepeval.test_case")
    fake_tc.SingleTurnParams = types.SimpleNamespace(  # type: ignore[attr-defined]
        INPUT="INPUT", ACTUAL_OUTPUT="ACTUAL_OUTPUT", EXPECTED_OUTPUT="EXPECTED_OUTPUT"
    )
    fake_deepeval.test_case = fake_tc  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "deepeval", fake_deepeval)
    monkeypatch.setitem(sys.modules, "deepeval.test_case", fake_tc)
    monkeypatch.setattr(
        cs_mod, "deepeval_metric", lambda *a, **kw: _FlakyDeepEvalMetric()
    )

    de_metric = CheckSuiteMetric(judge_model="gpt-4o-mini")
    assert de_metric.compute("answer", input_data=ctx) == pytest.approx(0.88)
    assert de_calls["n"] == 2
