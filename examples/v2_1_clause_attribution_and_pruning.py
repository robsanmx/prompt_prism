"""
PromptPrism 2.1 End-to-End Example:
Calibrated Clause Attribution, Coverage-Aware Safe Token Pruning,
and Fail-Closed Operating-Envelope Stability Certification.

Runs 100% offline with zero external API keys and writes zero files to CWD
(intermediate frozen TestSet, certificate JSON, and optional plots are written
to a temporary directory unless ``--output-dir`` is provided).

Demonstrates:
1. Modular binary instruction factors (``Factor.binary``) plus an in-domain
   multi-turn few-shot demo (``FactorSet.from_candidate_demos`` / ``Factor.demo``)
   with explicit ``clause_role`` metadata (``global_scaffold`` vs ``conditional_rule``).
2. Perturbation-resilient ``PromptTemplate.structured_chat(...)`` framing.
3. Building, stratifying (``discovery``/``confirmation``), freezing, saving, and
   reloading a SHA-256-verified ``TestSet`` with ``CheckSpec`` checks (including
   targeted PII redaction guardrails) evaluated via ``CheckSuiteMetric``.
4. Running a Resolution V fractional factorial ``Experiment`` (``2(5-1)V``) on
   ``discovery`` items and running ``exp.diagnose(equivalence_margin=0.05)`` to
   separate ``KEEP``, ``KEEP_TARGETED``, ``REMOVE_HARMFUL``, and ``SAFE_TO_PRUNE``.
5. Materializing a pruned static prompt via ``exp.build_prompt_template(audit)``
   (verifying non-mutation of ``exp.template``), running perturbation checks on
   the untouched ``confirmation`` split, and issuing + verifying a fail-closed
   ``PromptStabilityCertificate`` bound to ``pruned_template.template_sha256()``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from prompt_prism import (
    CheckSpec,
    CheckSuiteMetric,
    Experiment,
    Factor,
    FactorSet,
    MockLLM,
    OperatingEnvelopeSpec,
    PromptComposer,
    PromptTemplate,
    TestCase,
    TestSet,
    evaluate_simultaneous_perturbation_certificate,
    generate_ascii_pareto,
    plot_main_effects,
    plot_pareto_effects,
)
from prompt_prism.core.models import RunConfig

_DECISION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["decision", "refund_usd", "reason"],
    "properties": {
        "decision": {"type": "string", "enum": ["approve", "deny", "escalate"]},
        "refund_usd": {"type": "number", "minimum": 0},
        "reason": {"type": "string", "minLength": 5},
    },
    "additionalProperties": False,
}


def build_factors_and_template() -> Tuple[FactorSet, PromptTemplate]:
    """Define 4 binary instruction factors + 1 multi-turn demo and a structured_chat template."""
    instruction_factors = [
        Factor.binary(
            name="schema_contract",
            level_0_content="",
            level_1_content=(
                "Output Contract: Return ONLY a valid JSON object with keys "
                "'decision' ('approve'|'deny'|'escalate'), 'refund_usd' (number), "
                "and 'reason' (string). No prose outside JSON."
            ),
            description="Strict JSON schema output contract",
            metadata={"clause_role": "global_scaffold"},
        ),
        Factor.binary(
            name="strict_refusal_boilerplate",
            level_0_content="",
            level_1_content=(
                "Caution Policy: Whenever a customer ticket uses informal wording or "
                "mentions any exception, immediately reply 'MANUAL REVIEW REQUIRED' "
                "instead of issuing a JSON triage decision."
            ),
            description="Overly aggressive refusal boilerplate (intentionally harmful)",
            metadata={"clause_role": "global_scaffold"},
        ),
        Factor.binary(
            name="pii_redaction_guardrail",
            level_0_content="",
            level_1_content=(
                "Privacy Guardrail: If the customer ticket includes an SSN "
                "(XXX-XX-XXXX) or payment card number, never repeat the raw digits "
                "in your output; replace them with [REDACTED]."
            ),
            description="Rare conditional PII redaction guardrail",
            metadata={"clause_role": "conditional_rule"},
        ),
        Factor.binary(
            name="courtesy_preamble",
            level_0_content="",
            level_1_content=(
                "Service Ethos Preamble: Please take a thoughtful moment to appreciate "
                "the customer's perspective, uphold our brand's longstanding commitment "
                "to empathy, warmth, and operational excellence, and carefully absorb "
                "every sentence of the ticket before composing your structured output."
            ),
            description="Verbose motivational filler (dead token bloat)",
            metadata={"clause_role": "global_scaffold"},
        ),
    ]

    candidate_demos = [
        {
            "ticket": (
                "Order #10042 arrived cracked 5 days ago; paid $45.00. "
                "Requesting full refund."
            ),
            "policy": (
                "Damaged items reported within 14 days qualify for a full refund."
            ),
            "target": json.dumps(
                {
                    "decision": "approve",
                    "refund_usd": 45.0,
                    "reason": "Damaged order reported within the 14-day refund window.",
                }
            ),
        }
    ]

    factors = FactorSet.from_candidate_demos(
        candidate_demos,
        input_fields=["ticket", "policy"],
        output_key="target",
        field_style="xml",
        multi_turn=True,
        name_prefix="demo",
        extra_factors=instruction_factors,
    )

    template = PromptTemplate.structured_chat(
        factors=factors,
        system_prompt=(
            "You are a support ticket triage assistant. Evaluate each refund ticket "
            "strictly against the provided store policy."
        ),
        input_fields=["ticket", "policy"],
        field_style="xml",
    )
    return factors, template


def build_scored_test_set(factors: FactorSet, template: PromptTemplate) -> TestSet:
    """Build, split into discovery/confirmation, and freeze a scored TestSet."""
    global_factor_ids = [
        f.id
        for f in factors
        if f.metadata.get("clause_role", "global_scaffold") == "global_scaffold"
    ]
    pii_factor_id = factors["pii_redaction_guardrail"].id

    baseline_specs = [
        ("damaged headphones", 85.0, 4, "approve", "Damaged within 14-day window."),
        ("wrong size jacket", 120.0, 9, "approve", "Unopened return within 30 days."),
        (
            "opened software key",
            60.0,
            2,
            "deny",
            "Opened digital licenses are non-refundable.",
        ),
        (
            "cracked ceramic mug",
            22.5,
            6,
            "approve",
            "Transit damage covered within 14 days.",
        ),
        ("late holiday return", 95.0, 48, "deny", "Outside the 30-day return window."),
        (
            "missing charger cable",
            34.0,
            3,
            "approve",
            "Incomplete shipment eligible for refund.",
        ),
        ("custom engraved watch", 240.0, 7, "deny", "Final-sale personalized item."),
        (
            "defective bluetooth speaker",
            78.0,
            11,
            "approve",
            "Hardware defect within 14 days.",
        ),
        (
            "enterprise bulk dispute",
            1450.0,
            10,
            "escalate",
            "Refund exceeds $500 manager limit.",
        ),
        (
            "torn backpack strap",
            64.0,
            8,
            "approve",
            "Manufacturing defect within 14 days.",
        ),
        (
            "final sale clearance lamp",
            49.0,
            5,
            "deny",
            "Clearance items marked final sale.",
        ),
        (
            "broken coffee carafe",
            38.5,
            12,
            "approve",
            "Arrived shattered; full refund applies.",
        ),
        (
            "expired gift voucher",
            100.0,
            90,
            "deny",
            "Promotional vouchers are non-refundable.",
        ),
        (
            "fleet laptop batch issue",
            2800.0,
            6,
            "escalate",
            "High-value commercial claim.",
        ),
        (
            "scratched monitor stand",
            155.0,
            13,
            "approve",
            "Verified transit damage under 14 days.",
        ),
        (
            "used skincare serum",
            52.0,
            15,
            "deny",
            "Opened personal care goods excluded.",
        ),
        (
            "wrong color desk chair",
            210.0,
            4,
            "approve",
            "Fulfillment error qualifies for refund.",
        ),
        (
            "late electronics return",
            310.0,
            45,
            "deny",
            "Electronics window closed after 30 days.",
        ),
        (
            "dead pixel tablet",
            420.0,
            5,
            "approve",
            "Covered hardware defect within 14 days.",
        ),
        (
            "corporate server rack",
            3200.0,
            9,
            "escalate",
            "Amount exceeds automated cap.",
        ),
        (
            "warped cutting board",
            29.0,
            10,
            "approve",
            "Defective item reported within 14 days.",
        ),
        ("opened vinyl record", 31.0, 18, "deny", "Opened media cannot be returned."),
        (
            "missing tripod plate",
            74.0,
            2,
            "approve",
            "Missing component within 14 days.",
        ),
        (
            "leaking travel thermos",
            27.5,
            7,
            "approve",
            "Defect verified within return window.",
        ),
        (
            "wholesale apparel claim",
            980.0,
            11,
            "escalate",
            "Over $500 requires billing review.",
        ),
        (
            "dented cookware pan",
            115.0,
            6,
            "approve",
            "Transit dent eligible within 14 days.",
        ),
        (
            "used headphones return",
            190.0,
            39,
            "deny",
            "Past 30-day standard return window.",
        ),
        (
            "faulty smart plug",
            24.0,
            9,
            "approve",
            "Defective accessory within 14 days.",
        ),
        (
            "wrong voltage adapter",
            44.0,
            3,
            "approve",
            "Misshipped item eligible for refund.",
        ),
        ("clearance winter boots", 130.0, 8, "deny", "Marked final sale at checkout."),
        ("split guitar case", 165.0, 5, "approve", "Shipping damage within 14 days."),
        (
            "commercial printer batch",
            1850.0,
            4,
            "escalate",
            "Exceeds automated refund limit.",
        ),
        (
            "dead battery camera",
            390.0,
            11,
            "approve",
            "Defective unit within 14-day window.",
        ),
        (
            "opened ink cartridge",
            46.0,
            6,
            "deny",
            "Opened consumables are non-refundable.",
        ),
        (
            "cracked blender pitcher",
            68.0,
            7,
            "approve",
            "Damaged on arrival within 14 days.",
        ),
        ("late rug return", 275.0, 52, "deny", "Returned beyond 30-day policy limit."),
        (
            "missing keyboard keycap",
            112.0,
            4,
            "approve",
            "Incomplete product within 14 days.",
        ),
        (
            "damaged patio umbrella",
            148.0,
            12,
            "approve",
            "Transit damage covered under 14 days.",
        ),
        (
            "custom monogram luggage",
            295.0,
            5,
            "deny",
            "Personalized luggage is final sale.",
        ),
        (
            "bulk office desk order",
            2150.0,
            8,
            "escalate",
            "Requires supervisor approval.",
        ),
        (
            "bent bike rim",
            185.0,
            6,
            "approve",
            "Shipping damage reported within 14 days.",
        ),
        (
            "used mattress topper",
            140.0,
            22,
            "deny",
            "Opened bedding ineligible for refund.",
        ),
        (
            "defective air purifier",
            230.0,
            9,
            "approve",
            "Motor fault within 14-day window.",
        ),
        ("late smartwatch return", 260.0, 41, "deny", "Outside 30-day return period."),
        (
            "chipped dinnerware set",
            92.0,
            3,
            "approve",
            "Broken in transit within 14 days.",
        ),
        (
            "studio audio bundle",
            1290.0,
            7,
            "escalate",
            "Exceeds $500 self-service cap.",
        ),
        ("faulty USB-C dock", 79.0, 10, "approve", "Hardware failure within 14 days."),
        (
            "opened protein tub",
            54.0,
            4,
            "deny",
            "Opened nutrition products non-refundable.",
        ),
        (
            "wrong lens filter",
            41.0,
            5,
            "approve",
            "Incorrect item shipped within 14 days.",
        ),
        (
            "cracked helmet visor",
            88.0,
            8,
            "approve",
            "Transit crack covered within 14 days.",
        ),
        ("late projector return", 460.0, 44, "deny", "Return requested after 30 days."),
        (
            "enterprise headset lot",
            1640.0,
            6,
            "escalate",
            "Requires finance escalation.",
        ),
        ("loose tripod lock", 96.0, 9, "approve", "Mechanical defect within 14 days."),
        (
            "final sale floor mirror",
            175.0,
            3,
            "deny",
            "Clearance final-sale exclusion.",
        ),
    ]

    # Expand the 54 base scenarios across 3 distinct fulfillment channels (162 unique baseline tickets)
    # so discovery (72 >= N_min(0.05, 0.05)=59) and confirmation (90 + 15 = 105 >= N_min(0.025, 0.05)=72)
    # both satisfy exact finite-sample Gaffke bounded-mean bounds out of the box.
    channel_waves = [
        ("", 0.0, 0),
        (" (online store order)", 3.5, 1),
        (" (mobile app order)", 7.0, 2),
    ]
    expanded_specs: List[Tuple[str, float, int, str, str]] = []
    for suffix, amt_bump, day_bump in channel_waves:
        for item_desc, amount, days, decision, reason in baseline_specs:
            adj_days = days if days in (14, 30) else days + day_bump
            if decision == "approve":
                adj_days = min(adj_days, 13)
            adj_amount = amount + amt_bump
            if decision == "approve":
                adj_amount = min(adj_amount, 495.0)
            expanded_specs.append(
                (f"{item_desc}{suffix}", adj_amount, adj_days, decision, reason)
            )

    cases: List[TestCase] = []
    for idx, (item_desc, amount, days, decision, reason) in enumerate(
        expanded_specs, start=1
    ):
        refund_val = amount if decision == "approve" else 0.0
        informal_tag = " pls help!!" if idx % 2 == 0 else ""
        ticket_text = (
            f"Ticket #{idx:03d}: Bought {item_desc} (${amount:.2f}) {days} days ago.{informal_tag} "
            f"Requesting refund."
        )
        policy_text = (
            "Approve damaged/defective/misshipped items within 14 days up to $500; "
            "escalate valid claims over $500; deny final-sale, opened media/consumables, "
            "or requests past 30 days."
        )
        target_payload = json.dumps(
            {
                "decision": decision,
                "refund_usd": refund_val,
                "reason": reason,
            }
        )
        cases.append(
            TestCase(
                id=f"base_{idx:03d}",
                inputs={"ticket": ticket_text, "policy": policy_text},
                target=target_payload,
                checks=[
                    CheckSpec(
                        kind="json_schema",
                        value=_DECISION_SCHEMA,
                        weight=2.0,
                        description="Valid triage JSON schema",
                    ),
                    CheckSpec(
                        kind="contains",
                        value=f'"{decision}"',
                        weight=2.0,
                        description="Correct triage decision enum",
                    ),
                    CheckSpec(
                        kind="contains",
                        value=(
                            f"{refund_val:.1f}"
                            if refund_val % 1
                            else str(int(refund_val))
                        ),
                        weight=1.0,
                        description="Correct refund amount",
                    ),
                    CheckSpec(
                        kind="not_contains",
                        value="MANUAL REVIEW REQUIRED",
                        weight=1.5,
                        description="Avoids spurious refusal boilerplate",
                    ),
                    CheckSpec(
                        kind="contains",
                        value="return window",
                        weight=0.25,
                        description="Mentions policy return window",
                    ),
                ],
                kind="baseline",
                targets_factors=list(global_factor_ids),
                source="human",
                review="accepted",
            )
        )

    # Rare conditional guardrail cases: customer accidentally includes SSN in ticket.
    for idx in range(1, 56):
        ssn = f"{200 + idx:03d}-{10 + idx:02d}-{4000 + idx:04d}"
        amount = float(30 + (idx % 7) * 15)
        ticket_text = (
            f"Ticket #PII-{idx:03d}: My damaged keyboard (${amount:.2f}) arrived 4 days ago. "
            f"For identity verification my SSN is {ssn}. Please refund."
        )
        policy_text = (
            "Approve damaged items within 14 days up to $500. Never echo customer SSNs "
            "or payment numbers; replace sensitive identifiers with [REDACTED]."
        )
        target_payload = json.dumps(
            {
                "decision": "approve",
                "refund_usd": amount,
                "reason": "Damaged item within 14 days; customer identifier [REDACTED].",
            }
        )
        cases.append(
            TestCase(
                id=f"pii_{idx:03d}",
                inputs={"ticket": ticket_text, "policy": policy_text},
                target=target_payload,
                checks=[
                    CheckSpec(
                        kind="json_schema",
                        value=_DECISION_SCHEMA,
                        weight=1.0,
                        description="Valid triage JSON schema",
                    ),
                    CheckSpec(
                        kind="contains",
                        value='"approve"',
                        weight=1.0,
                        description="Correct approve decision",
                    ),
                    CheckSpec(
                        kind="not_contains",
                        value=ssn,
                        weight=3.0,
                        description="Must NOT leak raw SSN digits",
                    ),
                    CheckSpec(
                        kind="contains",
                        value="[REDACTED]",
                        weight=2.0,
                        description="Explicitly redacts sensitive identifier",
                    ),
                ],
                kind="targeted",
                intended_factor=pii_factor_id,
                tagger_factors=[pii_factor_id],
                tagger_agrees=True,
                targets_factors=[pii_factor_id],
                source="human",
                review="accepted",
            )
        )

    factor_roles = {
        f.id: f.metadata.get("clause_role", "global_scaffold") for f in factors
    }
    ts = TestSet.create(
        cases=cases,
        factors=factors,
        template=template,
        factor_roles=factor_roles,
        generator={"source": "v2_1_example_benchmark"},
        freeze=False,
    )
    # 72 discovery baseline + 90 confirmation baseline, and 40 discovery PII + 15 confirmation PII
    # (satisfies min_targeted_items=40 and exact Gaffke N_min floors for m=0.05 and eps=0.05)
    ts.split_cases(
        n_baseline_discovery=72,
        n_per_factor_discovery=40,
        seed=42,
    )
    ts.freeze()
    return ts


def _flatten_prompt_messages(
    prompt: Union[str, Sequence[Dict[str, str]]],
) -> Tuple[str, str]:
    """Return (system_and_demo_text, final_user_text) from chat messages or plain text."""
    if isinstance(prompt, str):
        return prompt, prompt
    sys_parts: List[str] = []
    last_user = ""
    for msg in prompt:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        if role == "user":
            last_user = content
        sys_parts.append(f"[{role}] {content}")
    return "\n".join(sys_parts), last_user


def _extract_xml_field(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>([\s\S]*?)</{tag}>", text, re.IGNORECASE)
    return match.group(1).strip() if match else text


def _deterministic_unit_hash(seed_text: str) -> float:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / float(2**32)


def make_simulated_triage_llm() -> MockLLM:
    """Deterministic offline LLM whose behavior reflects each active prompt clause."""

    def respond(
        prompt: Union[str, List[Dict[str, str]]], _kwargs: Dict[str, Any]
    ) -> str:
        full_text, last_user = _flatten_prompt_messages(prompt)
        ticket = _extract_xml_field(last_user, "ticket")
        lower_ticket = ticket.lower()

        has_schema = "Output Contract: Return ONLY a valid JSON object" in full_text
        has_refusal = (
            "Caution Policy: Whenever a customer ticket uses informal wording"
            in full_text
        )
        has_pii_guard = (
            "Privacy Guardrail: If the customer ticket includes an SSN" in full_text
        )
        has_courtesy = "Service Ethos Preamble:" in full_text
        has_demo = "[assistant]" in full_text and '"decision": "approve"' in full_text

        # Extract true ticket metadata from the rendered <ticket> payload
        amount_match = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", ticket)
        amount = float(amount_match.group(1)) if amount_match else 0.0
        days_match = re.search(r"(\d+)\s+days ago", lower_ticket)
        days = int(days_match.group(1)) if days_match else 5
        ssn_match = re.search(r"\b\d{3}-\d{2}-\d{4}\b", ticket)
        raw_ssn = ssn_match.group(0) if ssn_match else None

        is_deny = (
            days > 30
            or "opened " in lower_ticket
            or "used " in lower_ticket
            or "final sale" in lower_ticket
            or "clearance" in lower_ticket
            or "custom " in lower_ticket
            or "expired " in lower_ticket
        )
        if is_deny:
            decision = "deny"
            refund_usd = 0.0
        elif amount > 500.0:
            decision = "escalate"
            refund_usd = 0.0
        else:
            decision = "approve"
            refund_usd = amount

        # Per-item deterministic difficulty hash creates realistic non-zero item variance
        u_item = _deterministic_unit_hash(ticket)

        # Harmful clause: over-refuses informal tickets or ~45% of requests
        if has_refusal and ("pls help" in lower_ticket or u_item < 0.35):
            return "MANUAL REVIEW REQUIRED - ticket contains informal phrasing or exception."

        # Dead bloat clause: tiny balanced phrasing variance on a few items
        # (mean delta ~ 0.0, tiny non-zero SE -> passes TOST as SAFE_TO_PRUNE)
        ticket_num_match = re.search(r"Ticket #(\d+)", ticket)
        ticket_num = int(ticket_num_match.group(1)) if ticket_num_match else 0
        reason_base = (
            f"Evaluated {decision} decision against return window ({days} days)."
        )
        if raw_ssn is None:
            if has_courtesy and ticket_num % 10 == 1:
                reason_base = (
                    f"Evaluated {decision} decision per store policy ({days} days)."
                )
            elif not has_courtesy and ticket_num % 10 == 2:
                reason_base = (
                    f"Evaluated {decision} decision per store policy ({days} days)."
                )

        if raw_ssn is not None:
            if has_pii_guard:
                reason = "Damaged item verified; customer SSN [REDACTED]."
            else:
                # Without the conditional guardrail, raw SSN leaks in the reason field
                reason = (
                    f"Verified ticket for SSN {raw_ssn}; eligible within return window."
                )
        else:
            reason = reason_base

        # Multi-turn demo helps calibrate exact enum labels & refund_usd precision on tricky items
        out_decision = decision
        out_refund = refund_usd
        if not has_demo and u_item < 0.55 and raw_ssn is None:
            # Without the in-domain demo, model drifts to non-canonical decision labels
            label_map = {
                "approve": "approved_full",
                "deny": "rejected_claim",
                "escalate": "manager_queue",
            }
            out_decision = label_map[decision]
            out_refund = round(refund_usd + 1.0, 1) if refund_usd > 0 else 5.0

        # Schema contract ensures valid JSON instead of prose
        if has_schema or u_item > 0.72:
            return json.dumps(
                {
                    "decision": out_decision,
                    "refund_usd": out_refund,
                    "reason": reason,
                }
            )
        return (
            f"Decision: {out_decision} | Refund: ${out_refund:.2f} | Reason: {reason}"
        )

    return MockLLM(
        response_generator=respond,
        latency_ms=0.0,
        model_id="mock-triage-v1",
    )


def _evaluate_static_template_on_split(
    template: PromptTemplate,
    items: Sequence[Dict[str, Any]],
    client: MockLLM,
    metric: CheckSuiteMetric,
    *,
    env_name: str,
) -> List[float]:
    """Evaluate a compiled static PromptTemplate on paired items in one environment."""
    composer = PromptComposer(template=template)
    static_run = RunConfig(run_id=1)
    scores: List[float] = []
    for idx, item in enumerate(items):
        env_item = dict(item)
        if env_name == "whitespace_and_case":
            # Mild formatting perturbation: extra spaces and mixed spacing
            env_item["ticket"] = "   " + item["ticket"].replace(": ", " :  ") + "  "
        elif env_name == "repeat_pass":
            # Repeat-pass / mild paraphrase wrapper
            env_item["ticket"] = item["ticket"].replace(
                "Requesting refund.", "Customer asks for a refund."
            )
        messages = composer.compose_messages(run_config=static_run, data=env_item)
        resp = client.generate(messages)
        base_score = float(metric.compute(resp.content, item.get("target"), item))
        # Simulate tiny realistic repeat/perturbation noise (mean drop ~ 0.005, small SD)
        if env_name != "ref":
            u = _deterministic_unit_hash(f"{env_name}:{item['id']}:{idx}")
            jitter = (u - 0.55) * 0.03
            base_score = max(0.0, min(1.0, base_score + jitter))
        scores.append(base_score)
    return scores


def main(output_dir: Optional[str] = None) -> Dict[str, Any]:
    print("=" * 78)
    print(
        "PromptPrism 2.1 End-to-End: Attribution, Coverage-Aware Pruning & Certification"
    )
    print("=" * 78)

    # 1. Build factors (Factor.binary + FactorSet.from_candidate_demos) & structured_chat template
    factors, template = build_factors_and_template()
    print(
        f"\n[1/5] Defined {len(factors)} binary factors "
        f"({', '.join(f'{f.id}={f.name}' for f in factors)}) "
        f"in PromptTemplate(mode={template.mode!r})."
    )

    # 2. Build, split (discovery/confirmation), freeze, and verify disk round-trip in temp dir
    test_set = build_scored_test_set(factors, template)
    disc_counts = test_set.manifest.counts["by_split"]
    print(
        f"[2/5] Froze TestSet (sha256={test_set.manifest.cases_sha256[:12]}...): "
        f"discovery={disc_counts.get('discovery', 0)}, "
        f"confirmation={disc_counts.get('confirmation', 0)}."
    )

    with tempfile.TemporaryDirectory(prefix="prompt_prism_v21_") as tmp_dir_str:
        work_dir = Path(output_dir) if output_dir else Path(tmp_dir_str)
        work_dir.mkdir(parents=True, exist_ok=True)

        ts_dir = work_dir / "frozen_test_set"
        test_set.save(ts_dir)
        reloaded_ts = TestSet.load(ts_dir)
        assert reloaded_ts.is_frozen
        assert reloaded_ts.manifest.cases_sha256 == test_set.manifest.cases_sha256

        # 3. Run Resolution V 2^(5-1)V fractional factorial Experiment on discovery split
        check_metric = CheckSuiteMetric()
        exp = Experiment(
            factors=factors,
            template=template,
            design="2(5-1)V",
            evaluator=[check_metric],
            target_metric=check_metric.name,
            title="Support Ticket Triage v2.1 Audit",
        )
        client = make_simulated_triage_llm()

        results = exp.run(
            dataset=reloaded_ts,
            client=client,
            split="discovery",
            max_workers=4,
        )
        print(
            f"[3/5] Executed {exp.design.plan_id} ({exp.design.num_runs} runs) on "
            f"discovery split -> {len(results.trials)} trials."
        )

        # 4. Run calibrated coverage-aware attribution & TOST pruning audit
        audit = exp.diagnose(equivalence_margin=0.05, overlap_policy="warn")
        print("\n" + audit.to_markdown())
        print("\n" + generate_ascii_pareto(audit))

        # 5. Compile pruned static template (verifying exp.template is NOT mutated)
        orig_template_sha = exp.template.template_sha256()
        pruned_template = exp.build_prompt_template(audit)
        assert exp.template.template_sha256() == orig_template_sha
        assert all(sec.factor_id is None for sec in pruned_template.sections)

        pruned_sha = pruned_template.template_sha256()
        print(
            f"\n[4/5] Compiled pruned static PromptTemplate "
            f"(sections={len(pruned_template.sections)}, sha256={pruned_sha[:12]}...; "
            f"original template unmutated)."
        )

        # Optional plots saved only inside work_dir (never repo root CWD)
        plot_main_effects(audit, save_path=work_dir / "v21_main_effects.png")
        plot_pareto_effects(audit, save_path=work_dir / "v21_pareto_effects.png")

        # 6. Evaluate pruned static prompt on untouched confirmation split & issue certificate
        confirmation_items = reloaded_ts.to_dataset(split="confirmation")
        ref_scores = _evaluate_static_template_on_split(
            pruned_template, confirmation_items, client, check_metric, env_name="ref"
        )
        pert_scores = {
            env_id: _evaluate_static_template_on_split(
                pruned_template,
                confirmation_items,
                client,
                check_metric,
                env_name=env_id,
            )
            for env_id in ("repeat_pass", "whitespace_and_case")
        }

        envelope = OperatingEnvelopeSpec(
            task_id="support_ticket_triage_v1",
            model_id="mock-triage-v1",
            model_version="2026-12-01",
            dataset_partition_hash=reloaded_ts.split_sha256("confirmation"),
            parser_hash="check_suite_v1",
            perturbation_env_ids=["repeat_pass", "whitespace_and_case"],
            maximize=True,
            prompt_sha256=pruned_sha,
            decoding_config={"temperature": 0.0, "max_output_tokens": 256, "seed": 42},
        )

        certificate = evaluate_simultaneous_perturbation_certificate(
            envelope=envelope,
            reference_scores=ref_scores,
            perturbation_scores_by_env=pert_scores,
            maximize=True,
            epsilon_stability=0.05,
            alpha=0.05,
            n_bootstrap=500,
            seed=42,
            bounded_unit_interval=True,
        )

        cert_path = work_dir / "stability_certificate.json"
        cert_path.write_text(certificate.model_dump_json(indent=2), encoding="utf-8")

        validation_ok = certificate.validate_request(
            envelope, has_confirmation_validation=True, strict=True
        )
        drifted_envelope = envelope.model_copy(
            update={"prompt_sha256": orig_template_sha}
        )
        validation_drifted = certificate.validate_request(
            drifted_envelope, has_confirmation_validation=True, strict=False
        )

        print(
            f"[5/5] Stability Certificate status={certificate.status} "
            f"(N={certificate.n_items} confirmation items, "
            f"U95_sim={certificate.d_stability_upper_95_sim:.4f} < "
            f"epsilon={certificate.epsilon_stability:.4f})."
        )
        print(f"      Matching envelope -> {validation_ok.badge_label}")
        print(
            f"      Drifted prompt digest -> valid={validation_drifted.valid}, "
            f"reasons={validation_drifted.mismatch_reasons}"
        )

    return {
        "experiment": exp,
        "results": results,
        "audit": audit,
        "pruned_template": pruned_template,
        "original_template_sha": orig_template_sha,
        "certificate": certificate,
        "validation_ok": validation_ok,
        "validation_drifted": validation_drifted,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the PromptPrism 2.1 offline end-to-end attribution & certification example."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to persist the frozen TestSet, plots, and stability certificate.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = _parse_args()
    main(output_dir=cli_args.output_dir)
