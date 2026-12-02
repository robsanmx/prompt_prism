"""
Scored Test Set Generator: Clause-Role Classification, Baseline & Targeted Generation,
Independent Coverage Tagging, Filtering, Splitting, and Confirmation Refresh.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from ..core.factors import Factor, FactorSet, FactorType
from ..core.llm import CallableLLM, LLMClient, LLMResponse
from ..core.retry import (
    DEFAULT_NON_RETRYABLE_EXCEPTIONS,
    PERMANENT_HTTP_STATUS_CODES,
    _extract_status_code,
    call_with_retry,
)
from ..core.schema import canonical_json_sha256
from ..evaluation.checks import RESERVED_TEST_CASE_KEYS
from ..template.composer import PromptTemplate
from .filters import CaseFilterPipeline, FilterStats
from .models import ClauseRole, TestCase, TestSet

_CLASSIFY_ROLES_TEMPLATE = """[PROMPTPRISM_TASK:CLASSIFY_ROLES]
Classify each prompt clause into one of two roles:
- "conditional_rule": defines a verifiable output requirement, format contract, edge-case trigger, refusal, or abstention rule that changes what a correct answer looks like on triggered inputs.
- "global_scaffold": a general performance/accuracy scaffold (persona, step-by-step reasoning cue, few-shot demonstrations, self-verification) that does NOT change the definition of a correct answer.

Return ONLY valid JSON:
{"roles": {"<factor_id>": "conditional_rule" | "global_scaffold", ...}}
"""

_BASELINE_GEN_TEMPLATE = """[PROMPTPRISM_TASK:GENERATE_BASELINE]
Generate {n} realistic, diverse test inputs for the task below WITHOUT referencing any optional prompt clause.
For each item, attach 1-2 checks using ONLY these allowed `kind` values: {allowed_kinds} (never invent other kinds; never use "custom").
{judge_instruction}
Check "value" types:
- "json_schema": MUST be a JSON Schema object ({{...}}, e.g. {{"type": "object", "required": [...]}}), NEVER a JSON-encoded string.
- "exact": expected string, or null to compare against "target".
- "regex": concise valid regex string (<= 512 chars).
- "contains" / "not_contains"{judge_value_kinds}: non-empty string.
Matching & input rules:
- "exact", "contains", and "not_contains" match case-insensitively by default; ensure "reference_pass" and "reference_fail" differ in actual content, not just letter casing.
- Ensure checks reject empty strings and raw input echoes (e.g., use "exact", anchored "regex", or output-prefixed "contains" rather than substrings already present in the input).
- "inputs" must contain ONLY the required template variables and NEVER reserved keys ({reserved_keys_hint}).
CRITICAL: "reference_pass" MUST be a literal sample LLM output string (NOT an explanation!) that passes EVERY check; "reference_fail" MUST be a literal wrong LLM output string (NOT an explanation!) that fails at least one check.

Return ONLY valid JSON:
{{"cases": [{{"inputs": {{{vars_hint}}}, "target": "<optional reference answer>", "checks": [{{"kind": "{allowed_kinds_pipe}", "value": "<string, or JSON Schema object {{...}} when kind is json_schema>", "weight": 1.0, "description": "..."}}], "reference_pass": "<literal passing LLM response>", "reference_fail": "<literal failing LLM response>"}}]}}
"""

_TARGETED_RULE_TEMPLATE = """[PROMPTPRISM_TASK:GENERATE_TARGETED_RULE]
Generate {n} diverse targeted test inputs for conditional clause `{factor_id}` ({factor_name}) where following Level 1 instead of Level 0 strictly changes what a correct response looks like.
Include a spread of obvious triggers and subtle/edge-case triggers that genuinely activate the Level 1 rule. Do NOT include near-misses or non-triggering inputs where Level 0 and Level 1 require the same output (those belong in the baseline set, not targeted rule coverage).
Attach 1-2 checks encoding the clause's intended specification using ONLY these allowed `kind` values: {allowed_kinds} (never invent other kinds; never use "custom").
{judge_instruction}
Check "value" types:
- "json_schema": MUST be a JSON Schema object ({{...}}, e.g. {{"type": "object", "required": [...]}}), NEVER a JSON-encoded string.
- "exact": expected string, or null to compare against "target".
- "regex": concise valid regex string (<= 512 chars).
- "contains" / "not_contains"{judge_value_kinds}: non-empty string.
Matching & input rules:
- "exact", "contains", and "not_contains" match case-insensitively by default; ensure "reference_pass" and "reference_fail" differ in actual content, not just letter casing.
- Ensure checks reject empty strings and raw input echoes.
- "inputs" must contain ONLY the required template variables and NEVER reserved keys ({reserved_keys_hint}).
CRITICAL: "reference_pass" MUST be a literal sample LLM output string (NOT an explanation!) that passes EVERY check; "reference_fail" MUST be a literal wrong LLM output string (NOT an explanation!) that fails at least one check.

Return ONLY valid JSON:
{{"cases": [{{"inputs": {{{vars_hint}}}, "target": "<optional reference answer>", "checks": [{{"kind": "{allowed_kinds_pipe}", "value": "<string, or JSON Schema object {{...}} when kind is json_schema>", "weight": 1.0, "description": "..."}}], "reference_pass": "<literal passing LLM response>", "reference_fail": "<literal failing LLM response>"}}]}}
"""

_TARGETED_SCAFFOLD_TEMPLATE = """[PROMPTPRISM_TASK:GENERATE_TARGETED_SCAFFOLD]
Generate {n} hard, subtle, or ambiguous task inputs where global scaffold `{factor_id}` ({factor_name}) is hypothesized to improve task accuracy.
CRITICAL: Score strictly on baseline TASK CORRECTNESS. Do NOT create checks that test the scaffold's surface form (never check for reasoning text, persona voice, or verification commentary).
Attach 1-2 task checks using ONLY these allowed `kind` values: {allowed_kinds} (never invent other kinds; never use "custom").
{judge_instruction}
Check "value" types:
- "json_schema": MUST be a JSON Schema object ({{...}}, e.g. {{"type": "object", "required": [...]}}), NEVER a JSON-encoded string.
- "exact": expected string, or null to compare against "target".
- "regex": concise valid regex string (<= 512 chars).
- "contains" / "not_contains"{judge_value_kinds}: non-empty string.
Matching & input rules:
- "exact", "contains", and "not_contains" match case-insensitively by default; ensure "reference_pass" and "reference_fail" differ in actual content, not just letter casing.
- Ensure checks reject empty strings and raw input echoes.
- "inputs" must contain ONLY the required template variables and NEVER reserved keys ({reserved_keys_hint}).
CRITICAL: "reference_pass" MUST be a literal sample LLM output string (NOT an explanation!) that passes EVERY check; "reference_fail" MUST be a literal wrong LLM output string (NOT an explanation!) that fails at least one check.

Return ONLY valid JSON:
{{"cases": [{{"inputs": {{{vars_hint}}}, "target": "<optional reference answer>", "checks": [{{"kind": "{allowed_kinds_pipe}", "value": "<string, or JSON Schema object {{...}} when kind is json_schema>", "weight": 1.0, "description": "..."}}], "reference_pass": "<literal passing LLM response>", "reference_fail": "<literal failing LLM response>"}}]}}
"""

_TAG_COVERAGE_TEMPLATE = """[PROMPTPRISM_TASK:TAG_COVERAGE]
For each test case below, independently identify which prompt clauses directly apply to that input based on clause-trigger applicability (whether the clause's specific condition, format/guardrail requirement, edge-case trigger, or targeted difficulty criterion is triggered by the input).
Do NOT tag a clause merely because a general scaffold might marginally affect general style across all inputs.
CRITICAL: You MUST emit EVERY input `case_id` as a key in `"tags"`. Use an empty list `[]` when no clause applies; never omit any `case_id`.
Return ONLY valid JSON mapping every input case_id to a list of matching factor_ids:
{"tags": {"<case_id>": ["<factor_id>", ...]}}
"""

GENERATOR_PROMPT_HASH: str = canonical_json_sha256(
    {
        "classify": _CLASSIFY_ROLES_TEMPLATE,
        "baseline": _BASELINE_GEN_TEMPLATE,
        "targeted_rule": _TARGETED_RULE_TEMPLATE,
        "targeted_scaffold": _TARGETED_SCAFFOLD_TEMPLATE,
        "tagger": _TAG_COVERAGE_TEMPLATE,
    }
)

_SCAFFOLD_NAME_HINTS = (
    "persona",
    "role_framing",
    "few_shot",
    "demo",
    "exemplar",
    "reasoning",
    "cot",
    "chain_of_thought",
    "step_by_step",
    "decomposition",
    "verification",
    "self_verify",
    "self_critique",
)
_RULE_HINTS = (
    "json",
    "schema",
    "format",
    "contract",
    "null",
    "abstain",
    "out_of_scope",
    "refuse",
    "guardrail",
    "grounding",
    "forbid",
    "never ",
    "if no ",
    "when missing",
)


def _heuristic_clause_role(factor: Factor) -> ClauseRole:
    """Deterministic fallback classifier for `conditional_rule` vs. `global_scaffold`."""
    name_desc = f"{factor.name} {factor.description or ''}".lower()
    lvl1 = str(factor.get_level(1).content).lower()

    looks_scaffold_name = any(h in name_desc for h in _SCAFFOLD_NAME_HINTS)
    looks_rule_name = any(h in name_desc for h in _RULE_HINTS)

    # Explicit scaffold names (e.g. verification_pass, few_shot_demos, specialist_persona)
    # remain global_scaffold even if their body mentions verifying format/JSON examples.
    if looks_scaffold_name and not looks_rule_name:
        return "global_scaffold"
    if looks_rule_name or any(h in lvl1 for h in _RULE_HINTS):
        return "conditional_rule"
    if any(
        h in lvl1 for h in ("you are an expert", "think step by step", "example 1:")
    ):
        return "global_scaffold"
    return "conditional_rule"


def _repair_lone_backslashes(raw: str) -> str:
    """Escape invalid lone backslashes (e.g. regex `\\s`, `\\.`) without altering valid escapes."""
    return re.sub(r'(?<!\\)((?:\\\\)*)\\([^"\\/bfnrtu])', r"\1\\\\\2", raw)


def _try_json_loads(raw: str) -> Any:
    """Parse JSON, falling back once to escaping invalid lone backslashes (e.g. regex `\\s`, `\\.`)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        repaired = _repair_lone_backslashes(raw)
        if repaired != raw:
            return json.loads(repaired)
        raise


def _raw_decode_first_container(text: str) -> Optional[Any]:
    """Scan ``text`` with ``json.JSONDecoder().raw_decode`` for the first dict or list."""
    decoder = json.JSONDecoder()
    repaired = _repair_lone_backslashes(text)
    variants = (text,) if repaired == text else (text, repaired)
    for variant in variants:
        idx = 0
        n = len(variant)
        while idx < n:
            next_obj = variant.find("{", idx)
            next_arr = variant.find("[", idx)
            positions = [p for p in (next_obj, next_arr) if p != -1]
            if not positions:
                break
            pos = min(positions)
            try:
                obj, _ = decoder.raw_decode(variant, pos)
                if isinstance(obj, (dict, list)):
                    return obj
            except (ValueError, TypeError):
                pass
            idx = pos + 1
    return None


def _extract_json_payload(raw_text: str) -> Any:
    """Extract a JSON object or array from raw LLM text (scanning all fences and prose)."""
    text = ("" if raw_text is None else str(raw_text)).strip()
    if not text:
        raise ValueError("Empty LLM response")

    # Always attempt direct JSON parsing first so literal triple-backticks inside
    # JSON string values (e.g. `not_contains` / `reference_fail` anti-fence checks)
    # are never misread as outer markdown fences.
    try:
        return _try_json_loads(text)
    except Exception:
        pass

    candidates: List[str] = []

    def _add_candidate(block: str) -> None:
        cleaned = block.strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)

    # 1. Greedy outer fence handles a single fenced JSON payload with embedded backticks.
    outer = re.search(
        r"(?:^|\n)```(?:json)?\s*\n([\s\S]*)\n```(?:\s*$|\n)", text, re.IGNORECASE
    )
    if outer:
        _add_candidate(outer.group(1))

    # 2. Scan ALL explicitly ```json ... ``` blocks first, then ALL other fenced blocks.
    for match in re.finditer(r"```json\s*([\s\S]*?)\s*```", text, re.IGNORECASE):
        _add_candidate(match.group(1))
    for match in re.finditer(r"```(?:[^\n`]*)\s*([\s\S]*?)\s*```", text):
        _add_candidate(match.group(1))

    _add_candidate(text)

    # Pass A: exact JSON parse across all candidate blocks before substring scanning.
    for candidate in candidates:
        try:
            return _try_json_loads(candidate)
        except Exception:
            continue

    # Pass B: extract embedded JSON object/array via JSONDecoder.raw_decode.
    for candidate in candidates:
        decoded = _raw_decode_first_container(candidate)
        if decoded is not None:
            return decoded

    raise ValueError(f"Could not parse JSON payload from LLM response: {text[:200]!r}")


def _extract_cases_list(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("cases", "items", "tests", "examples"):
            val = payload.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
    return []


def _extract_tag_map(payload: Any) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if isinstance(payload, dict):
        if isinstance(payload.get("tags"), dict):
            for cid, tags in payload["tags"].items():
                if isinstance(tags, list):
                    out[str(cid)] = [str(t) for t in tags]
            return out
        if isinstance(payload.get("results"), list):
            payload = payload["results"]
        else:
            # Flat dict {case_id: [...]}
            for cid, tags in payload.items():
                if isinstance(tags, list):
                    out[str(cid)] = [str(t) for t in tags]
            return out

    if isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, dict) and "id" in entry:
                raw_tags = entry.get("factors") or entry.get("tags") or []
                if isinstance(raw_tags, list):
                    out[str(entry["id"])] = [str(t) for t in raw_tags]
    return out


def _is_retryable_llm_response(resp: Any) -> bool:
    """Return True when an LLMResponse indicates a retryable transient failure."""
    if not getattr(resp, "error", None):
        return False
    meta = getattr(resp, "metadata", None)
    if isinstance(meta, dict):
        status_code = meta.get("status_code")
        if (
            isinstance(status_code, int)
            and not isinstance(status_code, bool)
            and status_code in PERMANENT_HTTP_STATUS_CODES
        ):
            return False
    return True


def _is_permanent_error_response(resp: Any) -> bool:
    """Return True when an LLMResponse carries a permanent 4xx HTTP status code."""
    if not getattr(resp, "error", None):
        return False
    meta = getattr(resp, "metadata", None)
    if isinstance(meta, dict):
        status_code = meta.get("status_code")
        if (
            isinstance(status_code, int)
            and not isinstance(status_code, bool)
            and status_code in PERMANENT_HTTP_STATUS_CODES
        ):
            return True
    return False


def _format_filter_drop_summary(stats: FilterStats) -> str:
    """Format dominant filter drop buckets and reasons for shortfall warnings."""
    bucket_counts = [
        (name, getattr(stats, name))
        for name in (
            "dropped_duplicate",
            "dropped_sanity",
            "dropped_schema",
            "dropped_template_vars",
            "dropped_security",
            "dropped_judge_disabled",
        )
        if getattr(stats, name) > 0
    ]
    bucket_counts.sort(key=lambda kv: (-kv[1], kv[0]))
    if not bucket_counts:
        return (
            f"Filter stats (seen={stats.candidates_seen}, accepted={stats.accepted}): "
            "no filter drops recorded (LLM returned fewer candidates or transport errors occurred)."
        )
    buckets_str = ", ".join(f"{k}={v}" for k, v in bucket_counts)
    top_reasons = sorted(stats.reasons.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    if top_reasons:
        reasons_str = "; top reasons: " + ", ".join(
            f"{reason} ({cnt})" for reason, cnt in top_reasons
        )
    else:
        reasons_str = ""
    return (
        f"Filter drops (seen={stats.candidates_seen}, accepted={stats.accepted}): "
        f"{buckets_str}{reasons_str}."
    )


class TestSetGenerator:
    """Generates, filters, independently tags, splits, and freezes PromptPrism TestSets."""

    __test__ = False

    def __init__(
        self,
        client: Union[LLMClient, Callable[..., Any]],
        *,
        tagger_client: Optional[Union[LLMClient, Callable[..., Any]]] = None,
        n_baseline_discovery: int = 100,
        n_baseline_confirmation: int = 40,
        n_per_factor_discovery: int = 35,
        n_per_factor_confirmation: int = 20,
        max_oversample_factor: float = 2.0,
        batch_size: int = 15,
        tagger_batch_size: int = 20,
        dedup_jaccard_threshold: float = 0.9,
        seed: int = 0,
        judge_fallback: bool = True,
        include_check_descriptions: bool = False,
        allow_empty_inputs: bool = False,
        max_retries: int = 2,
        retry_base_delay: float = 0.1,
        retry_max_delay: float = 60.0,
        retry_jitter: bool = True,
    ):
        for attr_name, val in (
            ("n_baseline_discovery", n_baseline_discovery),
            ("n_baseline_confirmation", n_baseline_confirmation),
            ("n_per_factor_discovery", n_per_factor_discovery),
            ("n_per_factor_confirmation", n_per_factor_confirmation),
        ):
            if val < 0:
                raise ValueError(f"{attr_name} must be >= 0, got {val}")
        if max_oversample_factor < 1.0:
            raise ValueError(
                f"max_oversample_factor must be >= 1.0, got {max_oversample_factor}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if tagger_batch_size < 1:
            raise ValueError(f"tagger_batch_size must be >= 1, got {tagger_batch_size}")
        if not (0.0 < dedup_jaccard_threshold <= 1.0):
            raise ValueError(
                f"dedup_jaccard_threshold must lie in (0, 1], got {dedup_jaccard_threshold}"
            )
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if retry_base_delay < 0.0:
            raise ValueError(f"retry_base_delay must be >= 0.0, got {retry_base_delay}")
        if retry_max_delay < 0.0:
            raise ValueError(f"retry_max_delay must be >= 0.0, got {retry_max_delay}")

        self.client: LLMClient = (
            client if isinstance(client, LLMClient) else CallableLLM(client)
        )
        if tagger_client is None:
            warnings.warn(
                "[PromptPrism] `tagger_client` was not provided; falling back to self-tagging "
                "with the generator client. Pass an independent `tagger_client` (e.g., a "
                "separate model or provider) for unbiased coverage verification.",
                UserWarning,
                stacklevel=2,
            )
            self.tagger_client: LLMClient = self.client
        else:
            self.tagger_client = (
                tagger_client
                if isinstance(tagger_client, LLMClient)
                else CallableLLM(tagger_client)
            )
        self.n_baseline_discovery = int(n_baseline_discovery)
        self.n_baseline_confirmation = int(n_baseline_confirmation)
        self.n_per_factor_discovery = int(n_per_factor_discovery)
        self.n_per_factor_confirmation = int(n_per_factor_confirmation)
        self.max_oversample_factor = float(max_oversample_factor)
        self.batch_size = int(batch_size)
        self.tagger_batch_size = int(tagger_batch_size)
        self.dedup_jaccard_threshold = float(dedup_jaccard_threshold)
        self.seed = int(seed)
        self.judge_fallback = bool(judge_fallback)
        self.include_check_descriptions = bool(include_check_descriptions)
        self.allow_empty_inputs = bool(allow_empty_inputs)
        self.max_retries = int(max_retries)
        self.retry_base_delay = float(retry_base_delay)
        self.retry_max_delay = float(retry_max_delay)
        self.retry_jitter = bool(retry_jitter)

    def _call_llm(self, client: LLMClient, prompt: str) -> LLMResponse:
        """Invoke ``client.generate(prompt)`` with jittered exponential backoff."""
        resp = call_with_retry(
            lambda: client.generate(prompt),
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
            max_delay=self.retry_max_delay,
            jitter=self.retry_jitter,
            retry_if_result=_is_retryable_llm_response,
        )
        if not isinstance(resp, LLMResponse):
            return LLMResponse(content="" if resp is None else str(resp), raw=resp)
        return resp

    @staticmethod
    def _validate_factors(factors: Union[FactorSet, Sequence[Factor]]) -> FactorSet:
        factor_set = factors if isinstance(factors, FactorSet) else FactorSet(factors)
        if len(factor_set) == 0:
            raise ValueError("TestSetGenerator requires at least one Factor.")
        for factor in factor_set:
            if factor.factor_type == FactorType.PARAM:
                raise ValueError(
                    f"Factor {factor.id!r} ({factor.name!r}) has factor_type=PARAM; "
                    "TestSetGenerator does not support model parameter factors "
                    "(factor_type=PARAM)."
                )
            if len(factor.levels) != 2:
                raise ValueError(
                    f"Factor {factor.id!r} ({factor.name!r}) has {len(factor.levels)} levels; "
                    "TestSetGenerator currently requires binary (2-level) factors."
                )
        return factor_set

    @staticmethod
    def _validate_required_vars(required_vars: Sequence[str]) -> None:
        """Fail fast before any LLM calls if template variables collide with reserved keys."""
        collisions = sorted(set(required_vars) & RESERVED_TEST_CASE_KEYS)
        if collisions:
            raise ValueError(
                f"PromptTemplate requires input variable(s) {collisions} that collide with "
                f"RESERVED_TEST_CASE_KEYS ({sorted(RESERVED_TEST_CASE_KEYS)}). "
                "Rename these template placeholder variable(s) before running TestSetGenerator."
            )

    @staticmethod
    def _factor_alias_lookup(factor_set: FactorSet) -> Dict[str, str]:
        lookup: Dict[str, str] = {}
        for f in factor_set:
            lookup[f.id] = f.id
            lookup[f.id.lower()] = f.id
        for f in factor_set:
            if f.name not in lookup:
                lookup[f.name] = f.id
            if f.name.lower() not in lookup:
                lookup[f.name.lower()] = f.id
        return lookup

    def classify_factor_roles(
        self,
        factor_set: FactorSet,
        *,
        task_description: str = "",
        explicit_roles: Optional[Mapping[str, ClauseRole]] = None,
    ) -> Dict[str, ClauseRole]:
        """Classify each factor as `conditional_rule` or `global_scaffold`."""
        valid_roles = {"conditional_rule", "global_scaffold"}
        alias_lookup = self._factor_alias_lookup(factor_set)
        roles: Dict[str, ClauseRole] = {}

        # 1. Explicit caller overrides
        if explicit_roles:
            for k, role in explicit_roles.items():
                if role not in valid_roles:
                    raise ValueError(
                        f"Invalid clause role {role!r} for {k!r}; expected {sorted(valid_roles)}."
                    )
                fid = alias_lookup.get(str(k)) or alias_lookup.get(str(k).lower())
                if fid is None:
                    raise ValueError(
                        f"factor_roles key {k!r} does not match any factor in FactorSet."
                    )
                roles[fid] = role

        # 2. Factor.metadata["clause_role"]
        for f in factor_set:
            if f.id in roles:
                continue
            meta_role = f.metadata.get("clause_role")
            if meta_role is not None:
                if meta_role not in valid_roles:
                    raise ValueError(
                        f"Invalid Factor.metadata['clause_role']={meta_role!r} on {f.id!r}."
                    )
                roles[f.id] = meta_role

        unclassified = [f for f in factor_set if f.id not in roles]
        if not unclassified:
            return roles

        # 3. Single LLM pre-pass for remaining factors (with retry)
        clause_block = "\n".join(
            f"- {f.id} ({f.name}): description={f.description or ''!r}, "
            f"level_0={str(f.get_level(0).content)!r}, level_1={str(f.get_level(1).content)!r}"
            for f in unclassified
        )
        prompt = (
            f"{_CLASSIFY_ROLES_TEMPLATE}\n"
            f"Task: {task_description or '(unspecified)'}\n"
            f"Clauses:\n{clause_block}\n"
        )
        llm_error: Optional[str] = None
        try:
            resp = self._call_llm(self.client, prompt)
            if resp.error:
                llm_error = str(resp.error)
            elif not resp.content:
                llm_error = "empty response"
            else:
                payload = _extract_json_payload(resp.content)
                raw_roles = (
                    payload.get("roles", payload) if isinstance(payload, dict) else {}
                )
                if isinstance(raw_roles, dict):
                    for k, val in raw_roles.items():
                        fid = alias_lookup.get(str(k)) or alias_lookup.get(
                            str(k).lower()
                        )
                        if fid and fid not in roles and val in valid_roles:
                            roles[fid] = val  # type: ignore[assignment]
        except (PermissionError, ImportError):
            raise
        except Exception as exc:
            llm_error = str(exc)

        # 4. Deterministic fallback for any factor still unclassified
        heuristic_assigned: List[str] = []
        for f in unclassified:
            if f.id not in roles:
                roles[f.id] = _heuristic_clause_role(f)
                heuristic_assigned.append(f"{f.id} ({f.name})={roles[f.id]}")

        if heuristic_assigned:
            err_note = f" (LLM error: {llm_error})" if llm_error else ""
            warnings.warn(
                "[PromptPrism] classify_factor_roles fell back to deterministic heuristic "
                f"for {len(heuristic_assigned)} factor(s): {', '.join(heuristic_assigned)}"
                f"{err_note}. Pass `factor_roles={{...}}` or set "
                "`Factor.metadata['clause_role']` to override.",
                UserWarning,
                stacklevel=2,
            )

        return roles

    def _build_prompt_context(
        self,
        template: PromptTemplate,
        required_vars: Sequence[str],
        task_description: str,
        seed_examples: Optional[Sequence[Dict[str, Any]]],
    ) -> Tuple[Dict[str, str], str]:
        vars_hint = (
            ", ".join(f'"{v}": "..."' for v in required_vars) or '"input": "..."'
        )
        reserved_keys_hint = ", ".join(
            f'"{k}"' for k in sorted(RESERVED_TEST_CASE_KEYS)
        )
        det_kinds = ("exact", "regex", "contains", "not_contains", "json_schema")
        if self.judge_fallback:
            all_kinds = (*det_kinds, "llm_judge")
            judge_inst = (
                'Prefer deterministic checks ("exact", "regex", "contains", "not_contains", "json_schema"); '
                'use "llm_judge" ONLY when deterministic checks cannot express correctness.'
            )
            judge_value_kinds = ' / "llm_judge"'
        else:
            all_kinds = det_kinds
            judge_inst = 'Do NOT use "llm_judge"; use deterministic checks only.'
            judge_value_kinds = ""

        prompt_vars: Dict[str, str] = {
            "vars_hint": vars_hint,
            "reserved_keys_hint": reserved_keys_hint,
            "allowed_kinds": ", ".join(f'"{k}"' for k in all_kinds),
            "allowed_kinds_pipe": "|".join(all_kinds),
            "judge_instruction": judge_inst,
            "judge_value_kinds": judge_value_kinds,
        }

        ctx_parts = [f"Task: {task_description or '(see template)'}"]
        ctx_parts.append(f"Required input variables: {list(required_vars)}")
        if template.master_template:
            ctx_parts.append(f"Template:\n{template.master_template}")
        else:
            static_secs = [
                f"[{s.id}] {s.content}"
                for s in template.sections
                if s.is_active and not s.factor_id and s.content
            ]
            if static_secs:
                ctx_parts.append("Static prompt sections:\n" + "\n".join(static_secs))
        if seed_examples:
            shown = list(seed_examples)[:10]
            ctx_parts.append(
                "Real seed examples (match style & domain):\n"
                + json.dumps(shown, ensure_ascii=False, indent=2)
            )
        return prompt_vars, "\n\n".join(ctx_parts)

    def _generate_batch_loop(
        self,
        *,
        n_target: int,
        kind: str,
        intended_factor: Optional[str],
        prompt_builder: Callable[[int, int, List[str]], str],
        filter_pipeline: CaseFilterPipeline,
    ) -> List[TestCase]:
        if n_target <= 0:
            return []

        max_requests = max(
            n_target, int(math.ceil(n_target * self.max_oversample_factor))
        )
        collected: List[TestCase] = []
        requested = 0
        batch_idx = 0
        consecutive_zero_yield = 0

        while len(collected) < n_target and requested < max_requests:
            remaining = n_target - len(collected)
            budget_left = max_requests - requested
            ask_n = min(
                self.batch_size,
                budget_left,
                max(remaining, int(math.ceil(remaining * 1.25))),
            )
            recent_inputs = [c.canonical_inputs_text() for c in collected[-5:]]

            prompt = prompt_builder(ask_n, batch_idx, recent_inputs)
            batch_idx += 1

            try:
                resp = self._call_llm(self.client, prompt)
            except DEFAULT_NON_RETRYABLE_EXCEPTIONS:
                raise
            except Exception as exc:
                status_code = _extract_status_code(exc)
                if status_code in PERMANENT_HTTP_STATUS_CODES:
                    raise
                consecutive_zero_yield += 1
                if consecutive_zero_yield >= 4:
                    break
                continue

            if resp.error or not resp.content:
                if _is_permanent_error_response(resp):
                    break
                consecutive_zero_yield += 1
                if consecutive_zero_yield >= 4:
                    break
                continue

            # Charge oversample request budget ONLY after transport success.
            requested += ask_n

            try:
                payload = _extract_json_payload(resp.content)
                raw_cases = _extract_cases_list(payload)
            except Exception:
                consecutive_zero_yield += 1
                if consecutive_zero_yield >= 4:
                    break
                continue

            accepted_in_batch = 0
            for raw_case in raw_cases:
                if len(collected) >= n_target:
                    break
                case = filter_pipeline.filter_candidate(
                    raw_case,
                    kind=kind,
                    intended_factor=intended_factor,
                    source="synthetic",
                )
                if case is not None:
                    collected.append(case)
                    accepted_in_batch += 1

            if accepted_in_batch == 0:
                consecutive_zero_yield += 1
                if consecutive_zero_yield >= 4:
                    break
            else:
                consecutive_zero_yield = 0

        return collected

    def tag_cases(
        self,
        cases: Sequence[TestCase],
        factor_set: FactorSet,
        *,
        task_description: str = "",
        include_check_descriptions: Optional[bool] = None,
    ) -> int:
        """Independently tag every case (blind to `intended_factor`) using `tagger_client`.

        Retries transient transport errors via ``call_with_retry`` and retries an
        unparseable tagger batch once. Distinguishes explicit tagger disagreement
        (`case.id in tag_map` without `intended_factor` -> `tagger_agrees=False`)
        from a failed/omitted tagger response (`case.id not in tag_map` ->
        `tagger_agrees=None`).

        By default omits generator-authored `check_descriptions` to prevent leaking
        intended clause identity to the blind tagger; pass
        ``include_check_descriptions=True`` to opt in.

        Returns the number of cases omitted or untagged due to tagger failure.
        """
        if not cases:
            return 0

        use_check_descs = (
            self.include_check_descriptions
            if include_check_descriptions is None
            else bool(include_check_descriptions)
        )
        alias_lookup = self._factor_alias_lookup(factor_set)
        clauses_summary = "\n".join(
            f"- {f.id} ({f.name}): level_0={str(f.get_level(0).content)!r} -> "
            f"level_1={str(f.get_level(1).content)!r}"
            for f in factor_set
        )
        untagged_count = 0

        for start in range(0, len(cases), self.tagger_batch_size):
            batch = cases[start : start + self.tagger_batch_size]
            # Blind payload: omit `intended_factor`, `kind`, and (by default) `check_descriptions`.
            blind_items: List[Dict[str, Any]] = []
            for c in batch:
                item_payload: Dict[str, Any] = {
                    "id": c.id,
                    "inputs": c.inputs,
                    "target": c.target,
                }
                if use_check_descs:
                    item_payload["check_descriptions"] = [
                        chk.description for chk in c.checks if chk.description
                    ]
                blind_items.append(item_payload)

            prompt = (
                f"{_TAG_COVERAGE_TEMPLATE}\n"
                f"Task: {task_description or '(unspecified)'}\n"
                f"Clauses:\n{clauses_summary}\n\n"
                f"Cases:\n{json.dumps(blind_items, ensure_ascii=False)}\n"
            )
            tag_map: Dict[str, List[str]] = {}
            for _attempt in range(2):
                try:
                    resp = self._call_llm(self.tagger_client, prompt)
                    if not resp.error and resp.content:
                        payload = _extract_json_payload(resp.content)
                        parsed_map = _extract_tag_map(payload)
                        if parsed_map:
                            tag_map = parsed_map
                            break
                    elif _is_permanent_error_response(resp):
                        break
                except (PermissionError, ImportError):
                    raise
                except Exception as exc:
                    if _extract_status_code(exc) in PERMANENT_HTTP_STATUS_CODES:
                        raise
                    continue

            for case in batch:
                was_tagged = case.id in tag_map
                if not was_tagged:
                    untagged_count += 1
                    case.tagger_factors = []
                    case.tagger_agrees = None
                    if case.kind == "targeted":
                        if case.intended_factor:
                            canon_int = (
                                alias_lookup.get(case.intended_factor)
                                or alias_lookup.get(case.intended_factor.lower())
                                or case.intended_factor
                            )
                            case.intended_factor = canon_int
                        case.targets_factors = case.effective_targets_factors(
                            require_tag_agreement=True
                        )
                    else:
                        case.targets_factors = []
                    continue

                raw_tags = tag_map[case.id]
                canonical_tags: Set[str] = set()
                for t in raw_tags:
                    fid = alias_lookup.get(str(t)) or alias_lookup.get(str(t).lower())
                    if fid is not None:
                        canonical_tags.add(fid)
                case.tagger_factors = sorted(canonical_tags)

                if case.kind == "targeted":
                    if case.intended_factor:
                        canon_int = (
                            alias_lookup.get(case.intended_factor)
                            or alias_lookup.get(case.intended_factor.lower())
                            or case.intended_factor
                        )
                        case.intended_factor = canon_int
                        case.tagger_agrees = canon_int in canonical_tags
                    else:
                        case.tagger_agrees = None
                    case.targets_factors = case.effective_targets_factors(
                        require_tag_agreement=True
                    )
                else:
                    case.tagger_agrees = None
                    case.targets_factors = list(case.tagger_factors)

        if untagged_count > 0:
            warnings.warn(
                f"[PromptPrism] Independent coverage tagger failed or omitted {untagged_count} "
                f"of {len(cases)} case(s); their `tagger_agrees` remains None.",
                UserWarning,
                stacklevel=2,
            )
        return untagged_count

    def _split_generated_cases(
        self,
        test_set: TestSet,
        *,
        n_baseline_disc: int,
        n_baseline_conf: int,
        n_factor_disc: int,
        n_factor_conf: int,
        seed: int,
    ) -> None:
        """Assign discovery/confirmation splits per group, stratified on `(intended_factor, tagger_agrees)`.

        Groups that hit their full target receive exact `(n_disc, n_conf)` counts;
        groups that fell short split proportionally by `n_disc / (n_disc + n_conf)`
        so confirmation is not starved when `n_conf > 0`.
        """
        import numpy as np

        rng = np.random.default_rng(seed)

        def _compute_n_disc(group_len: int, target_d: int, target_c: int) -> int:
            total_target = target_d + target_c
            if target_c == 0:
                return group_len
            if target_d == 0:
                return 0
            if group_len >= total_target:
                return target_d
            if group_len == 1:
                return 1
            ratio = target_d / float(total_target)
            return max(1, min(group_len - 1, int(round(group_len * ratio))))

        def _assign(group: List[TestCase], target_d: int, target_c: int) -> None:
            if not group:
                return
            order = list(rng.permutation(len(group)))
            n_d = _compute_n_disc(len(group), target_d, target_c)
            for pos, idx in enumerate(order):
                group[idx].split = "discovery" if pos < n_d else "confirmation"

        def _agrees_rank(val: Optional[bool]) -> int:
            if val is True:
                return 0
            if val is False:
                return 1
            return 2

        def _assign_stratified(
            group: List[TestCase], target_d: int, target_c: int
        ) -> None:
            if not group:
                return
            total_n = len(group)
            total_disc = _compute_n_disc(total_n, target_d, target_c)

            strata_map: Dict[int, List[TestCase]] = {}
            for item in group:
                strata_map.setdefault(_agrees_rank(item.tagger_agrees), []).append(item)
            ordered_strata = [strata_map[r] for r in sorted(strata_map.keys())]

            quotas = [total_disc * len(s) / float(total_n) for s in ordered_strata]
            allocs = [int(q) for q in quotas]
            remainder = total_disc - sum(allocs)
            if remainder > 0:
                frac_order = sorted(
                    range(len(ordered_strata)),
                    key=lambda i: (-(quotas[i] - allocs[i]), i),
                )
                for idx in frac_order[:remainder]:
                    allocs[idx] += 1

            for stratum, n_d in zip(ordered_strata, allocs):
                order = list(rng.permutation(len(stratum)))
                for pos, idx in enumerate(order):
                    stratum[idx].split = "discovery" if pos < n_d else "confirmation"

        active_baseline = [
            c for c in test_set.cases if c.review != "rejected" and c.kind == "baseline"
        ]
        _assign(active_baseline, n_baseline_disc, n_baseline_conf)

        targeted_groups: Dict[str, List[TestCase]] = {}
        for c in test_set.cases:
            if c.review == "rejected" or c.kind != "targeted":
                continue
            key = test_set._canonical_factor_key(c.intended_factor or "", key_by="id")
            targeted_groups.setdefault(key, []).append(c)

        for key in sorted(targeted_groups.keys()):
            _assign_stratified(targeted_groups[key], n_factor_disc, n_factor_conf)

        test_set.recompute_metadata()

    def _generate_cases(
        self,
        *,
        factor_set: FactorSet,
        template: PromptTemplate,
        roles: Mapping[str, ClauseRole],
        required_vars: Sequence[str],
        task_description: str,
        seed_examples: Optional[Sequence[Dict[str, Any]]],
        n_baseline: int,
        n_per_factor: int,
        gen_seed: int,
        filter_pipeline: CaseFilterPipeline,
    ) -> Tuple[List[TestCase], Dict[str, Dict[str, int]]]:
        """Generate and filter baseline + per-factor targeted cases, tracking any shortfalls."""
        prompt_vars, shared_ctx = self._build_prompt_context(
            template, required_vars, task_description, seed_examples
        )
        shortfalls: Dict[str, Dict[str, int]] = {}

        def _baseline_prompt(n: int, b_idx: int, recent: List[str]) -> str:
            avoid = (
                f"\nAvoid repeating these recent inputs:\n{json.dumps(recent, ensure_ascii=False)}"
                if recent
                else ""
            )
            return (
                _BASELINE_GEN_TEMPLATE.format(n=n, **prompt_vars)
                + f"\n{shared_ctx}\nSeed: {gen_seed}, Batch: {b_idx}{avoid}\n"
            )

        baseline_cases = self._generate_batch_loop(
            n_target=n_baseline,
            kind="baseline",
            intended_factor=None,
            prompt_builder=_baseline_prompt,
            filter_pipeline=filter_pipeline,
        )
        if len(baseline_cases) < n_baseline:
            shortfalls["baseline"] = {
                "requested": n_baseline,
                "accepted": len(baseline_cases),
            }

        targeted_cases: List[TestCase] = []
        for factor in factor_set:
            role = roles.get(factor.id, "conditional_rule")
            tmpl_str = (
                _TARGETED_RULE_TEMPLATE
                if role == "conditional_rule"
                else _TARGETED_SCAFFOLD_TEMPLATE
            )
            clause_detail = (
                f"Factor ID: {factor.id}\n"
                f"Factor Name: {factor.name}\n"
                f"Clause Role: {role}\n"
                f"Description: {factor.description or ''}\n"
                f"Level 0 (OFF): {str(factor.get_level(0).content)!r}\n"
                f"Level 1 (ON):  {str(factor.get_level(1).content)!r}"
            )

            def _targeted_prompt(
                n: int,
                b_idx: int,
                recent: List[str],
                _tmpl: str = tmpl_str,
                _f: Factor = factor,
                _detail: str = clause_detail,
            ) -> str:
                avoid = (
                    f"\nAvoid repeating these recent inputs:\n{json.dumps(recent, ensure_ascii=False)}"
                    if recent
                    else ""
                )
                return (
                    _tmpl.format(
                        n=n,
                        factor_id=_f.id,
                        factor_name=_f.name,
                        **prompt_vars,
                    )
                    + f"\n{_detail}\n\n{shared_ctx}\nSeed: {gen_seed}, Batch: {b_idx}{avoid}\n"
                )

            f_cases = self._generate_batch_loop(
                n_target=n_per_factor,
                kind="targeted",
                intended_factor=factor.id,
                prompt_builder=_targeted_prompt,
                filter_pipeline=filter_pipeline,
            )
            if len(f_cases) < n_per_factor:
                shortfalls[factor.id] = {
                    "requested": n_per_factor,
                    "accepted": len(f_cases),
                }
            targeted_cases.extend(f_cases)

        return baseline_cases + targeted_cases, shortfalls

    def _resolved_model_ids(self) -> Tuple[str, str]:
        gen_model_id = str(self.client.model_id or "unknown")
        if self.tagger_client is self.client:
            tagger_model_id = gen_model_id
        else:
            tagger_model_id = str(self.tagger_client.model_id or "unknown")
        return gen_model_id, tagger_model_id

    def generate(
        self,
        factors: Union[FactorSet, Sequence[Factor]],
        template: PromptTemplate,
        *,
        task_description: str = "",
        seed_examples: Optional[Sequence[Dict[str, Any]]] = None,
        factor_roles: Optional[Mapping[str, ClauseRole]] = None,
        freeze: bool = True,
    ) -> TestSet:
        """Run the full generation pipeline: validate -> classify roles -> generate -> filter -> tag -> split -> freeze."""
        from .._version import __version__

        factor_set = self._validate_factors(factors)
        required_vars = sorted(template.required_data_variables(factor_set))
        self._validate_required_vars(required_vars)
        roles = self.classify_factor_roles(
            factor_set,
            task_description=task_description,
            explicit_roles=factor_roles,
        )

        filter_pipeline = CaseFilterPipeline(
            required_vars=required_vars,
            judge_fallback=self.judge_fallback,
            dedup_jaccard_threshold=self.dedup_jaccard_threshold,
            allow_empty_inputs=self.allow_empty_inputs,
        )

        all_cases, shortfalls = self._generate_cases(
            factor_set=factor_set,
            template=template,
            roles=roles,
            required_vars=required_vars,
            task_description=task_description,
            seed_examples=seed_examples,
            n_baseline=self.n_baseline_discovery + self.n_baseline_confirmation,
            n_per_factor=self.n_per_factor_discovery + self.n_per_factor_confirmation,
            gen_seed=self.seed,
            filter_pipeline=filter_pipeline,
        )

        # Independent blind coverage tagging
        untagged_count = self.tag_cases(
            all_cases, factor_set, task_description=task_description
        )

        if shortfalls:
            drop_summary = _format_filter_drop_summary(filter_pipeline.stats)
            warnings.warn(
                f"[PromptPrism] TestSetGenerator fell short of post-filter target counts: "
                f"{shortfalls}. {drop_summary}",
                UserWarning,
                stacklevel=2,
            )

        gen_model_id, tagger_model_id = self._resolved_model_ids()
        generator_meta: Dict[str, Any] = {
            "model_id": gen_model_id,
            "tagger_model_id": tagger_model_id,
            "prompt_hash": GENERATOR_PROMPT_HASH,
            "seed": self.seed,
            "prompt_prism_version": __version__,
            "filter_stats": filter_pipeline.stats.to_dict(),
        }
        if shortfalls:
            generator_meta["shortfalls"] = shortfalls
        if untagged_count > 0:
            generator_meta["tagger_untagged_cases"] = untagged_count

        ts = TestSet.create(
            all_cases,
            factors=factor_set,
            template=template,
            factor_roles=roles,
            generator=generator_meta,
            freeze=False,
        )

        # Split into discovery / confirmation
        if all_cases:
            self._split_generated_cases(
                ts,
                n_baseline_disc=self.n_baseline_discovery,
                n_baseline_conf=self.n_baseline_confirmation,
                n_factor_disc=self.n_per_factor_discovery,
                n_factor_conf=self.n_per_factor_confirmation,
                seed=self.seed,
            )

        if freeze:
            ts.freeze()
        return ts

    def refresh_confirmation(
        self,
        existing: TestSet,
        factors: Union[FactorSet, Sequence[Factor]],
        template: PromptTemplate,
        *,
        task_description: str = "",
        seed_examples: Optional[Sequence[Dict[str, Any]]] = None,
        seed_offset: int = 1,
        freeze: bool = True,
    ) -> TestSet:
        """Regenerate ONLY the `confirmation` split while preserving `discovery` and `split=None` cases untouched.

        Verifies factor/template hash consistency and deduplicates new confirmation items
        against ALL existing cases (discovery, unassigned, and retired confirmation) to prevent overlap.
        """
        from .._version import __version__

        if existing.is_frozen:
            existing.verify_integrity()

        factor_set = self._validate_factors(factors)
        expected_factors_sha = canonical_json_sha256(factor_set.to_dict())
        if (
            existing.manifest.factors_sha256
            and existing.manifest.factors_sha256 != expected_factors_sha
        ):
            raise ValueError(
                "Cannot refresh confirmation: supplied factors do not match existing TestSet "
                f"factors_sha256 ({existing.manifest.factors_sha256!r} != {expected_factors_sha!r})."
            )
        expected_template_sha = template.template_sha256()
        if (
            existing.manifest.template_sha256
            and existing.manifest.template_sha256 != expected_template_sha
        ):
            raise ValueError(
                "Cannot refresh confirmation: supplied template does not match existing TestSet "
                f"template_sha256 ({existing.manifest.template_sha256!r} != {expected_template_sha!r})."
            )

        required_vars = sorted(template.required_data_variables(factor_set))
        self._validate_required_vars(required_vars)
        roles = self.classify_factor_roles(
            factor_set,
            task_description=task_description,
            explicit_roles=existing.manifest.factor_roles or None,
        )

        # Preserve all non-confirmation cases (`discovery` and `split=None`, active and rejected) untouched
        preserved_cases = [
            c.model_copy(deep=True) for c in existing.cases if c.split != "confirmation"
        ]

        # Seed filter with ALL existing cases (discovery + unassigned + retired confirmation)
        # so refreshed confirmation items are strictly disjoint from every prior case.
        filter_pipeline = CaseFilterPipeline(
            required_vars=required_vars,
            judge_fallback=self.judge_fallback,
            dedup_jaccard_threshold=self.dedup_jaccard_threshold,
            existing_cases=existing.cases,
            allow_empty_inputs=self.allow_empty_inputs,
        )

        refresh_seed = self.seed + int(seed_offset)
        new_conf, shortfalls = self._generate_cases(
            factor_set=factor_set,
            template=template,
            roles=roles,
            required_vars=required_vars,
            task_description=task_description,
            seed_examples=seed_examples,
            n_baseline=self.n_baseline_confirmation,
            n_per_factor=self.n_per_factor_confirmation,
            gen_seed=refresh_seed,
            filter_pipeline=filter_pipeline,
        )

        untagged_count = self.tag_cases(
            new_conf, factor_set, task_description=task_description
        )
        for c in new_conf:
            c.split = "confirmation"

        if shortfalls:
            drop_summary = _format_filter_drop_summary(filter_pipeline.stats)
            warnings.warn(
                f"[PromptPrism] TestSetGenerator.refresh_confirmation fell short of target counts: "
                f"{shortfalls}. {drop_summary}",
                UserWarning,
                stacklevel=2,
            )

        gen_model_id, tagger_model_id = self._resolved_model_ids()
        gen_meta = dict(existing.manifest.generator)
        gen_meta.update(
            {
                "model_id": gen_model_id,
                "tagger_model_id": tagger_model_id,
                "prompt_hash": GENERATOR_PROMPT_HASH,
                "confirmation_refreshed_at": datetime.now(timezone.utc).isoformat(),
                "confirmation_refresh_seed": refresh_seed,
                "confirmation_filter_stats": filter_pipeline.stats.to_dict(),
                "prompt_prism_version": __version__,
            }
        )
        if shortfalls:
            gen_meta["confirmation_shortfalls"] = shortfalls
        else:
            gen_meta.pop("confirmation_shortfalls", None)
        if untagged_count > 0:
            gen_meta["confirmation_tagger_untagged_cases"] = untagged_count
        else:
            gen_meta.pop("confirmation_tagger_untagged_cases", None)

        refreshed = TestSet.create(
            preserved_cases + new_conf,
            factors=factor_set,
            template=template,
            factor_roles=roles,
            generator=gen_meta,
            freeze=freeze,
        )
        return refreshed
