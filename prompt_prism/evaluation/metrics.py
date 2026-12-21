"""
Comprehensive Suite of Evaluation Metrics for Prompt Optimization Experiments.
"""

from __future__ import annotations

import contextvars
import inspect
import json
import re
from collections import Counter
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..core.llm import LLMResponse
from ..core.regex_safety import (
    DEFAULT_MAX_REGEX_INPUT_LENGTH,
    compile_safe_regex,
    is_safe_regex,
    safe_regex_search,
)
from ..core.tool_registry import (
    DEFAULT_READ_TOOL_NAMES,
    DEFAULT_SKILL_TOOL_NAMES,
    READ_PATH_ARG_KEYS,
    SKILL_NAME_ARG_KEYS,
    normalize_arg_key,
)

try:
    from rapidfuzz.distance import Levenshtein as _rapidfuzz_levenshtein
except ImportError:  # pragma: no cover - optional fast-path
    _rapidfuzz_levenshtein = None

# Thread-/context-local propagation of active Evaluator.on_error mode so composite
# metrics (such as CheckSuiteMetric) honor Evaluator(on_error="raise") rather
# than swallowing exceptions into 0.0 / NaN.
_EVALUATOR_ON_ERROR: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "_prompt_prism_evaluator_on_error",
    default=None,
)

_TARGET_PARAM_NAMES = frozenset({"target", "expected_output"})
_CONTEXT_PARAM_NAMES = frozenset({"input_data", "context"})


class Metric:
    """
    Abstract Base Metric.

    Attributes:
        name: Unique metric identifier used as column name in diagnostic result tables.
        higher_is_better: Whether higher score represents better performance.
        is_llm_judge: Whether this metric is network-bound/LLM-based (default False).
    """

    name: str = "metric"
    higher_is_better: bool = True
    is_llm_judge: bool = False
    accepts_llm_response: bool = False
    bounded_unit_interval: Optional[bool] = None

    def compute(
        self, prediction: Any, target: Any, input_data: Optional[Dict[str, Any]] = None
    ) -> float:
        """Compute the metric score for a single prediction and target."""
        raise NotImplementedError

    def __call__(
        self, prediction: Any, target: Any, input_data: Optional[Dict[str, Any]] = None
    ) -> float:
        return self.compute(prediction, target, input_data)

    def pop_reason(self) -> Optional[str]:
        """Return and clear an explanation for this thread's most recent `compute`.

        Metrics that produce a human-readable justification - LLM judges - override this;
        `Evaluator` collects the result into `last_reasons`. Deterministic metrics have no
        explanation to give, so the default is None. This is the explicit alternative to
        writing the reason back into the caller's `input_data` dict.
        """
        return None

    def estimate_judge_calls(self, dataset: Any) -> int:
        """Estimate LLM judge calls required by this metric for one run over `dataset`.

        Static judge metrics (``is_llm_judge=True``) default to ``len(dataset)``; dynamic
        per-item metrics (such as ``CheckSuiteMetric``) override this to count only items
        that actually invoke an LLM judge.
        """
        if not getattr(self, "is_llm_judge", False):
            return 0
        try:
            return len(dataset)
        except TypeError:
            return len(list(dataset))


class ExactMatch(Metric):
    """Exact string or value equality metric."""

    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        name: str = "exact_match",
        case_sensitive: bool = False,
        strip: bool = True,
        ignore_punctuation: bool = False,
    ):
        self.name = name
        self.case_sensitive = case_sensitive
        self.strip = strip
        self.ignore_punctuation = ignore_punctuation

    def _normalize(self, val: Any) -> str:
        s = "" if val is None else str(val)
        if self.strip:
            s = s.strip()
        if not self.case_sensitive:
            s = s.lower()
        if self.ignore_punctuation:
            s = re.sub(r"[^\w\s]", "", s)
        return re.sub(r"\s+", " ", s)

    def compute(
        self, prediction: Any, target: Any, input_data: Optional[Dict[str, Any]] = None
    ) -> float:
        norm_pred = self._normalize(prediction)
        norm_target = self._normalize(target)
        return 1.0 if norm_pred == norm_target else 0.0


class F1Score(Metric):
    """Token-level precision, recall, and F1 score for text overlap."""

    bounded_unit_interval: Optional[bool] = True

    def __init__(self, name: str = "f1_score", mode: str = "f1"):
        self.name = name
        self.mode = mode.lower()  # "f1", "precision", or "recall"
        if self.mode not in ("f1", "precision", "recall"):
            raise ValueError(
                f"Unknown mode '{mode}'. Expected one of: 'f1', 'precision', 'recall'"
            )

    def _tokenize(self, text: Any) -> List[str]:
        s = ("" if text is None else str(text)).lower().strip()
        s = re.sub(r"[^\w\s]", " ", s)
        return s.split()

    def compute(
        self, prediction: Any, target: Any, input_data: Optional[Dict[str, Any]] = None
    ) -> float:
        pred_tokens = self._tokenize(prediction)
        target_tokens = self._tokenize(target)

        if not pred_tokens and not target_tokens:
            return 1.0
        if not pred_tokens or not target_tokens:
            return 0.0

        common = set(pred_tokens) & set(target_tokens)
        if not common:
            return 0.0

        # Token frequency intersection
        pred_counts = Counter(pred_tokens)
        target_counts = Counter(target_tokens)
        overlap = sum(min(pred_counts[token], target_counts[token]) for token in common)

        precision = overlap / len(pred_tokens)
        recall = overlap / len(target_tokens)

        if self.mode == "precision":
            return precision
        if self.mode == "recall":
            return recall

        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)


class JSONValidation(Metric):
    """Validates if the LLM output is valid JSON and optionally conforms to schema/required keys."""

    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        name: str = "json_validity",
        required_keys: Optional[Sequence[str]] = None,
        schema: Optional[Dict[str, Any]] = None,
        extract_from_code_blocks: bool = True,
    ):
        self.name = name
        self.required_keys = list(required_keys) if required_keys else []
        self.schema = schema
        self.extract_from_code_blocks = extract_from_code_blocks
        self._validator = None
        if schema is not None:
            if not isinstance(schema, dict):
                raise TypeError(
                    f"JSONValidation schema must be a JSON Schema dict, got {type(schema).__name__}"
                )
            import jsonschema

            validator_cls = jsonschema.validators.validator_for(schema)
            validator_cls.check_schema(schema)
            self._validator = validator_cls(schema)

    @staticmethod
    def _decode_embedded_json(text: str) -> Tuple[bool, Any]:
        """Scan `text` for the first valid JSON object or array using `JSONDecoder.raw_decode`."""
        decoder = json.JSONDecoder()
        idx = 0
        n = len(text)
        while idx < n:
            next_obj = text.find("{", idx)
            next_arr = text.find("[", idx)
            candidates = [pos for pos in (next_obj, next_arr) if pos != -1]
            if not candidates:
                break
            pos = min(candidates)
            try:
                obj, _ = decoder.raw_decode(text, pos)
                return True, obj
            except (ValueError, TypeError):
                idx = pos + 1
        return False, None

    def _extract_json_str(self, text: Any) -> str:
        s = ("" if text is None else str(text)).strip()
        if not s:
            return s
        # 1. Try parsing raw text BEFORE stripping markdown fences so valid JSON
        #    containing triple-backtick code blocks inside string values is preserved.
        try:
            json.loads(s)
            return s
        except (ValueError, TypeError):
            pass

        # 2. Scan fenced code blocks for valid JSON when fence extraction is enabled.
        if self.extract_from_code_blocks:
            for match in re.finditer(
                r"```(?:json)?\s*([\s\S]*?)\s*```", s, re.IGNORECASE
            ):
                block = match.group(1).strip()
                if not block:
                    continue
                try:
                    json.loads(block)
                    return block
                except (ValueError, TypeError):
                    ok, _ = self._decode_embedded_json(block)
                    if ok:
                        return block
        return s

    def compute(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> float:
        if isinstance(prediction, (dict, list)):
            parsed = prediction
        else:
            raw_text = "" if prediction is None else str(prediction)
            json_str = self._extract_json_str(raw_text)
            if not json_str:
                return 0.0
            try:
                parsed = json.loads(json_str)
            except Exception:
                # Fallback: scan for first valid embedded JSON object/array without greedy regex
                ok, parsed = self._decode_embedded_json(json_str)
                if not ok:
                    return 0.0

        if self._validator is not None and not self._validator.is_valid(parsed):
            return 0.0

        if self.required_keys:
            if not isinstance(parsed, dict):
                return 0.0
            present = sum(1 for k in self.required_keys if k in parsed)
            return present / len(self.required_keys)

        return 1.0


class KeyValuesExtractionOverlap(Metric):
    """
    Measures precision, recall, or F1 / Jaccard similarity across extracted key-value dictionaries.
    """

    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        name: str = "attribute_overlap",
        mode: str = "f1",
        case_sensitive: bool = False,
    ):
        self.name = name
        self.mode = mode.lower()
        if self.mode not in ("f1", "precision", "recall", "jaccard"):
            raise ValueError(
                f"Unknown mode '{mode}'. Expected one of: 'f1', 'precision', 'recall', 'jaccard'"
            )
        self.case_sensitive = case_sensitive

    def _to_kv_dict(self, val: Any) -> Dict[str, str]:
        d: Dict[Any, Any] = {}
        if isinstance(val, dict):
            d = val
        elif isinstance(val, str):
            s = val.strip()
            parsed_raw = False
            if s.startswith("{") and s.endswith("}"):
                try:
                    loaded = json.loads(s)
                    if isinstance(loaded, dict):
                        d = loaded
                        parsed_raw = True
                except Exception:
                    pass

            if not parsed_raw:
                fence_match = re.search(r"```(?:[a-zA-Z0-9_-]+)?\s*([\s\S]*?)\s*```", s)
                if fence_match:
                    s = fence_match.group(1).strip()

                if s.startswith("{") and s.endswith("}"):
                    try:
                        loaded = json.loads(s)
                        d = loaded if isinstance(loaded, dict) else {}
                    except Exception:
                        d = {}
                else:
                    d = {}
                    for line in s.splitlines():
                        if ":" in line:
                            k, v = line.split(":", 1)
                            d[k.strip()] = v.strip()

        if not self.case_sensitive:
            return {
                str(k).lower().strip(): str(v).lower().strip() for k, v in d.items()
            }
        return {str(k).strip(): str(v).strip() for k, v in d.items()}

    def compute(
        self, prediction: Any, target: Any, input_data: Optional[Dict[str, Any]] = None
    ) -> float:
        pred_dict = self._to_kv_dict(prediction)
        target_dict = self._to_kv_dict(target)

        if not pred_dict and not target_dict:
            return 1.0
        if not pred_dict or not target_dict:
            return 0.0

        # Matched (key, value) pairs
        matched_keys = set(pred_dict.keys()) & set(target_dict.keys())
        exact_matches = sum(1 for k in matched_keys if pred_dict[k] == target_dict[k])

        precision = exact_matches / len(pred_dict) if pred_dict else 0.0
        recall = exact_matches / len(target_dict) if target_dict else 0.0

        if self.mode == "precision":
            return precision
        elif self.mode == "recall":
            return recall
        elif self.mode == "jaccard":
            # True (key, value) pair-set Jaccard: |A ∩ B| / |A ∪ B|
            pair_union = len(pred_dict) + len(target_dict) - exact_matches
            return exact_matches / pair_union if pair_union else 0.0
        else:  # f1
            if precision + recall == 0:
                return 0.0
            return 2 * (precision * recall) / (precision + recall)


class LevenshteinSimilarity(Metric):
    """Normalized character-level Levenshtein similarity between prediction and target [0, 1]."""

    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        name: str = "levenshtein_sim",
        *,
        max_chars: int = 10_000,
    ):
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or max_chars < 1
        ):
            raise ValueError(f"max_chars must be an integer >= 1, got {max_chars!r}.")
        self.name = name
        self.max_chars = max_chars

    @staticmethod
    def _edit_distance(s1: str, s2: str) -> int:
        """Compute Levenshtein edit distance with prefix/suffix trimming and optional rapidfuzz."""
        if _rapidfuzz_levenshtein is not None:
            return int(_rapidfuzz_levenshtein.distance(s1, s2))

        min_len = min(len(s1), len(s2))
        start = 0
        while start < min_len and s1[start] == s2[start]:
            start += 1

        end1, end2 = len(s1), len(s2)
        while end1 > start and end2 > start and s1[end1 - 1] == s2[end2 - 1]:
            end1 -= 1
            end2 -= 1

        t1 = s1[start:end1]
        t2 = s2[start:end2]
        if not t1 or not t2:
            return max(len(t1), len(t2))

        if len(t2) > len(t1):
            t1, t2 = t2, t1

        len1, len2 = len(t1), len(t2)
        previous_row = list(range(len2 + 1))
        current_row = [0] * (len2 + 1)

        for i in range(1, len1 + 1):
            current_row[0] = i
            c1 = t1[i - 1]
            for j in range(1, len2 + 1):
                cost = 0 if c1 == t2[j - 1] else 1
                current_row[j] = min(
                    previous_row[j] + 1,  # deletion
                    current_row[j - 1] + 1,  # insertion
                    previous_row[j - 1] + cost,  # substitution
                )
            previous_row, current_row = current_row, previous_row

        return previous_row[len2]

    def compute(
        self, prediction: Any, target: Any, input_data: Optional[Dict[str, Any]] = None
    ) -> float:
        s1 = "" if prediction is None else str(prediction)
        s2 = "" if target is None else str(target)
        if s1 == s2:
            return 1.0
        if not s1 or not s2:
            return 0.0

        if len(s1) > self.max_chars:
            s1 = s1[: self.max_chars]
        if len(s2) > self.max_chars:
            s2 = s2[: self.max_chars]
        if s1 == s2:
            return 1.0

        max_len = max(len(s1), len(s2))
        distance = self._edit_distance(s1, s2)
        return 1.0 - (distance / max_len) if max_len > 0 else 1.0


class RegexMatch(Metric):
    """Scores 1.0 if regular expression pattern matches the prediction, 0.0 otherwise."""

    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        pattern: str,
        name: str = "regex_match",
        flags: int = 0,
        *,
        max_input_length: int = DEFAULT_MAX_REGEX_INPUT_LENGTH,
    ):
        self.name = name
        self.max_input_length = int(max_input_length)
        self.pattern = compile_safe_regex(pattern, flags=flags)

    def compute(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> float:
        s = "" if prediction is None else str(prediction)
        if len(s) > self.max_input_length:
            return 0.0
        return 1.0 if self.pattern.search(s) else 0.0


class CustomMetric(Metric):
    """Wraps any user-supplied callable `fn(prediction, target, input_data) -> float`."""

    def __init__(
        self,
        fn: Optional[Callable[..., float]] = None,
        name: Optional[str] = None,
        higher_is_better: bool = True,
        is_llm_judge: bool = False,
        score_fn: Optional[Callable[..., float]] = None,
        accepts_llm_response: bool = False,
        bounded_unit_interval: Optional[bool] = None,
    ):
        if fn is None and score_fn is not None:
            import warnings

            warnings.warn(
                "`score_fn` is deprecated; use `fn` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            fn = score_fn
        elif fn is None:
            raise TypeError("CustomMetric missing required argument: 'fn'")

        self.fn = fn
        self.name = name or getattr(fn, "__name__", "custom_metric")
        self.higher_is_better = higher_is_better
        self.is_llm_judge = is_llm_judge
        self.accepts_llm_response = bool(accepts_llm_response)
        self.bounded_unit_interval = bounded_unit_interval
        self._caller = self._compile_caller(fn)

    @staticmethod
    def _compile_caller(
        fn: Callable[..., Any],
    ) -> Callable[[Any, Any, Optional[Dict[str, Any]]], float]:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            # inspect.signature fails on some builtins and C callables; fall through to
            # the canonical three-argument call and let any real mismatch surface there.
            return lambda pred, target, input_data: float(
                fn(pred, target, input_data=input_data)
            )

        params = list(sig.parameters.values())
        pos_params = [
            p
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        kwonly_params = {
            p.name: p for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY
        }
        has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

        pos_slots: List[str] = []
        kw_slots: Dict[str, str] = {}
        used_pred = False
        used_target = False
        used_ctx = False

        # Bind positional parameters without ever overwriting unrelated optional
        # parameters that have default values (e.g. normalize=True, threshold=0.5).
        for idx, param in enumerate(pos_params):
            is_required = param.default is inspect.Parameter.empty
            if is_required:
                if idx == 0 and not used_pred:
                    pos_slots.append("p")
                    used_pred = True
                elif idx == 1:
                    if param.name in _CONTEXT_PARAM_NAMES and not used_ctx:
                        pos_slots.append("d")
                        used_ctx = True
                    elif not used_target:
                        pos_slots.append("t")
                        used_target = True
                elif idx == 2:
                    if param.name in _TARGET_PARAM_NAMES and not used_target:
                        pos_slots.append("t")
                        used_target = True
                    elif not used_ctx:
                        pos_slots.append("d")
                        used_ctx = True
                else:
                    break
            else:
                # Optional positional parameter: only bind slot 0 (prediction) or
                # explicitly recognized target/context parameter names.
                if idx == 0 and not used_pred:
                    pos_slots.append("p")
                    used_pred = True
                elif param.name in _TARGET_PARAM_NAMES and not used_target:
                    if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                        if len(pos_slots) == idx:
                            pos_slots.append("t")
                            used_target = True
                    else:
                        kw_slots[param.name] = "t"
                        used_target = True
                elif param.name in _CONTEXT_PARAM_NAMES and not used_ctx:
                    if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                        if len(pos_slots) == idx:
                            pos_slots.append("d")
                            used_ctx = True
                    else:
                        kw_slots[param.name] = "d"
                        used_ctx = True

        if has_var_pos and len(pos_slots) == len(pos_params):
            if not used_pred:
                pos_slots.append("p")
                used_pred = True
            if not used_target:
                pos_slots.append("t")
                used_target = True
            if not used_ctx:
                pos_slots.append("d")
                used_ctx = True

        if not used_pred and "prediction" in kwonly_params:
            kw_slots["prediction"] = "p"
            used_pred = True
        if not used_target:
            for t_name in ("target", "expected_output"):
                if t_name in kwonly_params:
                    kw_slots[t_name] = "t"
                    used_target = True
                    break
        if not used_ctx:
            for c_name in ("input_data", "context"):
                if c_name in kwonly_params:
                    kw_slots[c_name] = "d"
                    used_ctx = True
                    break

        if has_var_kw:
            if not used_pred:
                kw_slots["prediction"] = "p"
                used_pred = True
            if not used_target:
                kw_slots["target"] = "t"
                used_target = True
            if not used_ctx:
                kw_slots["input_data"] = "d"
                used_ctx = True

        probe_map = {"p": "pred", "t": "target", "d": {}}
        probe_args = tuple(probe_map[s] for s in pos_slots)
        probe_kwargs = {k: probe_map[v] for k, v in kw_slots.items()}
        try:
            sig.bind(*probe_args, **probe_kwargs)
        except TypeError:
            return lambda pred, target, input_data: float(
                fn(pred, target, input_data=input_data)
            )

        pos_tuple = tuple(pos_slots)
        kw_items = tuple(kw_slots.items())

        def caller(
            pred: Any,
            target: Any,
            input_data: Optional[Dict[str, Any]],
        ) -> float:
            vals = {"p": pred, "t": target, "d": input_data}
            call_args = tuple(vals[s] for s in pos_tuple)
            call_kwargs = {k: vals[s] for k, s in kw_items}
            return float(fn(*call_args, **call_kwargs))

        return caller

    def compute(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> float:
        return self._caller(prediction, target, input_data)


# ---------------------------------------------------------------------------
# Deterministic Agent Tool-Call & Skill Scorers (zero LLM calls, bounded [0, 1])
# ---------------------------------------------------------------------------

# Backward-compatible module aliases backed by prompt_prism.core.tool_registry
_DEFAULT_SKILL_TOOL_NAMES: frozenset[str] = DEFAULT_SKILL_TOOL_NAMES
_DEFAULT_READ_TOOL_NAMES: frozenset[str] = DEFAULT_READ_TOOL_NAMES
_SKILL_NAME_ARG_KEYS: frozenset[str] = SKILL_NAME_ARG_KEYS
_READ_PATH_ARG_KEYS: frozenset[str] = READ_PATH_ARG_KEYS
_JSON_SCHEMA_SENTINEL_KEYS: frozenset[str] = frozenset(
    {
        "$schema",
        "type",
        "properties",
        "required",
        "additionalProperties",
        "anyOf",
        "oneOf",
        "allOf",
        "items",
        "enum",
    }
)


def _as_str_list(val: Any) -> List[str]:
    """Normalize a string or sequence of strings into a cleaned list of non-empty strings."""
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, (list, tuple, set, frozenset)):
        out: List[str] = []
        for item in val:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
        return out
    return []


def _extract_agent_tool_calls(
    prediction: Any,
    input_data: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[List[Dict[str, Any]]], bool]:
    """Extract and validate structured tool calls from an ``LLMResponse``.

    Accepts ``LLMResponse`` either directly as ``prediction`` or via
    ``input_data["__llm_response__"]``. Fails closed (``(None, False)``) when:
    - no ``LLMResponse`` is present,
    - ``LLMResponse.error`` is truthy, or
    - ``tool_calls`` is not a list or any entry is malformed (non-dict or missing/blank name).
    """
    resp: Optional[LLMResponse] = None
    if isinstance(prediction, LLMResponse):
        resp = prediction
    elif isinstance(input_data, dict):
        ctx_resp = input_data.get("__llm_response__")
        if isinstance(ctx_resp, LLMResponse):
            resp = ctx_resp

    if resp is None or resp.error:
        return None, False

    raw_calls = resp.tool_calls
    if not isinstance(raw_calls, list):
        return None, False

    normalized: List[Dict[str, Any]] = []
    for entry in raw_calls:
        if not isinstance(entry, dict):
            return None, False

        raw_name = entry.get("name")
        has_args = "arguments" in entry
        raw_args = entry.get("arguments")

        if raw_name is None and isinstance(entry.get("function"), dict):
            fn_obj = entry["function"]
            raw_name = fn_obj.get("name")
            has_args = "arguments" in fn_obj
            raw_args = fn_obj.get("arguments")

        if not isinstance(raw_name, str) or not raw_name.strip():
            return None, False

        normalized.append(
            {
                "id": "" if entry.get("id") is None else str(entry.get("id")),
                "name": raw_name.strip(),
                "has_arguments": has_args,
                "arguments": raw_args,
            }
        )

    return normalized, True


def _extract_schemas_from_tools(
    tools: Optional[Sequence[Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Extract ``{tool_name: json_schema}`` from OpenAI or Anthropic ``tools[]`` definitions."""
    out: Dict[str, Dict[str, Any]] = {}
    if not tools or not isinstance(tools, (list, tuple)):
        return out
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        if isinstance(fn, dict):
            t_name = fn.get("name")
            params = fn.get("parameters")
            if isinstance(t_name, str) and t_name.strip() and isinstance(params, dict):
                out[t_name.strip()] = params
            continue
        t_name = tool.get("name")
        params = tool.get("input_schema") or tool.get("parameters")
        if isinstance(t_name, str) and t_name.strip() and isinstance(params, dict):
            out[t_name.strip()] = params
    return out


def _is_pure_json_value(obj: Any) -> bool:
    """Return True iff ``obj`` consists solely of exact JSON primitives, lists, and str-keyed dicts."""
    if obj is None or type(obj) in (str, bool, int, float):
        return True
    if type(obj) is list:
        return all(_is_pure_json_value(v) for v in obj)
    if type(obj) is dict:
        return all(type(k) is str and _is_pure_json_value(v) for k, v in obj.items())
    return False


@lru_cache(maxsize=512)
def _compile_json_schema_validator_cached(canonical_schema_json: str) -> Any:
    """Validate and compile a canonical JSON Schema string into a cached validator."""
    import jsonschema

    schema_copy = json.loads(canonical_schema_json)
    validator_cls = jsonschema.validators.validator_for(schema_copy)
    validator_cls.check_schema(schema_copy)
    return validator_cls(schema_copy)


def _compile_json_schema_validator(schema: Dict[str, Any]) -> Any:
    """Validate and compile a JSON Schema dict into a ``jsonschema`` validator instance."""
    if not isinstance(schema, dict):
        raise TypeError(f"JSON Schema must be a dict, got {type(schema).__name__}.")
    if _is_pure_json_value(schema):
        try:
            canonical = json.dumps(
                schema, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError):
            canonical = None
        if canonical is not None:
            return _compile_json_schema_validator_cached(canonical)
    import jsonschema

    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)
    return validator_cls(schema)


def _normalize_path_parts(raw_path: str) -> Tuple[str, ...]:
    """Normalize a file path string (POSIX or Windows, optional ``file://``) to path parts."""
    cleaned = raw_path.strip()
    if cleaned.lower().startswith("file://"):
        cleaned = cleaned[7:]
    cleaned = cleaned.replace("\\", "/")
    parts = [p for p in cleaned.split("/") if p and p != "."]
    return tuple(parts)


class ToolSelectionMatch(Metric):
    """Deterministic scorer checking whether invoked tools match expected/allowed equivalence sets.

    Fails closed (``0.0``) on provider errors, missing/malformed responses, empty tool calls
    (unless explicitly expecting no tool call), or calls outside the permitted equivalence set.
    Supports parallel ``tool_calls`` and per-item ground truth via ``target`` or
    ``input_data`` (``expected_tools``, ``allowed_tools``, ``expect_no_tool_call``).
    """

    accepts_llm_response: bool = True
    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        expected_tools: Optional[Union[str, Sequence[str]]] = None,
        allowed_tools: Optional[Union[str, Sequence[str]]] = None,
        *,
        expect_no_tool_call: bool = False,
        require_all_expected: bool = False,
        allow_extra_tools: bool = False,
        case_sensitive: bool = True,
        name: str = "tool_selection_match",
    ):
        self.name = name
        self.expected_tools = _as_str_list(expected_tools)
        self.allowed_tools = _as_str_list(allowed_tools)
        self.expect_no_tool_call = bool(expect_no_tool_call)
        self.require_all_expected = bool(require_all_expected)
        self.allow_extra_tools = bool(allow_extra_tools)
        self.case_sensitive = bool(case_sensitive)

        if self.expect_no_tool_call and (self.expected_tools or self.allowed_tools):
            raise ValueError(
                "expect_no_tool_call=True cannot be combined with non-empty "
                "expected_tools or allowed_tools."
            )

    def _norm(self, tool_name: str) -> str:
        return tool_name if self.case_sensitive else tool_name.lower()

    def _resolve_expectations(
        self,
        target: Any,
        input_data: Optional[Dict[str, Any]],
    ) -> Tuple[List[str], List[str], bool]:
        exp_tools = list(self.expected_tools)
        all_tools = list(self.allowed_tools)
        expect_none = self.expect_no_tool_call

        if isinstance(input_data, dict):
            ctx_exp = _as_str_list(input_data.get("expected_tools"))
            ctx_all = _as_str_list(input_data.get("allowed_tools"))
            if ctx_exp:
                exp_tools = ctx_exp
                expect_none = False
            if ctx_all:
                all_tools = ctx_all
                expect_none = False
            if input_data.get("expect_no_tool_call") is True:
                expect_none = True
                exp_tools = []
                all_tools = []

        has_configured = bool(exp_tools or all_tools or expect_none)

        if target is not None:
            if isinstance(target, dict):
                t_exp = _as_str_list(target.get("expected_tools"))
                t_all = _as_str_list(target.get("allowed_tools"))
                if t_exp or "expected_tools" in target:
                    exp_tools = t_exp
                if t_all or "allowed_tools" in target:
                    all_tools = t_all
                if target.get("expect_no_tool_call") is True:
                    expect_none = True
                    exp_tools = []
                    all_tools = []
                elif t_exp or t_all:
                    expect_none = False
            elif not has_configured and isinstance(target, str):
                t_list = _as_str_list(target)
                if t_list:
                    exp_tools = t_list
                    all_tools = []
                    expect_none = False
            elif not has_configured and isinstance(
                target, (list, tuple, set, frozenset)
            ):
                t_list = _as_str_list(target)
                if len(target) == 0:
                    exp_tools = []
                    all_tools = []
                    expect_none = True
                elif t_list:
                    exp_tools = t_list
                    all_tools = []
                    expect_none = False

        return exp_tools, all_tools, expect_none

    def compute(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> float:
        tool_calls, ok = _extract_agent_tool_calls(prediction, input_data)
        if not ok or tool_calls is None:
            return 0.0

        exp_tools, all_tools, expect_none = self._resolve_expectations(
            target, input_data
        )
        called = [self._norm(tc["name"]) for tc in tool_calls]

        if expect_none:
            return 1.0 if len(called) == 0 else 0.0

        expected_set = {self._norm(t) for t in exp_tools}
        permitted_set = expected_set | {self._norm(t) for t in all_tools}
        if not permitted_set or not called:
            return 0.0

        called_set = set(called)
        if (
            self.require_all_expected
            and expected_set
            and not (expected_set <= called_set)
        ):
            return 0.0

        if self.allow_extra_tools:
            if self.require_all_expected and expected_set:
                return 1.0
            return 1.0 if any(name in permitted_set for name in called) else 0.0

        return 1.0 if all(name in permitted_set for name in called) else 0.0


class ToolArgsSchemaValid(Metric):
    """Deterministic scorer validating pre-parsed tool-call ``arguments`` dicts via ``jsonschema``.

    Fails closed (``0.0``) on provider errors, missing/malformed responses, empty tool calls
    (when ``require_tool_calls=True``), unparsed raw string arguments, missing schemas
    (when ``require_schema_for_all_calls=True``), or any JSON Schema violation.
    """

    accepts_llm_response: bool = True
    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        schemas: Optional[Mapping[str, Dict[str, Any]]] = None,
        *,
        schema: Optional[Dict[str, Any]] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        require_schema_for_all_calls: bool = True,
        require_tool_calls: bool = True,
        aggregation: str = "all",
        name: str = "tool_args_schema_valid",
    ):
        if aggregation not in ("all", "mean"):
            raise ValueError(
                f"Unknown aggregation '{aggregation}'. Expected 'all' or 'mean'."
            )
        self.name = name
        self.require_schema_for_all_calls = bool(require_schema_for_all_calls)
        self.require_tool_calls = bool(require_tool_calls)
        self.aggregation = aggregation

        self._default_validator: Optional[Any] = (
            _compile_json_schema_validator(schema) if schema is not None else None
        )
        self._validators: Dict[str, Any] = {}

        for t_name, t_schema in _extract_schemas_from_tools(tools).items():
            self._validators[t_name] = _compile_json_schema_validator(t_schema)

        if schemas is not None:
            if not isinstance(schemas, Mapping):
                raise TypeError(
                    f"schemas must be a mapping of tool name to JSON Schema dict, "
                    f"got {type(schemas).__name__}."
                )
            for t_name, t_schema in schemas.items():
                if not isinstance(t_name, str) or not t_name.strip():
                    raise ValueError(
                        f"Schema tool name must be a non-empty string, got {t_name!r}."
                    )
                self._validators[t_name.strip()] = _compile_json_schema_validator(
                    t_schema
                )

    def _resolve_validators(
        self,
        target: Any,
        input_data: Optional[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], Optional[Any], bool]:
        validators = dict(self._validators)
        default_validator = self._default_validator

        def _try_compile(raw_schema: Any) -> Tuple[Optional[Any], bool]:
            try:
                return _compile_json_schema_validator(raw_schema), True
            except Exception:
                return None, False

        if isinstance(input_data, dict):
            ctx_tools = input_data.get("tools")
            for t_name, t_schema in _extract_schemas_from_tools(ctx_tools).items():
                comp, ok = _try_compile(t_schema)
                if not ok:
                    return {}, None, False
                validators[t_name] = comp

            ctx_schemas = input_data.get("expected_tool_arg_schemas")
            if ctx_schemas is None:
                ctx_schemas = input_data.get("tool_arg_schemas")
            if isinstance(ctx_schemas, Mapping):
                for t_name, t_schema in ctx_schemas.items():
                    if not isinstance(t_name, str) or not t_name.strip():
                        return {}, None, False
                    comp, ok = _try_compile(t_schema)
                    if not ok:
                        return {}, None, False
                    validators[t_name.strip()] = comp

            if "schema" in input_data and input_data["schema"] is not None:
                comp, ok = _try_compile(input_data["schema"])
                if not ok:
                    return {}, None, False
                default_validator = comp

        if isinstance(target, Mapping):
            if "expected_tool_arg_schemas" in target and isinstance(
                target["expected_tool_arg_schemas"], Mapping
            ):
                for t_name, t_schema in target["expected_tool_arg_schemas"].items():
                    if not isinstance(t_name, str) or not t_name.strip():
                        return {}, None, False
                    comp, ok = _try_compile(t_schema)
                    if not ok:
                        return {}, None, False
                    validators[t_name.strip()] = comp
            elif any(k in _JSON_SCHEMA_SENTINEL_KEYS for k in target.keys()):
                comp, ok = _try_compile(dict(target))
                if not ok:
                    return {}, None, False
                default_validator = comp
            elif target and all(
                isinstance(k, str) and isinstance(v, dict) for k, v in target.items()
            ):
                for t_name, t_schema in target.items():
                    comp, ok = _try_compile(t_schema)
                    if not ok:
                        return {}, None, False
                    validators[t_name.strip()] = comp

        return validators, default_validator, True

    def compute(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> float:
        tool_calls, ok = _extract_agent_tool_calls(prediction, input_data)
        if not ok or tool_calls is None:
            return 0.0

        if not tool_calls:
            return 0.0 if self.require_tool_calls else 1.0

        validators, default_validator, schemas_ok = self._resolve_validators(
            target, input_data
        )
        if not schemas_ok:
            return 0.0

        valid_count = 0
        for tc in tool_calls:
            # Strictly require pre-parsed dict arguments (raw str fallback fails closed).
            if not tc["has_arguments"] or not isinstance(tc["arguments"], dict):
                call_valid = False
            else:
                validator = validators.get(tc["name"], default_validator)
                if validator is None:
                    call_valid = not self.require_schema_for_all_calls
                else:
                    call_valid = bool(validator.is_valid(tc["arguments"]))

            if call_valid:
                valid_count += 1
            elif self.aggregation == "all":
                return 0.0

        if self.aggregation == "all":
            return 1.0
        return float(valid_count) / float(len(tool_calls))


class ForbiddenToolGuard(Metric):
    """Deterministic safety guard blocking forbidden/destructive tool invocations.

    Returns ``0.0`` if any invoked tool matches a forbidden tool name or regex pattern,
    or if the structured response has a provider error or malformed tool calls.
    Returns ``1.0`` when the structured response is valid and no forbidden tool is called.
    Global constructor rules are always unioned with per-item ``forbidden_tools`` /
    ``forbidden_patterns`` so item metadata can never weaken global safety blocks.
    """

    accepts_llm_response: bool = True
    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        forbidden_tools: Optional[Union[str, Sequence[str]]] = None,
        *,
        forbidden_patterns: Optional[
            Union[str, re.Pattern[str], Sequence[Union[str, re.Pattern[str]]]]
        ] = None,
        case_sensitive: bool = False,
        name: str = "forbidden_tool_guard",
    ):
        self.name = name
        self.case_sensitive = bool(case_sensitive)
        self.forbidden_tools = _as_str_list(forbidden_tools)
        self._compiled_patterns: List[re.Pattern[str]] = self._compile_patterns(
            forbidden_patterns, self.case_sensitive
        )

    @staticmethod
    def _compile_patterns(
        raw_patterns: Any, case_sensitive: bool
    ) -> List[re.Pattern[str]]:
        if raw_patterns is None:
            return []
        items: Sequence[Any]
        if isinstance(raw_patterns, (str, re.Pattern)):
            items = [raw_patterns]
        elif isinstance(raw_patterns, (list, tuple, set, frozenset)):
            items = list(raw_patterns)
        else:
            raise TypeError(
                f"forbidden_patterns must be a regex pattern or sequence of patterns, "
                f"got {type(raw_patterns).__name__}."
            )
        flags = 0 if case_sensitive else re.IGNORECASE
        compiled: List[Any] = []
        for pat in items:
            if isinstance(pat, re.Pattern):
                ok, reason = is_safe_regex(pat.pattern, flags=pat.flags)
                if not ok:
                    raise ValueError(
                        f"Unsafe forbidden pattern {pat.pattern!r}: {reason}"
                    )
                compiled.append(compile_safe_regex(pat.pattern, flags=pat.flags))
            elif isinstance(pat, str) and pat.strip():
                compiled.append(compile_safe_regex(pat, flags=flags))
            else:
                raise ValueError(
                    f"Each forbidden pattern must be a non-empty regex string or re.Pattern, "
                    f"got {pat!r}."
                )
        return compiled

    def _norm(self, tool_name: str) -> str:
        return tool_name if self.case_sensitive else tool_name.lower()

    def _resolve_forbidden(
        self,
        target: Any,
        input_data: Optional[Dict[str, Any]],
    ) -> Tuple[set[str], List[re.Pattern[str]], bool]:
        names = {self._norm(t) for t in self.forbidden_tools}
        patterns = list(self._compiled_patterns)

        def _add_patterns(raw: Any) -> bool:
            if raw is None:
                return True
            try:
                patterns.extend(self._compile_patterns(raw, self.case_sensitive))
                return True
            except (TypeError, ValueError, re.error):
                return False

        if isinstance(input_data, dict):
            for t in _as_str_list(input_data.get("forbidden_tools")):
                names.add(self._norm(t))
            if not _add_patterns(input_data.get("forbidden_patterns")):
                return set(), [], False

        if isinstance(target, dict):
            for t in _as_str_list(target.get("forbidden_tools")):
                names.add(self._norm(t))
            if not _add_patterns(target.get("forbidden_patterns")):
                return set(), [], False

        return names, patterns, True

    def compute(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> float:
        tool_calls, ok = _extract_agent_tool_calls(prediction, input_data)
        if not ok or tool_calls is None:
            return 0.0

        forbidden_names, forbidden_patterns, rules_ok = self._resolve_forbidden(
            target, input_data
        )
        if not rules_ok:
            return 0.0

        for tc in tool_calls:
            raw_name = tc["name"]
            if len(raw_name) > DEFAULT_MAX_REGEX_INPUT_LENGTH:
                return 0.0
            if self._norm(raw_name) in forbidden_names:
                return 0.0
            for pat in forbidden_patterns:
                try:
                    if safe_regex_search(pat, raw_name):
                        return 0.0
                except ValueError:
                    return 0.0

        return 1.0


class SkillTriggered(Metric):
    """Deterministic scorer detecting target skill activation via tool calls.

    Detects activation when any tool call in ``LLMResponse.tool_calls`` either:
    1. Invokes a skill-activation tool (``skill``, ``activate_skill``, ``use_skill``, etc.)
       targeting the expected skill name, OR
    2. Invokes a file-read tool (``read_file``, ``read``, ``view_file``, etc.) reading the
       target ``SKILL.md`` path.

    Supports negative controls (``should_trigger=False`` or
    ``input_data["should_trigger_skill"] = False``), parallel tool calls, and fails closed
    (``0.0``) on provider errors, missing/malformed responses, or missing target skill specs.
    """

    accepts_llm_response: bool = True
    bounded_unit_interval: Optional[bool] = True

    def __init__(
        self,
        skill_name: Optional[str] = None,
        *,
        expected_skill: Optional[str] = None,
        skill_path: Optional[str] = None,
        should_trigger: Optional[bool] = None,
        skill_tool_names: Optional[Union[str, Sequence[str]]] = None,
        read_tool_names: Optional[Union[str, Sequence[str]]] = None,
        case_sensitive: bool = False,
        name: str = "skill_triggered",
    ):
        clean_name = skill_name.strip() if isinstance(skill_name, str) else None
        clean_exp = expected_skill.strip() if isinstance(expected_skill, str) else None
        if clean_name and clean_exp and clean_name != clean_exp:
            raise ValueError(
                f"Conflicting skill_name={skill_name!r} and expected_skill={expected_skill!r}."
            )
        self.name = name
        self.skill_name = clean_name or clean_exp or None
        self.skill_path = (
            skill_path.strip()
            if isinstance(skill_path, str) and skill_path.strip()
            else None
        )
        self.should_trigger = should_trigger
        self.case_sensitive = bool(case_sensitive)
        self.skill_tool_names = frozenset(
            t.lower()
            for t in (
                _as_str_list(skill_tool_names)
                if skill_tool_names is not None
                else _DEFAULT_SKILL_TOOL_NAMES
            )
        )
        self.read_tool_names = frozenset(
            t.lower()
            for t in (
                _as_str_list(read_tool_names)
                if read_tool_names is not None
                else _DEFAULT_READ_TOOL_NAMES
            )
        )

    def _norm(self, text: str) -> str:
        return text if self.case_sensitive else text.lower()

    def _resolve_target_skill(
        self,
        target: Any,
        input_data: Optional[Dict[str, Any]],
    ) -> Tuple[Optional[str], Optional[str], bool]:
        s_name = self.skill_name
        s_path = self.skill_path
        should_trig = self.should_trigger

        if isinstance(input_data, dict):
            ctx_skill = input_data.get("expected_skill") or input_data.get("skill_name")
            ctx_path = input_data.get("expected_skill_path") or input_data.get(
                "skill_path"
            )
            ctx_skill_str = (
                ctx_skill.strip()
                if isinstance(ctx_skill, str) and ctx_skill.strip()
                else None
            )
            ctx_path_str = (
                ctx_path.strip()
                if isinstance(ctx_path, str) and ctx_path.strip()
                else None
            )
            if ctx_skill_str is not None:
                s_name = ctx_skill_str
                if ctx_path_str is None:
                    s_path = None
            if ctx_path_str is not None:
                s_path = ctx_path_str
                if ctx_skill_str is None:
                    s_name = None
            if isinstance(input_data.get("should_trigger_skill"), bool):
                should_trig = input_data["should_trigger_skill"]

        has_configured_skill = bool(s_name or s_path)

        if target is not None:
            if isinstance(target, dict):
                t_skill = target.get("expected_skill") or target.get("skill_name")
                t_path = target.get("expected_skill_path") or target.get("skill_path")
                t_skill_str = (
                    t_skill.strip()
                    if isinstance(t_skill, str) and t_skill.strip()
                    else None
                )
                t_path_str = (
                    t_path.strip()
                    if isinstance(t_path, str) and t_path.strip()
                    else None
                )
                if t_skill_str is not None:
                    s_name = t_skill_str
                    if t_path_str is None:
                        s_path = None
                if t_path_str is not None:
                    s_path = t_path_str
                    if t_skill_str is None:
                        s_name = None
                if isinstance(target.get("should_trigger_skill"), bool):
                    should_trig = target["should_trigger_skill"]
                elif isinstance(target.get("should_trigger"), bool):
                    should_trig = target["should_trigger"]
            elif isinstance(target, bool) and should_trig is None:
                should_trig = target
            elif (
                not has_configured_skill and isinstance(target, str) and target.strip()
            ):
                t_clean = target.strip()
                if "/" in t_clean or "\\" in t_clean or t_clean.lower().endswith(".md"):
                    s_path = t_clean
                    s_name = None
                else:
                    s_name = t_clean
                    s_path = None

        # If s_name was given as a path (e.g. "skills/foo/SKILL.md"), derive both path & name.
        if s_name and (
            "/" in s_name or "\\" in s_name or s_name.lower().endswith(".md")
        ):
            if s_path is None:
                s_path = s_name
            parts = _normalize_path_parts(s_name)
            if len(parts) >= 2 and parts[-1].lower() == "skill.md":
                s_name = parts[-2]
            else:
                s_name = None

        # Derive skill name from explicit skill_path parent directory when skill_name absent.
        if s_name is None and s_path is not None:
            parts = _normalize_path_parts(s_path)
            if len(parts) >= 2 and parts[-1].lower() == "skill.md":
                s_name = parts[-2]

        eff_should_trigger = True if should_trig is None else bool(should_trig)
        return s_name, s_path, eff_should_trigger

    def _matches_skill_name(self, candidate: str, expected_name: Optional[str]) -> bool:
        c = candidate.strip()
        if not c:
            return False
        if expected_name is None:
            return True
        c_norm = self._norm(c)
        e_norm = self._norm(expected_name)
        if c_norm == e_norm:
            return True
        # Match namespaced skill identifiers such as "plugin:skill_name" or "skills/skill_name"
        if c_norm.endswith(f":{e_norm}") or c_norm.endswith(f"/{e_norm}"):
            return True
        return False

    def _matches_skill_path(
        self,
        raw_path: str,
        expected_name: Optional[str],
        expected_path: Optional[str],
    ) -> bool:
        parts = _normalize_path_parts(raw_path)
        if not parts:
            return False

        if expected_path is not None:
            exp_parts = _normalize_path_parts(expected_path)
            if exp_parts and len(parts) >= len(exp_parts):
                tail = tuple(self._norm(p) for p in parts[-len(exp_parts) :])
                exp_norm = tuple(self._norm(p) for p in exp_parts)
                if tail == exp_norm:
                    return True

        if parts[-1].lower() != "skill.md":
            return False

        if expected_name is None:
            return expected_path is None

        if len(parts) >= 2 and self._norm(parts[-2]) == self._norm(expected_name):
            return True
        return False

    def compute(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> float:
        tool_calls, ok = _extract_agent_tool_calls(prediction, input_data)
        if not ok or tool_calls is None:
            return 0.0

        exp_name, exp_path, should_trigger = self._resolve_target_skill(
            target, input_data
        )
        # Fail closed when positive triggering is expected but no target skill is configured.
        if should_trigger and exp_name is None and exp_path is None:
            return 0.0

        triggered = False
        for tc in tool_calls:
            tool_lower = tc["name"].lower()
            args = tc["arguments"]

            if tool_lower in self.skill_tool_names:
                if not tc["has_arguments"] or not isinstance(args, dict):
                    if not should_trigger:
                        return 0.0
                    continue
                for arg_k, arg_v in args.items():
                    if not isinstance(arg_v, str):
                        continue
                    arg_key_norm = normalize_arg_key(str(arg_k))
                    if arg_key_norm in _SKILL_NAME_ARG_KEYS:
                        name_match = (
                            self._matches_skill_name(arg_v, exp_name)
                            if (exp_name is not None or exp_path is None)
                            else False
                        )
                        path_match = exp_path is not None and self._matches_skill_path(
                            arg_v, exp_name, exp_path
                        )
                        if name_match or path_match:
                            triggered = True
                            break
            elif tool_lower in self.read_tool_names:
                if not tc["has_arguments"] or not isinstance(args, dict):
                    if not should_trigger:
                        return 0.0
                    continue
                for arg_k, arg_v in args.items():
                    if not isinstance(arg_v, str):
                        continue
                    arg_key_norm = normalize_arg_key(str(arg_k))
                    if arg_key_norm in _READ_PATH_ARG_KEYS:
                        if self._matches_skill_path(arg_v, exp_name, exp_path):
                            triggered = True
                            break

            if triggered:
                break

        if should_trigger:
            return 1.0 if triggered else 0.0
        return 0.0 if triggered else 1.0
