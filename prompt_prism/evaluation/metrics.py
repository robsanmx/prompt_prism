"""
Comprehensive Suite of Evaluation Metrics for Prompt Optimization Experiments.
"""

from __future__ import annotations

import contextvars
import inspect
import json
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
        name: Unique metric identifier used as column name in ANOVA tables.
        higher_is_better: Whether higher score represents better performance.
        is_llm_judge: Whether this metric is network-bound/LLM-based (default False).
    """

    name: str = "metric"
    higher_is_better: bool = True
    is_llm_judge: bool = False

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

    def __init__(self, name: str = "levenshtein_sim"):
        self.name = name

    def compute(
        self, prediction: Any, target: Any, input_data: Optional[Dict[str, Any]] = None
    ) -> float:
        s1 = "" if prediction is None else str(prediction)
        s2 = "" if target is None else str(target)
        if s1 == s2:
            return 1.0
        if not s1 or not s2:
            return 0.0

        len1, len2 = len(s1), len(s2)
        previous_row = list(range(len2 + 1))
        current_row = [0] * (len2 + 1)

        for i in range(1, len1 + 1):
            current_row[0] = i
            c1 = s1[i - 1]
            for j in range(1, len2 + 1):
                cost = 0 if c1 == s2[j - 1] else 1
                current_row[j] = min(
                    previous_row[j] + 1,  # deletion
                    current_row[j - 1] + 1,  # insertion
                    previous_row[j - 1] + cost,  # substitution
                )
            previous_row, current_row = current_row, previous_row

        distance = previous_row[len2]
        max_len = max(len1, len2)
        return 1.0 - (distance / max_len) if max_len > 0 else 1.0


class RegexMatch(Metric):
    """Scores 1.0 if regular expression pattern matches the prediction, 0.0 otherwise."""

    def __init__(self, pattern: str, name: str = "regex_match", flags: int = 0):
        self.name = name
        self.pattern = re.compile(pattern, flags)

    def compute(
        self,
        prediction: Any,
        target: Any = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> float:
        s = "" if prediction is None else str(prediction)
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
