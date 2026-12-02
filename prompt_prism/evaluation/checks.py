"""Declarative check specifications, reserved test-case keys, and clean-input helpers."""

from __future__ import annotations

import json
import re
from typing import Any, Collection, Dict, Literal, Optional, Tuple

import jsonschema
from pydantic import BaseModel, Field, model_validator

RESERVED_TEST_CASE_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "target",
        "checks",
        "targets_factors",
        "intended_factor",
        "tagger_factors",
        "tagger_agrees",
        "kind",
        "split",
        "source",
        "review",
        "__prompt__",
        "__run_id__",
        "__sample_id__",
        "__test_inputs__",
    }
)

VALID_CHECK_KINDS: Tuple[str, ...] = (
    "exact",
    "regex",
    "contains",
    "not_contains",
    "json_schema",
    "llm_judge",
)

CheckKind = Literal[
    "exact",
    "regex",
    "contains",
    "not_contains",
    "json_schema",
    "llm_judge",
]


def extract_clean_input(
    input_data: Optional[Dict[str, Any]],
    *,
    extra_exclude_keys: Collection[str] = (),
) -> str:
    """Build an input-only string for LLM judges that NEVER reads ``__prompt__`` or ``__*`` keys."""
    data = input_data or {}
    if "__test_inputs__" in data and data["__test_inputs__"] is not None:
        return str(data["__test_inputs__"])
    exclude = (
        RESERVED_TEST_CASE_KEYS | set(extra_exclude_keys)
        if extra_exclude_keys
        else RESERVED_TEST_CASE_KEYS
    )
    clean = {
        k: v
        for k, v in data.items()
        if k not in exclude and not str(k).startswith("__")
    }
    if not clean:
        return ""
    return json.dumps(clean, sort_keys=True, ensure_ascii=False, default=str)


class CheckSpec(BaseModel):
    """Declarative scoring check attached to a TestCase."""

    kind: CheckKind
    value: Any = None
    weight: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    description: str = ""

    @model_validator(mode="after")
    def _validate_kind_and_value(self) -> CheckSpec:
        if self.kind == "regex":
            if not isinstance(self.value, str) or not self.value:
                raise ValueError(
                    "CheckSpec(kind='regex') requires a non-empty pattern string."
                )
            try:
                re.compile(self.value)
            except re.error as exc:
                raise ValueError(
                    f"Invalid regex pattern {self.value!r}: {exc}"
                ) from exc
        elif self.kind in ("contains", "not_contains", "llm_judge"):
            if not isinstance(self.value, str) or not self.value.strip():
                raise ValueError(
                    f"CheckSpec(kind={self.kind!r}) requires a non-empty string value."
                )
        elif self.kind == "json_schema":
            if not isinstance(self.value, dict):
                raise ValueError(
                    "CheckSpec(kind='json_schema') requires a JSON Schema dict."
                )
            validator_cls = jsonschema.validators.validator_for(self.value)
            try:
                validator_cls.check_schema(self.value)
            except jsonschema.SchemaError as exc:
                raise ValueError(f"Invalid JSON Schema: {exc.message}") from exc
        return self


__all__ = [
    "RESERVED_TEST_CASE_KEYS",
    "VALID_CHECK_KINDS",
    "CheckKind",
    "CheckSpec",
    "extract_clean_input",
]
