"""Declarative check specifications and reserved test-case dataset keys."""

from __future__ import annotations

import re
from typing import Any, Literal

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

CheckKind = Literal[
    "exact",
    "regex",
    "contains",
    "not_contains",
    "json_schema",
    "custom",
    "llm_judge",
]


class CheckSpec(BaseModel):
    """Declarative scoring check attached to a TestCase."""

    kind: CheckKind
    value: Any = None
    weight: float = Field(default=1.0, gt=0.0)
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
        elif self.kind == "custom":
            if not isinstance(self.value, str) or ":" not in self.value:
                raise ValueError(
                    "CheckSpec(kind='custom') requires a 'module.path:callable_name' string."
                )
            mod_part, fn_part = self.value.split(":", 1)
            if not mod_part.strip() or not fn_part.strip():
                raise ValueError(
                    f"Invalid custom check reference {self.value!r}; expected 'module:callable'."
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
    "CheckKind",
    "CheckSpec",
]
