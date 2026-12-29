"""Deterministic zero-LLM YAML/JSON rubric enricher for coding-agent checkpoints."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import jsonschema
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ..core.regex_safety import (
    DEFAULT_MAX_REGEX_INPUT_LENGTH,
    compile_safe_regex,
    safe_regex_search,
)
from ..core.schema import validate_schema_version
from .errors import AgentHarnessError, ErrorCode
from .models import CheckpointRecordV1

RULES_SCHEMA_MAJOR = 1
DEFAULT_RULES_SCHEMA_VERSION = "1.0.0"


def _clean_str_list(values: Sequence[str], *, field_name: str) -> list[str]:
    cleaned: list[str] = []
    for raw in values:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{field_name} entries must be non-empty strings.")
        cleaned.append(raw.strip())
    return list(dict.fromkeys(cleaned))


def _validate_str_sequence(values: Any, *, field_name: str) -> list[str]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError(f"{field_name} must be a sequence of strings.")
    return _clean_str_list(values, field_name=field_name)


def _validate_tool_error_patterns(
    values: Any, *, field_name: str = "tool_error_patterns"
) -> list[str]:
    cleaned = _validate_str_sequence(values, field_name=field_name)
    for pat in cleaned:
        try:
            compile_safe_regex(pat, flags=re.IGNORECASE)
        except (ValueError, re.error) as exc:
            raise ValueError(
                f"Invalid or unsafe {field_name} entry {pat!r}: {exc}"
            ) from exc
    return cleaned


def _extract_metadata_str_list(metadata: Mapping[str, Any], key: str) -> list[str]:
    raw = metadata.get(key)
    if not isinstance(raw, list):
        return []
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()]


def _check_schema_regexes(node: Any, *, tool_name: str) -> None:
    """Recursively verify that JSON Schema ``pattern`` / ``patternProperties`` regexes are ReDoS-safe."""
    if isinstance(node, Mapping):
        raw_pattern = node.get("pattern")
        if isinstance(raw_pattern, str):
            try:
                compile_safe_regex(raw_pattern)
            except (ValueError, re.error) as exc:
                raise ValueError(
                    f"Unsafe or invalid JSON Schema pattern for tool {tool_name!r}: {exc}"
                ) from exc
        raw_pat_props = node.get("patternProperties")
        if isinstance(raw_pat_props, Mapping):
            for pat_key, sub_schema in raw_pat_props.items():
                if isinstance(pat_key, str):
                    try:
                        compile_safe_regex(pat_key)
                    except (ValueError, re.error) as exc:
                        raise ValueError(
                            f"Unsafe or invalid JSON Schema patternProperties key for tool {tool_name!r}: {exc}"
                        ) from exc
                _check_schema_regexes(sub_schema, tool_name=tool_name)
        for key, val in node.items():
            if key not in ("pattern", "patternProperties"):
                _check_schema_regexes(val, tool_name=tool_name)
    elif isinstance(node, list):
        for item in node:
            _check_schema_regexes(item, tool_name=tool_name)


def _validate_tool_arg_schema(tool_name: str, schema: Any) -> dict[str, Any]:
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError(
            f"expected_tool_arg_schemas tool name must be a non-empty string, got {tool_name!r}."
        )
    if not isinstance(schema, dict):
        raise ValueError(
            f"expected_tool_arg_schemas[{tool_name!r}] must be a JSON Schema object."
        )
    clean_name = tool_name.strip()
    try:
        validator_cls = jsonschema.validators.validator_for(schema)
        validator_cls.check_schema(schema)
    except Exception as exc:
        raise ValueError(f"Invalid JSON Schema for tool {clean_name!r}: {exc}") from exc
    _check_schema_regexes(schema, tool_name=clean_name)
    return copy.deepcopy(schema)


def _extract_all_of_branches(schema: dict[str, Any]) -> list[dict[str, Any]]:
    if list(schema.keys()) == ["allOf"] and isinstance(schema["allOf"], list):
        branches: list[dict[str, Any]] = []
        for item in schema["allOf"]:
            if isinstance(item, dict):
                branches.extend(_extract_all_of_branches(item))
        if branches:
            return branches
    return [copy.deepcopy(schema)]


def _merge_json_schemas(
    existing: dict[str, Any] | None, incoming: dict[str, Any]
) -> dict[str, Any]:
    """Merge per-tool JSON Schemas conjunctively (``allOf``) so no constraint is silently dropped."""
    if existing is None:
        return copy.deepcopy(incoming)
    if existing == incoming:
        return copy.deepcopy(existing)
    branches = _extract_all_of_branches(existing) + _extract_all_of_branches(incoming)
    deduped: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for branch in branches:
        key = json.dumps(branch, sort_keys=True, separators=(",", ":"))
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(branch)
    if len(deduped) == 1:
        return deduped[0]
    return {"allOf": deduped}


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, Mapping)
            and block.get("type") in (None, "text", "input_text", "output_text")
            and block.get("text")
        )
    return "" if content is None else json.dumps(content, ensure_ascii=False)


def _extract_checkpoint_prompt_text(messages: Sequence[Mapping[str, Any]]) -> str:
    user_parts = [
        txt
        for msg in messages
        if msg.get("role") == "user"
        and (txt := _extract_message_text(msg.get("content")).strip())
    ]
    if user_parts:
        return "\n".join(user_parts)
    if messages:
        return _extract_message_text(messages[-1].get("content"))
    return ""


class RubricRuleSpec(BaseModel):
    """Single deterministic enrichment rule mapping checkpoint criteria to ground truth."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    prompt_regex: Optional[str] = None
    slice_id: Optional[str] = None
    match_surface_tags: list[str] = Field(default_factory=list)
    match_tools: list[str] = Field(default_factory=list)
    expected_tools: Optional[list[str]] = None
    add_expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    should_trigger_skill: Optional[bool] = None
    add_surface_tags: list[str] = Field(default_factory=list)
    expected_tool_arg_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tool_error_patterns: list[str] = Field(default_factory=list)
    ignored_tool_names: list[str] = Field(default_factory=list)

    @field_validator("rule_id")
    @classmethod
    def _check_rule_id(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("rule_id must be a non-empty string.")
        return clean

    @field_validator("slice_id")
    @classmethod
    def _check_slice_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        clean = value.strip()
        if not clean:
            raise ValueError("slice_id must be non-empty when specified.")
        return clean

    @field_validator("prompt_regex")
    @classmethod
    def _check_prompt_regex(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        try:
            compile_safe_regex(value, flags=re.IGNORECASE)
        except (ValueError, re.error) as exc:
            raise ValueError(
                f"Invalid or unsafe prompt_regex {value!r}: {exc}"
            ) from exc
        return value

    @field_validator(
        "match_surface_tags",
        "match_tools",
        "add_expected_tools",
        "forbidden_tools",
        "add_surface_tags",
        "ignored_tool_names",
    )
    @classmethod
    def _check_list_fields(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return _clean_str_list(value, field_name=str(info.field_name))

    @field_validator("tool_error_patterns")
    @classmethod
    def _check_tool_error_patterns(cls, value: list[str]) -> list[str]:
        return _validate_tool_error_patterns(value, field_name="tool_error_patterns")

    @field_validator("expected_tools")
    @classmethod
    def _check_expected_tools(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        if value is None:
            return None
        return _clean_str_list(value, field_name="expected_tools")

    @field_validator("expected_tool_arg_schemas")
    @classmethod
    def _check_tool_arg_schemas(
        cls, value: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        validated: dict[str, dict[str, Any]] = {}
        for tool_name, schema in value.items():
            clean_name = tool_name.strip() if isinstance(tool_name, str) else ""
            validated[clean_name] = _validate_tool_arg_schema(tool_name, schema)
        return validated

    @model_validator(mode="after")
    def _check_tool_conflicts(self) -> RubricRuleSpec:
        forbidden_set = set(self.forbidden_tools)
        expected_set = set(self.expected_tools or ()) | set(self.add_expected_tools)
        if overlap := sorted(forbidden_set & expected_set):
            raise ValueError(
                f"Rule {self.rule_id!r} has overlapping expected_tools and forbidden_tools: {overlap}."
            )
        return self


class RubricRuleSet(BaseModel):
    """Versioned collection of deterministic ``RubricRuleSpec`` rules."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = DEFAULT_RULES_SCHEMA_VERSION
    rules: list[RubricRuleSpec] = Field(default_factory=list)
    tool_error_patterns: list[str] = Field(default_factory=list)
    ignored_tool_names: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        validate_schema_version(value, RULES_SCHEMA_MAJOR, cls.__name__)
        return value

    @field_validator("tool_error_patterns")
    @classmethod
    def _check_tool_error_patterns(cls, value: list[str]) -> list[str]:
        return _validate_tool_error_patterns(value, field_name="tool_error_patterns")

    @field_validator("ignored_tool_names")
    @classmethod
    def _check_ignored_tool_names(cls, value: list[str]) -> list[str]:
        return _clean_str_list(value, field_name="ignored_tool_names")

    @model_validator(mode="after")
    def _check_unique_rule_ids(self) -> RubricRuleSet:
        seen: set[str] = set()
        for rule in self.rules:
            if rule.rule_id in seen:
                raise ValueError(f"Duplicate rubric rule_id {rule.rule_id!r}.")
            seen.add(rule.rule_id)
        return self


def load_rubric_rules(path: Path | str) -> RubricRuleSet:
    """Load and strictly validate a YAML or JSON ``RubricRuleSet`` file."""
    src = Path(path)
    if not src.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.IMPORT_ERROR,
            f"Rubric rules file not found: {src}",
            {"rules_path": str(src)},
        )
    raw_text = src.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Failed to parse rubric rules file {src}: {exc}",
            {"rules_path": str(src)},
        ) from exc
    if not isinstance(data, dict):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Rubric rules file {src} must decode to a YAML/JSON object.",
            {"rules_path": str(src)},
        )
    try:
        return RubricRuleSet.model_validate(data)
    except (ValidationError, ValueError) as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Invalid rubric rules schema in {src}: {exc}",
            {"rules_path": str(src)},
        ) from exc


def apply_rubric_rules(
    checkpoints: Sequence[CheckpointRecordV1],
    rules: RubricRuleSet,
) -> tuple[list[CheckpointRecordV1], int]:
    """Enrich checkpoints deterministically without mutating inputs; returns ``(enriched, matched_count)``."""
    # Re-validate defensively so callers bypassing Pydantic via model_construct still fail closed.
    try:
        top_error_patterns = _validate_tool_error_patterns(
            rules.tool_error_patterns, field_name="tool_error_patterns"
        )
    except (ValueError, re.error) as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"RubricRuleSet has invalid or unsafe tool_error_patterns: {exc}",
            {"field": "tool_error_patterns"},
        ) from exc
    try:
        top_ignored_tools = _validate_str_sequence(
            rules.ignored_tool_names, field_name="ignored_tool_names"
        )
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"RubricRuleSet has invalid ignored_tool_names: {exc}",
            {"field": "ignored_tool_names"},
        ) from exc

    compiled_rules: list[tuple[RubricRuleSpec, Any, list[str], list[str]]] = []
    for rule in rules.rules:
        compiled_pat: Any = None
        if rule.prompt_regex is not None:
            try:
                compiled_pat = compile_safe_regex(
                    rule.prompt_regex, flags=re.IGNORECASE
                )
            except (ValueError, re.error) as exc:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"Rule {rule.rule_id!r} has invalid or unsafe prompt_regex: {exc}",
                    {"rule_id": rule.rule_id},
                ) from exc
        try:
            rule_error_patterns = _validate_tool_error_patterns(
                rule.tool_error_patterns, field_name="tool_error_patterns"
            )
        except (ValueError, re.error) as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Rule {rule.rule_id!r} has invalid or unsafe tool_error_patterns: {exc}",
                {"rule_id": rule.rule_id, "field": "tool_error_patterns"},
            ) from exc
        try:
            rule_ignored_tools = _validate_str_sequence(
                rule.ignored_tool_names, field_name="ignored_tool_names"
            )
        except ValueError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Rule {rule.rule_id!r} has invalid ignored_tool_names: {exc}",
                {"rule_id": rule.rule_id, "field": "ignored_tool_names"},
            ) from exc
        for tool_name, schema in rule.expected_tool_arg_schemas.items():
            try:
                _validate_tool_arg_schema(tool_name, schema)
            except ValueError as exc:
                raise AgentHarnessError.from_code(
                    ErrorCode.INVALID_SCHEMA,
                    f"Rule {rule.rule_id!r} has invalid expected_tool_arg_schemas: {exc}",
                    {"rule_id": rule.rule_id, "tool_name": tool_name},
                ) from exc
        rule_overlap = sorted(
            set(rule.forbidden_tools)
            & (set(rule.expected_tools or ()) | set(rule.add_expected_tools))
        )
        if rule_overlap:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Rule {rule.rule_id!r} has overlapping expected_tools and forbidden_tools: {rule_overlap}.",
                {"rule_id": rule.rule_id, "overlap": rule_overlap},
            )
        compiled_rules.append(
            (rule, compiled_pat, rule_error_patterns, rule_ignored_tools)
        )

    has_top_level_hooks = bool(top_error_patterns or top_ignored_tools)
    enriched: list[CheckpointRecordV1] = []
    matched_count = 0

    for cp in checkpoints:
        incumbent_tools: set[str] = set(cp.expected_tools) | {
            tag[5:]
            for tag in cp.surface_tags
            if tag.startswith("tool:") and len(tag) > 5
        }
        prompt_text = _extract_checkpoint_prompt_text(cp.messages)
        haystack = (
            prompt_text
            if len(prompt_text) <= DEFAULT_MAX_REGEX_INPUT_LENGTH
            else prompt_text[-DEFAULT_MAX_REGEX_INPUT_LENGTH:]
        )

        expected_tools = list(cp.expected_tools)
        allowed_tools = list(cp.allowed_tools)
        forbidden_tools = list(cp.forbidden_tools)
        should_trigger_skill = cp.should_trigger_skill
        surface_tags = list(cp.surface_tags)
        expected_tool_arg_schemas = copy.deepcopy(cp.expected_tool_arg_schemas)
        metadata = copy.deepcopy(cp.metadata)
        matched_rule_ids: list[str] = []
        matched_error_patterns: list[str] = []
        matched_ignored_tools: list[str] = []

        for (
            rule,
            compiled_pat,
            rule_error_patterns,
            rule_ignored_tools,
        ) in compiled_rules:
            if rule.slice_id is not None and cp.slice_id != rule.slice_id:
                continue
            if rule.match_surface_tags and not (
                set(rule.match_surface_tags) & set(surface_tags)
            ):
                continue
            if rule.match_tools and not (set(rule.match_tools) & incumbent_tools):
                continue
            if compiled_pat is not None:
                try:
                    if safe_regex_search(compiled_pat, haystack) is None:
                        continue
                except ValueError as exc:
                    raise AgentHarnessError.from_code(
                        ErrorCode.INVALID_SCHEMA,
                        f"Rule {rule.rule_id!r} regex matching failed: {exc}",
                        {"rule_id": rule.rule_id, "checkpoint_id": cp.checkpoint_id},
                    ) from exc

            matched_rule_ids.append(rule.rule_id)

            if rule.expected_tools is not None:
                expected_tools = list(dict.fromkeys(rule.expected_tools))
                allowed_tools = list(dict.fromkeys(rule.expected_tools))
            if rule.add_expected_tools:
                expected_tools = list(
                    dict.fromkeys([*expected_tools, *rule.add_expected_tools])
                )
                allowed_tools = list(
                    dict.fromkeys([*allowed_tools, *rule.add_expected_tools])
                )
            if rule.forbidden_tools:
                forbidden_tools = list(
                    dict.fromkeys([*forbidden_tools, *rule.forbidden_tools])
                )
            if rule.should_trigger_skill is not None:
                should_trigger_skill = rule.should_trigger_skill
            if rule.add_surface_tags:
                surface_tags = list(
                    dict.fromkeys([*surface_tags, *rule.add_surface_tags])
                )
            for tool_name, schema in rule.expected_tool_arg_schemas.items():
                expected_tool_arg_schemas[tool_name] = _merge_json_schemas(
                    expected_tool_arg_schemas.get(tool_name), schema
                )
            if rule_error_patterns:
                matched_error_patterns.extend(rule_error_patterns)
            if rule_ignored_tools:
                matched_ignored_tools.extend(rule_ignored_tools)

        if not matched_rule_ids and not has_top_level_hooks:
            enriched.append(cp.model_copy(deep=True))
            continue

        if overlap := sorted(
            set(forbidden_tools) & (set(expected_tools) | set(allowed_tools))
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Rubric rules {matched_rule_ids!r} produced overlapping forbidden_tools and "
                f"expected_tools/allowed_tools on checkpoint {cp.checkpoint_id!r}: {overlap}.",
                {
                    "checkpoint_id": cp.checkpoint_id,
                    "overlap": overlap,
                    "matched_rules": matched_rule_ids,
                },
            )

        if matched_rule_ids:
            existing_matched = metadata.get("matched_rules")
            prior_ids = (
                [str(x) for x in existing_matched]
                if isinstance(existing_matched, list)
                else []
            )
            metadata["matched_rules"] = list(
                dict.fromkeys([*prior_ids, *matched_rule_ids])
            )

        prior_patterns = _extract_metadata_str_list(metadata, "tool_error_patterns")
        prior_ignored = _extract_metadata_str_list(metadata, "ignored_tool_names")
        merged_patterns = list(
            dict.fromkeys(
                [*prior_patterns, *top_error_patterns, *matched_error_patterns]
            )
        )
        merged_ignored = list(
            dict.fromkeys([*prior_ignored, *top_ignored_tools, *matched_ignored_tools])
        )
        if merged_patterns:
            metadata["tool_error_patterns"] = merged_patterns
        if merged_ignored:
            metadata["ignored_tool_names"] = merged_ignored

        payload = cp.model_dump(mode="python")
        payload.update(
            {
                "expected_tools": expected_tools,
                "allowed_tools": allowed_tools,
                "forbidden_tools": forbidden_tools,
                "should_trigger_skill": should_trigger_skill,
                "surface_tags": surface_tags,
                "expected_tool_arg_schemas": expected_tool_arg_schemas,
                "metadata": metadata,
            }
        )
        try:
            enriched.append(CheckpointRecordV1.model_validate(payload))
        except (ValidationError, ValueError) as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Enriched checkpoint {cp.checkpoint_id!r} failed validation: {exc}",
                {"checkpoint_id": cp.checkpoint_id, "matched_rules": matched_rule_ids},
            ) from exc
        matched_count += 1

    return enriched, matched_count


__all__ = [
    "RULES_SCHEMA_MAJOR",
    "DEFAULT_RULES_SCHEMA_VERSION",
    "RubricRuleSpec",
    "RubricRuleSet",
    "load_rubric_rules",
    "apply_rubric_rules",
]
