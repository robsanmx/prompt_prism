"""
YAML/JSON configuration and LLM client loaders for PromptPrism test set generation.

Supports:
- Loading binary/general Factor definitions (`factors.yaml` / `factors.json`) via Pydantic schemas
- Loading PromptTemplate definitions (`template.yaml` / `template.json`) via Pydantic schemas
- Loading optional seed example files (`.jsonl`, `.json`, `.yaml`, `.csv`)
- Resolving `--client module:callable` (core) and optional `--model <name>` via LiteLLM (`cloud` extra)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..core.factors import Factor, FactorSet, FactorType
from ..core.llm import LLMClient
from ..runner.client import LiteLLMClient
from ..runner.loader import load_client_from_spec as _runner_load_client_from_spec
from ..runner.loader import resolve_cli_client as _runner_resolve_cli_client
from ..template.composer import PromptSection, PromptTemplate, TemplateMode

_VALID_CLAUSE_ROLES = frozenset({"conditional_rule", "global_scaffold"})
_BINARY_SHORTHAND_KEYS = frozenset(
    {
        "level_0",
        "level_1",
        "level_0_content",
        "level_1_content",
        "level_0_name",
        "level_1_name",
    }
)


def _load_yaml_or_json(path: Union[str, Path]) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    try:
        if file_path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError(
            f"Failed to parse configuration file '{file_path}': {exc}"
        ) from exc
    if data is None:
        raise ValueError(f"Configuration file is empty: {file_path}")
    return data


def _coerce_factor_type(raw: Any) -> FactorType:
    if isinstance(raw, FactorType):
        return raw
    if isinstance(raw, str):
        try:
            return FactorType(raw.strip().lower())
        except ValueError as exc:
            valid = sorted(ft.value for ft in FactorType)
            raise ValueError(
                f"Invalid factor_type {raw!r}; expected one of {valid}."
            ) from exc
    raise ValueError(f"Invalid factor_type {raw!r}; expected string or FactorType.")


def _reject_bool_int(val: Any, field_name: str) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Field '{field_name}' must be an integer, got bool.")
    return int(val)


class _FactorEntrySchema(BaseModel):
    """Strict Pydantic schema for a single factor entry in YAML/JSON."""

    model_config = ConfigDict(extra="forbid")

    id: Optional[Union[str, int]] = None
    name: str
    description: Optional[str] = None
    position: Optional[int] = None
    factor_type: Optional[FactorType] = None
    metadata: Optional[Dict[str, Any]] = None
    default_level_code: Optional[int] = None
    clause_role: Optional[str] = None
    levels: Optional[List[Any]] = None
    level_0: Any = None
    level_1: Any = None
    level_0_content: Any = None
    level_1_content: Any = None
    level_0_name: Optional[str] = None
    level_1_name: Optional[str] = None

    @field_validator("id", mode="before")
    @classmethod
    def _validate_id(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("Factor 'id' must be a string or integer, got bool.")
        return str(v).strip()

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Factor requires a non-empty string 'name'.")
        return v.strip()

    @field_validator("factor_type", mode="before")
    @classmethod
    def _validate_factor_type(cls, v: Any) -> Optional[FactorType]:
        if v is None:
            return None
        return _coerce_factor_type(v)

    @field_validator("position", mode="before")
    @classmethod
    def _validate_position(cls, v: Any) -> Optional[int]:
        return _reject_bool_int(v, "position")

    @field_validator("default_level_code", mode="before")
    @classmethod
    def _validate_default_level_code(cls, v: Any) -> Optional[int]:
        return _reject_bool_int(v, "default_level_code")

    @model_validator(mode="after")
    def _validate_entry(self) -> _FactorEntrySchema:
        fields_set = self.model_fields_set
        has_levels = "levels" in fields_set and self.levels is not None
        shorthand_used = fields_set & _BINARY_SHORTHAND_KEYS
        if has_levels and shorthand_used:
            raise ValueError(
                f"Factor {self.name!r} specifies both 'levels' and binary shorthand keys "
                f"({sorted(shorthand_used)})."
            )
        if "level_0" in fields_set and "level_0_content" in fields_set:
            raise ValueError(
                f"Factor {self.name!r} specifies both 'level_0' and 'level_0_content'."
            )
        if "level_1" in fields_set and "level_1_content" in fields_set:
            raise ValueError(
                f"Factor {self.name!r} specifies both 'level_1' and 'level_1_content'."
            )

        meta = dict(self.metadata) if self.metadata is not None else {}
        if self.clause_role is not None:
            role_str = self.clause_role.strip()
            if role_str not in _VALID_CLAUSE_ROLES:
                raise ValueError(
                    f"Factor {self.name!r} has invalid clause_role {self.clause_role!r}; "
                    f"expected one of {sorted(_VALID_CLAUSE_ROLES)}."
                )
            meta["clause_role"] = role_str
        elif "clause_role" in meta:
            role_str = str(meta["clause_role"]).strip()
            if role_str not in _VALID_CLAUSE_ROLES:
                raise ValueError(
                    f"Factor {self.name!r} has invalid metadata.clause_role "
                    f"{meta['clause_role']!r}; expected one of {sorted(_VALID_CLAUSE_ROLES)}."
                )
            meta["clause_role"] = role_str
        self.metadata = meta
        return self

    def to_factor(self) -> Factor:
        fid = "" if self.id is None else str(self.id)
        meta = dict(self.metadata or {})
        fields_set = self.model_fields_set

        if "levels" in fields_set and self.levels is not None:
            kwargs: Dict[str, Any] = {
                "id": fid,
                "name": self.name,
                "levels": self.levels,
                "description": self.description,
                "metadata": meta,
            }
            if self.factor_type is not None:
                kwargs["factor_type"] = self.factor_type
            if self.position is not None:
                kwargs["position"] = self.position
            if self.default_level_code is not None:
                kwargs["default_level_code"] = self.default_level_code
            return Factor(**kwargs)

        raw_l0 = (
            self.level_0_content if "level_0_content" in fields_set else self.level_0
        )
        raw_l1 = (
            self.level_1_content if "level_1_content" in fields_set else self.level_1
        )
        bin_kwargs: Dict[str, Any] = {
            "name": self.name,
            "level_0_content": "" if raw_l0 is None else raw_l0,
            "level_1_content": "" if raw_l1 is None else raw_l1,
            "id": fid,
            "description": self.description,
            "level_0_name": "Off" if self.level_0_name is None else self.level_0_name,
            "level_1_name": "On" if self.level_1_name is None else self.level_1_name,
            "factor_type": (
                FactorType.SECTION if self.factor_type is None else self.factor_type
            ),
            "metadata": meta,
        }
        # Only pass position when explicitly specified in YAML so binary factors
        # do not fabricate position=idx and collide with PromptTemplate.from_factors().
        if self.position is not None:
            bin_kwargs["position"] = self.position
        factor = Factor.binary(**bin_kwargs)
        if self.default_level_code is not None:
            factor.default_level_code = self.default_level_code
        return factor


class _FactorsFileSchema(BaseModel):
    """Strict Pydantic schema for a factors YAML/JSON file."""

    model_config = ConfigDict(extra="forbid")

    factors: List[_FactorEntrySchema] = Field(min_length=1)


class _PromptSectionSchema(BaseModel):
    """Strict Pydantic schema for a PromptSection entry in template YAML/JSON."""

    model_config = ConfigDict(extra="forbid")

    id: str
    factor_id: Optional[str] = None
    content: Optional[str] = ""
    role: Optional[str] = None
    position: Optional[int] = 0
    prefix: Optional[str] = ""
    suffix: Optional[str] = ""
    is_active: Optional[bool] = True
    interpolate: Optional[bool] = False
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    name: Optional[str] = None
    messages_key: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    @field_validator("position", mode="before")
    @classmethod
    def _validate_position(cls, v: Any) -> Optional[int]:
        return _reject_bool_int(v, "position")

    def to_prompt_section(self) -> PromptSection:
        return PromptSection(
            id=self.id,
            factor_id=self.factor_id,
            content="" if self.content is None else self.content,
            role=self.role,
            position=0 if self.position is None else self.position,
            prefix="" if self.prefix is None else self.prefix,
            suffix="" if self.suffix is None else self.suffix,
            is_active=True if self.is_active is None else self.is_active,
            interpolate=False if self.interpolate is None else self.interpolate,
            tool_call_id=self.tool_call_id,
            tool_calls=self.tool_calls,
            name=self.name,
            messages_key=self.messages_key,
            metadata={} if self.metadata is None else dict(self.metadata),
        )


class _TemplateFileSchema(BaseModel):
    """Strict Pydantic schema for template YAML/JSON files (direct or shorthand)."""

    model_config = ConfigDict(extra="forbid")

    sections: Optional[List[_PromptSectionSchema]] = None
    master_template: Optional[str] = None
    system_prompt: Optional[str] = None
    data_template: Optional[str] = None
    default_role: Optional[str] = None
    delimiter: Optional[str] = None
    mode: Optional[TemplateMode] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None

    @model_validator(mode="after")
    def _validate_template_mode_fields(self) -> _TemplateFileSchema:
        has_sections = "sections" in self.model_fields_set and self.sections is not None
        has_master = self.master_template is not None
        has_direct = has_sections or has_master
        has_shorthand = bool(self.model_fields_set & {"system_prompt", "data_template"})

        if has_direct and has_shorthand:
            raise ValueError(
                "Template file mixes direct ('sections'/'master_template') and "
                "shorthand ('system_prompt'/'data_template') fields."
            )
        if self.sections and self.master_template is not None:
            raise ValueError(
                "Template file cannot specify both 'sections' and 'master_template'."
            )
        if not has_direct and not has_shorthand:
            raise ValueError(
                "Template file must specify 'sections', 'master_template', or "
                "'system_prompt'/'data_template'."
            )
        return self


def load_factors_file(path: Union[str, Path]) -> FactorSet:
    """Load a `FactorSet` from a YAML or JSON file validated via strict Pydantic schemas.

    Accepts either a top-level list of factor definitions or a mapping with a
    `"factors"` list. Each factor maps 1:1 to `Factor.binary(...)` (supporting
    `level_0`/`level_0_content`, `level_1`/`level_1_content`, `level_0_name`,
    `level_1_name`, and optional `clause_role`) or full `Factor(levels=[...])`.
    """
    raw = _load_yaml_or_json(path)
    if isinstance(raw, list):
        payload: Dict[str, Any] = {"factors": raw}
    elif isinstance(raw, dict):
        payload = raw
    else:
        raise ValueError(
            f"Factors file '{path}' must contain a list of factors or a mapping with 'factors'."
        )

    parsed = _FactorsFileSchema.model_validate(payload)
    factors = [entry.to_factor() for entry in parsed.factors]
    return FactorSet(factors)


def load_template_file(
    path: Union[str, Path],
    *,
    factors: Optional[Union[FactorSet, Sequence[Factor]]] = None,
) -> PromptTemplate:
    """Load a `PromptTemplate` from a YAML or JSON file validated via strict Pydantic schemas.

    Supports three schemas:
    1. Canonical `PromptTemplate.to_dict()` / `from_dict()` format (`sections`, `default_role`, `delimiter`, `mode`).
    2. Jinja2 `master_template` format (`master_template`, optional `default_role`, `delimiter`, `mode`).
    3. Convenience `PromptTemplate.from_factors()` shorthand (`system_prompt`, `data_template`),
       which requires `factors` to be provided.
    """
    raw = _load_yaml_or_json(path)
    if not isinstance(raw, dict):
        raise ValueError(
            f"Template file '{path}' must contain a YAML/JSON mapping, got {type(raw).__name__}."
        )

    cfg = _TemplateFileSchema.model_validate(raw)
    default_role = "user" if cfg.default_role is None else cfg.default_role
    delimiter = "\n\n" if cfg.delimiter is None else cfg.delimiter
    mode: TemplateMode = "auto" if cfg.mode is None else cfg.mode

    has_shorthand = bool(cfg.model_fields_set & {"system_prompt", "data_template"})
    if has_shorthand:
        if factors is None:
            raise ValueError(
                f"Template file '{path}' uses 'system_prompt'/'data_template' shorthand, "
                "which requires factors to be supplied."
            )
        tmpl = PromptTemplate.from_factors(
            factors,
            system_prompt=cfg.system_prompt,
            data_template=cfg.data_template,
            mode=mode,
            tools=cfg.tools,
            tool_choice=cfg.tool_choice,
        )
        tmpl.default_role = default_role
        tmpl.delimiter = delimiter
        return tmpl

    if cfg.master_template is not None:
        return PromptTemplate(
            master_template=cfg.master_template,
            default_role=default_role,
            delimiter=delimiter,
            mode=mode,
            tools=cfg.tools,
            tool_choice=cfg.tool_choice,
        )

    sections = [sec.to_prompt_section() for sec in (cfg.sections or [])]
    return PromptTemplate(
        sections=sections,
        default_role=default_role,
        delimiter=delimiter,
        mode=mode,
        tools=cfg.tools,
        tool_choice=cfg.tool_choice,
    )


def load_seed_examples_file(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load optional seed examples from `.jsonl`, `.json`, `.yaml`/`.yml`, or `.csv`."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Seed examples file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        try:
            rows: List[Any] = [
                json.loads(line)
                for line in file_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse JSONL seed examples file '{file_path}': {exc}"
            ) from exc
    elif suffix == ".csv":
        df = pd.read_csv(file_path)
        rows = [
            {k: (None if pd.isna(v) else v) for k, v in rec.items()}
            for rec in df.to_dict(orient="records")
        ]
    else:
        raw = _load_yaml_or_json(file_path)
        if isinstance(raw, list):
            rows = raw
        elif isinstance(raw, dict):
            if isinstance(raw.get("examples"), list):
                rows = raw["examples"]
            elif isinstance(raw.get("seeds"), list):
                rows = raw["seeds"]
            else:
                raise ValueError(
                    f"Seed examples file '{file_path}' mapping must contain 'examples' or 'seeds' list."
                )
        else:
            raise ValueError(
                f"Seed examples file '{file_path}' must contain a list of example dicts."
            )

    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(
                f"Seed example #{idx} in '{file_path}' must be an object/mapping, got {type(row).__name__}."
            )
        out.append(dict(row))
    return out


def load_client_from_spec(spec: str) -> LLMClient:
    """Deprecated alias for :func:`prompt_prism.runner.loader.load_client_from_spec`.

    Scheduled for removal in v3.0.0.
    """
    warnings.warn(
        "prompt_prism.testgen.loaders.load_client_from_spec is deprecated and will be "
        "removed in v3.0.0; import from prompt_prism.runner.loader instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _runner_load_client_from_spec(spec)


def resolve_cli_client(
    *,
    client_spec: Optional[str] = None,
    model: Optional[str] = None,
    role: str = "generator",
    temperature: Optional[float] = None,
) -> LLMClient:
    """Deprecated alias for :func:`prompt_prism.runner.loader.resolve_cli_client`.

    Scheduled for removal in v3.0.0.
    """
    warnings.warn(
        "prompt_prism.testgen.loaders.resolve_cli_client is deprecated and will be "
        "removed in v3.0.0; import from prompt_prism.runner.loader instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _runner_resolve_cli_client(
        client_spec=client_spec,
        model=model,
        role=role,
        temperature=temperature,
    )


__all__ = [
    "LiteLLMClient",
    "load_client_from_spec",
    "load_factors_file",
    "load_seed_examples_file",
    "load_template_file",
    "resolve_cli_client",
]
