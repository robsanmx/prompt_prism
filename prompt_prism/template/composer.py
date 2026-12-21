"""
Modular Prompt Composition & Templating Engine for Design of Experiments.
"""

from __future__ import annotations

import copy
import functools
import json
import keyword
import string
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Union

import jinja2
from jinja2 import meta as jinja2_meta
from jinja2.sandbox import ImmutableSandboxedEnvironment
from pydantic import BaseModel, Field

from ..core.factors import (
    VALID_FIELD_STYLES,
    Factor,
    FactorSet,
    format_framed_fields,
)
from ..core.models import RunConfig
from ..core.schema import canonical_json_sha256

TemplateMode = Literal["auto", "text", "chat"]

_SANDBOX_ENV = ImmutableSandboxedEnvironment(
    undefined=jinja2.StrictUndefined,
)

_JINJA_RESERVED_IDENTIFIERS = frozenset(
    {
        "true",
        "false",
        "none",
        "and",
        "or",
        "not",
        "in",
        "is",
        "if",
        "else",
        "elif",
        "endif",
        "for",
        "endfor",
        "block",
        "endblock",
        "extends",
        "include",
        "import",
        "from",
        "macro",
        "endmacro",
        "set",
        "endset",
        "with",
        "endwith",
        "loop",
        "self",
        "super",
    }
)


@functools.lru_cache(maxsize=512)
def _compile_template(source: str) -> jinja2.Template:
    """Compile and cache a Jinja2 template in an immutable sandbox with StrictUndefined."""
    return _SANDBOX_ENV.from_string(source)


def _validate_input_field_identifier(field_name: Any) -> str:
    """Validate that an input field name is a safe Jinja2 / Python identifier."""
    if (
        not isinstance(field_name, str)
        or not field_name.isidentifier()
        or keyword.iskeyword(field_name)
        or field_name.lower() in _JINJA_RESERVED_IDENTIFIERS
    ):
        raise ValueError(
            f"Invalid input_fields entry {field_name!r}: "
            "each field name must be a valid non-reserved Jinja2/Python identifier."
        )
    return field_name


def _extract_template_variables(raw_text: str, *, strict: bool = False) -> Set[str]:
    """Extract undeclared placeholder variable names from Jinja2 or `string.Template` text."""
    if not raw_text:
        return set()
    if "{{" in raw_text or "{%" in raw_text:
        try:
            parsed = _SANDBOX_ENV.parse(raw_text)
            return set(jinja2_meta.find_undeclared_variables(parsed))
        except jinja2.TemplateSyntaxError:
            if strict:
                raise
            return set()
    if "$" in raw_text:
        return set(string.Template(raw_text).get_identifiers())
    return set()


_OPTIONAL_SECTION_KEYS = frozenset(
    {"tool_call_id", "tool_calls", "name", "messages_key"}
)


def _validate_and_copy_tools(
    tools: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Validate and deep-copy an OpenAI-compatible ``tools[]`` schema list verbatim.

    Never compiles or interpolates Jinja2 templates inside tool schemas.
    """
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise TypeError(
            f"tools must be a sequence of tool schema dicts, got {type(tools).__name__}."
        )
    validated: List[Dict[str, Any]] = []
    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise TypeError(f"tools[{idx}] must be a dict, got {type(tool).__name__}.")
        if tool.get("type") == "function" and "function" in tool:
            fn_spec = tool["function"]
            if (
                not isinstance(fn_spec, dict)
                or not isinstance(fn_spec.get("name"), str)
                or not fn_spec["name"].strip()
            ):
                raise ValueError(
                    f"tools[{idx}]['function'] must be a dict with a non-empty string 'name'."
                )
        validated.append(copy.deepcopy(tool))
    return validated


def _is_tool_schema_list(value: Any) -> bool:
    """Return True if ``value`` looks like a non-empty list of OpenAI tool schema dicts."""
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(
            isinstance(item, dict) and ("function" in item or "type" in item)
            for item in value
        )
    )


def _is_mergeable_plain_message(msg: Dict[str, Any]) -> bool:
    """Return True only for plain text messages that may be concatenated when consecutive."""
    return (
        msg.get("role") not in ("tool", "function")
        and set(msg.keys()) == {"role", "content"}
        and isinstance(msg.get("content"), str)
    )


class PromptSection(BaseModel):
    """
    A modular section of a prompt that can be toggled, varied, or conditioned on a factor.

    Attributes:
        id: Section identifier (e.g. 'persona', 'task', 'examples', 'constraints').
        factor_id: Optional ID or name of the Factor controlling this section.
        content: Default content or template string if not overridden by factor levels.
        role: Message role ('system', 'user', 'assistant', 'tool') for chat completion models.
        position: Ordering position (lower numbers appear earlier in prompt).
        prefix: Optional prefix (e.g., '### INSTRUCTIONS:\\n').
        suffix: Optional suffix (e.g., '\\n').
        is_active: Whether section is active regardless of factors.
        interpolate: Whether Jinja2 interpolation is enabled for this section (default False).
        tool_call_id: Optional tool call ID for ``role='tool'`` messages.
        tool_calls: Optional structured OpenAI-compatible ``tool_calls`` list for ``role='assistant'``.
        name: Optional tool/function name for ``role='tool'`` / ``role='function'`` messages.
        messages_key: Optional dataset key supplying a structured multi-turn ``messages[]`` list.
    """

    id: str
    factor_id: Optional[str] = None
    content: str = ""
    role: Optional[str] = (
        None  # 'system', 'user', 'assistant', 'tool', or None for text template
    )
    position: int = 0
    prefix: str = ""
    suffix: str = ""
    is_active: bool = True
    interpolate: bool = False
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    name: Optional[str] = None
    messages_key: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if (
            self.interpolate
            and self.content
            and ("{{" in self.content or "{%" in self.content)
        ):
            _compile_template(self.content)

    def render(
        self,
        factor_level_content: Optional[Any] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Render this section, executing sandboxed Jinja2 only when ``interpolate=True``."""
        raw_text = (
            str(factor_level_content)
            if factor_level_content is not None
            else self.content
        )
        if not raw_text.strip():
            return ""

        if self.interpolate and ("{{" in raw_text or "{%" in raw_text):
            tmpl = _compile_template(raw_text)
            raw_text = tmpl.render(**(data or {}))

        rendered = raw_text.strip()
        if rendered:
            if self.prefix:
                rendered = f"{self.prefix}{rendered}"
            if self.suffix:
                rendered = f"{rendered}{self.suffix}"
        return rendered


class PromptTemplate:
    """
    A template containing multiple modular sections or a sandboxed Jinja2 master template.
    """

    def __init__(
        self,
        sections: Optional[Sequence[PromptSection]] = None,
        master_template: Optional[str] = None,
        default_role: str = "user",
        delimiter: str = "\n\n",
        mode: TemplateMode = "auto",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ):
        if mode not in ("auto", "text", "chat"):
            raise ValueError(
                f"PromptTemplate mode must be 'auto', 'text', or 'chat', got {mode!r}."
            )
        section_list = list(sections or [])
        if section_list and master_template is not None:
            raise ValueError(
                "PromptTemplate cannot specify both 'sections' and 'master_template'."
            )
        self.sections: List[PromptSection] = section_list
        self.master_template: Optional[str] = master_template
        self.default_role = default_role
        self.delimiter = delimiter
        self.mode: TemplateMode = mode
        self.tools: Optional[List[Dict[str, Any]]] = (
            _validate_and_copy_tools(tools) if tools is not None else None
        )
        self.tool_choice: Optional[Any] = (
            copy.deepcopy(tool_choice) if tool_choice is not None else None
        )
        self._compiled_master: Optional[jinja2.Template] = (
            _compile_template(master_template) if master_template is not None else None
        )

    @property
    def resolved_mode(self) -> Literal["text", "chat"]:
        """Resolve effective rendering mode ('text' or 'chat')."""
        if self.mode in ("text", "chat"):
            return self.mode
        if self.master_template is not None:
            return "text"
        if self.tools is not None:
            return "chat"
        if any(
            sec.role is not None or sec.messages_key is not None
            for sec in self.sections
        ):
            return "chat"
        return "text"

    def add_section(
        self,
        id: str,
        factor_id: Optional[str] = None,
        content: str = "",
        role: Optional[str] = None,
        position: Optional[int] = None,
        prefix: str = "",
        suffix: str = "",
        interpolate: bool = False,
        *,
        tool_call_id: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        name: Optional[str] = None,
        messages_key: Optional[str] = None,
    ) -> PromptSection:
        """
        Add a section to the prompt template.

        When ``mode="auto"`` (default), setting an explicit ``role`` on any section switches
        rendering to chat messages; set ``mode="text"`` or ``mode="chat"`` to override explicitly.
        """
        if self.master_template is not None:
            raise ValueError(
                "Cannot call add_section() on a PromptTemplate that defines 'master_template'."
            )
        if position is not None:
            pos = position
        elif self.sections:
            pos = max(s.position for s in self.sections) + 1
        else:
            pos = 0
        sec = PromptSection(
            id=id,
            factor_id=factor_id,
            content=content,
            role=role,
            position=pos,
            prefix=prefix,
            suffix=suffix,
            interpolate=interpolate,
            tool_call_id=tool_call_id,
            tool_calls=copy.deepcopy(tool_calls) if tool_calls is not None else None,
            name=name,
            messages_key=messages_key,
        )
        self.sections.append(sec)
        self.sections.sort(key=lambda s: s.position)
        return sec

    @classmethod
    def from_factors(
        cls,
        factors: Union[FactorSet, Sequence[Factor]],
        system_prompt: Optional[str] = None,
        data_template: Optional[str] = None,
        *,
        mode: TemplateMode = "auto",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> PromptTemplate:
        """
        Convenience constructor: creates a PromptTemplate directly from a set of Factors.
        Each Factor becomes a literal (``interpolate=False``) PromptSection controlled by that Factor,
        while ``data_template`` becomes an interpolated ``data_payload`` section placed at the end.
        """
        template = cls(mode=mode, tools=tools, tool_choice=tool_choice)
        pos = 0
        if system_prompt:
            template.add_section(
                id="system_static",
                content=system_prompt,
                role="system",
                position=pos,
                interpolate=False,
            )
            pos += 1

        for factor in factors:
            sec_pos = factor.position if factor.position is not None else pos
            template.add_section(
                id=factor.name,
                factor_id=factor.id or factor.name,
                position=sec_pos,
                interpolate=False,
            )
            pos += 1

        if data_template:
            max_pos = max((s.position for s in template.sections), default=-1)
            template.add_section(
                id="data_payload",
                content=data_template,
                position=max_pos + 1,
                interpolate=True,
            )

        return template

    @classmethod
    def structured_chat(
        cls,
        factors: Union[FactorSet, Sequence[Factor]],
        *,
        system_prompt: Optional[str] = None,
        input_fields: Optional[Sequence[str]] = None,
        data_template: Optional[str] = None,
        field_style: str = "xml",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> PromptTemplate:
        """Build a perturbation-resilient structured chat PromptTemplate.

        Places ``system_prompt`` and non-demo instruction factors in ``role='system'``,
        emits demo factors (``metadata['is_demo']=True`` or list-of-turns content) as
        native alternating ``user``/``assistant`` chat turns with ``interpolate=False``,
        and frames task inputs in explicit XML (``<field>{{ field }}</field>``),
        bracket (``[[ ## field ## ]]``), or plain (``field: {{ field }}``) delimiters
        in the final interpolated ``role='user'`` turn.
        """
        if field_style not in VALID_FIELD_STYLES:
            raise ValueError(
                f"field_style must be 'xml', 'brackets', or 'plain', got {field_style!r}"
            )
        template = cls(
            default_role="user",
            mode="chat",
            tools=tools,
            tool_choice=tool_choice,
        )
        pos = 0
        if system_prompt:
            template.add_section(
                id="system_static",
                content=system_prompt,
                role="system",
                position=pos,
                interpolate=False,
            )
            pos += 1

        demo_factors: List[Factor] = []
        inst_factors: List[Factor] = []
        for factor in factors:
            is_demo = bool(factor.metadata.get("is_demo")) or any(
                isinstance(lvl.content, list) for lvl in factor.levels
            )
            if is_demo:
                demo_factors.append(factor)
            else:
                inst_factors.append(factor)

        for factor in inst_factors:
            sec_role = str(factor.metadata.get("role") or "system")
            template.add_section(
                id=factor.name,
                factor_id=factor.id or factor.name,
                role=sec_role,
                position=pos,
                interpolate=False,
            )
            pos += 1

        for factor in demo_factors:
            template.add_section(
                id=factor.name,
                factor_id=factor.id or factor.name,
                role="user",
                position=pos,
                interpolate=False,
            )
            pos += 1

        if data_template is not None:
            payload_tmpl: Optional[str] = data_template
        elif input_fields:
            validated_fields = [
                _validate_input_field_identifier(fld) for fld in input_fields
            ]
            payload_tmpl = format_framed_fields(
                [(fld, f"{{{{ {fld} }}}}") for fld in validated_fields],
                field_style=field_style,
            )
        else:
            payload_tmpl = None

        if payload_tmpl:
            max_pos = max((s.position for s in template.sections), default=-1)
            template.add_section(
                id="data_payload",
                content=payload_tmpl,
                role="user",
                position=max_pos + 1,
                interpolate=True,
            )

        return template

    @classmethod
    def agent_chat(
        cls,
        factors: Union[FactorSet, Sequence[Factor]] = (),
        *,
        system_prompt: Optional[str] = None,
        messages_key: str = "messages",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> PromptTemplate:
        """Build a multi-turn agent chat template with literal system clauses,
        structured checkpoint ``messages[]`` passthrough, and non-interpolated ``tools[]``.
        """
        template = cls(
            default_role="user",
            mode="chat",
            tools=tools,
            tool_choice=tool_choice,
        )
        pos = 0
        if system_prompt:
            template.add_section(
                id="system_static",
                content=system_prompt,
                role="system",
                position=pos,
                interpolate=False,
            )
            pos += 1
        for factor in factors:
            sec_role = str(factor.metadata.get("role") or "system")
            template.add_section(
                id=factor.name,
                factor_id=factor.id or factor.name,
                role=sec_role,
                position=pos,
                interpolate=False,
            )
            pos += 1
        template.add_section(
            id="conversation_messages",
            messages_key=messages_key,
            position=pos,
            interpolate=False,
        )
        return template

    def to_dict(self) -> Dict[str, Any]:
        """Serialize template structure to a canonical JSON-compatible dictionary."""
        serialized_sections: List[Dict[str, Any]] = []
        for sec in self.sections:
            raw_sec = sec.model_dump(mode="json")
            for opt_key in _OPTIONAL_SECTION_KEYS:
                if raw_sec.get(opt_key) is None:
                    raw_sec.pop(opt_key, None)
            serialized_sections.append(raw_sec)

        out: Dict[str, Any] = {
            "master_template": self.master_template,
            "default_role": self.default_role,
            "delimiter": self.delimiter,
            "sections": serialized_sections,
        }
        if self.mode != "auto":
            out["mode"] = self.mode
        if self.tools is not None:
            out["tools"] = copy.deepcopy(self.tools)
        if self.tool_choice is not None:
            out["tool_choice"] = copy.deepcopy(self.tool_choice)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PromptTemplate:
        """Reconstruct a PromptTemplate from a dictionary produced by `to_dict()`."""
        sections = [PromptSection(**s) for s in data.get("sections", [])]
        return cls(
            sections=sections,
            master_template=data.get("master_template"),
            default_role=data.get("default_role", "user"),
            delimiter=data.get("delimiter", "\n\n"),
            mode=data.get("mode", "auto"),
            tools=data.get("tools"),
            tool_choice=data.get("tool_choice"),
        )

    def template_sha256(self) -> str:
        """Compute canonical-JSON SHA-256 hash of this PromptTemplate."""
        return canonical_json_sha256(self.to_dict())

    def required_data_variables(
        self,
        factors: Optional[Union[FactorSet, Sequence[Factor]]] = None,
        *,
        include_literal: bool = False,
    ) -> Set[str]:
        """Extract all dataset variable names required to render this template.

        Does not mutate caller ``Factor`` objects and scans multi-turn list contents.
        Handles both ``master_template`` (Jinja2, subtracting factor context keys) and
        section-based templates (Jinja2 and ``string.Template`` ``$var`` placeholders).
        By default skips sections where ``interpolate=False`` so literal text such as
        ``$100`` or ``{{ json }}`` does not produce false-positive variable requirements;
        pass ``include_literal=True`` to scan literal sections as well.
        """
        if isinstance(factors, FactorSet):
            factor_set = factors
        elif factors:
            factor_set = FactorSet([f.model_copy() for f in factors])
        else:
            factor_set = FactorSet()

        factor_context_keys: Set[str] = set()
        for factor in factor_set:
            factor_context_keys.add(factor.name)
            factor_context_keys.add(f"{factor.name}_level")
            factor_context_keys.add(f"{factor.name}_name")
            if factor.id:
                factor_context_keys.add(factor.id)
                factor_context_keys.add(f"{factor.id}_level")

        if self.master_template is not None:
            return (
                _extract_template_variables(self.master_template, strict=True)
                - factor_context_keys
            )

        required: Set[str] = set()
        for sec in self.sections:
            if not sec.is_active:
                continue
            if not sec.interpolate and not include_literal:
                continue
            if sec.factor_id:
                sec_factor = factor_set.get(sec.factor_id)
                if sec_factor is not None:
                    for lvl in sec_factor.levels:
                        if isinstance(lvl.content, str):
                            required.update(
                                _extract_template_variables(
                                    lvl.content, strict=sec.interpolate
                                )
                            )
                        elif isinstance(lvl.content, list):
                            for turn in lvl.content:
                                if isinstance(turn, dict):
                                    turn_content = turn.get("content")
                                    if isinstance(turn_content, str):
                                        required.update(
                                            _extract_template_variables(
                                                turn_content, strict=sec.interpolate
                                            )
                                        )
                elif sec.content:
                    required.update(
                        _extract_template_variables(sec.content, strict=sec.interpolate)
                    )
            elif sec.content:
                required.update(
                    _extract_template_variables(sec.content, strict=sec.interpolate)
                )
        return required


class PromptComposer:
    """
    Compiles full prompts or chat message arrays for specific DoE RunConfigs and input datasets.
    """

    def __init__(
        self,
        template: PromptTemplate,
        factors: Optional[Union[FactorSet, Sequence[Factor]]] = None,
        *,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ):
        self.template = template
        if isinstance(factors, FactorSet):
            self.factors = factors
        elif factors is not None:
            self.factors = FactorSet(factors)
        else:
            self.factors = FactorSet()
        self.tools: Optional[List[Dict[str, Any]]] = (
            _validate_and_copy_tools(tools) if tools is not None else None
        )
        self.tool_choice: Optional[Any] = (
            copy.deepcopy(tool_choice) if tool_choice is not None else None
        )

    @staticmethod
    def _resolve_level_code(factor: Factor, run_config: RunConfig) -> int:
        if factor.id and factor.id in run_config.factor_levels:
            return run_config.factor_levels[factor.id]
        if factor.name in run_config.factor_levels:
            return run_config.factor_levels[factor.name]
        if factor.name in run_config.factor_names:
            return run_config.factor_names[factor.name]
        if factor.id and factor.id in run_config.factor_names:
            return run_config.factor_names[factor.id]
        return factor.default_level_code

    def compose_tools(
        self,
        run_config: Optional[RunConfig] = None,
        data: Optional[Dict[str, Any]] = None,
        *,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Resolve an OpenAI-compatible ``tools[]`` schema list verbatim (zero Jinja interpolation)."""
        if tools is not None:
            return _validate_and_copy_tools(tools)
        if self.tools is not None:
            return copy.deepcopy(self.tools)
        if self.template.tools is not None:
            return copy.deepcopy(self.template.tools)
        if data and _is_tool_schema_list(data.get("tools")):
            return _validate_and_copy_tools(data["tools"])
        return None

    def compose_tool_choice(
        self,
        run_config: Optional[RunConfig] = None,
        data: Optional[Dict[str, Any]] = None,
        *,
        tool_choice: Optional[Any] = None,
    ) -> Optional[Any]:
        """Resolve optional ``tool_choice`` configuration verbatim (zero Jinja interpolation)."""
        if tool_choice is not None:
            return copy.deepcopy(tool_choice)
        if self.tool_choice is not None:
            return copy.deepcopy(self.tool_choice)
        if self.template.tool_choice is not None:
            return copy.deepcopy(self.template.tool_choice)
        if data and "tool_choice" in data and data["tool_choice"] is not None:
            if (
                self.tools is not None
                or self.template.tools is not None
                or _is_tool_schema_list(data.get("tools"))
            ):
                return copy.deepcopy(data["tool_choice"])
        return None

    def compose_request(
        self,
        run_config: RunConfig,
        data: Optional[Dict[str, Any]] = None,
        *,
        messages: Optional[Sequence[Dict[str, Any]]] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Compose a canonical chat request payload containing ``messages`` and optional ``tools``/``tool_choice``."""
        composed_msgs = self.compose_messages(
            run_config=run_config,
            data=data,
            messages=messages,
        )
        payload: Dict[str, Any] = {"messages": composed_msgs}
        resolved_tools = self.compose_tools(
            run_config=run_config,
            data=data,
            tools=tools,
        )
        if resolved_tools is not None:
            payload["tools"] = resolved_tools
        resolved_tool_choice = self.compose_tool_choice(
            run_config=run_config,
            data=data,
            tool_choice=tool_choice,
        )
        if resolved_tool_choice is not None:
            payload["tool_choice"] = resolved_tool_choice
        return payload

    def compose(
        self,
        run_config: RunConfig,
        data: Optional[Dict[str, Any]] = None,
    ) -> Union[str, List[Dict[str, Any]]]:
        """Compose either chat messages or plain text according to ``template.resolved_mode``."""
        if self.template.resolved_mode == "chat":
            return self.compose_messages(run_config=run_config, data=data)
        return self.compose_text(run_config=run_config, data=data)

    def compose_text(
        self,
        run_config: RunConfig,
        data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Compose a single formatted prompt string for a given run configuration.
        """
        data = data or {}

        # If master Jinja2 template is provided
        if self.template.master_template is not None:
            # Build context dict with factor level contents and data
            context: Dict[str, Any] = dict(data)
            for factor in self.factors:
                level_code = self._resolve_level_code(factor, run_config)
                lvl = factor.get_level(level_code)
                context[factor.name] = lvl.content
                context[f"{factor.name}_level"] = level_code
                context[f"{factor.name}_name"] = lvl.name
                if factor.id:
                    context[factor.id] = lvl.content
                    context[f"{factor.id}_level"] = level_code

            tmpl = _compile_template(self.template.master_template)
            return tmpl.render(**context).strip()

        # Section-based composition
        sorted_sections = sorted(self.template.sections, key=lambda s: s.position)
        rendered_parts = []

        for sec in sorted_sections:
            if not sec.is_active:
                continue

            level_content: Any = None
            if sec.messages_key:
                raw_msgs = data.get(sec.messages_key)
                if isinstance(raw_msgs, list):
                    level_content = raw_msgs
            elif sec.factor_id:
                sec_factor = self.factors.get(sec.factor_id)
                if sec_factor:
                    lvl_code = self._resolve_level_code(sec_factor, run_config)
                    level = sec_factor.get_level(lvl_code)
                    level_content = level.content

            if isinstance(level_content, list):
                turn_lines = []
                for turn in level_content:
                    if not isinstance(turn, dict):
                        continue
                    r_lbl = str(turn.get("role", "user")).capitalize()
                    raw_turn_content = turn.get("content")
                    if isinstance(raw_turn_content, str) and raw_turn_content.strip():
                        t_txt = sec.render(
                            factor_level_content=raw_turn_content, data=data
                        )
                        if t_txt:
                            turn_lines.append(f"{r_lbl}: {t_txt}")
                    elif turn.get("tool_calls"):
                        turn_lines.append(
                            f"{r_lbl}: {json.dumps(turn['tool_calls'], ensure_ascii=True)}"
                        )
                rendered = "\n".join(turn_lines)
            else:
                rendered = sec.render(factor_level_content=level_content, data=data)
            if rendered:
                rendered_parts.append(rendered)

        return self.template.delimiter.join(rendered_parts).strip()

    def _normalize_structured_turn(
        self,
        turn: Dict[str, Any],
        *,
        sec: Optional[PromptSection],
        data: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Normalize a single structured message dict while preserving tool fields verbatim."""
        msg = copy.deepcopy(turn)
        sec_role = sec.role if sec is not None else None
        role = str(msg.get("role") or sec_role or self.template.default_role)
        msg["role"] = role

        has_tool_structure = (
            role in ("tool", "function")
            or "tool_calls" in msg
            or "tool_call_id" in msg
            or "name" in msg
        )

        if "content" not in msg:
            if not has_tool_structure:
                return None
            msg["content"] = None if "tool_calls" in msg else ""
            return msg

        raw_content = msg["content"]
        if raw_content is None:
            if not has_tool_structure:
                return None
            return msg

        if isinstance(raw_content, str):
            if sec is not None:
                rendered = sec.render(factor_level_content=raw_content, data=data)
            else:
                rendered = raw_content.strip()
            if rendered:
                msg["content"] = rendered
                return msg
            if has_tool_structure:
                msg["content"] = ""
                return msg
            return None

        # Non-string structured content (e.g. content blocks list) preserved verbatim.
        return msg

    def _append_message(
        self,
        messages: List[Dict[str, Any]],
        msg: Dict[str, Any],
        *,
        allow_merge: bool,
    ) -> None:
        """Append a message, merging ONLY consecutive plain mergeable turns when allowed."""
        if (
            allow_merge
            and messages
            and messages[-1].get("role") == msg.get("role")
            and _is_mergeable_plain_message(messages[-1])
            and _is_mergeable_plain_message(msg)
        ):
            messages[-1][
                "content"
            ] = f"{messages[-1]['content']}{self.template.delimiter}{msg['content']}".strip()
        else:
            messages.append(msg)

    def compose_messages(
        self,
        run_config: RunConfig,
        data: Optional[Dict[str, Any]] = None,
        *,
        messages: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Compose structured chat messages preserving multi-turn ordering and tool metadata:
        e.g. ``[{'role': 'system', ...}, {'role': 'user', ...}, {'role': 'assistant', 'content': None, 'tool_calls': [...]}, {'role': 'tool', 'tool_call_id': ..., 'content': ...}]``.

        Consecutive plain text sections sharing the same non-tool role (such as system
        instruction clauses) are merged with ``template.delimiter``; consecutive/parallel
        ``role='tool'`` messages (with ``tool_call_id``), assistant ``tool_calls`` messages,
        and non-system turns from structured ``messages[]`` histories are NEVER merged.
        """
        data = data or {}
        sorted_sections = sorted(self.template.sections, key=lambda s: s.position)

        composed: List[Dict[str, Any]] = []
        last_was_boundary = False

        for sec in sorted_sections:
            if not sec.is_active:
                continue

            if sec.messages_key:
                raw_history = data.get(sec.messages_key)
                if isinstance(raw_history, list):
                    for turn in raw_history:
                        if not isinstance(turn, dict):
                            continue
                        norm = self._normalize_structured_turn(turn, sec=sec, data=data)
                        if norm is None:
                            continue
                        is_plain_system = norm.get(
                            "role"
                        ) == "system" and _is_mergeable_plain_message(norm)
                        self._append_message(
                            composed,
                            norm,
                            allow_merge=is_plain_system and not last_was_boundary,
                        )
                        last_was_boundary = not is_plain_system
                continue

            level_content: Any = None
            if sec.factor_id:
                factor = self.factors.get(sec.factor_id)
                if factor:
                    lvl_code = self._resolve_level_code(factor, run_config)
                    level = factor.get_level(lvl_code)
                    level_content = level.content

            # Support multi-turn chat payloads (e.g. Factor.demo or tool-call histories)
            if isinstance(level_content, list):
                for turn in level_content:
                    if not isinstance(turn, dict):
                        continue
                    norm = self._normalize_structured_turn(turn, sec=sec, data=data)
                    if norm is None:
                        continue
                    allow_merge = not last_was_boundary and _is_mergeable_plain_message(
                        norm
                    )
                    self._append_message(composed, norm, allow_merge=allow_merge)
                    last_was_boundary = not _is_mergeable_plain_message(norm)
                continue

            rendered = sec.render(factor_level_content=level_content, data=data)
            role = sec.role or self.template.default_role
            has_sec_tool_fields = (
                role in ("tool", "function")
                or sec.tool_call_id is not None
                or sec.tool_calls is not None
                or sec.name is not None
            )

            if not rendered and not has_sec_tool_fields:
                continue

            msg: Dict[str, Any] = {"role": role}
            if sec.tool_calls is not None:
                msg["content"] = rendered if rendered else None
                msg["tool_calls"] = copy.deepcopy(sec.tool_calls)
            else:
                msg["content"] = rendered
            if sec.tool_call_id is not None:
                msg["tool_call_id"] = sec.tool_call_id
            if sec.name is not None:
                msg["name"] = sec.name

            allow_merge = not last_was_boundary and _is_mergeable_plain_message(msg)
            self._append_message(composed, msg, allow_merge=allow_merge)
            last_was_boundary = not _is_mergeable_plain_message(msg)

        if messages is not None:
            for turn in messages:
                if not isinstance(turn, dict):
                    continue
                norm = self._normalize_structured_turn(turn, sec=None, data=data)
                if norm is None:
                    continue
                is_plain_system = norm.get(
                    "role"
                ) == "system" and _is_mergeable_plain_message(norm)
                self._append_message(
                    composed,
                    norm,
                    allow_merge=is_plain_system and not last_was_boundary,
                )
                last_was_boundary = not is_plain_system

        if not composed:
            # Fallback
            full_text = self.compose_text(run_config, data)
            if full_text:
                composed.append(
                    {"role": self.template.default_role, "content": full_text}
                )

        return composed
