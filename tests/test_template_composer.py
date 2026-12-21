"""
Unit tests for PromptSection, PromptTemplate, and PromptComposer.
"""

import jinja2
import pytest
from jinja2.sandbox import SecurityError

from prompt_prism.core.factors import Factor, FactorSet, Level
from prompt_prism.core.models import RunConfig
from prompt_prism.template.composer import PromptComposer, PromptSection, PromptTemplate


def test_prompt_section_render():
    sec = PromptSection(
        id="task",
        content="Extract attributes from: {{ text }}",
        prefix="### TASK:\n",
        interpolate=True,
    )
    rendered = sec.render(data={"text": "Nike Shoes"})
    assert rendered == "### TASK:\nExtract attributes from: Nike Shoes"


def test_prompt_section_default_interpolate_false_and_no_delimiter_field():
    assert "delimiter" not in PromptSection.model_fields

    sec = PromptSection(
        id="literal",
        content="Return Jinja example: {{ user_name }} and price $50 or {raw}",
    )
    assert sec.interpolate is False
    rendered = sec.render(data={"user_name": "SHOULD_NOT_INTERPOLATE", "raw": "NO"})
    assert rendered == "Return Jinja example: {{ user_name }} and price $50 or {raw}"


def test_prompt_section_interpolate_does_not_mangle_braces_or_dollars():
    sec = PromptSection(
        id="payload",
        content="Context: {literal_braces} Cost: $50 Query: {{ query }}",
        interpolate=True,
    )
    rendered = sec.render(data={"query": "shoes", "literal_braces": "WRONG"})
    assert rendered == "Context: {literal_braces} Cost: $50 Query: shoes"


def test_jinja_ssti_raises_security_error():
    ssti = "{{ ''.__class__.__mro__[1].__subclasses__() }}"

    # 1. Explicit interpolated section
    sec = PromptSection(id="evil", content=ssti, interpolate=True)
    with pytest.raises(SecurityError):
        sec.render(data={})
    with pytest.raises(SecurityError):
        sec.render(data=None)

    # 2. Master template
    tmpl = PromptTemplate(master_template=ssti)
    composer = PromptComposer(tmpl)
    with pytest.raises(SecurityError):
        composer.compose_text(RunConfig(run_id=1), data={})


def test_jinja_undefined_and_syntax_errors_raise():
    sec = PromptSection(
        id="strict", content="Hello {{ missing_var }}", interpolate=True
    )
    with pytest.raises(jinja2.UndefinedError):
        sec.render(data={"other": "x"})
    with pytest.raises(jinja2.UndefinedError):
        sec.render(data={})

    tmpl = PromptTemplate(master_template="Hi {{ missing_master }}")
    composer = PromptComposer(tmpl)
    with pytest.raises(jinja2.UndefinedError):
        composer.compose_text(RunConfig(run_id=1), data={})

    with pytest.raises(jinja2.TemplateSyntaxError):
        PromptTemplate(master_template="{% if unclosed %}")

    with pytest.raises(jinja2.TemplateSyntaxError):
        PromptSection(id="bad", content="{% if unclosed %}", interpolate=True)


def test_factor_demo_and_literal_instructions_never_interpolate():
    ssti = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
    demo = Factor.demo(
        "code_demo",
        user_content=f"Explain Jinja syntax {{{{ code }}}} and {ssti}",
        assistant_content="Use {{ variable }} for output.",
        multi_turn=True,
    )
    inst = Factor.binary(
        "rule",
        level_0_content="",
        level_1_content="Preserve literal {{ placeholders }} verbatim.",
    )
    fset = FactorSet([inst, demo])
    rc = RunConfig(run_id=1, factor_levels={"A": 1, "B": 1})

    # structured_chat
    chat_tmpl = PromptTemplate.structured_chat(
        fset,
        system_prompt="Literal system {{ should_stay }}",
        input_fields=["query"],
    )
    msgs = PromptComposer(chat_tmpl, fset).compose_messages(
        rc, data={"query": "hello", "code": "BOOM", "should_stay": "BOOM"}
    )
    assert "Literal system {{ should_stay }}" in msgs[0]["content"]
    assert "Preserve literal {{ placeholders }} verbatim." in msgs[0]["content"]
    assert "{{ code }}" in msgs[1]["content"]
    assert ssti in msgs[1]["content"]
    assert "Use {{ variable }} for output." == msgs[2]["content"]
    assert "<query>hello</query>" == msgs[3]["content"]

    # from_factors + compose_text
    text_tmpl = PromptTemplate.from_factors(
        fset,
        system_prompt="System {{ raw }}",
        data_template="Query: {{ query }}",
    )
    txt = PromptComposer(text_tmpl, fset).compose_text(
        rc, data={"query": "hello", "code": "BOOM", "raw": "BOOM"}
    )
    assert "System {{ raw }}" in txt
    assert ssti in txt
    assert "Query: hello" in txt


def test_prompt_composer_modular_sections():
    f1 = Factor.binary(
        "persona", level_0_content="", level_1_content="You are an expert AI."
    )
    f2 = Factor.binary(
        "format",
        level_0_content="Return plaintext.",
        level_1_content="Return JSON object.",
    )
    f_set = FactorSet([f1, f2])

    template = PromptTemplate.from_factors(
        factors=f_set,
        system_prompt="Base system instruction.",
        data_template="Product: {{ title }}",
    )
    composer = PromptComposer(template=template, factors=f_set)

    # Run config with persona=1, format=0
    run1 = RunConfig(run_id=1, factor_levels={"A": 1, "B": 0})
    text1 = composer.compose_text(run1, data={"title": "Laptop"})

    assert "Base system instruction." in text1
    assert "You are an expert AI." in text1
    assert "Return plaintext." in text1
    assert "Product: Laptop" in text1

    # Run config with persona=0, format=1
    run2 = RunConfig(run_id=2, factor_levels={"A": 0, "B": 1})
    text2 = composer.compose_text(run2, data={"title": "Laptop"})
    assert "You are an expert AI." not in text2
    assert "Return JSON object." in text2


def test_prompt_composer_chat_messages():
    f1 = Factor.binary("persona", level_1_content="Expert role")
    f_set = FactorSet([f1])

    tmpl = PromptTemplate()
    tmpl.add_section(id="sys", content="System instruction", role="system", position=0)
    tmpl.add_section(id="persona", factor_id="A", role="system", position=1)
    tmpl.add_section(
        id="user_data",
        content="Input: {{ val }}",
        role="user",
        position=2,
        interpolate=True,
    )

    composer = PromptComposer(template=tmpl, factors=f_set)
    messages = composer.compose_messages(
        RunConfig(run_id=1, factor_levels={"A": 1}), data={"val": "123"}
    )

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "System instruction" in messages[0]["content"]
    assert "Expert role" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "Input: 123" in messages[1]["content"]


def test_prompt_composer_jinja_master():
    tmpl = PromptTemplate(master_template="""
{% if persona %}Persona: {{ persona }}{% endif %}
Task: Extract data from {{ item_name }}.
Format: {{ format }}
        """.strip())
    f1 = Factor.binary("persona", level_1_content="Senior Auditor")
    f2 = Factor.binary("format", level_0_content="YAML", level_1_content="JSON")
    f_set = FactorSet([f1, f2])

    composer = PromptComposer(template=tmpl, factors=f_set)
    text = composer.compose_text(
        RunConfig(run_id=1, factor_levels={"A": 1, "B": 1}),
        data={"item_name": "Invoice #42"},
    )

    assert "Persona: Senior Auditor" in text
    assert "Task: Extract data from Invoice #42." in text
    assert "Format: JSON" in text


def test_prompt_template_mode_and_dual_sections_master_rejection():
    f1 = Factor.binary("persona", level_1_content="Be concise.")
    fset = FactorSet([f1])

    # Explicit mode="text" overrides system_prompt role="system"
    tmpl_text = PromptTemplate.from_factors(
        fset,
        system_prompt="System intro",
        data_template="Q: {{ q }}",
        mode="text",
    )
    assert tmpl_text.mode == "text"
    assert tmpl_text.resolved_mode == "text"
    out = PromptComposer(tmpl_text, fset).compose(
        RunConfig(run_id=1, factor_levels={"A": 1}), data={"q": "hi"}
    )
    assert isinstance(out, str)
    assert "System intro" in out
    assert "Q: hi" in out

    # Round-trip preserves explicit mode
    rebuilt_text = PromptTemplate.from_dict(tmpl_text.to_dict())
    assert rebuilt_text.mode == "text"
    assert rebuilt_text.template_sha256() == tmpl_text.template_sha256()

    # Default mode="auto" omits "mode" from to_dict() for schema compatibility
    tmpl_auto = PromptTemplate.from_factors(fset, data_template="Q: {{ q }}")
    assert tmpl_auto.mode == "auto"
    assert tmpl_auto.resolved_mode == "text"
    assert "mode" not in tmpl_auto.to_dict()

    # Explicit mode="chat" on role-less sections forces chat message output
    tmpl_chat = PromptTemplate(
        sections=[PromptSection(id="p", content="Hello {{ q }}", interpolate=True)],
        mode="chat",
    )
    assert tmpl_chat.resolved_mode == "chat"
    msgs = PromptComposer(tmpl_chat).compose(RunConfig(run_id=1), data={"q": "world"})
    assert msgs == [{"role": "user", "content": "Hello world"}]

    # Invalid mode raises ValueError
    with pytest.raises(ValueError, match="mode"):
        PromptTemplate(mode="invalid")  # type: ignore[arg-type]

    # Simultaneous sections and master_template raises ValueError
    with pytest.raises(ValueError, match="both 'sections' and 'master_template'"):
        PromptTemplate(
            sections=[PromptSection(id="s1", content="hi")],
            master_template="master {{ x }}",
        )

    # Calling add_section on master_template raises ValueError
    tmpl_m = PromptTemplate(master_template="hello {{ x }}")
    with pytest.raises(ValueError, match="master_template"):
        tmpl_m.add_section(id="extra", content="nope")


def test_section_positioning_zero_max_pos_and_add_section_none():
    f_late = Factor.binary("late", level_1_content="LATE", position=10)
    f_zero = Factor.binary("zero", level_1_content="ZERO", position=0)
    fset = FactorSet([f_late, f_zero])

    tmpl = PromptTemplate.from_factors(fset, data_template="DATA: {{ x }}")
    ids_and_pos = [(s.id, s.position) for s in tmpl.sections]
    assert ids_and_pos == [("zero", 0), ("late", 10), ("data_payload", 11)]

    # add_section(position=None) appends after max position (12, not len(sections)=3)
    tail = tmpl.add_section(id="tail", content="TAIL")
    assert tail.position == 12
    assert [s.id for s in tmpl.sections] == ["zero", "late", "data_payload", "tail"]


def test_structured_chat_input_fields_validation_and_field_style_alignment():
    demos = [{"context": "Doc A", "question": "What?", "target": "Ans"}]
    for style in ("xml", "brackets", "plain"):
        fset = FactorSet.from_candidate_demos(
            demos,
            input_fields=["context", "question"],
            output_key="target",
            field_style=style,
            multi_turn=True,
        )
        tmpl = PromptTemplate.structured_chat(
            fset,
            system_prompt="Answer carefully.",
            input_fields=["context", "question"],
            field_style=style,
        )
        assert tmpl.mode == "chat"
        rc = RunConfig(run_id=1, factor_levels={"A": 1})
        msgs = PromptComposer(tmpl, fset).compose_messages(
            rc, data={"context": "Doc A", "question": "What?"}
        )
        # Demo user message and live user message must use identical framing!
        assert msgs[1]["content"] == msgs[3]["content"]

    for bad_field in (
        "user-query",
        "foo bar",
        "123bad",
        "{{ evil }}",
        "for",
        "class",
        "true",
        "",
        "a.b",
    ):
        with pytest.raises(ValueError, match="Invalid input_fields entry"):
            PromptTemplate.structured_chat([], input_fields=[bad_field])


def test_required_data_variables_non_mutating_and_multiturn_scan():
    raw_factors = [
        Factor.binary("persona", level_1_content="Expert"),
        Factor(
            name="multiturn_factor",
            levels=[
                Level(code=0, name="Off", content=""),
                Level(
                    code=1,
                    name="On",
                    content=[
                        {"role": "user", "content": "Question: {{ user_q }}"},
                        {"role": "assistant", "content": "Expected: {{ hint_a }}"},
                    ],
                ),
            ],
        ),
    ]
    assert raw_factors[0].id == ""
    assert raw_factors[1].id == ""

    tmpl = PromptTemplate.from_factors(raw_factors, data_template="Payload: {{ doc }}")
    # By default, interpolate=False factor sections are skipped
    vars_default = tmpl.required_data_variables(raw_factors)
    assert raw_factors[0].id == ""
    assert raw_factors[1].id == ""
    assert vars_default == {"doc"}

    # Opting into include_literal=True or interpolate=True scans multi-turn factor contents
    vars_literal = tmpl.required_data_variables(raw_factors, include_literal=True)
    assert vars_literal == {"doc", "user_q", "hint_a"}

    multiturn_sec = next(s for s in tmpl.sections if s.id == "multiturn_factor")
    multiturn_sec.interpolate = True
    vars_found = tmpl.required_data_variables(raw_factors)

    # Caller Factor objects must not be mutated
    assert raw_factors[0].id == ""
    assert raw_factors[1].id == ""
    assert vars_found == {"doc", "user_q", "hint_a"}


def test_compose_messages_preserves_parallel_tool_turns_and_assistant_tool_calls():
    tool_history = [
        {"role": "user", "content": "Fetch weather for NYC and LA."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_nyc",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "NYC"}',
                    },
                },
                {
                    "id": "call_la",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "LA"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_nyc",
            "name": "get_weather",
            "content": '{"temp_f": 72}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_la",
            "name": "get_weather",
            "content": '{"temp_f": 81}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_empty",
            "name": "noop",
            "content": "",
        },
    ]
    factors = [
        Factor.binary("rule", level_1_content="Prefer parallel tool calls."),
        Factor(
            name="tool_demo",
            levels=[
                Level(code=0, name="Off", content=""),
                Level(code=1, name="On", content=tool_history),
            ],
        ),
    ]
    fset = FactorSet(factors)
    tmpl = PromptTemplate.structured_chat(
        fset,
        system_prompt="You are a tool-using assistant.",
        input_fields=["query"],
    )
    composer = PromptComposer(tmpl, fset)
    msgs = composer.compose_messages(
        RunConfig(run_id=1, factor_levels={"A": 1, "B": 1}),
        data={"query": "Compare temperatures."},
    )

    # Consecutive plain system sections still merge
    assert msgs[0]["role"] == "system"
    assert "You are a tool-using assistant." in msgs[0]["content"]
    assert "Prefer parallel tool calls." in msgs[0]["content"]

    # User -> Assistant(content=None, tool_calls=[...]) -> 3 separate role="tool" turns -> final user
    assert msgs[1] == {"role": "user", "content": "Fetch weather for NYC and LA."}
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"] is None
    assert len(msgs[2]["tool_calls"]) == 2
    assert msgs[2]["tool_calls"][0]["id"] == "call_nyc"
    assert msgs[2]["tool_calls"][1]["id"] == "call_la"

    # Consecutive role="tool" turns MUST NOT be merged and preserve tool_call_id + empty content
    assert msgs[3] == {
        "role": "tool",
        "tool_call_id": "call_nyc",
        "name": "get_weather",
        "content": '{"temp_f": 72}',
    }
    assert msgs[4] == {
        "role": "tool",
        "tool_call_id": "call_la",
        "name": "get_weather",
        "content": '{"temp_f": 81}',
    }
    assert msgs[5] == {
        "role": "tool",
        "tool_call_id": "call_empty",
        "name": "noop",
        "content": "",
    }
    assert msgs[6] == {
        "role": "user",
        "content": "<query>Compare temperatures.</query>",
    }
    assert len(msgs) == 7

    # Direct PromptSection tool / assistant turns also stay separate
    direct_tmpl = PromptTemplate(mode="chat")
    direct_tmpl.add_section(id="u", role="user", content="Run checks")
    direct_tmpl.add_section(
        id="a",
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "ping", "arguments": "{}"},
            }
        ],
    )
    direct_tmpl.add_section(
        id="t1", role="tool", content="pong1", tool_call_id="c1", name="ping"
    )
    direct_tmpl.add_section(
        id="t2", role="tool", content="pong2", tool_call_id="c2", name="ping"
    )
    direct_msgs = PromptComposer(direct_tmpl).compose_messages(RunConfig(run_id=1))
    assert len(direct_msgs) == 4
    assert direct_msgs[1]["content"] is None
    assert direct_msgs[2]["tool_call_id"] == "c1"
    assert direct_msgs[3]["tool_call_id"] == "c2"


def test_prompt_template_tools_no_jinja_interpolation_and_roundtrip():
    ssti = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": f"Search docs with literal {{{{ query }}}}, {{% if unclosed %}}, $50, and {ssti}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Regex like ^[a-z]{{2,4}}$ with {{ mustache }}",
                        }
                    },
                    "required": ["pattern"],
                },
            },
        }
    ]
    tmpl = PromptTemplate.from_factors(
        [Factor.binary("rule", level_1_content="Use search_docs first.")],
        data_template="Task: {{ task }}",
        tools=tools,
        tool_choice="auto",
    )
    # Adding tools switches auto mode -> chat
    assert tmpl.resolved_mode == "chat"

    # Mutating caller list must not mutate template tools
    tools[0]["function"]["name"] = "MUTATED"
    assert tmpl.tools is not None
    assert tmpl.tools[0]["function"]["name"] == "search_docs"

    # Round-trip through to_dict() / from_dict() preserves tools, tool_choice, and sha256
    serialized = tmpl.to_dict()
    rebuilt = PromptTemplate.from_dict(serialized)
    assert rebuilt.tools == tmpl.tools
    assert rebuilt.tool_choice == "auto"
    assert rebuilt.template_sha256() == tmpl.template_sha256()

    # Compose request interpolates only data_payload; tool schemas stay 100% literal
    fset = FactorSet([Factor.binary("rule", level_1_content="Use search_docs first.")])
    composer = PromptComposer(tmpl, fset)
    req = composer.compose_request(
        RunConfig(run_id=1, factor_levels={"A": 1}),
        data={"task": "find invoices", "query": "SHOULD_NOT_INTERPOLATE"},
    )
    assert req["tool_choice"] == "auto"
    assert req["tools"][0]["function"]["name"] == "search_docs"
    assert "{{ query }}" in req["tools"][0]["function"]["description"]
    assert "{% if unclosed %}" in req["tools"][0]["function"]["description"]
    assert ssti in req["tools"][0]["function"]["description"]
    assert (
        "{{ mustache }}"
        in req["tools"][0]["function"]["parameters"]["properties"]["pattern"][
            "description"
        ]
    )
    assert any("Task: find invoices" in str(m["content"]) for m in req["messages"])

    # Validation rejects malformed tool schemas
    with pytest.raises(TypeError, match="sequence of tool schema dicts"):
        PromptTemplate(tools="not-a-list")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a dict"):
        PromptTemplate(tools=["not-a-dict"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-empty string 'name'"):
        PromptTemplate(tools=[{"type": "function", "function": {"name": ""}}])
