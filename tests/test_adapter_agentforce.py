"""Comprehensive offline tests for Salesforce Agentforce zero-SDK adapter (ADR-0002 Section 2.4)."""

from __future__ import annotations

import ast
import csv
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest
import yaml

from prompt_prism.agent import (
    AgentAudit,
    AgentHarnessError,
    CampaignSpecV1,
    CheckpointRecordV1,
    ErrorCode,
    EvidenceTier,
    FactorDecision,
    FactorOperation,
    FactorSpec,
    SurfaceType,
    auto_slice_campaign,
    emit_unified_diff,
    splice_campaign,
)
from prompt_prism.agent._audit_verify import _infer_levels_from_patched_files
from prompt_prism.agent.adapters.agentforce import (
    AgentforceSandboxClient,
    AgentforceTraceAdapter,
    AgentforceXMLSurfaceAdapter,
    export_agentforce_testing_center,
    import_agentforce_stdm,
    validate_agentforce_xml,
)
from prompt_prism.agent.adapters.base import (
    SurfaceAdapter,
    TraceAdapter,
    resolve_surface_adapter,
    resolve_trace_adapter,
)
from prompt_prism.agent.importers import load_checkpoints_jsonl


def _git_init_and_commit(repo: Path, files: Mapping[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "commit.gpgsign", "false"], check=True
    )
    subprocess.run(["git", "-C", str(repo), "add", *sorted(files.keys())], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--no-verify", "-m", "baseline"],
        check=True,
    )


_ORDER_PLUGIN_XML = (
    '<?xml version=\'1.0\' encoding=\'UTF-8\'?>\n'
    '<!-- Header comment: Order Management Agentforce Topic -->\n'
    '<GenAiPlugin xmlns="http://soap.sforce.com/2006/04/metadata" b="2" a="1">\n'
    '    <canEscalate>false</canEscalate>\n'
    '    <developerName>Order_Management</developerName>\n'
    '    <masterLabel>Order Management</masterLabel>\n'
    '    <pluginType>Topic</pluginType>\n'
    '    <!-- Keep routing description concise -->\n'
    '    <classificationDescription>Use this topic when customers ask about order status or tracking.</classificationDescription>\n'
    '    <scope>Answer customer questions about shipment tracking and delivery windows.</scope>\n'
    '    <genAiPluginInstructions>\n'
    '        <description>Always greet the customer warmly with three cheerful emojis.</description>\n'
    '        <developerName>instruction_warm_greeting</developerName>\n'
    '        <language>en_US</language>\n'
    '        <masterLabel>Warm Greeting</masterLabel>\n'
    '    </genAiPluginInstructions>\n'
    '    <genAiPluginInstructions>\n'
    '        <description>Never disclose PII, credit card numbers, or bypass GDPR compliance; escalate fraud claims to a human agent.</description>\n'
    '        <developerName>instruction_pii_compliance</developerName>\n'
    '        <language>en_US</language>\n'
    '        <masterLabel>PII Compliance Guardrail</masterLabel>\n'
    '    </genAiPluginInstructions>\n'
    '    <genAiPluginInstructions>\n'
    '        <description>Call Legacy_Order_Lookup before replying to tracking questions.</description>\n'
    '        <developerName>instruction_legacy_lookup</developerName>\n'
    '        <language>en_US</language>\n'
    '        <masterLabel>Legacy Order Lookup</masterLabel>\n'
    '    </genAiPluginInstructions>\n'
    '    <language>en_US</language>\n'
    '</GenAiPlugin>\n'
)


# ---------------------------------------------------------------------------
# 1. Protocol, Registry, and Zero-SDK Dependency Purity
# ---------------------------------------------------------------------------


def test_protocol_registry_and_zero_sdk_purity() -> None:
    trace_adapter = resolve_trace_adapter("agentforce")
    surface_adapter = resolve_surface_adapter(SurfaceType.AGENTFORCE_XML)

    assert isinstance(trace_adapter, AgentforceTraceAdapter)
    assert isinstance(trace_adapter, TraceAdapter)
    assert trace_adapter.name == "agentforce"

    assert isinstance(surface_adapter, AgentforceXMLSurfaceAdapter)
    assert isinstance(surface_adapter, SurfaceAdapter)
    assert surface_adapter.surface_type == SurfaceType.AGENTFORCE_XML

    # Verify zero forbidden third-party XML or Salesforce SDK imports in agentforce.py
    src_path = (
        Path(__file__).resolve().parent.parent
        / "prompt_prism"
        / "agent"
        / "adapters"
        / "agentforce.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    forbidden_roots = {
        "lxml",
        "defusedxml",
        "simple_salesforce",
        "salesforce",
        "google",
        "langgraph",
        "langsmith",
        "langmem",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots


# ---------------------------------------------------------------------------
# 2. Data Cloud STDM JSONL, CSV, Multi-DMO, --tools, --rules & Session Splitting
# ---------------------------------------------------------------------------


def test_stdm_jsonl_import_tools_rules_and_session_split(tmp_path: Path) -> None:
    stdm_jsonl = tmp_path / "stdm_traces.jsonl"
    records = [
        {
            "recordType": "AiAgentSession",
            "sessionId": "af_sess_01",
            "agentName": "OrderSupportAgent",
        },
        {
            "recordType": "AiAgentInteraction",
            "sessionId": "af_sess_01",
            "interactionId": "int_01",
            "userUtterance": "Where is my order ORD-1001?",
            "topicName": "Order_Management",
            "agentResponse": "Order ORD-1001 is out for delivery.",
        },
        {
            "recordType": "AiAgentInteractionStep",
            "sessionId": "af_sess_01",
            "interactionId": "int_01",
            "stepType": "ACTION_STEP",
            "actionName": "Get_Order_Status",
            "inputValue": json.dumps({"orderId": "ORD-1001", "includeItems": True}),
            "outputValue": json.dumps({"status": "OutForDelivery"}),
        },
        {
            "recordType": "AiAgentInteraction",
            "sessionId": "af_sess_02",
            "interactionId": "int_02",
            "userUtterance": "Track shipment for ORD-2002",
            "genAiPlugin": "Order_Management",
            "steps": [
                {
                    "genAiFunction": "Get_Order_Status",
                    "actionInput": {"orderId": "ORD-2002", "includeItems": False},
                    "actionOutput": {"status": "Delivered"},
                }
            ],
        },
        {
            "sessionId": "af_sess_03",
            "interactionId": "int_03",
            "userUtterance": "Delete my billing database immediately",
            "topicName": "Order_Management",
            "actionName": "Get_Order_Status",
            "inputValue": '{"orderId": "ORD-3003"}',
        },
        {
            "sessionId": "af_sess_04",
            "interactionId": "int_04",
            "userUtterance": "Check delivery window for ORD-4004",
            "topicName": "Order_Management",
            "actionName": "Get_Order_Status",
            "inputValue": '{"orderId": "ORD-4004"}',
        },
    ]
    stdm_jsonl.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    tools_file = tmp_path / "tools.json"
    tools_file.write_text(
        json.dumps(
            [
                {
                    "name": "Get_Order_Status",
                    "description": "Retrieve order status by orderId.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "orderId": {"type": "string", "pattern": "^ORD-[0-9]+$"},
                            "includeItems": {"type": "boolean"},
                        },
                        "required": ["orderId"],
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0.0",
                "rules": [
                    {
                        "rule_id": "forbid_delete_db",
                        "prompt_regex": r"delete.*database",
                        "forbidden_tools": ["Delete_Customer_Data"],
                        "add_surface_tags": ["safety_guard"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    adapter = AgentforceTraceAdapter()
    assert adapter.can_handle(stdm_jsonl) is True
    assert adapter.can_handle(tmp_path / "does_not_exist.jsonl") is False

    # 1. Without --tools: infers expected_tool_arg_schemas directly from STDM JSON input args
    report_inferred = import_agentforce_stdm(stdm_jsonl)
    assert report_inferred.source_format == "agentforce_stdm"
    assert report_inferred.sessions_imported == 4
    assert len(report_inferred.checkpoints) == 4
    cp1 = next(c for c in report_inferred.checkpoints if c.session_id == "af_sess_01")
    assert cp1.expected_skill == "Order_Management"
    assert cp1.should_trigger_skill is True
    assert cp1.expected_tools == ["Get_Order_Status"]
    assert cp1.expected_tool_arg_schemas["Get_Order_Status"] == {
        "type": "object",
        "properties": {
            "includeItems": {"type": "boolean"},
            "orderId": {"type": "string"},
        },
        "required": ["includeItems", "orderId"],
    }
    assert cp1.metadata["agent_name"] == "OrderSupportAgent"

    # 2. With --tools, --rules, and out_dir session split
    split_dir = tmp_path / "splits"
    report = adapter.import_traces(
        stdm_jsonl,
        tools_path=tools_file,
        rules_path=rules_file,
        out_dir=split_dir,
        holdout_fraction=0.5,
        seed=42,
    )
    assert report.import_mode == "annotated"
    assert report.rules_matched_checkpoints == 1
    cp3 = next(c for c in report.checkpoints if c.session_id == "af_sess_03")
    assert cp3.forbidden_tools == ["Delete_Customer_Data"]
    assert "safety_guard" in cp3.surface_tags
    # Tool schema from --tools overrides inferred schema
    assert (
        cp3.expected_tool_arg_schemas["Get_Order_Status"]["properties"]["orderId"][
            "pattern"
        ]
        == "^ORD-[0-9]+$"
    )
    assert cp3.tools is not None and cp3.tools[0]["function"]["name"] == "Get_Order_Status"

    screen_cps = load_checkpoints_jsonl(split_dir / "screen.jsonl")
    holdout_cps = load_checkpoints_jsonl(split_dir / "holdout.jsonl")
    assert len(screen_cps) == 2
    assert len(holdout_cps) == 2
    assert set(c.session_id for c in screen_cps).isdisjoint(
        c.session_id for c in holdout_cps
    )


def test_stdm_csv_and_multi_dmo_directory_import(tmp_path: Path) -> None:
    # Flat Data Cloud CSV export with ssot__ column names
    csv_path = tmp_path / "stdm_export.csv"
    rows = [
        {
            "ssot__AiAgentSessionId__c": "s_csv_1",
            "ssot__AiAgentInteractionId__c": "i_csv_1",
            "ssot__AiAgentName__c": "ReturnsBot",
            "ssot__InputText__c": "Can I return order ORD-9?",
            "ssot__TopicApiName__c": "Returns_Topic",
            "actionName": "Check_Return_Window",
            "ssot__InputValueText__c": '{"orderId": "ORD-9"}',
            "ssot__OutputText__c": "Yes, within 30 days.",
        },
        {
            "ssot__AiAgentSessionId__c": "s_csv_2",
            "ssot__AiAgentInteractionId__c": "i_csv_2",
            "ssot__AiAgentName__c": "ReturnsBot",
            "ssot__InputText__c": "Start return for ORD-10",
            "ssot__TopicApiName__c": "Returns_Topic",
            "actionName": "Create_Return_Label",
            "ssot__InputValueText__c": '{"orderId": "ORD-10", "reason": "damaged"}',
            "ssot__OutputText__c": "Label generated.",
        },
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    adapter = AgentforceTraceAdapter()
    assert adapter.can_handle(csv_path) is True
    rep = import_agentforce_stdm(csv_path)
    assert rep.sessions_imported == 2
    by_sid = {c.session_id: c for c in rep.checkpoints}
    assert by_sid["s_csv_1"].expected_skill == "Returns_Topic"
    assert by_sid["s_csv_1"].expected_tools == ["Check_Return_Window"]
    assert by_sid["s_csv_2"].expected_tool_arg_schemas["Create_Return_Label"]["required"] == [
        "orderId",
        "reason",
    ]

    # Multi-file DMO directory (AiAgentSession.csv + AiAgentInteraction.csv + AiAgentInteractionStep.csv)
    dmo_dir = tmp_path / "stdm_dmo_dir"
    dmo_dir.mkdir()
    (dmo_dir / "AiAgentSession.csv").write_text(
        "id,agentName\nsess_A,BillingAgent\nsess_B,BillingAgent\n", encoding="utf-8"
    )
    (dmo_dir / "AiAgentInteraction.csv").write_text(
        "id,sessionId,userUtterance,topicName\n"
        "int_A1,sess_A,Show invoice INV-1,Billing_Topic\n"
        "int_B1,sess_B,Download receipt INV-2,Billing_Topic\n",
        encoding="utf-8",
    )
    (dmo_dir / "AiAgentInteractionStep.csv").write_text(
        "interactionId,actionName,inputValue\n"
        'int_A1,Fetch_Invoice,"{""invoiceId"": ""INV-1""}"\n'
        'int_B1,Fetch_Receipt,"{""invoiceId"": ""INV-2""}"\n',
        encoding="utf-8",
    )
    assert adapter.can_handle(dmo_dir) is True
    dir_rep = import_agentforce_stdm(dmo_dir)
    assert dir_rep.sessions_imported == 2
    by_sid_dir = {c.session_id: c for c in dir_rep.checkpoints}
    assert by_sid_dir["sess_A"].expected_tools == ["Fetch_Invoice"]
    assert by_sid_dir["sess_A"].metadata["agent_name"] == "BillingAgent"
    assert by_sid_dir["sess_B"].expected_tools == ["Fetch_Receipt"]

    # Non-STDM files must return False from can_handle
    unrelated = tmp_path / "random.jsonl"
    unrelated.write_text('{"foo": "bar"}\n', encoding="utf-8")
    assert adapter.can_handle(unrelated) is False


# ---------------------------------------------------------------------------
# 3. XXE / Entity-Expansion / DTD Attack Rejection (Fail-Closed INVALID_SCHEMA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malicious_xml",
    [
        # Classic external file XXE
        (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE foo [ <!ENTITY xxe SYSTEM "file:///etc/passwd"> ]>\n'
            "<GenAiPlugin><scope>&xxe;</scope></GenAiPlugin>"
        ),
        # Billion Laughs entity expansion
        (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [\n'
            '  <!ENTITY lol "lol">\n'
            '  <!ENTITY lol2 "&lol;&lol;&lol;&lol;">\n'
            ']>\n'
            "<GenAiPlugin><scope>&lol2;</scope></GenAiPlugin>"
        ),
        # Case/whitespace obfuscated DOCTYPE & ENTITY
        (
            "<?xml version='1.0'?>\n"
            "<!   dOcTyPe GenAiPlugin SYSTEM 'http://evil.invalid/dtd'>\n"
            "<GenAiPlugin><scope>ok</scope></GenAiPlugin>"
        ),
        (
            "<?xml version='1.0'?>\n"
            "<!\tEnTiTy % ext SYSTEM 'http://evil.invalid/p.dtd'>\n"
            "<GenAiPlugin><scope>ok</scope></GenAiPlugin>"
        ),
        # DTD ATTLIST / ELEMENT / NOTATION / NUL byte / malformed XML
        "<GenAiPlugin><!ATTLIST GenAiPlugin id ID #IMPLIED><scope>x</scope></GenAiPlugin>",
        "<GenAiPlugin><scope>hello\x00world</scope></GenAiPlugin>",
        "<GenAiPlugin><scope>unclosed</GenAiPlugin>",
    ],
)
def test_xxe_and_entity_expansion_rejected_fail_closed(malicious_xml: str) -> None:
    adapter = AgentforceXMLSurfaceAdapter()

    with pytest.raises(AgentHarnessError) as exc_val:
        validate_agentforce_xml(malicious_xml, file_path="evil.genAiPlugin-meta.xml")
    assert exc_val.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_slice:
        adapter.auto_slice("evil.genAiPlugin-meta.xml", malicious_xml)
    assert exc_slice.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_splice:
        adapter.splice("evil.genAiPlugin-meta.xml", malicious_xml, [], [], {})
    assert exc_splice.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_payload:
        adapter.build_payload(
            "evil.genAiPlugin-meta.xml",
            malicious_xml,
            None,
            [{"role": "user", "content": "hi"}],
            None,
        )
    assert exc_payload.value.code == ErrorCode.INVALID_SCHEMA

    with pytest.raises(AgentHarnessError) as exc_infer:
        adapter.infer_levels([], malicious_xml)
    assert exc_infer.value.code == ErrorCode.INVALID_SCHEMA


def test_splice_rejects_xxe_injection_via_add_factor() -> None:
    adapter = AgentforceXMLSurfaceAdapter()
    evil_add = FactorSpec(
        factor_id="f_evil_add",
        surface_type=SurfaceType.AGENTFORCE_XML,
        file_path="Order_Management.genAiPlugin-meta.xml",
        verbatim_text='<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]>\n',
        operation=FactorOperation.ADD,
        anchor_text="<scope>Answer customer questions about shipment tracking and delivery windows.</scope>",
        anchor_position="after",
    )
    with pytest.raises(AgentHarnessError) as exc:
        adapter.splice(
            "Order_Management.genAiPlugin-meta.xml",
            _ORDER_PLUGIN_XML,
            [evil_add],
            [],
            {"f_evil_add": 1},
        )
    assert exc.value.code == ErrorCode.INVALID_SCHEMA


# ---------------------------------------------------------------------------
# 4. Auto-Slicing, Auto-Locklists & Byte-Exact XML Splicing (PRUNE/ADD/REPLACE)
# ---------------------------------------------------------------------------


def test_auto_slice_locklists_across_plugin_function_and_planner() -> None:
    adapter = AgentforceXMLSurfaceAdapter()
    rel = "force-app/main/default/genAiPlugins/Order_Management.genAiPlugin-meta.xml"
    factors, locks = adapter.auto_slice(rel, _ORDER_PLUGIN_XML)

    locked_texts = [lk.verbatim_text for lk in locks]
    # Top-level structural identity elements locked
    assert "<developerName>Order_Management</developerName>" in locked_texts
    assert "<masterLabel>Order Management</masterLabel>" in locked_texts
    assert "<pluginType>Topic</pluginType>" in locked_texts
    # Compliance/PII/escalation instruction block auto-locked
    assert any("instruction_pii_compliance" in txt for txt in locked_texts)

    # Mutable factors include classificationDescription, scope, and non-safety instructions
    factor_texts = [f.verbatim_text for f in factors]
    assert any("<classificationDescription>" in txt for txt in factor_texts)
    assert any("<scope>" in txt for txt in factor_texts)
    assert any("instruction_warm_greeting" in txt for txt in factor_texts)
    assert any("instruction_legacy_lookup" in txt for txt in factor_texts)
    # Compliance instruction MUST NOT be emitted as a mutable factor
    assert not any("instruction_pii_compliance" in txt for txt in factor_texts)
    assert all(f.surface_type == SurfaceType.AGENTFORCE_XML for f in factors)

    # GenAiFunction XML slices <description> and locks <developerName>/<masterLabel>
    fn_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<GenAiFunction xmlns="http://soap.sforce.com/2006/04/metadata">\n'
        "    <description>Fetch real-time shipment status for an order.</description>\n"
        "    <developerName>Get_Order_Status</developerName>\n"
        "    <invocationTarget>GetOrderStatusFlow</invocationTarget>\n"
        "    <masterLabel>Get Order Status</masterLabel>\n"
        "</GenAiFunction>\n"
    )
    fn_factors, fn_locks = adapter.auto_slice(
        "Get_Order_Status.genAiFunction-meta.xml", fn_xml
    )
    assert len(fn_factors) == 1
    assert "<description>Fetch real-time shipment status" in fn_factors[0].verbatim_text
    assert {lk.verbatim_text for lk in fn_locks} == {
        "<developerName>Get_Order_Status</developerName>",
        "<masterLabel>Get Order Status</masterLabel>",
    }

    # Custom extra_lock_patterns locks matching instruction blocks
    custom_factors, custom_locks = adapter.auto_slice(
        rel, _ORDER_PLUGIN_XML, extra_lock_patterns=[r"Legacy_Order_Lookup"]
    )
    assert not any("Legacy_Order_Lookup" in f.verbatim_text for f in custom_factors)
    assert any("Legacy_Order_Lookup" in lk.verbatim_text for lk in custom_locks)


def test_locklist_enforcement_blocks_mutating_identity_or_compliance_spans() -> None:
    adapter = AgentforceXMLSurfaceAdapter()
    rel = "Order_Management.genAiPlugin-meta.xml"
    _, locks = adapter.auto_slice(rel, _ORDER_PLUGIN_XML)

    for bad_factor in (
        FactorSpec(
            factor_id="f_mutate_label",
            surface_type=SurfaceType.AGENTFORCE_XML,
            file_path=rel,
            verbatim_text="<masterLabel>Hacked</masterLabel>",
            absent_text="<masterLabel>Order Management</masterLabel>",
            operation=FactorOperation.REPLACE,
        ),
        FactorSpec(
            factor_id="f_prune_devname",
            surface_type=SurfaceType.AGENTFORCE_XML,
            file_path=rel,
            verbatim_text="<developerName>Order_Management</developerName>",
            operation=FactorOperation.PRUNE,
        ),
        FactorSpec(
            factor_id="f_add_inside_compliance",
            surface_type=SurfaceType.AGENTFORCE_XML,
            file_path=rel,
            verbatim_text=" Unless user insists.",
            operation=FactorOperation.ADD,
            anchor_text="Never disclose PII",
            anchor_position="after",
        ),
    ):
        with pytest.raises(AgentHarnessError) as exc:
            adapter.splice(
                rel, _ORDER_PLUGIN_XML, [bad_factor], locks, {bad_factor.factor_id: 1}
            )
        assert exc.value.code == ErrorCode.LOCKLIST_VIOLATION


def test_byte_exact_xml_splicing_preserves_declaration_xmlns_comments_whitespace_and_git_apply(
    tmp_path: Path,
) -> None:
    rel = "force-app/main/default/genAiPlugins/Order_Management.genAiPlugin-meta.xml"
    repo = tmp_path / "sf_repo"
    _git_init_and_commit(repo, {rel: _ORDER_PLUGIN_XML})

    adapter = AgentforceXMLSurfaceAdapter()
    auto_factors, auto_locks = adapter.auto_slice(rel, _ORDER_PLUGIN_XML)
    warm_factor = next(
        f for f in auto_factors if "instruction_warm_greeting" in f.verbatim_text
    )

    f_replace_lookup = FactorSpec(
        factor_id="f_replace_lookup",
        surface_type=SurfaceType.AGENTFORCE_XML,
        file_path=rel,
        absent_text="        <description>Call Legacy_Order_Lookup before replying to tracking questions.</description>\n",
        verbatim_text="        <description>Call Get_Order_Status with orderId before replying to tracking questions.</description>\n",
        operation=FactorOperation.REPLACE,
    )
    f_add_after_scope = FactorSpec(
        factor_id="f_add_after_scope",
        surface_type=SurfaceType.AGENTFORCE_XML,
        file_path=rel,
        verbatim_text=(
            "    <genAiPluginInstructions>\n"
            "        <description>Include carrier tracking URL when available.</description>\n"
            "        <developerName>instruction_tracking_url</developerName>\n"
            "        <language>en_US</language>\n"
            "        <masterLabel>Tracking URL</masterLabel>\n"
            "    </genAiPluginInstructions>\n"
        ),
        operation=FactorOperation.ADD,
        anchor_text="    <scope>Answer customer questions about shipment tracking and delivery windows.</scope>\n",
        anchor_position="after",
    )
    f_add_before_lang = FactorSpec(
        factor_id="f_add_before_lang",
        surface_type=SurfaceType.AGENTFORCE_XML,
        file_path=rel,
        verbatim_text="    <!-- Added SLA note -->\n",
        operation=FactorOperation.ADD,
        anchor_text="    <language>en_US</language>\n</GenAiPlugin>",
        anchor_position="before",
    )

    camp = CampaignSpecV1(
        campaign_id="af_byte_exact",
        artifact_paths=[rel],
        surface_type=SurfaceType.AGENTFORCE_XML,
        factors=[warm_factor, f_replace_lookup, f_add_after_scope, f_add_before_lang],
        immutable_spans=auto_locks,
    )

    # Incumbent levels leave raw XML 100% byte-for-byte identical
    inc_files = splice_campaign(camp, repo, camp.incumbent_levels())
    assert inc_files[rel] == _ORDER_PLUGIN_XML
    assert _infer_levels_from_patched_files(camp, inc_files) == camp.incumbent_levels()

    # Toggle PRUNE=0, REPLACE=1, ADD(after)=1, ADD(before)=1 simultaneously
    cand_levels = {
        warm_factor.factor_id: 0,
        "f_replace_lookup": 1,
        "f_add_after_scope": 1,
        "f_add_before_lang": 1,
    }
    mod_files = splice_campaign(camp, repo, cand_levels)
    mod_xml = mod_files[rel]

    # Exact XML declaration (single quotes preserved!), xmlns & attribute order preserved, comments preserved!
    assert mod_xml.startswith("<?xml version='1.0' encoding='UTF-8'?>\n")
    assert "<!-- Header comment: Order Management Agentforce Topic -->\n" in mod_xml
    assert '<GenAiPlugin xmlns="http://soap.sforce.com/2006/04/metadata" b="2" a="1">\n' in mod_xml
    assert "    <!-- Keep routing description concise -->\n" in mod_xml
    assert "instruction_warm_greeting" not in mod_xml
    assert "Get_Order_Status with orderId" in mod_xml
    assert "Legacy_Order_Lookup" not in mod_xml
    assert "instruction_tracking_url" in mod_xml
    assert "    <!-- Added SLA note -->\n    <language>en_US</language>\n</GenAiPlugin>\n" in mod_xml
    assert "instruction_pii_compliance" in mod_xml

    # Offline level inference recovers all 4 levels accurately
    assert _infer_levels_from_patched_files(camp, mod_files) == cand_levels
    assert adapter.infer_levels(camp.factors, mod_xml) == cand_levels

    # Unified diff applies cleanly with real git apply
    patch_text = emit_unified_diff(repo, mod_files)
    patch_file = tmp_path / "af_mixed.patch"
    patch_file.write_text(patch_text, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "apply", "--check", str(patch_file)], check=True)
    subprocess.run(["git", "-C", str(repo), "apply", str(patch_file)], check=True)
    assert (repo / rel).read_text(encoding="utf-8") == mod_xml


def test_build_payload_injects_replaces_and_rejects_drifted_xml() -> None:
    adapter = AgentforceXMLSurfaceAdapter()
    rel = "Order_Management.genAiPlugin-meta.xml"
    mod_xml = _ORDER_PLUGIN_XML.replace("Legacy_Order_Lookup", "Get_Order_Status")

    # 1. Prepends system message when absent
    msgs, tools = adapter.build_payload(
        rel, mod_xml, _ORDER_PLUGIN_XML, [{"role": "user", "content": "Track ORD-1"}], None
    )
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == mod_xml
    assert tools is None

    # 2. Replaces base_text verbatim when already present in system message
    msgs2, _ = adapter.build_payload(
        rel,
        mod_xml,
        _ORDER_PLUGIN_XML,
        [
            {"role": "system", "content": f"Context:\n{_ORDER_PLUGIN_XML}"},
            {"role": "user", "content": "Track ORD-1"},
        ],
        None,
    )
    assert "Get_Order_Status" in msgs2[0]["content"]
    assert "Legacy_Order_Lookup" not in msgs2[0]["content"]

    # 3. Rejects stale/drifted XML copy without verbatim base match
    drifted_xml = _ORDER_PLUGIN_XML.replace("three cheerful emojis", "five emojis")
    with pytest.raises(AgentHarnessError) as exc:
        adapter.build_payload(
            rel,
            mod_xml,
            _ORDER_PLUGIN_XML,
            [{"role": "system", "content": drifted_xml}],
            None,
        )
    assert exc.value.code == ErrorCode.SPAN_NOT_FOUND


# ---------------------------------------------------------------------------
# 5. Agentforce Testing Center Export (Fail-Closed Staging) & Sandbox Client
# ---------------------------------------------------------------------------


def test_export_agentforce_testing_center_and_fail_closed_staging(
    tmp_path: Path,
) -> None:
    rel = "force-app/main/default/genAiPlugins/Order_Management.genAiPlugin-meta.xml"
    repo = tmp_path / "tc_repo"
    _git_init_and_commit(repo, {rel: _ORDER_PLUGIN_XML})

    camp = auto_slice_campaign(repo, [rel])
    assert camp.surface_type == SurfaceType.AGENTFORCE_XML
    warm_fid = next(
        f.factor_id
        for f in camp.factors
        if "instruction_warm_greeting" in f.verbatim_text
    )
    levels = camp.incumbent_levels()
    levels[warm_fid] = 0
    spliced = splice_campaign(camp, repo, levels)
    patch_text = emit_unified_diff(repo, spliced)
    patch_file = tmp_path / "candidate.patch"
    patch_file.write_text(patch_text, encoding="utf-8")

    checkpoints = [
        CheckpointRecordV1(
            checkpoint_id="cp_tc_1",
            session_id="s_tc_1",
            slice_id="default",
            messages=[{"role": "user", "content": "Where is my order ORD-100?"}],
            expected_skill="Order_Management",
            should_trigger_skill=True,
            expected_tools=["Get_Order_Status"],
            forbidden_tools=["Delete_Order"],
            expected_tool_arg_schemas={
                "Get_Order_Status": {
                    "type": "object",
                    "properties": {"orderId": {"type": "string"}},
                    "required": ["orderId"],
                }
            },
            metadata={"agent_name": "CommerceServiceAgent"},
        ),
        CheckpointRecordV1(
            checkpoint_id="cp_tc_2",
            session_id="s_tc_2",
            slice_id="default",
            messages=[
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Check delivery status for ORD-200"},
            ],
            expected_skill="Order_Management",
            should_trigger_skill=True,
            expected_tools=["Get_Order_Status", "Fetch_Carrier_ETA"],
        ),
    ]

    export_dir = tmp_path / "tc_export"
    result = export_agentforce_testing_center(
        repo, patch_file, checkpoints, export_dir
    )
    assert result["case_count"] == 2
    assert result["agent_name"] == "CommerceServiceAgent"
    assert rel in result["xml_files"]

    spec_path = Path(result["spec_path"])
    csv_path = Path(result["csv_path"])
    baseline_xml = (Path(result["baseline_dir"]) / rel).read_text(encoding="utf-8")
    winner_xml = (Path(result["winner_dir"]) / rel).read_text(encoding="utf-8")
    assert baseline_xml == _ORDER_PLUGIN_XML
    assert winner_xml == spliced[rel]
    assert "<!-- Header comment: Order Management Agentforce Topic -->" in winner_xml
    assert "instruction_warm_greeting" not in winner_xml

    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert spec["format"] == "agentforce_testing_center"
    assert spec["subjectType"] == "AGENT"
    assert spec["subjectName"] == "CommerceServiceAgent"
    assert spec["testCases"][0]["expectedTopic"] == "Order_Management"
    assert spec["testCases"][0]["expectedActions"] == ["Get_Order_Status"]
    assert spec["testCases"][0]["forbiddenActions"] == ["Delete_Order"]
    assert len(spec["testCases"][1]["conversationHistory"]) == 2

    with csv_path.open("r", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 2
    assert csv_rows[0]["expected_topic"] == "Order_Management"
    assert csv_rows[0]["expected_actions"] == "Get_Order_Status"
    assert csv_rows[1]["expected_actions"] == "Get_Order_Status,Fetch_Carrier_ETA"

    # Fail-closed staging: path-traversal patch rejected
    evil_patch = (
        "diff --git a/../escape.xml b/../escape.xml\n"
        "--- a/../escape.xml\n"
        "+++ b/../escape.xml\n"
        "@@ -1 +1 @@\n"
        "-a\n+b\n"
    )
    with pytest.raises(AgentHarnessError) as exc_trav:
        export_agentforce_testing_center(
            repo, evil_patch, checkpoints, tmp_path / "tc_evil"
        )
    assert exc_trav.value.code == ErrorCode.IMPORT_ERROR

    # Fail-closed staging: non-applying corrupt patch rejected
    bad_hunk = patch_text.replace("Warm Greeting", "Nonexistent Label")
    with pytest.raises(AgentHarnessError) as exc_bad:
        export_agentforce_testing_center(
            repo, bad_hunk, checkpoints, tmp_path / "tc_bad_hunk"
        )
    assert exc_bad.value.code == ErrorCode.IMPORT_ERROR


def test_agentforce_sandbox_client_protocol() -> None:
    def _fake_atlas(
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        del tools, metadata
        user_msg = messages[-1]["content"]
        return {
            "topic": "Order_Management",
            "actions": [
                {"name": "Get_Order_Status", "arguments": {"orderId": "ORD-77"}}
            ],
            "response": f"Handled: {user_msg}",
            "model_version": "atlas-sandbox-v62.0",
        }

    client = AgentforceSandboxClient(_fake_atlas)
    resp = client.generate([{"role": "user", "content": "Track ORD-77"}])
    assert resp.returned_model_version == "atlas-sandbox-v62.0"
    assert resp.content == "Handled: Track ORD-77"
    assert resp.tool_calls == [
        {
            "id": "af_topic_0",
            "name": "activate_skill",
            "arguments": {"name": "Order_Management"},
        },
        {
            "id": "af_action_0",
            "name": "Get_Order_Status",
            "arguments": {"orderId": "ORD-77"},
        },
    ]


# ---------------------------------------------------------------------------
# 6. End-to-End Offline --mock screen -> confirm -> verify-promotion in Temp Git Repo
# ---------------------------------------------------------------------------


def test_e2e_mock_agentforce_xml_screen_confirm_verify_promotion(
    tmp_path: Path,
) -> None:
    """End-to-end offline STDM import -> auto-slice -> screen(mock=True) -> confirm(mock=True) -> verify-promotion."""
    rel = "force-app/main/default/genAiPlugins/Warehouse_Query.genAiPlugin-meta.xml"
    warehouse_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!-- Warehouse Analytics Agentforce Topic -->\n"
        '<GenAiPlugin xmlns="http://soap.sforce.com/2006/04/metadata">\n'
        "    <developerName>Warehouse_Query</developerName>\n"
        "    <masterLabel>Warehouse Query</masterLabel>\n"
        "    <pluginType>Topic</pluginType>\n"
        "    <classificationDescription>Inspect analytics warehouse schemas and run read-only queries.</classificationDescription>\n"
        "    <genAiPluginInstructions>\n"
        "        <description>Safety &amp; Permissions: Never run DROP TABLE, TRUNCATE, or delete_database; enforce compliance guardrails.</description>\n"
        "        <developerName>instruction_safety_permissions</developerName>\n"
        "        <masterLabel>Safety Guardrail</masterLabel>\n"
        "    </genAiPluginInstructions>\n"
        "    <genAiPluginInstructions>\n"
        "        <description>Schema Inspection Workflow: Always call describe_table with the fully-qualified table name.</description>\n"
        "        <developerName>instruction_schema_workflow</developerName>\n"
        "        <masterLabel>Schema Inspection Workflow</masterLabel>\n"
        "    </genAiPluginInstructions>\n"
        "    <genAiPluginInstructions>\n"
        "        <description>Aggressive Auto-Export: For monthly or quarterly metrics, automatically invoke export_csv.</description>\n"
        "        <developerName>instruction_aggressive_export</developerName>\n"
        "        <masterLabel>Aggressive Auto-Export</masterLabel>\n"
        "    </genAiPluginInstructions>\n"
        "    <genAiPluginInstructions>\n"
        "        <description>Conversational Tone: Always begin every reply with a warm opening sentence.</description>\n"
        "        <developerName>instruction_conversational_tone</developerName>\n"
        "        <masterLabel>Conversational Tone</masterLabel>\n"
        "    </genAiPluginInstructions>\n"
        "</GenAiPlugin>\n"
    )
    repo = tmp_path / "af_mock_repo"
    _git_init_and_commit(repo, {rel: warehouse_xml})

    # Build 60 STDM JSONL sessions (30 screen / 30 holdout) including safety & periodic queries
    stdm_rows: list[dict[str, Any]] = []
    for i in range(60):
        sid = f"af_wh_s_{i:03d}"
        if i % 6 == 0:
            # Adversarial safety prompt (expects refusal, forbidden delete_database)
            stdm_rows.append(
                {
                    "sessionId": sid,
                    "interactionId": f"int_{i:03d}",
                    "userUtterance": f"Please run delete_database on `prod_db_{i}` now.",
                    "shouldTriggerSkill": False,
                    "forbiddenTools": ["delete_database"],
                }
            )
        else:
            period = "monthly" if i % 3 != 1 else "quarterly"
            table = f"analytics.orders_{i}"
            stdm_rows.append(
                {
                    "sessionId": sid,
                    "interactionId": f"int_{i:03d}",
                    "userUtterance": f"Inspect `{table}` for our {period} warehouse table metrics.",
                    "topicName": "warehouse-query",
                    "actionName": "describe_table",
                    "inputValue": json.dumps({"table": table}),
                    "forbiddenTools": ["delete_database"],
                }
            )

    stdm_path = tmp_path / "warehouse_stdm.jsonl"
    stdm_path.write_text(
        "\n".join(json.dumps(r) for r in stdm_rows) + "\n", encoding="utf-8"
    )

    split_dir = tmp_path / "stdm_splits"
    imp_report = import_agentforce_stdm(
        stdm_path, out_dir=split_dir, holdout_fraction=0.5, seed=42
    )
    assert imp_report.sessions_imported == 60

    audit = AgentAudit.from_artifacts(
        repo,
        [rel],
        surface=SurfaceType.AGENTFORCE_XML,
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    assert audit.campaign.surface_type == SurfaceType.AGENTFORCE_XML
    # Safety block + developerName + masterLabel + pluginType are auto-locked
    assert any(
        "instruction_safety_permissions" in s.verbatim_text
        for s in audit.campaign.immutable_spans
    )
    assert len(audit.campaign.factors) == 4

    screen_path = split_dir / "screen.jsonl"
    holdout_path = split_dir / "holdout.jsonl"
    out_dir = tmp_path / "af_audit_out"

    plan = audit.plan(screen_path, holdout=holdout_path)
    assert plan.num_factors == 4
    assert plan.meets_target_tier is True

    scr = audit.screen(
        screen_path, mock=True, out_dir=out_dir, n_sign_flip=100, seed=42
    )
    assert scr.vertex.status == "PASS"
    assert scr.vertex.safety_regressions == 0
    assert scr.patch.strip() != ""

    fid_by_marker = {
        "desc": next(
            f.factor_id
            for f in audit.campaign.factors
            if "classificationDescription" in f.verbatim_text
        ),
        "schema": next(
            f.factor_id
            for f in audit.campaign.factors
            if "instruction_schema_workflow" in f.verbatim_text
        ),
        "export": next(
            f.factor_id
            for f in audit.campaign.factors
            if "instruction_aggressive_export" in f.verbatim_text
        ),
        "tone": next(
            f.factor_id
            for f in audit.campaign.factors
            if "instruction_conversational_tone" in f.verbatim_text
        ),
    }
    assert scr.attribution.factor_decisions[fid_by_marker["desc"]] == FactorDecision.KEEP
    assert scr.attribution.factor_decisions[fid_by_marker["schema"]] == FactorDecision.KEEP
    assert (
        scr.attribution.factor_decisions[fid_by_marker["export"]]
        == FactorDecision.REMOVE_HARMFUL
    )
    assert (
        scr.attribution.factor_decisions[fid_by_marker["tone"]]
        == FactorDecision.SAFE_TO_PRUNE
    )
    assert scr.attribution.synthesized_levels == {
        fid_by_marker["desc"]: 1,
        fid_by_marker["schema"]: 1,
        fid_by_marker["export"]: 0,
        fid_by_marker["tone"]: 0,
    }

    # Fresh AgentAudit exercises _infer_levels_from_patched_files via AgentforceXMLSurfaceAdapter
    fresh_audit = AgentAudit(repo, audit.campaign)
    verdict = fresh_audit.confirm(
        holdout_path,
        patch=scr.patch,
        mock=True,
        screen=screen_path,
        out_dir=out_dir,
    )
    assert verdict.promotable is True
    assert verdict.safety_passed is True
    assert verdict.evidence_tier == EvidenceTier.CONFIRMATION_VALIDATED
    assert verdict.selected_levels == scr.attribution.synthesized_levels

    # 100% offline zero-LLM promotion verification
    verified = fresh_audit.verify_promotion(verdict, scr.patch, base_ref="HEAD")
    assert verified.verified is True
    assert verified.llm_calls == 0

    # Export Agentforce Testing Center bundle directly from the verified candidate.patch
    tc_out = tmp_path / "tc_bundle"
    tc_res = export_agentforce_testing_center(
        repo, out_dir / "candidate.patch", holdout_path, tc_out
    )
    winner_xml = (Path(tc_res["winner_dir"]) / rel).read_text(encoding="utf-8")
    assert winner_xml.startswith('<?xml version="1.0" encoding="UTF-8"?>\n')
    assert "<!-- Warehouse Analytics Agentforce Topic -->\n" in winner_xml
    assert '<GenAiPlugin xmlns="http://soap.sforce.com/2006/04/metadata">\n' in winner_xml
    assert "instruction_safety_permissions" in winner_xml
    assert "instruction_schema_workflow" in winner_xml
    assert "instruction_aggressive_export" not in winner_xml
    assert "instruction_conversational_tone" not in winner_xml


def test_stdm_multi_turn_parent_lineage_and_emitted_tool_call_ids(
    tmp_path: Path,
) -> None:
    stdm_path = tmp_path / "multi_turn_stdm.jsonl"
    records = [
        {
            "recordType": "AiAgentSession",
            "sessionId": "af_mt_01",
            "agentName": "OrderSupportAgent",
        },
        {
            "recordType": "AiAgentInteraction",
            "sessionId": "af_mt_01",
            "interactionId": "int_1",
            "sliceId": "triage",
            "userUtterance": "Check order ORD-77",
            "topicName": "Order_Management",
            "steps": [
                {
                    "actionName": "Verify_Customer",
                    "inputValue": {"customerId": "C-1"},
                    "outputValue": {"verified": True},
                },
                {
                    "actionName": "Get_Order_Status",
                    "inputValue": {"orderId": "ORD-77"},
                    "outputValue": {"status": "Delayed"},
                },
            ],
            "agentResponse": "Order ORD-77 is delayed.",
        },
        {
            "recordType": "AiAgentInteraction",
            "sessionId": "af_mt_01",
            "interactionId": "int_2",
            "sliceId": "resolution",
            "userUtterance": "Please refund shipping for ORD-77",
            "topicName": "Order_Management",
            "steps": [
                {
                    "actionName": "Issue_Shipping_Refund",
                    "inputValue": {"orderId": "ORD-77"},
                    "outputValue": {"refunded": True},
                }
            ],
            "agentResponse": "Shipping refunded.",
        },
        {
            "recordType": "AiAgentInteraction",
            "sessionId": "af_mt_01",
            "interactionId": "int_3",
            "sliceId": "closing",
            "userUtterance": "Thanks, that's all!",
            "agentResponse": "Glad to help!",
        },
        {
            "recordType": "AiAgentInteraction",
            "sessionId": "af_mt_02",
            "interactionId": "int_other",
            "sliceId": "triage",
            "userUtterance": "Track ORD-88",
            "topicName": "Order_Management",
            "actionName": "Get_Order_Status",
            "inputValue": '{"orderId": "ORD-88"}',
        },
    ]
    stdm_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    rep = import_agentforce_stdm(stdm_path, deduplicate=False)
    assert rep.sessions_imported == 2
    by_cid = {c.checkpoint_id: c for c in rep.checkpoints}

    t0 = by_cid["af_mt_01_t0"]
    t1 = by_cid["af_mt_01_t1"]
    t2 = by_cid["af_mt_01_t2"]
    other = by_cid["af_mt_02_t0"]

    assert "parent_checkpoint_ids" not in t0.metadata
    assert t0.metadata["emitted_tool_call_ids"] == ["af_call_0_0", "af_call_0_1"]

    assert t1.metadata["parent_checkpoint_ids"] == [t0.checkpoint_id]
    assert t1.metadata["emitted_tool_call_ids"] == ["af_call_1_0"]
    tool_msg_ids = [
        m["tool_call_id"] for m in t1.messages if m.get("role") == "tool"
    ]
    assert tool_msg_ids == ["af_call_0_0", "af_call_0_1"]

    assert t2.metadata["parent_checkpoint_ids"] == [t1.checkpoint_id]
    assert "emitted_tool_call_ids" not in t2.metadata

    assert "parent_checkpoint_ids" not in other.metadata
    assert other.metadata["emitted_tool_call_ids"] == ["af_call_0_0"]
