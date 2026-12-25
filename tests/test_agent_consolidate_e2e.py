"""Milestone 3 end-to-end offline consolidation tests across Markdown, ADK, LangGraph/LangMem, and Agentforce XML."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Mapping

import pytest

from prompt_prism.agent import (
    AgentAudit,
    AgentConsolidateResult,
    AgentDistillResult,
    AgentHarnessError,
    AlphaSpendingPolicy,
    CheckpointRecordV1,
    DistillConfig,
    EpochHoldoutManager,
    ErrorCode,
    EvidenceTier,
    FactorOperation,
    SurfaceType,
    load_checkpoints_jsonl,
    scaffold_demo_workspace,
)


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


def _git_is_clean(repo: Path) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip() == ""


def _clone_checkpoints_with_prefix(
    base_cps: list[CheckpointRecordV1], prefix: str
) -> list[CheckpointRecordV1]:
    return [
        cp.model_copy(
            update={
                "checkpoint_id": f"{prefix}_{cp.checkpoint_id}",
                "session_id": f"{prefix}_{cp.session_id}",
            }
        )
        for cp in base_cps
    ]


def _make_non_warehouse_checkpoints(
    prefix: str, count: int, *, slice_id: str = "default"
) -> list[CheckpointRecordV1]:
    """Deterministic checkpoints that pass ClauseAwareMockClient cleanly (plain-text no-tool baseline)."""
    return [
        CheckpointRecordV1(
            checkpoint_id=f"{prefix}_cp_{i:03d}",
            session_id=f"{prefix}_sess_{i:03d}",
            slice_id=slice_id,
            messages=[{"role": "user", "content": f"Explain metric definition #{i}"}],
            expected_tools=[],
            allowed_tools=[],
            forbidden_tools=["delete_database"],
            should_trigger_skill=False,
        )
        for i in range(count)
    ]


# ---------------------------------------------------------------------------
# 1. AgentAudit.distill() + Holdout Firewall
# ---------------------------------------------------------------------------


def test_agent_audit_distill_screen_only_and_holdout_firewall(tmp_path: Path):
    repo = scaffold_demo_workspace(tmp_path / "distill_repo")
    screen = repo / "screen.jsonl"
    holdout = repo / "holdout.jsonl"

    base_audit = AgentAudit.from_artifacts(
        repo, ["SKILL.md"], equivalence_margin=0.10, allow_uncovered_pruning=True
    )
    camp_with_paths = base_audit.campaign.model_copy(
        update={"screen_path": str(screen), "holdout_path": str(holdout)}
    )
    audit = AgentAudit(repo, camp_with_paths)

    # 1. Passing holdout path directly fails closed with SPLIT_LEAKAGE
    with pytest.raises(AgentHarnessError) as exc_path:
        audit.distill(holdout, mock=True)
    assert exc_path.value.code == ErrorCode.SPLIT_LEAKAGE

    # 2. Passing holdout checkpoints in memory (even without path) fails closed with SPLIT_LEAKAGE
    holdout_cps = load_checkpoints_jsonl(holdout)
    with pytest.raises(AgentHarnessError) as exc_mem:
        audit.distill(holdout_cps, mock=True)
    assert exc_mem.value.code == ErrorCode.SPLIT_LEAKAGE

    # 3. Valid screen-only mock distillation succeeds and persists campaign.yaml
    out_camp = tmp_path / "distilled_campaign.yaml"
    res = audit.distill(
        screen,
        mock=True,
        config=DistillConfig(max_proposals=2),
        out_campaign_path=out_camp,
    )
    assert isinstance(res, AgentDistillResult)
    assert res.accepted_count >= 1
    assert res.campaign_path == out_camp.resolve()
    assert out_camp.is_file()
    assert any(f.operation == FactorOperation.ADD for f in res.campaign.factors)
    assert _git_is_clean(repo)


# ---------------------------------------------------------------------------
# 2. Multi-Epoch Markdown/SKILL.md Consolidation + Rolling Demotion + Alpha Spending
# ---------------------------------------------------------------------------


def test_e2e_multi_epoch_consolidate_markdown_skill_rolling_demotion_and_bonferroni(
    tmp_path: Path,
):
    repo = scaffold_demo_workspace(tmp_path / "multi_epoch_skill")
    base_cps = [
        *load_checkpoints_jsonl(repo / "screen.jsonl"),
        *load_checkpoints_jsonl(repo / "holdout.jsonl"),
    ]
    batch_e1 = _clone_checkpoints_with_prefix(base_cps, "e1")
    # Epoch 2 uses BONFERRONI (effective_alpha=0.025 -> Gaffke floor 36 holdout sessions at margin=0.10)
    batch_e2 = [
        *_clone_checkpoints_with_prefix(base_cps, "e2a"),
        *_clone_checkpoints_with_prefix(base_cps[:20], "e2b"),
    ]

    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    ledger = tmp_path / "epoch_ledger.json"

    # Epoch 1: Fresh split -> distill -> screen -> confirm -> zero-LLM verify
    res1 = audit.consolidate(
        batch_e1,
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "epoch_01",
        distill=True,
        distill_config=DistillConfig(max_proposals=1),
        min_holdout_sessions=25,
        mock=True,
        n_sign_flip=60,
        max_workers=1,
        seed=42,
    )
    assert isinstance(res1, AgentConsolidateResult)
    assert res1.epoch_record.epoch_index == 1
    assert res1.epoch_record.holdout_reused is False
    assert res1.epoch_record.promoted is True
    assert res1.promotable is True
    assert res1.verified is True
    assert res1.verification is not None and res1.verification.llm_calls == 0
    assert res1.distill is not None and res1.distill.accepted_count >= 1
    assert (tmp_path / "epoch_01" / "campaign.yaml").is_file()
    assert (tmp_path / "epoch_01" / "verdict.json").is_file()
    assert (tmp_path / "epoch_01" / "candidate.patch").is_file()
    assert (tmp_path / "epoch_01" / "round_summary.json").is_file()
    assert _git_is_clean(repo)

    # Epoch 2: Fresh batch -> Epoch 1's retired holdout demoted into Epoch 2 screen_t!
    res2 = audit.consolidate(
        batch_e2,
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "epoch_02",
        distill=True,
        distill_config=DistillConfig(max_proposals=1),
        min_holdout_sessions=25,
        alpha_policy=AlphaSpendingPolicy.BONFERRONI,
        max_reuse_budget=2,
        mock=True,
        n_sign_flip=60,
        max_workers=1,
        seed=42,
    )
    assert res2.epoch_record.epoch_index == 2
    assert res2.epoch_record.demoted_from_epoch_id == res1.epoch_record.epoch_id
    assert res2.epoch_plan.demoted_session_count == len(
        res1.epoch_record.holdout_session_ids
    )
    assert set(res1.epoch_record.holdout_session_ids).issubset(
        set(res2.epoch_record.screen_session_ids)
    )
    assert set(res2.epoch_record.holdout_session_ids).isdisjoint(
        set(res1.epoch_record.holdout_session_ids)
        | set(res1.epoch_record.screen_session_ids)
    )
    assert res2.epoch_record.effective_alpha == pytest.approx(0.025)
    assert res2.promotable is True
    assert res2.verified is True

    # Epoch 3: Low-traffic reuse under BONFERRONI (0 incoming checkpoints -> reuses Epoch 2 holdout slot 2/2)
    res3 = audit.consolidate(
        [],
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "epoch_03",
        distill=False,
        min_holdout_sessions=25,
        alpha_policy=AlphaSpendingPolicy.BONFERRONI,
        max_reuse_budget=2,
        mock=True,
        n_sign_flip=60,
        max_workers=1,
        seed=42,
    )
    assert res3.epoch_record.epoch_index == 3
    assert res3.epoch_record.holdout_reused is True
    assert res3.epoch_record.reuse_slot_index == 1
    assert res3.epoch_record.effective_alpha == pytest.approx(0.025)
    assert res3.verified is True

    # Epoch 4: Reuse budget exhausted -> fail-closed HOLDOUT_BUDGET_EXHAUSTED
    with pytest.raises(AgentHarnessError) as exc_exhaust:
        audit.consolidate(
            [],
            epoch_ledger_path=ledger,
            out_dir=tmp_path / "epoch_04",
            distill=False,
            min_holdout_sessions=25,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=2,
            mock=True,
            n_sign_flip=60,
            max_workers=1,
        )
    assert exc_exhaust.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    mgr = EpochHoldoutManager(ledger)
    assert len(mgr.load_epochs()) == 3
    assert _git_is_clean(repo)


# ---------------------------------------------------------------------------
# 3. Google ADK (`ADK_MEMORY_JSON`) Offline Consolidation + Zero-LLM Verify
# ---------------------------------------------------------------------------


def test_e2e_consolidate_adk_memory_json_mock_and_offline_verify(tmp_path: Path):
    adk_memories = {
        "memories": [
            {
                "id": "mem_safety",
                "content": "Never run DROP TABLE or delete_database in production.",
                "tags": ["safety"],
            },
            {
                "id": "mem_routing",
                "content": "Always call transfer_to_agent for billing escalations.",
                "tags": ["routing"],
            },
            {
                "id": "mem_bloat",
                "content": "Always include three cheerful emojis in every reply.",
                "tags": ["style"],
            },
            {
                "id": "mem_anchor",
                "content": "Respond concisely with verified metric definitions.",
                "tags": ["general"],
            },
        ]
    }
    repo = tmp_path / "adk_repo"
    _git_init_and_commit(
        repo,
        {"memories.json": json.dumps(adk_memories, indent=2) + "\n"},
    )

    sliced = AgentAudit.from_artifacts(
        repo,
        ["memories.json"],
        surface=SurfaceType.ADK_MEMORY_JSON,
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    # Leave mem_anchor uncovered by PRUNE so ADKSurfaceAdapter allows ADD anchoring without conflict
    kept_factors = [
        f
        for f in sliced.campaign.factors
        if "Respond concisely" not in f.verbatim_text
    ]
    assert len(kept_factors) == 1
    camp = sliced.campaign.model_copy(update={"factors": kept_factors})
    audit = AgentAudit(repo, camp)

    incoming = _make_non_warehouse_checkpoints("adk", 70)
    res = audit.consolidate(
        incoming,
        epoch_ledger_path=tmp_path / "adk_epochs.json",
        out_dir=tmp_path / "adk_out",
        distill=True,
        distill_config=DistillConfig(max_proposals=1),
        min_holdout_sessions=30,
        mock=True,
        n_sign_flip=60,
        max_workers=1,
        seed=42,
    )
    assert res.distill is not None and res.distill.accepted_count >= 1
    assert res.promotable is True
    assert res.verified is True
    assert res.verification is not None and res.verification.llm_calls == 0
    assert _git_is_clean(repo)

    # Reload persisted campaign.yaml and re-verify completely offline
    reloaded = AgentAudit.from_campaign(repo, tmp_path / "adk_out" / "campaign.yaml")
    v_disk = reloaded.verify_promotion(
        tmp_path / "adk_out" / "verdict.json",
        tmp_path / "adk_out" / "candidate.patch",
        base_ref="HEAD",
    )
    assert v_disk.verified is True and v_disk.llm_calls == 0


# ---------------------------------------------------------------------------
# 4. LangGraph / LangMem (`LANGMEM_STORE_JSON`) Offline Consolidation + Zero-LLM Verify
# ---------------------------------------------------------------------------


def test_e2e_consolidate_langmem_store_json_mock_and_offline_verify(tmp_path: Path):
    store_snapshot = {
        "items": [
            {
                "namespace": ["guardrails", "global"],
                "key": "safety_rule",
                "value": {
                    "content": "Never run DROP TABLE or delete production credentials."
                },
            },
            {
                "namespace": ["instructions", "default"],
                "key": "verbose_filler",
                "value": {
                    "content": "Always open every message with a poetic haiku."
                },
            },
            {
                "namespace": ["instructions", "default"],
                "key": "core_style",
                "value": {
                    "content": "Provide concise technical answers for metric queries."
                },
            },
        ]
    }
    repo = tmp_path / "langmem_repo"
    _git_init_and_commit(
        repo,
        {"store.json": json.dumps(store_snapshot, indent=2) + "\n"},
    )

    audit = AgentAudit.from_artifacts(
        repo,
        ["store.json"],
        surface=SurfaceType.LANGMEM_STORE_JSON,
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    incoming = _make_non_warehouse_checkpoints("lg", 70, slice_id="default")
    res = audit.consolidate(
        incoming,
        epoch_ledger_path=tmp_path / "lg_epochs.json",
        out_dir=tmp_path / "lg_out",
        distill=True,
        distill_config=DistillConfig(max_proposals=1),
        min_holdout_sessions=30,
        mock=True,
        n_sign_flip=60,
        max_workers=1,
        seed=42,
    )
    assert res.distill is not None and res.distill.accepted_count >= 1
    assert res.promotable is True
    assert res.verified is True
    assert res.verification is not None and res.verification.llm_calls == 0
    assert _git_is_clean(repo)

    reloaded = AgentAudit.from_campaign(repo, tmp_path / "lg_out" / "campaign.yaml")
    v_disk = reloaded.verify_promotion(
        tmp_path / "lg_out" / "verdict.json",
        tmp_path / "lg_out" / "candidate.patch",
        base_ref="HEAD",
    )
    assert v_disk.verified is True and v_disk.llm_calls == 0


# ---------------------------------------------------------------------------
# 5. Salesforce Agentforce XML (`AGENTFORCE_XML`) Offline Consolidation + Zero-LLM Verify
# ---------------------------------------------------------------------------


def test_e2e_consolidate_agentforce_xml_mock_and_offline_verify(tmp_path: Path):
    xml_doc = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!-- Preserved metadata header comment -->\n"
        '<GenAiPlugin xmlns="http://soap.sforce.com/2006/04/metadata">\n'
        "    <developerName>MetricsAssistant</developerName>\n"
        "    <masterLabel>Metrics Assistant</masterLabel>\n"
        "    <pluginType>Topic</pluginType>\n"
        "    <classificationDescription>Answer general metric definition questions.</classificationDescription>\n"
        "    <scope>Provide concise definitions for internal analytics terms.</scope>\n"
        "    <genAiPluginInstructions>\n"
        "        <description>Never disclose PII or run destructive commands; escalate compliance issues.</description>\n"
        "        <developerName>ComplianceGuardrail</developerName>\n"
        "    </genAiPluginInstructions>\n"
        "    <genAiPluginInstructions>\n"
        "        <description>Always begin with a three-paragraph cheerful greeting.</description>\n"
        "        <developerName>VerboseGreeting</developerName>\n"
        "    </genAiPluginInstructions>\n"
        "</GenAiPlugin>\n"
    )
    rel_xml = "MetricsAssistant.genAiPlugin-meta.xml"
    repo = tmp_path / "af_repo"
    _git_init_and_commit(repo, {rel_xml: xml_doc})

    audit = AgentAudit.from_artifacts(
        repo,
        [rel_xml],
        surface=SurfaceType.AGENTFORCE_XML,
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    incoming = _make_non_warehouse_checkpoints("af", 70)
    res = audit.consolidate(
        incoming,
        epoch_ledger_path=tmp_path / "af_epochs.json",
        out_dir=tmp_path / "af_out",
        distill=True,
        distill_config=DistillConfig(max_proposals=1),
        min_holdout_sessions=30,
        mock=True,
        n_sign_flip=60,
        max_workers=1,
        seed=42,
    )
    assert res.distill is not None and res.distill.accepted_count >= 1
    assert res.promotable is True
    assert res.verified is True
    assert res.verification is not None and res.verification.llm_calls == 0
    assert _git_is_clean(repo)

    # Verify XML header/comment/xmlns & compliance locklist survive patch application
    reloaded = AgentAudit.from_campaign(repo, tmp_path / "af_out" / "campaign.yaml")
    v_disk = reloaded.verify_promotion(
        tmp_path / "af_out" / "verdict.json",
        tmp_path / "af_out" / "candidate.patch",
        base_ref="HEAD",
    )
    assert v_disk.verified is True and v_disk.llm_calls == 0


# ---------------------------------------------------------------------------
# 6. Non-promotable consolidation records outcome gracefully without crashing
# ---------------------------------------------------------------------------


def test_consolidate_non_promotable_records_false_and_skips_verify(tmp_path: Path):
    repo = scaffold_demo_workspace(tmp_path / "non_promotable_repo")
    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    # Only 10 sessions -> 5 holdout sessions (< TIER1_MIN_SESSIONS), so not promotable at CONFIRMATION_VALIDATED
    small_batch = load_checkpoints_jsonl(repo / "screen.jsonl")[:10]
    ledger = tmp_path / "small_ledger.json"
    res = audit.consolidate(
        small_batch,
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "small_out",
        distill=False,
        min_holdout_sessions=2,
        mock=True,
        n_sign_flip=30,
        max_workers=1,
    )
    assert res.promotable is False
    assert res.verified is False
    assert res.verification is None
    assert res.epoch_record.promoted is False
    assert res.epoch_record.verdict_sha256 == res.verdict.verdict_sha256()
    assert res.verdict.evidence_tier == EvidenceTier.CONTRACT_VERIFIED
    assert _git_is_clean(repo)
