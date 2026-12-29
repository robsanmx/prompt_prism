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
    """Deterministic checkpoints for non-warehouse adapters; includes a small failing slice for non-blind distill."""
    return [
        CheckpointRecordV1(
            checkpoint_id=f"{prefix}_cp_{i:03d}",
            session_id=f"{prefix}_sess_{i:03d}",
            slice_id=slice_id,
            messages=[{"role": "user", "content": f"Explain metric definition #{i}"}],
            expected_tools=["lookup_metric"] if i % 10 == 0 else [],
            allowed_tools=["lookup_metric"] if i % 10 == 0 else [],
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
    # 20 sessions -> 10 screen (prunes harmful clause) & 10 holdout (< TIER1_MIN_SESSIONS), so not promotable
    small_batch = load_checkpoints_jsonl(repo / "screen.jsonl")[:20]
    ledger = tmp_path / "small_ledger.json"
    res = audit.consolidate(
        small_batch,
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "small_out",
        distill=False,
        min_holdout_sessions=2,
        mock=True,
        n_sign_flip=100,
        max_workers=1,
    )
    assert res.promotable is False
    assert ErrorCode.NO_OP_PATCH not in res.verdict.failure_codes
    assert ErrorCode.TIER_BELOW_MINIMUM in res.verdict.failure_codes
    assert res.verified is False
    assert res.verification is None
    assert res.epoch_record.promoted is False
    assert res.epoch_record.verdict_sha256 == res.verdict.verdict_sha256()
    assert res.verdict.evidence_tier == EvidenceTier.CONTRACT_VERIFIED
    assert len(EpochHoldoutManager(ledger).load_epochs()) == 1
    assert _git_is_clean(repo)


# ---------------------------------------------------------------------------
# 7. WP-1 / WP-2 Consolidation Atomicity, No-Op Short-Circuit & Ledger Sync
# ---------------------------------------------------------------------------


def test_consolidate_crash_in_screen_or_stale_ref_preserves_epoch_ledger_and_sessions(
    tmp_path: Path,
):
    repo = scaffold_demo_workspace(tmp_path / "crash_repo")
    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    batch = [
        *load_checkpoints_jsonl(repo / "screen.jsonl"),
        *load_checkpoints_jsonl(repo / "holdout.jsonl"),
    ]
    ledger = tmp_path / "crash_epochs.json"

    # Simulated failure mid-epoch (invalid base_ref fails in screen/distill after prepare_epoch)
    with pytest.raises(AgentHarnessError):
        audit.consolidate(
            batch,
            epoch_ledger_path=ledger,
            out_dir=tmp_path / "failed_out",
            base_ref="refs/heads/definitely-nonexistent-branch",
            distill=False,
            min_holdout_sessions=25,
            mock=True,
            n_sign_flip=50,
            max_workers=1,
        )

    mgr = EpochHoldoutManager(ledger)
    assert mgr.load_epochs() == []
    assert mgr.seen_session_ids() == set()

    # Re-running the EXACT same batch after recovery succeeds as epoch_0001 with zero filtered sessions
    res = audit.consolidate(
        batch,
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "recovered_out",
        base_ref="HEAD",
        distill=False,
        min_holdout_sessions=25,
        mock=True,
        n_sign_flip=50,
        max_workers=1,
    )
    assert res.epoch_record.epoch_index == 1
    assert res.epoch_plan.new_session_count == len({cp.session_id for cp in batch})
    assert res.epoch_plan.warnings == []
    assert res.promotable is True
    assert len(mgr.load_epochs()) == 1


def test_consolidate_noop_patch_skips_holdout_and_does_not_promote(tmp_path: Path):
    repo = scaffold_demo_workspace(tmp_path / "noop_repo")
    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    tiny_batch = load_checkpoints_jsonl(repo / "screen.jsonl")[:8]
    ledger = tmp_path / "noop_epochs.json"
    out_dir = tmp_path / "noop_out"

    res = audit.consolidate(
        tiny_batch,
        epoch_ledger_path=ledger,
        out_dir=out_dir,
        distill=False,
        min_holdout_sessions=2,
        mock=True,
        n_sign_flip=30,
        max_workers=1,
    )
    assert res.promotable is False
    assert res.verified is False
    assert res.verification is None
    assert res.verdict.failure_codes == [ErrorCode.NO_OP_PATCH]
    assert res.verdict.holdout_lease is None
    assert res.verdict.n_confirm_sessions == 0
    assert res.verdict.metadata.get("noop_patch") is True
    assert res.verdict.metadata.get("epoch_id") == "epoch_0001"
    # No-op patch must NOT commit to the epoch ledger or burn holdout/seen sessions
    mgr = EpochHoldoutManager(ledger)
    assert mgr.load_epochs() == []
    assert mgr.seen_session_ids() == set()

    # Explicit confirm() fails closed with NO_OP_PATCH unless allow_noop_patch=True
    with pytest.raises(AgentHarnessError) as exc_noop:
        audit.confirm(
            repo / "holdout.jsonl",
            patch="",
            out_dir=tmp_path / "confirm_noop",
            mock=True,
            max_workers=1,
        )
    assert exc_noop.value.code == ErrorCode.NO_OP_PATCH


def test_consolidate_empty_screen_on_reuse_fails_closed(tmp_path: Path):
    repo = scaffold_demo_workspace(tmp_path / "empty_screen_repo")
    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    batch = [
        *load_checkpoints_jsonl(repo / "screen.jsonl"),
        *load_checkpoints_jsonl(repo / "holdout.jsonl"),
    ]
    ledger = tmp_path / "empty_screen_epochs.json"

    res1 = audit.consolidate(
        batch,
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "ep1",
        distill=False,
        min_holdout_sessions=25,
        alpha_policy=AlphaSpendingPolicy.BONFERRONI,
        max_reuse_budget=2,
        mock=True,
        n_sign_flip=200,
        max_workers=1,
    )
    assert res1.promotable is True

    # Epoch 2 with 0 incoming checkpoints and NO retired holdout bank has 0 screen checkpoints -> fail closed!
    with pytest.raises(AgentHarnessError) as exc_empty:
        audit.consolidate(
            [],
            epoch_ledger_path=ledger,
            out_dir=tmp_path / "ep2_empty",
            distill=False,
            min_holdout_sessions=25,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=2,
            mock=True,
            n_sign_flip=200,
            max_workers=1,
        )
    assert exc_empty.value.code == ErrorCode.INSUFFICIENT_EVIDENCE
    # Must NOT have burned reuse slot 2/2
    assert len(EpochHoldoutManager(ledger).load_epochs()) == 1


def test_consolidate_shared_holdout_lease_slot_sync_and_metadata_in_verdict_sha(
    tmp_path: Path,
):
    from prompt_prism.agent.models import VerdictV1

    repo = scaffold_demo_workspace(tmp_path / "lease_sync_repo")
    base_cps = [
        *load_checkpoints_jsonl(repo / "screen.jsonl"),
        *load_checkpoints_jsonl(repo / "holdout.jsonl"),
    ]
    batch_e1 = _clone_checkpoints_with_prefix(base_cps, "ls1")
    batch_e2 = _clone_checkpoints_with_prefix(base_cps, "ls2")
    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    ledger = tmp_path / "lease_sync_epochs.json"

    audit.consolidate(
        batch_e1,
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "ls_e1",
        distill=False,
        min_holdout_sessions=25,
        mock=True,
        n_sign_flip=50,
        max_workers=1,
    )
    res2 = audit.consolidate(
        batch_e2,
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "ls_e2",
        distill=False,
        min_holdout_sessions=25,
        alpha_policy=AlphaSpendingPolicy.BONFERRONI,
        max_reuse_budget=2,
        mock=True,
        n_sign_flip=200,
        max_workers=1,
    )
    res3 = audit.consolidate(
        [],
        epoch_ledger_path=ledger,
        out_dir=tmp_path / "ls_e3",
        distill=False,
        min_holdout_sessions=25,
        alpha_policy=AlphaSpendingPolicy.BONFERRONI,
        max_reuse_budget=2,
        mock=True,
        n_sign_flip=200,
        max_workers=1,
    )

    # Shared lease ledger must track both reads on the reused holdout partition
    assert res2.verdict.holdout_lease is not None
    assert res3.verdict.holdout_lease is not None
    assert res2.verdict.holdout_lease.slot_index == 1
    assert res3.verdict.holdout_lease.slot_index == 2
    assert (tmp_path / "lease_sync_epochs_holdout_leases.json").is_file()

    # epoch_id, reuse_slot_index, truncated_cells must be stamped BEFORE verdict_sha256 & verdict.json write
    disk_verdict = VerdictV1.model_validate_json(
        (tmp_path / "ls_e3" / "verdict.json").read_text(encoding="utf-8")
    )
    assert disk_verdict.metadata["epoch_id"] == "epoch_0003"
    assert disk_verdict.metadata["reuse_slot_index"] == 1
    assert disk_verdict.metadata["truncated_cells"] == 0
    assert disk_verdict.verdict_sha256() == res3.verdict.verdict_sha256()
    assert disk_verdict.verdict_sha256() == res3.epoch_record.verdict_sha256


def test_consolidate_passes_incumbent_cells_to_distill_without_double_billing(
    tmp_path: Path,
):
    from prompt_prism.agent.mock import ClauseAwareMockClient
    from prompt_prism.core.llm import CallableLLM, LLMResponse

    repo = scaffold_demo_workspace(tmp_path / "nobill_repo")
    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    batch = [
        *load_checkpoints_jsonl(repo / "screen.jsonl"),
        *load_checkpoints_jsonl(repo / "holdout.jsonl"),
    ]

    inner = ClauseAwareMockClient()
    call_count = {"n": 0}

    class _CountingMockClient:
        def generate(self, prompt: str, **kwargs):
            call_count["n"] += 1
            return inner.generate(prompt, **kwargs)

    distill_stub = CallableLLM(
        lambda _p, **_kw: LLMResponse(
            content=json.dumps(
                {
                    "proposals": [
                        {
                            "surface_type": "skill_md",
                            "operation": "add",
                            "file_path": "SKILL.md",
                            "verbatim_text": "\n## Distilled Check\nVerify table columns before querying.\n",
                            "absent_text": "",
                            "anchor_text": "# Warehouse Query Skill\n",
                            "anchor_position": "after",
                        }
                    ]
                }
            ),
            token_usage={"prompt_tokens": 50, "completion_tokens": 30},
        )
    )

    # Pre-distill incumbent baseline MUST be reused by screen() (zero extra triage calls).
    res = audit.consolidate(
        batch,
        epoch_ledger_path=tmp_path / "nobill_epochs.json",
        out_dir=tmp_path / "nobill_out",
        distill=True,
        distill_config=DistillConfig(max_proposals=1),
        min_holdout_sessions=25,
        client=_CountingMockClient(),
        distill_client=distill_stub,
        mock=False,
        n_sign_flip=50,
        max_workers=1,
        seed=42,
    )
    assert res.distill is not None
    assert res.distill.accepted_count >= 1
    # Verify distillation was non-blind (found real failing sessions from precomputed incumbent cells)
    assert len(res.distill.distill_result.failure_clusters) >= 1
    assert any(
        c.failure_count > 0 for c in res.distill.distill_result.failure_clusters
    )
    n_screen = len(res.epoch_plan.screen_checkpoints)
    n_holdout = len(res.epoch_plan.holdout_checkpoints)
    # Expected LLM calls: 2*n_screen (triage ONCE, not twice!) + screening DoE arms*n_screen + confirm(2*repeats*n_holdout)
    # With 5 factors -> PB-8 or 2^(5-1)=16 arms; triage is 2*n_screen (NOT 4*n_screen).
    triage_plus_screen_max = (2 + 16 + 1) * n_screen + 4 * n_holdout
    assert call_count["n"] <= triage_plus_screen_max


def test_consolidate_shares_single_spend_tracker_across_phases(tmp_path: Path):
    from prompt_prism.agent.runner import SpendTracker

    repo = scaffold_demo_workspace(tmp_path / "spend_repo")
    audit = AgentAudit.from_artifacts(
        repo,
        ["SKILL.md"],
        equivalence_margin=0.10,
        allow_uncovered_pruning=True,
    )
    batch = [
        *load_checkpoints_jsonl(repo / "screen.jsonl"),
        *load_checkpoints_jsonl(repo / "holdout.jsonl"),
    ]
    # Measure full cost first with a generous tracker
    probe_tracker = SpendTracker(budget_usd=100.0)
    res_full = audit.consolidate(
        batch,
        epoch_ledger_path=tmp_path / "probe_epochs.json",
        out_dir=tmp_path / "probe_out",
        distill=False,
        min_holdout_sessions=25,
        mock=True,
        n_sign_flip=50,
        max_workers=1,
        spend_tracker=probe_tracker,
    )
    assert res_full.promotable is True
    assert probe_tracker.spent_usd > 0.0

    # Set budget to half of full consolidate cost: passes screen partially / fails combined budget!
    tight_ledger = tmp_path / "tight_epochs.json"
    tight_tracker = SpendTracker(budget_usd=probe_tracker.spent_usd * 0.5)
    with pytest.raises(AgentHarnessError) as exc_cost:
        audit.consolidate(
            batch,
            epoch_ledger_path=tight_ledger,
            out_dir=tmp_path / "tight_out",
            distill=False,
            min_holdout_sessions=25,
            mock=True,
            n_sign_flip=50,
            max_workers=1,
            spend_tracker=tight_tracker,
        )
    assert exc_cost.value.code == ErrorCode.COST_LIMIT_EXCEEDED
    # Budget abort must not leave a burnt epoch in the ledger
    assert EpochHoldoutManager(tight_ledger).load_epochs() == []


# ---------------------------------------------------------------------------
# 8. Importer Lineage + Distill Trajectory RCA End-to-End Isolation
# ---------------------------------------------------------------------------


def test_e2e_importer_lineage_to_distill_rca_root_cause_isolation(
    tmp_path: Path,
) -> None:
    from prompt_prism.agent import (
        CausalRole,
        RootCauseReport,
        ScoringPolicy,
        import_langgraph_traces,
        splice_campaign,
        validate_locklist,
    )
    from prompt_prism.agent.runner import ReplayCellResult
    from prompt_prism.core.llm import LLMResponse

    # 1. LangSmith multi-turn trace with wrapper chain runs bridging LLM checkpoints
    ls_runs = [
        # Session 1: router -> [wrapper chain] -> coder -> reviewer (all 3 fail)
        {
            "id": "root_s1",
            "trace_id": "tr_s1",
            "name": "LangGraph",
            "run_type": "chain",
            "start_time": "2026-12-28T11:00:00Z",
            "extra": {"metadata": {"thread_id": "th_e2e_chain"}},
        },
        {
            "id": "run_router",
            "parent_run_id": "root_s1",
            "trace_id": "tr_s1",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T11:00:01Z",
            "extra": {
                "metadata": {
                    "thread_id": "th_e2e_chain",
                    "langgraph_node": "router",
                }
            },
            "inputs": {
                "messages": [{"role": "user", "content": "Patch checkout bug"}]
            },
            "outputs": {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "tc_r1", "name": "route_task", "args": {"lane": "code"}}
                        ],
                    }
                ]
            },
        },
        {
            "id": "run_mid_wrap",
            "parent_run_id": "run_router",
            "trace_id": "tr_s1",
            "name": "coder_wrapper",
            "run_type": "chain",
            "start_time": "2026-12-28T11:00:02Z",
            "extra": {
                "metadata": {
                    "thread_id": "th_e2e_chain",
                    "langgraph_node": "coder",
                }
            },
        },
        {
            "id": "run_coder",
            "parent_run_id": "run_mid_wrap",
            "trace_id": "tr_s1",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T11:00:03Z",
            "extra": {
                "metadata": {
                    "thread_id": "th_e2e_chain",
                    "langgraph_node": "coder",
                }
            },
            "inputs": {
                "messages": [
                    {"role": "user", "content": "Patch checkout bug"},
                    {"role": "tool", "tool_call_id": "tc_r1", "content": "lane=code"},
                ]
            },
            "outputs": {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_c1",
                                "name": "write_patch",
                                "args": {"file_path": "checkout.py"},
                            }
                        ],
                    }
                ]
            },
        },
        {
            "id": "run_reviewer",
            "parent_run_id": "run_coder",
            "trace_id": "tr_s1",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T11:00:04Z",
            "extra": {
                "metadata": {
                    "thread_id": "th_e2e_chain",
                    "langgraph_node": "reviewer",
                }
            },
            "inputs": {
                "messages": [
                    {"role": "user", "content": "Review checkout patch"},
                    {"role": "tool", "tool_call_id": "tc_c1", "content": "patched"},
                ]
            },
            "outputs": {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "tc_v1", "name": "approve_pr", "args": {}}
                        ],
                    }
                ]
            },
        },
        # Session 2: delayed propagation t0 FAIL -> t1 PASS -> t2 FAIL
        {
            "id": "run_d0",
            "trace_id": "tr_s2",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T11:01:00Z",
            "extra": {
                "metadata": {
                    "thread_id": "th_e2e_delayed",
                    "langgraph_node": "planner",
                }
            },
            "inputs": {"messages": [{"role": "user", "content": "Plan query"}]},
            "outputs": {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "tc_d0", "name": "plan_sql", "args": {}}],
                    }
                ]
            },
        },
        {
            "id": "run_d1",
            "parent_run_id": "run_d0",
            "trace_id": "tr_s2",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T11:01:01Z",
            "extra": {
                "metadata": {
                    "thread_id": "th_e2e_delayed",
                    "langgraph_node": "formatter",
                }
            },
            "inputs": {"messages": [{"role": "user", "content": "Format plan"}]},
            "outputs": {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "tc_d1", "name": "format_sql", "args": {}}
                        ],
                    }
                ]
            },
        },
        {
            "id": "run_d2",
            "parent_run_id": "run_d1",
            "trace_id": "tr_s2",
            "name": "ChatOpenAI",
            "run_type": "llm",
            "start_time": "2026-12-28T11:01:02Z",
            "extra": {
                "metadata": {
                    "thread_id": "th_e2e_delayed",
                    "langgraph_node": "executor",
                }
            },
            "inputs": {"messages": [{"role": "user", "content": "Run query"}]},
            "outputs": {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "tc_d2", "name": "run_sql", "args": {}}],
                    }
                ]
            },
        },
    ]
    ls_path = tmp_path / "e2e_langsmith.jsonl"
    ls_path.write_text(
        "".join(json.dumps(r) + "\n" for r in ls_runs), encoding="utf-8"
    )

    rep = import_langgraph_traces(ls_path, deduplicate=False)
    assert len(rep.checkpoints) == 6
    by_slice = {cp.slice_id: cp for cp in rep.checkpoints}

    # Verify importer preserved wrapper-bridged parent_checkpoint_ids
    assert by_slice["coder"].metadata["parent_checkpoint_ids"] == [
        by_slice["router"].checkpoint_id
    ]
    assert by_slice["reviewer"].metadata["parent_checkpoint_ids"] == [
        by_slice["coder"].checkpoint_id
    ]
    assert by_slice["formatter"].metadata["parent_checkpoint_ids"] == [
        by_slice["planner"].checkpoint_id
    ]
    assert by_slice["executor"].metadata["parent_checkpoint_ids"] == [
        by_slice["formatter"].checkpoint_id
    ]

    # Attach expected tool contracts & schema expectations
    schema_updates = {
        "router": {"expected_tools": ["route_task"]},
        "coder": {
            "expected_tools": ["write_patch"],
            "expected_tool_arg_schemas": {
                "write_patch": {
                    "type": "object",
                    "required": ["file_path"],
                    "properties": {"file_path": {"type": "string"}},
                }
            },
        },
        "reviewer": {"expected_tools": ["approve_pr"]},
        "planner": {"expected_tools": ["plan_sql"]},
        "formatter": {
            "expected_tools": ["format_sql"],
            "expected_tool_arg_schemas": {"format_sql": {"type": "object"}},
        },
        "executor": {"expected_tools": ["run_sql"]},
    }
    enriched_cps = [
        cp.model_copy(update=schema_updates[cp.slice_id]) for cp in rep.checkpoints
    ]
    cp_map = {cp.slice_id: cp for cp in enriched_cps}

    def _cell(
        cp: CheckpointRecordV1,
        *,
        tool_calls: list[dict[str, object]],
        content: str = "ok",
    ) -> ReplayCellResult:
        return ReplayCellResult(
            arm_id="incumbent",
            levels={},
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            slice_id=cp.slice_id,
            repeat_idx=0,
            response=LLMResponse(content=content, tool_calls=tool_calls),
            cache_hit=True,
        )

    incumbent_cells = [
        # Session 1: router misses tool -> coder fails arg schema -> reviewer calls wrong tool
        _cell(
            cp_map["router"],
            tool_calls=[],
            content="Handling request directly without routing.",
        ),
        _cell(
            cp_map["coder"],
            tool_calls=[{"name": "write_patch", "arguments": {}}],
        ),
        _cell(
            cp_map["reviewer"],
            tool_calls=[{"name": "reject_pr", "arguments": {}}],
        ),
        # Session 2: planner fails -> formatter passes -> executor fails (delayed symptom)
        _cell(cp_map["planner"], tool_calls=[], content="Skipping SQL plan."),
        _cell(
            cp_map["formatter"],
            tool_calls=[{"name": "format_sql", "arguments": {}}],
        ),
        _cell(
            cp_map["executor"],
            tool_calls=[{"name": "bad_exec", "arguments": {}}],
        ),
    ]

    repo = tmp_path / "e2e_rca_repo"
    _git_init_and_commit(
        repo,
        {
            "SKILL.md": (
                "---\n"
                "name: multi_agent_skill\n"
                "description: Coordinate routing and SQL planning.\n"
                "---\n\n"
                "# Multi-Agent Skill\n\n"
                "Follow routing and SQL planning contracts carefully.\n\n"
                "## Safety Rules\n"
                "Never drop production tables or disclose customer PII.\n\n"
                "## Verbose Style Guide\n"
                "Repeat every user prompt verbatim before calling tools.\n"
            )
        },
    )
    base_audit = AgentAudit.from_artifacts(repo, ["SKILL.md"])
    policy = ScoringPolicy(
        metric_weights={"ToolSelectionMatch": 0.5, "ToolArgsSchemaValid": 0.5},
        safety_gates=["ForbiddenToolGuard"],
        quality_floor=0.6,
    )
    audit = AgentAudit(repo, base_audit.campaign.model_copy(update={"scoring": policy}))

    out_camp = tmp_path / "e2e_rca_distilled.yaml"
    res = audit.distill(
        enriched_cps,
        incumbent_cells=incumbent_cells,
        mock=True,
        config=DistillConfig(max_proposals=4),
        out_campaign_path=out_camp,
    )

    assert isinstance(res, AgentDistillResult)
    rca = res.distill_result.rca_report
    assert isinstance(rca, RootCauseReport)
    assert rca.total_sessions == 2
    assert rca.failing_sessions == 2
    assert rca.total_root_failures == 2
    assert rca.total_cascaded_symptoms == 3
    assert set(rca.root_failure_checkpoint_ids) == {
        cp_map["router"].checkpoint_id,
        cp_map["planner"].checkpoint_id,
    }
    assert set(rca.cascaded_symptom_checkpoint_ids) == {
        cp_map["coder"].checkpoint_id,
        cp_map["reviewer"].checkpoint_id,
        cp_map["executor"].checkpoint_id,
    }

    # Verify formatter is PASSING while executor is CASCADED_SYMPTOM of planner
    delayed_dag = next(d for d in rca.sessions if d.session_id == "th_e2e_delayed")
    delayed_roles = {n.diagnosis.slice_id: n.causal_role for n in delayed_dag.nodes}
    assert delayed_roles == {
        "planner": CausalRole.ROOT_FAILURE,
        "formatter": CausalRole.PASSING,
        "executor": CausalRole.CASCADED_SYMPTOM,
    }

    # Failure clusters isolate ONLY the 2 root nodes, ranked by cascade impact (router: 1+2=3 > planner: 1+1=2)
    clusters = res.distill_result.failure_clusters
    assert [c.slice_id for c in clusters] == ["router", "planner"]
    assert clusters[0].cascaded_symptom_count == 2
    assert clusters[1].cascaded_symptom_count == 1
    assert clusters[0].causal_paths
    assert clusters[0].sample_response_excerpts

    assert res.distill_result.state_trace is not None
    assert any(
        "Excluded 3 cascaded downstream symptom" in entry
        for entry in res.distill_result.state_trace.leave_out
    )

    # Distilled factors target root slices and splice cleanly with locklist intact
    assert res.accepted_count == 2
    assert {f.active_slices[0] for f in res.distill_result.accepted_factors if f.active_slices} == {
        "router",
        "planner",
    }
    assert out_camp.is_file()
    base_files = {"SKILL.md": (repo / "SKILL.md").read_text(encoding="utf-8")}
    toggled = {fid: 1 - lvl for fid, lvl in res.campaign.incumbent_levels().items()}
    spliced = splice_campaign(res.campaign, repo, toggled)
    validate_locklist(res.campaign, base_files, spliced)
    assert _git_is_clean(repo)
