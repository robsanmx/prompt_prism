"""Tests for continual sleep-time epoch ledger, rolling holdout demotion, and alpha spending."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from prompt_prism.agent.epochs import (
    AlphaSpendingPolicy,
    EpochHoldoutManager,
    EpochPlan,
    EpochRecordV1,
    compute_effective_alpha,
)
from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.importers import load_checkpoints_jsonl
from prompt_prism.agent.models import CheckpointRecordV1, canonical_partition_sha256


def _make_cp(
    session_id: str,
    *,
    slice_id: str = "default",
    turn_index: int = 0,
) -> CheckpointRecordV1:
    return CheckpointRecordV1(
        checkpoint_id=f"{session_id}_{slice_id}_t{turn_index}",
        session_id=session_id,
        slice_id=slice_id,
        turn_index=turn_index,
        messages=[{"role": "user", "content": f"Handle request for {session_id}"}],
        expected_tools=["search_docs"],
        allowed_tools=["search_docs"],
    )


def _make_batch(prefix: str, count: int) -> list[CheckpointRecordV1]:
    return [_make_cp(f"{prefix}_s{idx:02d}") for idx in range(1, count + 1)]


class TestEpochContracts:
    def test_epoch_record_forbids_extra_and_validates_invariants(self) -> None:
        base_kwargs = {
            "epoch_id": "epoch_0001",
            "epoch_index": 1,
            "created_at": "2026-12-24T00:00:00+00:00",
            "screen_partition_sha256": "a" * 64,
            "holdout_partition_sha256": "b" * 64,
            "screen_session_ids": ["s2", "s1"],
            "holdout_session_ids": ["s4", "s3"],
            "effective_alpha": 0.05,
        }
        rec = EpochRecordV1(**base_kwargs)
        assert rec.schema_version == "1.0.0"
        assert rec.screen_session_ids == ["s1", "s2"]
        assert rec.holdout_session_ids == ["s3", "s4"]
        assert rec.alpha_policy == AlphaSpendingPolicy.FRESH_ONLY
        assert rec.holdout_reused is False
        assert rec.reuse_slot_index == 0
        assert len(rec.canonical_sha256()) == 64

        with pytest.raises(ValidationError):
            EpochRecordV1(**base_kwargs, unexpected_field=123)  # type: ignore[call-arg]

        with pytest.raises(ValidationError):
            EpochRecordV1(**{**base_kwargs, "schema_version": "2.0.0"})

        with pytest.raises(ValidationError):
            EpochRecordV1(**{**base_kwargs, "epoch_index": 0})

        with pytest.raises(ValidationError):
            EpochRecordV1(**{**base_kwargs, "holdout_session_ids": []})

        with pytest.raises(ValidationError):
            EpochRecordV1(
                **{
                    **base_kwargs,
                    "screen_session_ids": ["s1", "s3"],
                    "holdout_session_ids": ["s3", "s4"],
                }
            )

    def test_epoch_plan_forbids_extra_fields(self) -> None:
        cp_s = _make_cp("s1")
        cp_h = _make_cp("s2")
        rec = EpochRecordV1(
            epoch_id="epoch_0001",
            epoch_index=1,
            created_at="2026-12-24T00:00:00+00:00",
            screen_partition_sha256=canonical_partition_sha256([cp_s]),
            holdout_partition_sha256=canonical_partition_sha256([cp_h]),
            screen_session_ids=["s1"],
            holdout_session_ids=["s2"],
            effective_alpha=0.05,
        )
        plan = EpochPlan(
            epoch_record=rec,
            screen_checkpoints=[cp_s],
            holdout_checkpoints=[cp_h],
            effective_alpha=0.05,
            new_session_count=2,
            demoted_session_count=0,
        )
        assert plan.schema_version == "1.0.0"
        with pytest.raises(ValidationError):
            EpochPlan(
                epoch_record=rec,
                screen_checkpoints=[cp_s],
                holdout_checkpoints=[cp_h],
                effective_alpha=0.05,
                new_session_count=2,
                demoted_session_count=0,
                extra_key="nope",  # type: ignore[call-arg]
            )


class TestComputeEffectiveAlpha:
    def test_fresh_only_allows_slot_zero_and_blocks_reuse(self) -> None:
        assert compute_effective_alpha(
            0.05,
            policy=AlphaSpendingPolicy.FRESH_ONLY,
            reuse_slot=0,
            max_reuse_budget=1,
        ) == pytest.approx(0.05)

        with pytest.raises(AgentHarnessError) as exc_info:
            compute_effective_alpha(
                0.05,
                policy=AlphaSpendingPolicy.FRESH_ONLY,
                reuse_slot=1,
                max_reuse_budget=5,
            )
        assert exc_info.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    def test_bonferroni_splits_uniformly_and_exhausts_at_budget(self) -> None:
        alphas = [
            compute_effective_alpha(
                0.06,
                policy=AlphaSpendingPolicy.BONFERRONI,
                reuse_slot=slot,
                max_reuse_budget=3,
            )
            for slot in range(3)
        ]
        assert alphas == pytest.approx([0.02, 0.02, 0.02])
        assert sum(alphas) == pytest.approx(0.06)

        with pytest.raises(AgentHarnessError) as exc_info:
            compute_effective_alpha(
                0.06,
                policy=AlphaSpendingPolicy.BONFERRONI,
                reuse_slot=3,
                max_reuse_budget=3,
            )
        assert exc_info.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    def test_geometric_halves_each_use_and_exhausts_at_budget_or_underflow(self) -> None:
        alphas = [
            compute_effective_alpha(
                0.08,
                policy=AlphaSpendingPolicy.GEOMETRIC,
                reuse_slot=slot,
                max_reuse_budget=3,
            )
            for slot in range(3)
        ]
        assert alphas == pytest.approx([0.04, 0.02, 0.01])
        assert sum(alphas) < 0.08

        with pytest.raises(AgentHarnessError) as exc_info:
            compute_effective_alpha(
                0.08,
                policy=AlphaSpendingPolicy.GEOMETRIC,
                reuse_slot=3,
                max_reuse_budget=3,
            )
        assert exc_info.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

        with pytest.raises(AgentHarnessError) as underflow_exc:
            compute_effective_alpha(
                0.05,
                policy=AlphaSpendingPolicy.GEOMETRIC,
                reuse_slot=2000,
                max_reuse_budget=5000,
            )
        assert underflow_exc.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"base_alpha": 0.0, "policy": AlphaSpendingPolicy.FRESH_ONLY, "reuse_slot": 0, "max_reuse_budget": 1},
            {"base_alpha": -0.05, "policy": AlphaSpendingPolicy.FRESH_ONLY, "reuse_slot": 0, "max_reuse_budget": 1},
            {"base_alpha": 0.5, "policy": AlphaSpendingPolicy.FRESH_ONLY, "reuse_slot": 0, "max_reuse_budget": 1},
            {"base_alpha": math.nan, "policy": AlphaSpendingPolicy.FRESH_ONLY, "reuse_slot": 0, "max_reuse_budget": 1},
            {"base_alpha": math.inf, "policy": AlphaSpendingPolicy.FRESH_ONLY, "reuse_slot": 0, "max_reuse_budget": 1},
            {"base_alpha": True, "policy": AlphaSpendingPolicy.FRESH_ONLY, "reuse_slot": 0, "max_reuse_budget": 1},
            {"base_alpha": 0.05, "policy": "invalid_policy", "reuse_slot": 0, "max_reuse_budget": 1},
            {"base_alpha": 0.05, "policy": AlphaSpendingPolicy.BONFERRONI, "reuse_slot": -1, "max_reuse_budget": 2},
            {"base_alpha": 0.05, "policy": AlphaSpendingPolicy.BONFERRONI, "reuse_slot": True, "max_reuse_budget": 2},
            {"base_alpha": 0.05, "policy": AlphaSpendingPolicy.BONFERRONI, "reuse_slot": 0, "max_reuse_budget": 0},
            {"base_alpha": 0.05, "policy": AlphaSpendingPolicy.BONFERRONI, "reuse_slot": 0, "max_reuse_budget": False},
        ],
    )
    def test_strict_validation_rejects_invalid_inputs(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(AgentHarnessError) as exc_info:
            compute_effective_alpha(**kwargs)  # type: ignore[arg-type]
        assert exc_info.value.code == ErrorCode.INVALID_SCHEMA


class TestRollingDemotionAndZeroLeakage:
    def test_multi_epoch_rolling_demotion_epochs_1_to_3(self, tmp_path: Path) -> None:
        ledger = tmp_path / "epochs.json"
        mgr = EpochHoldoutManager(ledger)

        # Epoch 1: 6 fresh sessions -> 3 screen, 3 holdout
        plan1 = mgr.prepare_epoch(_make_batch("e1", 6), holdout_fraction=0.5, seed=42)
        rec1 = plan1.epoch_record
        assert rec1.epoch_id == "epoch_0001"
        assert rec1.epoch_index == 1
        assert rec1.demoted_from_epoch_id is None
        assert rec1.holdout_reused is False
        assert rec1.reuse_slot_index == 0
        assert plan1.new_session_count == 6
        assert plan1.demoted_session_count == 0
        assert len(rec1.screen_session_ids) == 3
        assert len(rec1.holdout_session_ids) == 3
        assert set(rec1.screen_session_ids).isdisjoint(rec1.holdout_session_ids)

        # Epoch 2: 6 fresh sessions -> 3 new screen + 3 demoted from epoch 1 holdout; 3 fresh holdout
        plan2 = mgr.prepare_epoch(_make_batch("e2", 6), holdout_fraction=0.5, seed=42)
        rec2 = plan2.epoch_record
        assert rec2.epoch_id == "epoch_0002"
        assert rec2.epoch_index == 2
        assert rec2.demoted_from_epoch_id == "epoch_0001"
        assert rec2.holdout_reused is False
        assert plan2.new_session_count == 6
        assert plan2.demoted_session_count == 3
        assert set(rec1.holdout_session_ids).issubset(set(rec2.screen_session_ids))
        assert len(rec2.screen_session_ids) == 6
        assert len(rec2.holdout_session_ids) == 3
        assert set(rec2.screen_session_ids).isdisjoint(rec2.holdout_session_ids)
        # Zero leakage: epoch 2 holdout has zero overlap with ANY epoch 1 session
        e1_all = set(rec1.screen_session_ids) | set(rec1.holdout_session_ids)
        assert set(rec2.holdout_session_ids).isdisjoint(e1_all)

        # Epoch 3: 6 fresh sessions -> 3 new screen + retired replay bank (epoch 2 + epoch 1 holdouts)
        plan3 = mgr.prepare_epoch(_make_batch("e3", 6), holdout_fraction=0.5, seed=42)
        rec3 = plan3.epoch_record
        assert rec3.epoch_id == "epoch_0003"
        assert rec3.epoch_index == 3
        assert rec3.demoted_from_epoch_id == "epoch_0002"
        assert rec3.holdout_reused is False
        assert plan3.new_session_count == 6
        assert plan3.demoted_session_count == 6
        assert set(rec2.holdout_session_ids).issubset(set(rec3.screen_session_ids))
        assert set(rec1.holdout_session_ids).issubset(set(rec3.screen_session_ids))
        assert len(rec3.screen_session_ids) == 9
        assert len(rec3.holdout_session_ids) == 3
        assert set(rec3.screen_session_ids).isdisjoint(rec3.holdout_session_ids)
        # Zero leakage: all 3 holdout sets are pairwise disjoint and disjoint from all prior sessions
        e12_all = e1_all | set(rec2.screen_session_ids) | set(rec2.holdout_session_ids)
        assert set(rec3.holdout_session_ids).isdisjoint(e12_all)
        assert set(rec1.holdout_session_ids).isdisjoint(rec2.holdout_session_ids)
        assert set(rec2.holdout_session_ids).isdisjoint(rec3.holdout_session_ids)
        assert set(rec1.holdout_session_ids).isdisjoint(rec3.holdout_session_ids)

    def test_multi_slice_sessions_stay_atomic_across_splits_and_demotion(self, tmp_path: Path) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        batch1 = [
            _make_cp(f"ms1_{i}", slice_id=slc)
            for i in range(4)
            for slc in ("L1_routing", "L2_execution")
        ]
        plan1 = mgr.prepare_epoch(batch1, holdout_fraction=0.5, seed=7)
        assert set(plan1.epoch_record.screen_session_ids).isdisjoint(
            plan1.epoch_record.holdout_session_ids
        )
        assert len(plan1.holdout_checkpoints) == 2 * len(plan1.epoch_record.holdout_session_ids)

        batch2 = [
            _make_cp(f"ms2_{i}", slice_id=slc)
            for i in range(4)
            for slc in ("L1_routing", "L2_execution")
        ]
        plan2 = mgr.prepare_epoch(batch2, holdout_fraction=0.5, seed=7)
        demoted_sids = set(plan1.epoch_record.holdout_session_ids)
        screen2_by_sid: dict[str, set[str]] = {}
        for cp in plan2.screen_checkpoints:
            screen2_by_sid.setdefault(cp.session_id, set()).add(cp.slice_id)
        for sid in demoted_sids:
            assert screen2_by_sid[sid] == {"L1_routing", "L2_execution"}

    def test_duplicate_incoming_sessions_are_filtered_preventing_holdout_leakage(
        self, tmp_path: Path
    ) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        batch1 = _make_batch("e1", 6)
        plan1 = mgr.prepare_epoch(batch1, holdout_fraction=0.5)
        e1_sessions = set(plan1.epoch_record.screen_session_ids) | set(
            plan1.epoch_record.holdout_session_ids
        )

        # Re-ingest ALL of batch1 mixed with 4 brand-new sessions
        batch2 = [*batch1, *_make_batch("e2", 4)]
        plan2 = mgr.prepare_epoch(batch2, holdout_fraction=0.5)

        assert plan2.new_session_count == 4
        assert any("Filtered 6 previously seen session(s)" in w for w in plan2.warnings)
        # No epoch 1 session can ever enter epoch 2 holdout
        assert set(plan2.epoch_record.holdout_session_ids).isdisjoint(e1_sessions)
        assert set(plan2.epoch_record.holdout_session_ids).issubset(
            {f"e2_s{i:02d}" for i in range(1, 5)}
        )

    def test_max_replay_sessions_caps_demoted_buffer_newest_first(
        self, tmp_path: Path
    ) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        plan1 = mgr.prepare_epoch(_make_batch("e1", 6), holdout_fraction=0.5)
        plan2 = mgr.prepare_epoch(
            _make_batch("e2", 6), holdout_fraction=0.5, max_replay_sessions=2
        )
        assert plan2.demoted_session_count == 2
        assert len(plan2.epoch_record.screen_session_ids) == 3 + 2

        # Epoch 3 with max_replay_sessions=4 gets all 3 of epoch 2's retired holdout + 1 from epoch 1
        plan3 = mgr.prepare_epoch(
            _make_batch("e3", 6), holdout_fraction=0.5, max_replay_sessions=4
        )
        assert plan3.demoted_session_count == 4
        assert set(plan2.epoch_record.holdout_session_ids).issubset(
            set(plan3.epoch_record.screen_session_ids)
        )
        assert len(
            set(plan1.epoch_record.holdout_session_ids)
            & set(plan3.epoch_record.screen_session_ids)
        ) == 1

        # Epoch 4 with max_replay_sessions=0 demotes nothing
        plan4 = mgr.prepare_epoch(
            _make_batch("e4", 6), holdout_fraction=0.5, max_replay_sessions=0
        )
        assert plan4.demoted_session_count == 0
        assert plan4.epoch_record.demoted_from_epoch_id is None
        assert len(plan4.epoch_record.screen_session_ids) == 3

    def test_explicit_previous_holdout_override_and_leakage_guards(
        self, tmp_path: Path
    ) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        plan1 = mgr.prepare_epoch(_make_batch("e1", 6), holdout_fraction=0.5)

        # Explicit empty previous_holdout_checkpoints suppresses demotion
        plan2 = mgr.prepare_epoch(
            _make_batch("e2", 4),
            holdout_fraction=0.5,
            previous_holdout_checkpoints=[],
        )
        assert plan2.demoted_session_count == 0
        assert plan2.epoch_record.demoted_from_epoch_id is None

        # Passing a previous_holdout_checkpoints containing a session that enters fresh holdout fails closed
        batch3 = _make_batch("e3", 4)
        with pytest.raises(AgentHarnessError) as exc_info:
            mgr.prepare_epoch(
                batch3,
                holdout_fraction=0.5,
                previous_holdout_checkpoints=batch3,
            )
        assert exc_info.value.code == ErrorCode.SPLIT_LEAKAGE

        # Within-batch duplicate (session_id, slice_id) fails closed with SPLIT_LEAKAGE
        dup_cp = _make_cp("dup_s1")
        with pytest.raises(AgentHarnessError) as dup_exc:
            mgr.prepare_epoch([dup_cp, dup_cp, _make_cp("dup_s2")])
        assert dup_exc.value.code == ErrorCode.SPLIT_LEAKAGE

        # Trying to revive a prior screen session as active_holdout_checkpoints fails closed
        leaked_screen_cp = plan1.screen_checkpoints[0]
        with pytest.raises(AgentHarnessError) as screen_leak_exc:
            mgr.prepare_epoch(
                [],
                alpha_policy=AlphaSpendingPolicy.BONFERRONI,
                max_reuse_budget=3,
                active_holdout_checkpoints=[leaked_screen_cp],
            )
        assert screen_leak_exc.value.code == ErrorCode.SPLIT_LEAKAGE

        # Trying to revive a retired holdout (epoch 1 holdout, retired when epoch 2 took fresh holdout)
        # fails closed with SPLIT_LEAKAGE even though plan2 had demoted_session_count == 0!
        with pytest.raises(AgentHarnessError) as retired_leak_exc:
            mgr.prepare_epoch(
                [],
                alpha_policy=AlphaSpendingPolicy.BONFERRONI,
                max_reuse_budget=3,
                active_holdout_checkpoints=plan1.holdout_checkpoints,
            )
        assert retired_leak_exc.value.code == ErrorCode.SPLIT_LEAKAGE


class TestLowTrafficAlphaSpending:
    def test_fresh_only_fails_closed_on_low_traffic(self, tmp_path: Path) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        batch1 = _make_batch("e1", 6)
        mgr.prepare_epoch(batch1, holdout_fraction=0.5)

        # Zero incoming checkpoints -> HOLDOUT_BUDGET_EXHAUSTED
        with pytest.raises(AgentHarnessError) as exc_empty:
            mgr.prepare_epoch([], min_holdout_sessions=1)
        assert exc_empty.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

        # All previously seen checkpoints -> 0 new -> HOLDOUT_BUDGET_EXHAUSTED
        with pytest.raises(AgentHarnessError) as exc_dup:
            mgr.prepare_epoch(batch1, min_holdout_sessions=1)
        assert exc_dup.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

        # Fresh holdout count (2) < min_holdout_sessions (4) -> HOLDOUT_BUDGET_EXHAUSTED
        with pytest.raises(AgentHarnessError) as exc_min:
            mgr.prepare_epoch(
                _make_batch("e2", 4),
                holdout_fraction=0.5,
                min_holdout_sessions=4,
            )
        assert exc_min.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

        # Ledger was NOT mutated by any failed prepare_epoch call
        assert len(mgr.load_epochs()) == 1

    def test_bonferroni_reuses_active_holdout_and_exhausts_after_budget(
        self, tmp_path: Path
    ) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")

        # Epoch 1 (fresh, use 1/3)
        plan1 = mgr.prepare_epoch(
            _make_batch("e1", 6),
            base_alpha=0.06,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=3,
        )
        h1_sha = plan1.epoch_record.holdout_partition_sha256
        assert plan1.effective_alpha == pytest.approx(0.02)
        assert plan1.epoch_record.holdout_reused is False
        assert plan1.epoch_record.reuse_slot_index == 0
        assert mgr.partition_use_count(h1_sha) == 1
        assert mgr.partition_spent_alpha(h1_sha) == pytest.approx(0.02)

        # Epoch 2 (low traffic with 1 fresh session < split minimum, use 2/3)
        plan2 = mgr.prepare_epoch(
            [_make_cp("trickle_1")],
            base_alpha=0.06,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=3,
        )
        assert plan2.effective_alpha == pytest.approx(0.02)
        assert plan2.epoch_record.holdout_reused is True
        assert plan2.epoch_record.reuse_slot_index == 1
        assert plan2.epoch_record.holdout_partition_sha256 == h1_sha
        assert plan2.epoch_record.screen_session_ids == ["trickle_1"]
        assert set(plan2.epoch_record.screen_session_ids).isdisjoint(
            plan2.epoch_record.holdout_session_ids
        )
        assert mgr.partition_use_count(h1_sha) == 2
        assert mgr.partition_spent_alpha(h1_sha) == pytest.approx(0.04)

        # Epoch 3 (zero traffic, use 3/3)
        plan3 = mgr.prepare_epoch(
            [],
            base_alpha=0.06,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=3,
        )
        assert plan3.effective_alpha == pytest.approx(0.02)
        assert plan3.epoch_record.holdout_reused is True
        assert plan3.epoch_record.reuse_slot_index == 2
        assert plan3.epoch_record.holdout_partition_sha256 == h1_sha
        assert mgr.partition_use_count(h1_sha) == 3
        assert mgr.partition_spent_alpha(h1_sha) == pytest.approx(0.06)

        # Epoch 4 (use 4/3 -> EXHAUSTED!)
        with pytest.raises(AgentHarnessError) as exc_info:
            mgr.prepare_epoch(
                [],
                base_alpha=0.06,
                alpha_policy=AlphaSpendingPolicy.BONFERRONI,
                max_reuse_budget=3,
            )
        assert exc_info.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

        # Once fresh traffic arrives in Epoch 4, a brand-new holdout partition resets budget
        # and demotes the previously reused h1 holdout into screen_4!
        plan4 = mgr.prepare_epoch(
            _make_batch("e4", 6),
            base_alpha=0.06,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=3,
        )
        assert plan4.epoch_record.holdout_reused is False
        assert plan4.epoch_record.reuse_slot_index == 0
        assert plan4.epoch_record.holdout_partition_sha256 != h1_sha
        assert set(plan1.epoch_record.holdout_session_ids).issubset(
            set(plan4.epoch_record.screen_session_ids)
        )
        assert "trickle_1" not in set(plan4.epoch_record.holdout_session_ids)

    def test_geometric_alpha_spending_and_budget_exhaustion(self, tmp_path: Path) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        plan1 = mgr.prepare_epoch(
            _make_batch("g1", 6),
            base_alpha=0.08,
            alpha_policy=AlphaSpendingPolicy.GEOMETRIC,
            max_reuse_budget=3,
        )
        h_sha = plan1.epoch_record.holdout_partition_sha256
        assert plan1.effective_alpha == pytest.approx(0.04)
        assert plan1.epoch_record.holdout_reused is False

        plan2 = mgr.prepare_epoch(
            [],
            base_alpha=0.08,
            alpha_policy=AlphaSpendingPolicy.GEOMETRIC,
            max_reuse_budget=3,
        )
        assert plan2.effective_alpha == pytest.approx(0.02)
        assert plan2.epoch_record.holdout_reused is True
        assert plan2.epoch_record.reuse_slot_index == 1

        plan3 = mgr.prepare_epoch(
            [],
            base_alpha=0.08,
            alpha_policy=AlphaSpendingPolicy.GEOMETRIC,
            max_reuse_budget=3,
        )
        assert plan3.effective_alpha == pytest.approx(0.01)
        assert plan3.epoch_record.holdout_reused is True
        assert plan3.epoch_record.reuse_slot_index == 2
        assert mgr.partition_spent_alpha(h_sha) == pytest.approx(0.07)
        assert mgr.partition_spent_alpha(h_sha) < 0.08

        with pytest.raises(AgentHarnessError) as exc_info:
            mgr.prepare_epoch(
                [],
                base_alpha=0.08,
                alpha_policy=AlphaSpendingPolicy.GEOMETRIC,
                max_reuse_budget=3,
            )
        assert exc_info.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    def test_cannot_retroactively_reuse_after_fresh_only_spent_full_alpha(
        self, tmp_path: Path
    ) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        mgr.prepare_epoch(
            _make_batch("e1", 6),
            base_alpha=0.05,
            alpha_policy=AlphaSpendingPolicy.FRESH_ONLY,
        )
        # Epoch 1 already spent full 0.05; switching to BONFERRONI in Epoch 2 would exceed 0.05
        with pytest.raises(AgentHarnessError) as exc_info:
            mgr.prepare_epoch(
                [],
                base_alpha=0.05,
                alpha_policy=AlphaSpendingPolicy.BONFERRONI,
                max_reuse_budget=3,
            )
        assert exc_info.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    def test_subsetted_or_mutated_active_holdout_cannot_bypass_alpha_budget(
        self, tmp_path: Path
    ) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        plan1 = mgr.prepare_epoch(
            _make_batch("b1", 6),
            base_alpha=0.05,
            alpha_policy=AlphaSpendingPolicy.FRESH_ONLY,
        )
        assert len(plan1.holdout_checkpoints) == 3

        # Attempt 1: subsetting active holdout to forge a new partition SHA-256
        with pytest.raises(AgentHarnessError) as subset_exc:
            mgr.prepare_epoch(
                [],
                base_alpha=0.05,
                alpha_policy=AlphaSpendingPolicy.BONFERRONI,
                max_reuse_budget=3,
                active_holdout_checkpoints=plan1.holdout_checkpoints[:-1],
            )
        assert subset_exc.value.code == ErrorCode.SPLIT_LEAKAGE

        # Attempt 2: mutating checkpoint metadata to forge a new partition SHA-256
        mutated = [
            plan1.holdout_checkpoints[0].model_copy(
                update={"metadata": {"tampered": True}}
            ),
            *plan1.holdout_checkpoints[1:],
        ]
        with pytest.raises(AgentHarnessError) as mutate_exc:
            mgr.prepare_epoch(
                [],
                base_alpha=0.05,
                alpha_policy=AlphaSpendingPolicy.BONFERRONI,
                max_reuse_budget=3,
                active_holdout_checkpoints=mutated,
            )
        assert mutate_exc.value.code == ErrorCode.SPLIT_LEAKAGE

        # Attempt 3: subsetting after exhausting BONFERRONI budget on a separate ledger
        mgr_bonf = EpochHoldoutManager(tmp_path / "epochs_bonf.json")
        bonf1 = mgr_bonf.prepare_epoch(
            _make_batch("b2", 6),
            base_alpha=0.04,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=2,
        )
        # Valid reuse passing exact active holdout checkpoints succeeds (use 2/2)
        bonf2 = mgr_bonf.prepare_epoch(
            [],
            base_alpha=0.04,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=2,
            active_holdout_checkpoints=bonf1.holdout_checkpoints,
        )
        assert bonf2.epoch_record.holdout_reused is True
        assert bonf2.epoch_record.reuse_slot_index == 1

        # Subsetted active_holdout_checkpoints after exhaustion fails closed with SPLIT_LEAKAGE
        with pytest.raises(AgentHarnessError) as bonf_subset_exc:
            mgr_bonf.prepare_epoch(
                [],
                base_alpha=0.04,
                alpha_policy=AlphaSpendingPolicy.BONFERRONI,
                max_reuse_budget=2,
                active_holdout_checkpoints=bonf1.holdout_checkpoints[:-1],
            )
        assert bonf_subset_exc.value.code == ErrorCode.SPLIT_LEAKAGE
        # Ledger remains untouched by failed bypass attempts
        assert len(mgr_bonf.load_epochs()) == 2

    def test_no_active_holdout_available_under_bonferroni_fails_closed(
        self, tmp_path: Path
    ) -> None:
        mgr = EpochHoldoutManager(tmp_path / "epochs.json")
        with pytest.raises(AgentHarnessError) as exc_info:
            mgr.prepare_epoch(
                [],
                alpha_policy=AlphaSpendingPolicy.BONFERRONI,
                max_reuse_budget=3,
            )
        assert exc_info.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED


class TestPersistenceAndOutcomes:
    def test_atomic_persistence_reload_out_dir_and_record_outcome(
        self, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "nested" / "epoch_ledger.json"
        out1 = tmp_path / "epoch_1_splits"
        mgr1 = EpochHoldoutManager(ledger)

        plan1 = mgr1.prepare_epoch(
            _make_batch("p1", 6),
            holdout_fraction=0.5,
            out_dir=out1,
        )
        assert ledger.is_file()
        assert plan1.screen_path == out1 / "screen.jsonl"
        assert plan1.holdout_path == out1 / "holdout.jsonl"
        assert load_checkpoints_jsonl(plan1.screen_path) == plan1.screen_checkpoints
        assert load_checkpoints_jsonl(plan1.holdout_path) == plan1.holdout_checkpoints

        # Record promotion outcome
        verdict_hash = "c" * 64
        updated = mgr1.record_epoch_outcome(
            plan1.epoch_record.epoch_id,
            promoted=True,
            verdict_sha256=verdict_hash,
        )
        assert updated.promoted is True
        assert updated.verdict_sha256 == verdict_hash

        # Reload with a brand-new manager instance from disk
        mgr2 = EpochHoldoutManager(ledger)
        epochs = mgr2.load_epochs()
        assert len(epochs) == 1
        assert epochs[0].promoted is True
        assert epochs[0].verdict_sha256 == verdict_hash
        assert mgr2.get_epoch("epoch_0001") == updated
        assert mgr2.latest_epoch() == updated
        assert mgr2.seen_session_ids() == {f"p1_s{i:02d}" for i in range(1, 7)}

        # Next epoch on reloaded manager demotes persisted holdout seamlessly
        out2 = tmp_path / "epoch_2_splits"
        plan2 = mgr2.prepare_epoch(_make_batch("p2", 6), out_dir=out2)
        assert plan2.epoch_record.epoch_id == "epoch_0002"
        assert plan2.epoch_record.demoted_from_epoch_id == "epoch_0001"
        assert set(plan1.epoch_record.holdout_session_ids).issubset(
            set(plan2.epoch_record.screen_session_ids)
        )
        assert plan2.screen_path == out2 / "screen.jsonl"
        assert len(load_checkpoints_jsonl(plan2.screen_path)) == len(
            plan2.screen_checkpoints
        )

    def test_record_epoch_outcome_validation_and_corrupt_ledger_fail_closed(
        self, tmp_path: Path
    ) -> None:
        ledger = tmp_path / "epochs.json"
        mgr = EpochHoldoutManager(ledger)
        mgr.prepare_epoch(_make_batch("o1", 4))

        with pytest.raises(AgentHarnessError) as unknown_exc:
            mgr.record_epoch_outcome("epoch_9999", promoted=False)
        assert unknown_exc.value.code == ErrorCode.INVALID_SCHEMA

        with pytest.raises(AgentHarnessError) as bad_bool:
            mgr.record_epoch_outcome("epoch_0001", promoted="yes")  # type: ignore[arg-type]
        assert bad_bool.value.code == ErrorCode.INVALID_SCHEMA

        with pytest.raises(AgentHarnessError) as bad_sha:
            mgr.record_epoch_outcome("epoch_0001", promoted=True, verdict_sha256="   ")
        assert bad_sha.value.code == ErrorCode.INVALID_SCHEMA

        # Corrupt ledger JSON fails closed with INVALID_SCHEMA
        ledger.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(AgentHarnessError) as corrupt_exc:
            mgr.load_epochs()
        assert corrupt_exc.value.code == ErrorCode.INVALID_SCHEMA

        # Incompatible schema major version in ledger fails closed
        ledger.write_text(
            json.dumps({"schema_version": "9.0.0", "epochs": []}),
            encoding="utf-8",
        )
        with pytest.raises(AgentHarnessError) as schema_exc:
            mgr.load_epochs()
        assert schema_exc.value.code == ErrorCode.INVALID_SCHEMA


def _mp_reuse_worker(args: tuple[str, int]) -> tuple[bool, str]:
    ledger_str, worker_id = args
    mgr = EpochHoldoutManager(Path(ledger_str))
    try:
        plan = mgr.prepare_epoch(
            [],
            base_alpha=0.05,
            min_holdout_sessions=2,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=3,
            seed=100 + worker_id,
        )
        return True, plan.epoch_record.epoch_id
    except AgentHarnessError as exc:
        return False, exc.code.value


def test_partition_usage_pins_origin_base_alpha_policy_and_budget(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "pinned_epochs.json"
    mgr = EpochHoldoutManager(ledger)
    mgr.prepare_epoch(
        _make_batch("pin", 6),
        base_alpha=0.05,
        min_holdout_sessions=2,
        alpha_policy=AlphaSpendingPolicy.BONFERRONI,
        max_reuse_budget=3,
    )

    # Inflating base_alpha on active partition reuse must fail closed
    with pytest.raises(AgentHarnessError) as exc_alpha:
        mgr.prepare_epoch(
            [],
            base_alpha=0.20,
            min_holdout_sessions=2,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=3,
        )
    assert exc_alpha.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    # Switching alpha_policy on active partition reuse must fail closed
    with pytest.raises(AgentHarnessError) as exc_pol:
        mgr.prepare_epoch(
            [],
            base_alpha=0.05,
            min_holdout_sessions=2,
            alpha_policy=AlphaSpendingPolicy.GEOMETRIC,
            max_reuse_budget=3,
        )
    assert exc_pol.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    # Inflating max_reuse_budget on active partition reuse must fail closed
    with pytest.raises(AgentHarnessError) as exc_budget:
        mgr.prepare_epoch(
            [],
            base_alpha=0.05,
            min_holdout_sessions=2,
            alpha_policy=AlphaSpendingPolicy.BONFERRONI,
            max_reuse_budget=10,
        )
    assert exc_budget.value.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED

    # Matching origin parameters succeeds on slot 2/3
    plan2 = mgr.prepare_epoch(
        [],
        base_alpha=0.05,
        min_holdout_sessions=2,
        alpha_policy=AlphaSpendingPolicy.BONFERRONI,
        max_reuse_budget=3,
    )
    assert plan2.epoch_record.holdout_reused is True
    assert plan2.epoch_record.reuse_slot_index == 1
    assert plan2.effective_alpha == pytest.approx(0.05 / 3.0)


def test_prepare_epoch_two_phase_commit_does_not_burn_budget_on_abort(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "two_phase.json"
    mgr = EpochHoldoutManager(ledger)
    batch = _make_batch("tp", 6)

    staged1 = mgr.prepare_epoch(batch, min_holdout_sessions=2, commit=False)
    assert not ledger.exists()
    assert mgr.load_epochs() == []
    assert mgr.seen_session_ids() == set()

    # Re-staging the same batch after an aborted run sees zero filtered sessions
    staged2 = mgr.prepare_epoch(batch, min_holdout_sessions=2, commit=False)
    assert staged2.epoch_record.epoch_id == "epoch_0001"
    assert staged2.new_session_count == len(batch)
    assert staged2.warnings == []
    assert staged2.epoch_record.holdout_partition_sha256 == staged1.epoch_record.holdout_partition_sha256

    committed = mgr.commit_epoch(
        staged2,
        promoted=True,
        verdict_sha256="a" * 64,
    )
    assert committed.epoch_id == "epoch_0001"
    assert committed.promoted is True
    assert committed.verdict_sha256 == "a" * 64
    assert len(mgr.load_epochs()) == 1
    assert len(mgr.seen_session_ids()) == 6

    # Conflicting staged plan for the same epoch_id with different partition fails closed
    conflicting_staged = mgr.prepare_epoch(
        _make_batch("tp_alt", 6), min_holdout_sessions=2, commit=False
    )
    # Force stale epoch_id collision as in a concurrent race before commit
    stale_conflict = conflicting_staged.model_copy(
        update={
            "epoch_record": conflicting_staged.epoch_record.model_copy(
                update={"epoch_id": "epoch_0001", "epoch_index": 1}
            )
        }
    )
    with pytest.raises(AgentHarnessError) as exc_stale:
        mgr.commit_epoch(stale_conflict, promoted=False)
    assert exc_stale.value.code == ErrorCode.SPLIT_LEAKAGE


def test_epoch_holdout_manager_multiprocess_race(tmp_path: Path) -> None:
    import multiprocessing as mp

    ledger = tmp_path / "mp_epochs.json"
    mgr = EpochHoldoutManager(ledger)
    mgr.prepare_epoch(
        _make_batch("mp", 6),
        base_alpha=0.05,
        min_holdout_sessions=2,
        alpha_policy=AlphaSpendingPolicy.BONFERRONI,
        max_reuse_budget=3,
    )

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=6) as pool:
        results = pool.map(_mp_reuse_worker, [(str(ledger), i) for i in range(6)])

    ok_ids = sorted(msg for ok, msg in results if ok)
    fail_codes = [msg for ok, msg in results if not ok]
    assert len(ok_ids) == 2
    assert len(fail_codes) == 4
    assert all(code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED.value for code in fail_codes)
    assert len(mgr.load_epochs()) == 3
