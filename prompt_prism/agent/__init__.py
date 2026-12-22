"""Agent-native context-rot auditing subsystem for ``prompt_prism``."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .errors import (
    ERROR_EXIT_CODES,
    AgentHarnessError,
    ErrorCode,
    ExitCode,
    exit_code_for,
)
from .models import (
    BUILTIN_AGENT_METRICS,
    DEFAULT_SCHEMA_VERSION,
    MAX_ROUND_SUMMARY_BYTES,
    SCHEMA_MAJOR,
    TIER1_MIN_SESSIONS,
    TIER2_MIN_SESSIONS,
    AgentMetricName,
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    FactorDecision,
    FactorSpec,
    FactorSummary,
    HoldoutLease,
    ImmutableSpan,
    RoundSummaryV1,
    ScoringPolicy,
    SurfaceType,
    VerdictV1,
    canonical_bundle_sha256,
    canonical_partition_sha256,
    cert_min_n_zero_flip,
    classify_attainable_tier,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # workspace.py
    "read_repo_file": (".workspace", "read_repo_file"),
    "auto_slice_campaign": (".workspace", "auto_slice_campaign"),
    "validate_locklist": (".workspace", "validate_locklist"),
    "splice_campaign": (".workspace", "splice_campaign"),
    "build_arm_payload": (".workspace", "build_arm_payload"),
    "emit_unified_diff": (".workspace", "emit_unified_diff"),
    # runner.py
    "ArmPayloadBuilder": (".runner", "ArmPayloadBuilder"),
    "DEFAULT_MODEL_PRICING_PER_1M": (".runner", "DEFAULT_MODEL_PRICING_PER_1M"),
    "FALLBACK_PRICING_PER_1M": (".runner", "FALLBACK_PRICING_PER_1M"),
    "TAIL_RETRY_MAX_FRACTION": (".runner", "TAIL_RETRY_MAX_FRACTION"),
    "SpendTracker": (".runner", "SpendTracker"),
    "env_id_incumbent_triage": (".runner", "env_id_incumbent_triage"),
    "env_id_screen_control": (".runner", "env_id_screen_control"),
    "env_id_holdout": (".runner", "env_id_holdout"),
    "build_cache_params": (".runner", "build_cache_params"),
    "open_replay_cache": (".runner", "open_replay_cache"),
    "ReplayArm": (".runner", "ReplayArm"),
    "CostEstimate": (".runner", "CostEstimate"),
    "ReplayCellResult": (".runner", "ReplayCellResult"),
    "ReplayRunResult": (".runner", "ReplayRunResult"),
    "filter_eligible_checkpoints": (".runner", "filter_eligible_checkpoints"),
    "make_default_payload_builder": (".runner", "make_default_payload_builder"),
    "estimate_run_cost": (".runner", "estimate_run_cost"),
    "run_replay_matrix": (".runner", "run_replay_matrix"),
    # stats.py
    "CellScorer": (".stats", "CellScorer"),
    "TriageDiagnostics": (".stats", "TriageDiagnostics"),
    "ScreeningAttributionResult": (".stats", "ScreeningAttributionResult"),
    "VertexCheckResult": (".stats", "VertexCheckResult"),
    "select_screening_design": (".stats", "select_screening_design"),
    "enforce_session_independence": (".stats", "enforce_session_independence"),
    "score_cell": (".stats", "score_cell"),
    "triage_incumbent_flakiness": (".stats", "triage_incumbent_flakiness"),
    "build_agent_coverage_map": (".stats", "build_agent_coverage_map"),
    "run_screening_attribution": (".stats", "run_screening_attribution"),
    "check_synthesized_vertex": (".stats", "check_synthesized_vertex"),
    "HoldoutLeaseStore": (".stats", "HoldoutLeaseStore"),
    "acquire_holdout_lease": (".stats", "acquire_holdout_lease"),
    "required_confirmation_slices": (".stats", "required_confirmation_slices"),
    "build_round_summary": (".stats", "build_round_summary"),
    "build_verdict_stability_envelope": (".stats", "build_verdict_stability_envelope"),
    "evaluate_confirmation": (".stats", "evaluate_confirmation"),
    # importers.py
    "ImportReport": (".importers", "ImportReport"),
    "SplitResult": (".importers", "SplitResult"),
    "import_agent_traces": (".importers", "import_agent_traces"),
    "import_jsonl_transcripts": (".importers", "import_jsonl_transcripts"),
    "import_sessions": (".importers", "import_sessions"),
    "import_otel_genai": (".importers", "import_otel_genai"),
    "write_checkpoints_jsonl": (".importers", "write_checkpoints_jsonl"),
    "load_checkpoints_jsonl": (".importers", "load_checkpoints_jsonl"),
    "split_screen_holdout": (".importers", "split_screen_holdout"),
    "export_skills_eval": (".importers", "export_skills_eval"),
    "export_promptfoo": (".importers", "export_promptfoo"),
    # rubric_rules.py
    "RubricRuleSpec": (".rubric_rules", "RubricRuleSpec"),
    "RubricRuleSet": (".rubric_rules", "RubricRuleSet"),
    "load_rubric_rules": (".rubric_rules", "load_rubric_rules"),
    "apply_rubric_rules": (".rubric_rules", "apply_rubric_rules"),
    # audit.py
    "AgentAudit": (".audit", "AgentAudit"),
    "AgentPlanResult": (".audit", "AgentPlanResult"),
    "AgentScreenResult": (".audit", "AgentScreenResult"),
    "AgentVerifyResult": (".audit", "AgentVerifyResult"),
    # mock.py
    "ClauseAwareMockClient": (".mock", "ClauseAwareMockClient"),
    "get_warehouse_query_fixture_dir": (".mock", "get_warehouse_query_fixture_dir"),
    "scaffold_demo_workspace": (".mock", "scaffold_demo_workspace"),
    # business_impact.py
    "BusinessImpactReport": (".business_impact", "BusinessImpactReport"),
    "ClauseBusinessImpact": (".business_impact", "ClauseBusinessImpact"),
    "CostProjection": (".business_impact", "CostProjection"),
    "RiskProtectionSummary": (".business_impact", "RiskProtectionSummary"),
    "PortfolioBusinessImpact": (".business_impact", "PortfolioBusinessImpact"),
    "analyze_business_impact": (".business_impact", "analyze_business_impact"),
    "analyze_business_portfolio": (".business_impact", "analyze_business_portfolio"),
    "render_business_markdown": (".business_impact", "render_business_markdown"),
    "render_business_text": (".business_impact", "render_business_text"),
}

if TYPE_CHECKING:
    from .audit import (
        AgentAudit,
        AgentPlanResult,
        AgentScreenResult,
        AgentVerifyResult,
    )
    from .business_impact import (
        BusinessImpactReport,
        ClauseBusinessImpact,
        CostProjection,
        PortfolioBusinessImpact,
        RiskProtectionSummary,
        analyze_business_impact,
        analyze_business_portfolio,
        render_business_markdown,
        render_business_text,
    )
    from .importers import (
        ImportReport,
        SplitResult,
        export_promptfoo,
        export_skills_eval,
        import_agent_traces,
        import_jsonl_transcripts,
        import_otel_genai,
        import_sessions,
        load_checkpoints_jsonl,
        split_screen_holdout,
        write_checkpoints_jsonl,
    )
    from .mock import (
        ClauseAwareMockClient,
        get_warehouse_query_fixture_dir,
        scaffold_demo_workspace,
    )
    from .rubric_rules import (
        RubricRuleSet,
        RubricRuleSpec,
        apply_rubric_rules,
        load_rubric_rules,
    )
    from .runner import (
        DEFAULT_MODEL_PRICING_PER_1M,
        FALLBACK_PRICING_PER_1M,
        TAIL_RETRY_MAX_FRACTION,
        ArmPayloadBuilder,
        CostEstimate,
        ReplayArm,
        ReplayCellResult,
        ReplayRunResult,
        SpendTracker,
        build_cache_params,
        env_id_holdout,
        env_id_incumbent_triage,
        env_id_screen_control,
        estimate_run_cost,
        filter_eligible_checkpoints,
        make_default_payload_builder,
        open_replay_cache,
        run_replay_matrix,
    )
    from .stats import (
        CellScorer,
        HoldoutLeaseStore,
        ScreeningAttributionResult,
        TriageDiagnostics,
        VertexCheckResult,
        acquire_holdout_lease,
        build_agent_coverage_map,
        build_round_summary,
        build_verdict_stability_envelope,
        check_synthesized_vertex,
        enforce_session_independence,
        evaluate_confirmation,
        required_confirmation_slices,
        run_screening_attribution,
        score_cell,
        select_screening_design,
        triage_incumbent_flakiness,
    )
    from .workspace import (
        auto_slice_campaign,
        build_arm_payload,
        emit_unified_diff,
        read_repo_file,
        splice_campaign,
        validate_locklist,
    )

__all__ = [
    # errors.py
    "ExitCode",
    "ErrorCode",
    "ERROR_EXIT_CODES",
    "exit_code_for",
    "AgentHarnessError",
    # models.py
    "SCHEMA_MAJOR",
    "DEFAULT_SCHEMA_VERSION",
    "MAX_ROUND_SUMMARY_BYTES",
    "TIER1_MIN_SESSIONS",
    "TIER2_MIN_SESSIONS",
    "BUILTIN_AGENT_METRICS",
    "AgentMetricName",
    "SurfaceType",
    "EvidenceTier",
    "FactorDecision",
    "cert_min_n_zero_flip",
    "classify_attainable_tier",
    "canonical_bundle_sha256",
    "canonical_partition_sha256",
    "ScoringPolicy",
    "ImmutableSpan",
    "FactorSpec",
    "CampaignSpecV1",
    "CheckpointRecordV1",
    "FactorSummary",
    "RoundSummaryV1",
    "HoldoutLease",
    "VerdictV1",
    # workspace.py
    "read_repo_file",
    "auto_slice_campaign",
    "validate_locklist",
    "splice_campaign",
    "build_arm_payload",
    "emit_unified_diff",
    # runner.py
    "ArmPayloadBuilder",
    "DEFAULT_MODEL_PRICING_PER_1M",
    "FALLBACK_PRICING_PER_1M",
    "TAIL_RETRY_MAX_FRACTION",
    "SpendTracker",
    "env_id_incumbent_triage",
    "env_id_screen_control",
    "env_id_holdout",
    "build_cache_params",
    "open_replay_cache",
    "ReplayArm",
    "CostEstimate",
    "ReplayCellResult",
    "ReplayRunResult",
    "filter_eligible_checkpoints",
    "make_default_payload_builder",
    "estimate_run_cost",
    "run_replay_matrix",
    # stats.py
    "CellScorer",
    "TriageDiagnostics",
    "ScreeningAttributionResult",
    "VertexCheckResult",
    "select_screening_design",
    "enforce_session_independence",
    "score_cell",
    "triage_incumbent_flakiness",
    "build_agent_coverage_map",
    "run_screening_attribution",
    "check_synthesized_vertex",
    "HoldoutLeaseStore",
    "acquire_holdout_lease",
    "required_confirmation_slices",
    "build_round_summary",
    "build_verdict_stability_envelope",
    "evaluate_confirmation",
    # importers.py
    "ImportReport",
    "SplitResult",
    "import_agent_traces",
    "import_jsonl_transcripts",
    "import_sessions",
    "import_otel_genai",
    "write_checkpoints_jsonl",
    "load_checkpoints_jsonl",
    "split_screen_holdout",
    "export_skills_eval",
    "export_promptfoo",
    # rubric_rules.py
    "RubricRuleSpec",
    "RubricRuleSet",
    "load_rubric_rules",
    "apply_rubric_rules",
    # audit.py
    "AgentAudit",
    "AgentPlanResult",
    "AgentScreenResult",
    "AgentVerifyResult",
    # mock.py
    "ClauseAwareMockClient",
    "get_warehouse_query_fixture_dir",
    "scaffold_demo_workspace",
    # business_impact.py
    "BusinessImpactReport",
    "ClauseBusinessImpact",
    "CostProjection",
    "RiskProtectionSummary",
    "PortfolioBusinessImpact",
    "analyze_business_impact",
    "analyze_business_portfolio",
    "render_business_markdown",
    "render_business_text",
]


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name in _LAZY_EXPORTS:
            module_name, attr_name = _LAZY_EXPORTS[name]
            value = getattr(importlib.import_module(module_name, __name__), attr_name)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
