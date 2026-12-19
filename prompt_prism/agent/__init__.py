"""Agent-native context-rot auditing contracts and error model for ``prompt_prism``."""

from __future__ import annotations

from .errors import ERROR_EXIT_CODES, AgentHarnessError, ErrorCode, ExitCode, exit_code_for
from .models import (
    BUILTIN_AGENT_METRICS, DEFAULT_SCHEMA_VERSION, MAX_ROUND_SUMMARY_BYTES, SCHEMA_MAJOR,
    TIER1_MIN_SESSIONS, TIER2_MIN_SESSIONS, AgentMetricName, CampaignSpecV1, CheckpointRecordV1,
    EvidenceTier, FactorDecision, FactorSpec, FactorSummary, HoldoutLease, ImmutableSpan,
    RoundSummaryV1, ScoringPolicy, SurfaceType, VerdictV1, canonical_bundle_sha256,
    canonical_partition_sha256, cert_min_n_zero_flip, classify_attainable_tier,
)

__all__ = [
    "ExitCode", "ErrorCode", "ERROR_EXIT_CODES", "exit_code_for", "AgentHarnessError",
    "SCHEMA_MAJOR", "DEFAULT_SCHEMA_VERSION", "MAX_ROUND_SUMMARY_BYTES",
    "TIER1_MIN_SESSIONS", "TIER2_MIN_SESSIONS", "BUILTIN_AGENT_METRICS", "AgentMetricName",
    "SurfaceType", "EvidenceTier", "FactorDecision",
    "cert_min_n_zero_flip", "classify_attainable_tier",
    "canonical_bundle_sha256", "canonical_partition_sha256",
    "ScoringPolicy", "ImmutableSpan", "FactorSpec", "CampaignSpecV1",
    "CheckpointRecordV1", "FactorSummary", "RoundSummaryV1", "HoldoutLease", "VerdictV1",
]
