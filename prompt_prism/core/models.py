"""
Core data structures for representing Design Matrices, Run Configurations, Trials, and Experiment Results.
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field, field_validator

from .schema import canonical_json_sha256, validate_schema_version

if TYPE_CHECKING:
    import pandas as pd


class RunConfig(BaseModel):
    """
    Configuration for a single experimental run (a specific combination of factor levels).

    Attributes:
        run_id: Sequential or unique identifier of the run.
        factor_levels: Mapping of factor identifier (or name) to the assigned level code.
        factor_names: Optional mapping of factor name to level code.
        params: Model parameters (e.g. temperature, max_tokens) configured for this run.
        metadata: Extra metadata for tracking (e.g. plan_id, repetition).
    """

    run_id: int
    factor_levels: Dict[str, int] = Field(default_factory=dict)
    factor_names: Dict[str, int] = Field(default_factory=dict)
    combination_string: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def get_level(self, factor_id_or_name: str) -> int:
        """Get level code for a factor by ID or name."""
        if factor_id_or_name in self.factor_levels:
            return self.factor_levels[factor_id_or_name]
        if factor_id_or_name in self.factor_names:
            return self.factor_names[factor_id_or_name]
        raise KeyError(f"Factor '{factor_id_or_name}' not found in RunConfig")

    @property
    def level_string(self) -> str:
        """Compact string representation of levels (e.g. '01001')."""
        if self.combination_string:
            return self.combination_string
        return "".join(
            str(self.factor_levels[k]) for k in sorted(self.factor_levels.keys())
        )


class DesignMatrix(BaseModel):
    """
    A full Design of Experiments (DoE) matrix.

    Attributes:
        plan_id: Name or code of the design (e.g. '2(5-1)V', 'PB-12', 'Full-2^4').
        factor_ids: Ordered list of factor IDs (e.g. ['A', 'B', 'C', 'D', 'E']).
        factor_names: Optional descriptive names corresponding to factor_ids.
        runs: List of RunConfig objects representing each experimental condition.
        resolution: Design resolution (e.g., 3 for Res III, 4 for Res IV, 5 for Res V, None for PB/custom).
        generators: Generator formulas (e.g. ['E=ABCD']).
        metadata: Additional details (number of factors, fraction, design properties).
    """

    plan_id: str
    factor_ids: List[str]
    factor_names: List[str] = Field(default_factory=list)
    runs: List[RunConfig] = Field(default_factory=list)
    resolution: Optional[int] = None
    generators: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def num_factors(self) -> int:
        return len(self.factor_ids)

    @property
    def num_runs(self) -> int:
        return len(self.runs)

    def to_dataframe(self, coded: bool = False) -> pd.DataFrame:
        """Convert the design matrix to a pandas DataFrame.

        Args:
            coded: If False (default), factor columns contain raw integer level codes
                (e.g. ``{0, 1}`` for 2-level designs). If True, 2-level ``{0, 1}``
                factor columns are effect-coded into ``{-1, +1}`` via ``2 * x - 1``.

        Raises:
            ValueError: If ``coded=True`` and any factor level code is outside ``{0, 1}``.
        """
        import pandas as pd

        if not self.runs:
            return pd.DataFrame(columns=["run_id", *self.factor_ids, "combination"])
        records = []
        for run in self.runs:
            row: Dict[str, Any] = {"run_id": run.run_id}
            for fid in self.factor_ids:
                val = run.factor_levels.get(fid, 0)
                if coded:
                    if val not in (0, 1):
                        raise ValueError(
                            f"Cannot apply {{-1, +1}} coding to non-binary level "
                            f"{val!r} for factor {fid!r} in run {run.run_id}."
                        )
                    row[fid] = 1 if val == 1 else -1
                else:
                    row[fid] = val
            row["combination"] = run.level_string
            records.append(row)
        return pd.DataFrame(records)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        factor_ids: Optional[List[str]] = None,
        plan_id: str = "custom",
        run_id_col: str = "run_id",
    ) -> DesignMatrix:
        """Create a DesignMatrix from a pandas DataFrame."""
        if factor_ids is None:
            # Exclude metadata columns
            exclude = {
                run_id_col,
                "combination",
                "order",
                "run",
                "EXPERIMENT_ORDER",
                "PLAN_ID",
                "FACTORS_COMBINATION",
            }
            factor_ids = [c for c in df.columns if c not in exclude]

        runs = []
        for pos, (_, row) in enumerate(df.iterrows(), start=1):
            run_id = int(row[run_id_col]) if run_id_col in row else pos
            f_levels = {fid: int(row[fid]) for fid in factor_ids}
            runs.append(RunConfig(run_id=run_id, factor_levels=f_levels))

        return cls(plan_id=plan_id, factor_ids=factor_ids, runs=runs)


class Trial(BaseModel):
    """
    The result of executing one RunConfig on a single sample dataset item.
    """

    trial_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_id: int
    sample_id: Union[str, int]
    factor_levels: Dict[str, int] = Field(default_factory=dict)
    prompt: Union[str, List[Dict[str, Any]]] = ""
    raw_response: Any = None
    parsed_response: Any = None
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    returned_model_version: Optional[str] = None
    metrics: Dict[str, float] = Field(default_factory=dict)
    latency_ms: Optional[float] = None
    token_usage: Dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ExperimentResults(BaseModel):
    """
    Collection of all trials and metadata for an experiment run.
    """

    experiment_id: str
    design: DesignMatrix
    trials: List[Trial] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    _CORE_COLUMNS: ClassVar[frozenset[str]] = frozenset(
        {"trial_id", "run_id", "sample_id", "latency_ms", "error"}
    )
    _STANDARD_TOKEN_COLUMNS: ClassVar[Tuple[str, ...]] = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
    )

    def to_dataframe(self) -> pd.DataFrame:
        """
        Flatten all trial executions, token usage, and metrics into a pandas DataFrame ready for statistical analysis.

        Core columns (``trial_id``, ``run_id``, ``sample_id``, ``latency_ms``, ``error``) and
        design factor columns are protected from overwrites by ``Trial.metadata``,
        ``Trial.token_usage``, or ``Trial.metrics`` (colliding keys are stored under
        ``metadata.<key>`` / ``token_usage.<key>`` / ``metric.<key>``).
        """
        import pandas as pd

        if not self.trials:
            return pd.DataFrame(
                columns=[
                    "trial_id",
                    "run_id",
                    "sample_id",
                    "latency_ms",
                    "error",
                    *self._STANDARD_TOKEN_COLUMNS,
                    *self.design.factor_ids,
                ]
            )

        design_factor_set = set(self.design.factor_ids)
        any_tool_calls = any(bool(t.tool_calls) for t in self.trials)
        any_model_version = any(
            t.returned_model_version is not None for t in self.trials
        )
        records = []
        for t in self.trials:
            protected = self._CORE_COLUMNS | design_factor_set | set(t.factor_levels)
            row: Dict[str, Any] = {
                "trial_id": t.trial_id,
                "run_id": t.run_id,
                "sample_id": t.sample_id,
                "latency_ms": t.latency_ms,
                "error": t.error,
            }

            # Token usage columns (standard columns always exposed; extra keys included if reported)
            seen_tok_keys: set[str] = set()
            for tok_k in self._STANDARD_TOKEN_COLUMNS:
                seen_tok_keys.add(tok_k)
                tok_val = t.token_usage.get(tok_k)
                if tok_k in protected:
                    row[f"token_usage.{tok_k}"] = tok_val
                else:
                    row[tok_k] = tok_val
            for tok_k, tok_val in t.token_usage.items():
                if tok_k in seen_tok_keys:
                    continue
                if tok_k in protected:
                    row[f"token_usage.{tok_k}"] = tok_val
                else:
                    row[tok_k] = tok_val

            if any_tool_calls:
                tc_col = (
                    "trial.tool_calls" if "tool_calls" in protected else "tool_calls"
                )
                row[tc_col] = list(t.tool_calls)
            if any_model_version:
                mv_col = (
                    "trial.returned_model_version"
                    if "returned_model_version" in protected
                    else "returned_model_version"
                )
                row[mv_col] = t.returned_model_version

            # Trial metadata (e.g. combination, env_id, judge_reasons.*)
            if t.metadata:
                for meta_k, meta_v in t.metadata.items():
                    if meta_k in protected:
                        row[f"metadata.{meta_k}"] = meta_v
                    elif (
                        meta_k in ("tool_calls", "returned_model_version")
                        and meta_k in row
                    ):
                        continue
                    else:
                        row[meta_k] = meta_v

            # Factor levels (always intact)
            for fid, lvl in t.factor_levels.items():
                row[fid] = lvl

            # Metric scores (cannot overwrite core or factor columns)
            for m_name, m_val in t.metrics.items():
                if m_name in protected:
                    row[f"metric.{m_name}"] = m_val
                else:
                    row[m_name] = m_val

            records.append(row)
        return pd.DataFrame(records)

    def summary_by_run(self, metric_name: Optional[str] = None) -> pd.DataFrame:
        """Compute mean and std of metrics grouped by experimental run."""
        import pandas as pd

        if not self.trials:
            cols = [metric_name] if metric_name else []
            return pd.DataFrame(
                columns=pd.MultiIndex.from_product([cols, ["mean", "std"]]),
                index=pd.Index([], name="run_id"),
            )

        df = self.to_dataframe()
        if metric_name:
            if metric_name in df.columns:
                metric_cols = [metric_name]
            elif f"metric.{metric_name}" in df.columns:
                metric_cols = [f"metric.{metric_name}"]
            else:
                raise KeyError(
                    f"Metric {metric_name!r} not found in ExperimentResults DataFrame."
                )
        else:
            all_metric_keys: set[str] = set()
            all_token_keys: set[str] = set(self._STANDARD_TOKEN_COLUMNS)
            for t in self.trials:
                for k in t.metrics.keys():
                    all_metric_keys.add(k)
                    all_metric_keys.add(f"metric.{k}")
                for k in t.token_usage.keys():
                    all_token_keys.add(k)
                    all_token_keys.add(f"token_usage.{k}")
            metric_cols = [
                c
                for c in df.columns
                if c in all_metric_keys
                and c not in self._CORE_COLUMNS
                and c not in self.design.factor_ids
            ]
            if not metric_cols:
                metric_cols = [
                    c
                    for c in df.columns
                    if c not in self._CORE_COLUMNS
                    and c not in all_token_keys
                    and c not in self.design.factor_ids
                    and pd.api.types.is_numeric_dtype(df[c])
                ]
        if not metric_cols:
            return pd.DataFrame(
                columns=pd.MultiIndex.from_product([[], ["mean", "std"]]),
                index=pd.Index(sorted(df["run_id"].unique()), name="run_id"),
            )
        return df.groupby("run_id")[metric_cols].agg(["mean", "std"])

    def to_csv(
        self,
        path: Union[str, Path],
        *,
        index: bool = False,
        **kwargs: Any,
    ) -> Path:
        """Export flattened trial results to a UTF-8 CSV file, creating parent directories."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        kwargs.setdefault("encoding", "utf-8")
        self.to_dataframe().to_csv(out_path, index=index, **kwargs)
        return out_path


class PromptEvidenceState(str):
    """Explicit evidence tier for a prompt configuration report."""

    PREDICTED = "predicted"
    CONFIRMATION_VALIDATED = "confirmation-validated"
    STABILITY_CERTIFIED = "stability-certified"

    VALID_STATES = (
        "predicted",
        "confirmation-validated",
        "stability-certified",
    )


# Backward-compatibility alias for internal callers importing the old private helper.
_canonical_json_sha256 = canonical_json_sha256


class OperatingEnvelopeSpec(BaseModel):
    """Explicit, SHA-256-hashed operating envelope bounding any confirmation or stability claim."""

    schema_version: str = "1.1.0"
    task_id: str
    model_id: str
    model_version: str
    dataset_partition_hash: str
    parser_hash: str
    perturbation_env_ids: List[str] = Field(default_factory=list)
    algorithm_version: str = "promptprism_cert_v2.2.1"
    maximize: bool = True
    prompt_sha256: Optional[str] = None
    decoding_config: Dict[str, Any] = Field(
        default_factory=lambda: {
            "temperature": 0.0,
            "max_output_tokens": 512,
            "seed": 42,
        }
    )

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        validate_schema_version(value, 1, "OperatingEnvelopeSpec")
        return value

    @field_validator("prompt_sha256")
    @classmethod
    def _validate_prompt_sha256(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("prompt_sha256 must be None or a non-empty digest string.")
        return stripped

    def envelope_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        payload.pop("schema_version", None)
        payload["perturbation_env_ids"] = sorted(
            set(payload.get("perturbation_env_ids", []))
        )
        return canonical_json_sha256(payload)


class EnvelopeValidationResult(BaseModel):
    """Result of validating a runtime or deployment request against a certificate's operating envelope."""

    valid: bool
    evidence_state: str
    can_display_passing_stability_badge: bool
    badge_label: str
    mismatch_reasons: List[str] = Field(default_factory=list)


class PromptStabilityCertificate(BaseModel):
    """Machine-readable, fail-closed stability certificate bound to a named OperatingEnvelopeSpec.

    Certifies simultaneous perturbation stability across registered environments within the
    declared operating envelope and always fails closed whenever any task, model, version,
    dataset, parser, prompt digest, optimization direction, perturbation, decoding,
    schema, or algorithm boundary differs.
    """

    schema_version: str = "1.1.0"
    certificate_id: str = Field(default_factory=lambda: f"cert-{uuid.uuid4().hex[:12]}")
    experimental: bool = False
    envelope: OperatingEnvelopeSpec
    status: str = "FAIL"  # One of: PASS, FAIL, INVALID/OUT_OF_ENVELOPE
    alpha: float = 0.05
    n_items: int = 0
    reference_mean: Optional[float] = None
    d_stability_estimate: Optional[float] = None
    d_stability_upper_95_sim: Optional[float] = None
    epsilon_stability: float = 0.02
    missing_cells_count: int = 0
    drift_events: List[str] = Field(default_factory=list)
    worst_env_id: Optional[str] = None
    per_env_drops: Dict[str, float] = Field(default_factory=dict)
    per_env_se: Dict[str, float] = Field(default_factory=dict)
    repeat_noise_se: Optional[float] = None
    recommended_min_n: Optional[int] = None
    diagnostic_note: Optional[str] = None

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        validate_schema_version(value, 1, "PromptStabilityCertificate")
        return value

    def certificate_sha256(self) -> str:
        return canonical_json_sha256(self.model_dump(mode="json"))

    @property
    def is_passing_within_envelope(self) -> bool:
        try:
            validate_schema_version(
                self.schema_version, 1, "PromptStabilityCertificate"
            )
            validate_schema_version(
                self.envelope.schema_version, 1, "OperatingEnvelopeSpec"
            )
        except ValueError:
            return False

        if self.status != "PASS":
            return False
        if self.missing_cells_count != 0 or len(self.drift_events) != 0:
            return False
        if not self.envelope.perturbation_env_ids:
            return False
        if self.n_items <= 0:
            return False
        if not (math.isfinite(float(self.alpha)) and 0.0 < float(self.alpha) < 0.5):
            return False
        if self.reference_mean is not None and not math.isfinite(
            float(self.reference_mean)
        ):
            return False
        if self.d_stability_estimate is None or not math.isfinite(
            float(self.d_stability_estimate)
        ):
            return False
        if self.d_stability_upper_95_sim is None or not math.isfinite(
            float(self.d_stability_upper_95_sim)
        ):
            return False
        if not (
            math.isfinite(float(self.epsilon_stability))
            and float(self.epsilon_stability) > 0.0
        ):
            return False
        return float(self.d_stability_estimate) < float(
            self.epsilon_stability
        ) and float(self.d_stability_upper_95_sim) < float(self.epsilon_stability)

    def validate_request(
        self,
        request_envelope: Optional[OperatingEnvelopeSpec],
        *,
        has_confirmation_validation: bool = False,
        max_epsilon: Optional[float] = None,
        strict: bool = False,
        require_prompt_digest: bool = False,
    ) -> EnvelopeValidationResult:
        """Validate a caller's operating envelope against this certificate (fail-closed).

        Genuine observed perturbation drops (``d_stability_estimate >= epsilon``) hard-fail
        and never downgrade to ``confirmation-validated`` even when
        ``has_confirmation_validation=True``.
        """
        if max_epsilon is not None and not (
            math.isfinite(float(max_epsilon)) and float(max_epsilon) > 0.0
        ):
            raise ValueError("max_epsilon must be a finite float > 0")

        envelope_reasons: List[str] = []
        integrity_reasons: List[str] = []

        for ver, artifact_label in (
            (self.schema_version, "PromptStabilityCertificate"),
            (self.envelope.schema_version, "OperatingEnvelopeSpec"),
        ):
            try:
                validate_schema_version(ver, 1, artifact_label)
            except ValueError as exc:
                integrity_reasons.append(f"schema_version_invalid:{exc}")

        if request_envelope is None:
            envelope_reasons.append("missing_request_envelope")
            if not self.envelope.perturbation_env_ids:
                integrity_reasons.append("empty_perturbation_environments")
        else:
            try:
                validate_schema_version(
                    request_envelope.schema_version, 1, "OperatingEnvelopeSpec"
                )
            except ValueError as exc:
                envelope_reasons.append(f"request_schema_version_invalid:{exc}")

            if request_envelope.task_id != self.envelope.task_id:
                envelope_reasons.append(
                    f"task_id_mismatch:{request_envelope.task_id}!={self.envelope.task_id}"
                )
            if request_envelope.model_id != self.envelope.model_id:
                envelope_reasons.append(
                    f"model_id_mismatch:{request_envelope.model_id}!={self.envelope.model_id}"
                )
            if request_envelope.model_version != self.envelope.model_version:
                envelope_reasons.append(
                    f"model_version_mismatch:{request_envelope.model_version}!={self.envelope.model_version}"
                )
            if (
                request_envelope.dataset_partition_hash
                != self.envelope.dataset_partition_hash
            ):
                envelope_reasons.append("dataset_partition_hash_mismatch")
            if request_envelope.parser_hash != self.envelope.parser_hash:
                envelope_reasons.append("parser_hash_mismatch")
            if (
                not self.envelope.perturbation_env_ids
                or not request_envelope.perturbation_env_ids
            ):
                envelope_reasons.append("empty_perturbation_environments")
            if sorted(set(request_envelope.perturbation_env_ids)) != sorted(
                set(self.envelope.perturbation_env_ids)
            ):
                envelope_reasons.append("perturbation_environments_mismatch")
            if request_envelope.algorithm_version != self.envelope.algorithm_version:
                envelope_reasons.append(
                    f"algorithm_version_mismatch:{request_envelope.algorithm_version}!={self.envelope.algorithm_version}"
                )
            if bool(request_envelope.maximize) != bool(self.envelope.maximize):
                envelope_reasons.append(
                    f"maximize_mismatch:{request_envelope.maximize}!={self.envelope.maximize}"
                )
            if request_envelope.prompt_sha256 != self.envelope.prompt_sha256:
                envelope_reasons.append("prompt_sha256_mismatch")
            if request_envelope.decoding_config != self.envelope.decoding_config:
                envelope_reasons.append("decoding_config_mismatch")

        if require_prompt_digest and self.envelope.prompt_sha256 is None:
            envelope_reasons.append("missing_prompt_sha256")
        elif (
            require_prompt_digest
            and request_envelope is not None
            and request_envelope.prompt_sha256 is None
        ):
            envelope_reasons.append("missing_prompt_sha256")

        if self.missing_cells_count > 0:
            integrity_reasons.append(f"missing_cells:{self.missing_cells_count}")
        elif self.missing_cells_count < 0:
            integrity_reasons.append(
                f"invalid_missing_cells:{self.missing_cells_count}"
            )
        if self.n_items < 0 or (self.status == "PASS" and self.n_items == 0):
            integrity_reasons.append(f"invalid_n_items:{self.n_items}")
        if self.drift_events:
            integrity_reasons.extend(f"drift:{ev}" for ev in self.drift_events)
        if not (math.isfinite(float(self.alpha)) and 0.0 < float(self.alpha) < 0.5):
            integrity_reasons.append(f"invalid_alpha:{self.alpha}")
        eps_valid = (
            math.isfinite(float(self.epsilon_stability))
            and float(self.epsilon_stability) > 0.0
        )
        if not eps_valid:
            integrity_reasons.append(
                f"invalid_epsilon_stability:{self.epsilon_stability}"
            )
        elif max_epsilon is not None and float(self.epsilon_stability) > float(
            max_epsilon
        ):
            integrity_reasons.append(
                f"epsilon_exceeds_max:{self.epsilon_stability}>{max_epsilon}"
            )
        if self.reference_mean is not None and not math.isfinite(
            float(self.reference_mean)
        ):
            integrity_reasons.append("non_finite_reference_mean")
        d_est_val: Optional[float] = None
        if self.d_stability_estimate is not None:
            d_est_candidate = float(self.d_stability_estimate)
            if math.isfinite(d_est_candidate):
                d_est_val = d_est_candidate
            else:
                integrity_reasons.append("non_finite_d_stability_estimate")
        if self.d_stability_upper_95_sim is not None and not math.isfinite(
            float(self.d_stability_upper_95_sim)
        ):
            integrity_reasons.append("non_finite_d_stability_upper_95_sim")

        effective_epsilon: Optional[float]
        if eps_valid:
            effective_epsilon = (
                min(float(self.epsilon_stability), float(max_epsilon))
                if max_epsilon is not None
                else float(self.epsilon_stability)
            )
        elif max_epsilon is not None:
            effective_epsilon = float(max_epsilon)
        else:
            effective_epsilon = None

        genuine_drop_reason: Optional[str] = None
        genuine_drop_badge: Optional[str] = None
        if (
            d_est_val is not None
            and effective_epsilon is not None
            and d_est_val >= effective_epsilon
        ):
            genuine_drop_reason = (
                f"genuine_perturbation_drop:{d_est_val}>={effective_epsilon}"
            )
            genuine_drop_badge = (
                f"STABILITY REJECTED (GENUINE DROP: "
                f"{d_est_val:.4f} >= {effective_epsilon:.4f})"
            )
        has_genuine_drop = genuine_drop_reason is not None

        reasons = envelope_reasons + integrity_reasons
        if reasons:
            if genuine_drop_reason is not None:
                reasons = [*reasons, genuine_drop_reason]
            if strict:
                raise ValueError(
                    "Certificate validation refused (out of envelope): "
                    + "; ".join(reasons)
                )
            disqualifies_confirmation = (
                bool(envelope_reasons)
                or has_genuine_drop
                or any(
                    r.startswith(
                        ("drift:", "schema_version_invalid:", "invalid_", "non_finite_")
                    )
                    for r in integrity_reasons
                )
            )
            fallback_state = (
                PromptEvidenceState.CONFIRMATION_VALIDATED
                if (has_confirmation_validation and not disqualifies_confirmation)
                else PromptEvidenceState.PREDICTED
            )
            return EnvelopeValidationResult(
                valid=False,
                evidence_state=fallback_state,
                can_display_passing_stability_badge=False,
                badge_label="OUT-OF-ENVELOPE (NO STABILITY ASSURANCE)",
                mismatch_reasons=reasons,
            )

        if self.is_passing_within_envelope:
            return EnvelopeValidationResult(
                valid=True,
                evidence_state=PromptEvidenceState.STABILITY_CERTIFIED,
                can_display_passing_stability_badge=True,
                badge_label=(
                    f"STABILITY-CERTIFIED WITHIN ENVELOPE {self.envelope.envelope_sha256()[:12]} "
                    f"(U95={self.d_stability_upper_95_sim:.4f} < {self.epsilon_stability:.4f})"
                ),
                mismatch_reasons=[],
            )

        fail_reasons: List[str] = []
        if self.status != "PASS":
            fail_reasons.append("certificate_status_not_pass")
            fail_reasons.append(f"certificate_status:{self.status}")
        if genuine_drop_reason is not None:
            fail_reasons.append(genuine_drop_reason)
        if (
            self.d_stability_estimate is None
            or self.d_stability_upper_95_sim is None
            or not (
                math.isfinite(float(self.d_stability_estimate))
                and math.isfinite(float(self.d_stability_upper_95_sim))
            )
        ):
            fail_reasons.append("missing_or_non_finite_stability_bounds")
        elif not (float(self.d_stability_upper_95_sim) < float(self.epsilon_stability)):
            fail_reasons.append(
                f"stability_bound_exceeds_epsilon:{self.d_stability_upper_95_sim}>={self.epsilon_stability}"
            )
        if not fail_reasons:
            fail_reasons.append("certificate_not_passing_within_envelope")

        if strict:
            raise ValueError(
                "Certificate validation refused (stability certificate not passing): "
                + "; ".join(fail_reasons)
            )

        return EnvelopeValidationResult(
            valid=False,
            evidence_state=(
                PromptEvidenceState.CONFIRMATION_VALIDATED
                if (
                    has_confirmation_validation
                    and self.status == "FAIL"
                    and not has_genuine_drop
                )
                else PromptEvidenceState.PREDICTED
            ),
            can_display_passing_stability_badge=False,
            badge_label=(
                genuine_drop_badge
                if genuine_drop_badge is not None
                else f"STABILITY NOT CERTIFIED ({self.status})"
            ),
            mismatch_reasons=fail_reasons,
        )


class PromptSelectionReport(BaseModel):
    """Public selection report explicitly distinguishing predicted, confirmation-validated, and stability-certified states."""

    schema_version: str = "1.0.0"
    strategy: str
    evidence_state: str = PromptEvidenceState.PREDICTED
    experimental: bool = False
    selected_factor_levels: Dict[str, int]
    selected_run_id: Optional[int] = None
    predicted_or_screen_score: float
    confirmation_score: Optional[float] = None
    can_display_passing_stability_badge: bool = False
    stability_badge_label: str = "UNVERIFIED (SINGLE-STAGE PREDICTED ONLY)"
    envelope: Optional[OperatingEnvelopeSpec] = None
    certificate: Optional[PromptStabilityCertificate] = None
    notes: List[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "### PromptPrism Selection & Evidence State Report",
            f"- **Strategy:** `{self.strategy}`"
            + (" *(experimental opt-in)*" if self.experimental else ""),
            f"- **Evidence State:** `{self.evidence_state}`",
            f"- **Stability Badge:** `{self.stability_badge_label}`",
            f"- **Selected Factor Levels:** `{self.selected_factor_levels}`",
            f"- **Screen / Model-Predicted Score:** `{self.predicted_or_screen_score:.4f}`",
        ]
        if self.confirmation_score is not None:
            lines.append(
                f"- **Held-Out Confirmation Score:** `{self.confirmation_score:.4f}`"
            )
        if self.envelope is not None:
            lines.append(
                f"- **Operating Envelope:** task=`{self.envelope.task_id}`, "
                f"model=`{self.envelope.model_id}@{self.envelope.model_version}`, "
                f"sha256=`{self.envelope.envelope_sha256()[:16]}`"
            )
        for note in self.notes:
            lines.append(f"- *Note:* {note}")
        return "\n".join(lines)
