"""
Top-Level Experiment Orchestrator for Prompt Optimization, Calibrated Clause Attribution,
and Safe Token Pruning using Fractional Factorial & Plackett-Burman Design of Experiments.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import json
import warnings
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Union,
)

import pandas as pd

from .core.factors import Factor, FactorSet
from .core.llm import LLMClient
from .core.models import (
    DesignMatrix,
    ExperimentResults,
    OperatingEnvelopeSpec,
    PromptSelectionReport,
    PromptStabilityCertificate,
)
from .core.schema import CoverageSpec
from .design.generators import (
    FractionalFactorialGenerator,
    FullFactorialGenerator,
    PlackettBurmanGenerator,
)
from .design.recommender import recommend_design
from .evaluation.evaluator import Evaluator
from .evaluation.metrics import ExactMatch, F1Score, Metric
from .runner.runner import ExperimentRunner
from .template.composer import (
    _SANDBOX_ENV,
    PromptComposer,
    PromptSection,
    PromptTemplate,
    _compile_template,
)
from .testgen.models import SplitSelector, TestSet

if TYPE_CHECKING:
    from .analysis.diagnostics import CalibratedAttributionAudit
    from .reporting.reporter import AnalysisReport


def _content_char_length(content: Any) -> int:
    """Count visible text characters in a Factor level's content.

    For multi-turn chat demo payloads (lists of ``{"role": ..., "content": ...}`` dicts),
    sums the character lengths of each message's ``"content"`` field rather than Python's
    dict-list ``str(...)`` representation.
    """
    if content is None:
        return 0
    if isinstance(content, list):
        total = 0
        for item in content:
            if isinstance(item, dict):
                val = item.get("content")
                if val is not None:
                    total += len(str(val))
                if item.get("tool_calls"):
                    total += len(json.dumps(item["tool_calls"], ensure_ascii=True))
            elif item is not None:
                total += len(str(item))
        return total
    return len(str(content))


def _parse_targets_cell(val: Any) -> List[str]:
    """Parse one cell of a ``targets_factors`` column into raw factor tags."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    try:
        if pd.isna(val):
            return []
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "[]"}:
        return []
    if s.startswith("["):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(s)
                if isinstance(parsed, (list, tuple, set)):
                    return [
                        str(x).strip()
                        for x in parsed
                        if x is not None and str(x).strip()
                    ]
            except Exception:
                continue
    sep = ";" if ";" in s else ","
    return [part.strip() for part in s.split(sep) if part.strip()]


def _build_design_from_str(design_id: str, factors: FactorSet) -> DesignMatrix:
    """Construct a DesignMatrix bound to ``factors.ids`` from a plan string ID."""
    cleaned = design_id.strip()
    normalized = cleaned.lower().replace("-", "_").replace(" ", "_")
    if normalized in {"fullfactorial", "full_factorial"}:
        level_counts = [len(f.levels) for f in factors]
        if all(n == 2 for n in level_counts):
            return FullFactorialGenerator.create(
                factor_ids=factors.ids,
                factor_names=factors.names,
            )
        return FullFactorialGenerator.create(
            factor_ids=factors.ids,
            factor_names=factors.names,
            levels_per_factor=level_counts,
        )

    if cleaned.upper().startswith("PB-"):
        runs_part = cleaned[3:]
        try:
            pb_runs = int(runs_part)
        except ValueError as exc:
            raise ValueError(
                f"Invalid Plackett-Burman design ID {design_id!r}. "
                "Expected 'PB-8', 'PB-12', 'PB-16', 'PB-20', or 'PB-24'."
            ) from exc
        return PlackettBurmanGenerator.create(
            num_factors=len(factors),
            factor_ids=factors.ids,
            factor_names=factors.names,
            runs=pb_runs,
        )

    return FractionalFactorialGenerator.from_plan_id(
        cleaned,
        factor_ids=factors.ids,
        factor_names=factors.names,
    )


class Experiment:
    """
    Experiment orchestrator for fractional factorial DoE, calibrated clause attribution,
    safe token pruning, and prompt template materialization.
    """

    def __init__(
        self,
        factors: Union[FactorSet, Sequence[Factor]],
        template: PromptTemplate,
        design: Optional[Union[DesignMatrix, str]] = None,
        max_runs: Optional[int] = None,
        evaluator: Optional[Union[Evaluator, Sequence[Metric]]] = None,
        target_metric: str = "f1_score",
        title: str = "PromptPrism Experiment",
    ):
        if isinstance(factors, FactorSet):
            self.factors = factors
        elif isinstance(factors, Sequence) and not isinstance(factors, (str, bytes)):
            self.factors = FactorSet(factors)
        else:
            raise TypeError(
                f"factors must be a FactorSet or Sequence[Factor], got {type(factors).__name__}."
            )

        self.template = template
        self.composer = PromptComposer(template=self.template, factors=self.factors)
        self.title = title
        self.target_metric = target_metric

        # Set up design matrix
        if isinstance(design, DesignMatrix):
            self.design = design
        elif isinstance(design, str):
            self.design = _build_design_from_str(design, self.factors)
        elif design is None:
            self.design = recommend_design(factors=self.factors, max_runs=max_runs)
        else:
            raise TypeError(
                f"design must be a DesignMatrix, plan ID string, or None, got {type(design).__name__}."
            )

        # Fail fast if custom factor IDs or factor count disagree with the design matrix
        if len(self.factors) != self.design.num_factors:
            raise ValueError(
                f"Factor count mismatch: Experiment has {len(self.factors)} factor(s) "
                f"({self.factors.ids}), but design '{self.design.plan_id}' has "
                f"{self.design.num_factors} factor(s) ({self.design.factor_ids})."
            )
        if set(self.factors.ids) != set(self.design.factor_ids):
            missing_in_design = sorted(
                set(self.factors.ids) - set(self.design.factor_ids)
            )
            extra_in_design = sorted(
                set(self.design.factor_ids) - set(self.factors.ids)
            )
            raise ValueError(
                f"Factor ID mismatch between factors ({self.factors.ids}) and design "
                f"'{self.design.plan_id}' ({self.design.factor_ids}): "
                f"missing_in_design={missing_in_design}, extra_in_design={extra_in_design}. "
                "Pass matching factor_ids when constructing DesignMatrix or let Experiment build the design."
            )

        if isinstance(evaluator, Evaluator):
            self.evaluator = evaluator
        elif evaluator:
            self.evaluator = Evaluator(evaluator)
        else:
            self.evaluator = Evaluator([ExactMatch(), F1Score()])

        self.last_results: Optional[ExperimentResults] = None
        self.last_audit: Optional[CalibratedAttributionAudit] = None
        self.last_report: Optional[AnalysisReport] = None
        self._last_test_set: Optional[TestSet] = None
        self._last_split: Optional[SplitSelector] = None

    @classmethod
    def from_factors(
        cls,
        factors: Sequence[Factor],
        design: Optional[Union[DesignMatrix, str]] = None,
        max_runs: Optional[int] = None,
        system_prompt: Optional[str] = None,
        data_template: Optional[str] = None,
        metrics: Optional[Sequence[Metric]] = None,
        target_metric: str = "f1_score",
        title: str = "PromptPrism Experiment",
        *,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Experiment:
        """
        Create an Experiment directly from a sequence of Factors and optional prompt templates.

        Note: Supplying ``system_prompt`` assigns ``role="system"`` only to that static
        ``system_static`` section (factor sections and ``data_payload`` remain on the
        template's ``default_role="user"``). Under default ``PromptTemplate.mode="auto"``,
        having any role-tagged section causes the runner to pass structured chat messages
        (``List[Dict[str, Any]]``) to the LLM client instead of a single text string.
        To place instruction factors in ``role="system"`` as well, construct the template
        with ``PromptTemplate.structured_chat(...)``.
        """
        factor_set = factors if isinstance(factors, FactorSet) else FactorSet(factors)
        template = PromptTemplate.from_factors(
            factors=factor_set,
            system_prompt=system_prompt,
            data_template=data_template,
            tools=tools,
            tool_choice=tool_choice,
        )
        return cls(
            factors=factor_set,
            template=template,
            design=design,
            max_runs=max_runs,
            evaluator=metrics,
            target_metric=target_metric,
            title=title,
        )

    def _resolve_maximize(self, metric_name: str, maximize: Optional[bool]) -> bool:
        """Resolve optimization direction, defaulting ``latency_ms`` to minimize (False)."""
        if maximize is not None:
            return bool(maximize)
        for m in self.evaluator.metrics:
            if m.name == metric_name:
                return bool(getattr(m, "higher_is_better", True))
        if metric_name == "latency_ms":
            return False
        return True

    def _estimate_per_run_judge_calls(
        self,
        items: Union[pd.DataFrame, Sequence[Dict[str, Any]]],
    ) -> tuple[int, bool]:
        """Return ``(per_run_judge_calls, has_uncached_judge_metric)``."""
        n_samples = len(items)
        per_run_calls = 0
        has_uncached = False
        for m in self.evaluator.metrics:
            if hasattr(m, "estimate_judge_calls"):
                m_calls = int(m.estimate_judge_calls(items))
            elif getattr(m, "is_llm_judge", False):
                m_calls = n_samples
            else:
                m_calls = 0
            if m_calls > 0:
                per_run_calls += m_calls
                has_cache = (
                    getattr(m, "judge_cache", None) is not None
                    or getattr(m, "cache", None) is not None
                )
                if not has_cache:
                    has_uncached = True
        return per_run_calls, has_uncached

    def estimate_judge_calls(
        self,
        dataset: Union[pd.DataFrame, Sequence[Dict[str, Any]], TestSet],
        *,
        split: SplitSelector = "discovery",
    ) -> int:
        """Estimate the total number of LLM judge calls needed for this experiment."""
        raw_items: Union[pd.DataFrame, Sequence[Dict[str, Any]]] = (
            dataset.to_dataset(split=split) if isinstance(dataset, TestSet) else dataset
        )
        items: Union[pd.DataFrame, Sequence[Dict[str, Any]]] = (
            raw_items
            if isinstance(raw_items, (list, tuple, pd.DataFrame))
            else list(raw_items)
        )
        per_run_calls, _ = self._estimate_per_run_judge_calls(items)
        return len(self.design.runs) * per_run_calls

    def run(
        self,
        dataset: Union[pd.DataFrame, Sequence[Dict[str, Any]], TestSet],
        client: Union[LLMClient, Callable[..., Any]],
        max_workers: int = 4,
        cache_db: Optional[str] = None,
        target_col: str = "target",
        id_col: str = "id",
        experiment_id: str = "exp_01",
        progress_callback: Optional[Callable[[int, int], None]] = None,
        *,
        split: SplitSelector = "discovery",
        model_id: Optional[str] = None,
    ) -> ExperimentResults:
        """
        Execute the experiment over a dataset or frozen `TestSet` (defaults to `split='discovery'`).
        """
        from .runner.cache import ResponseCache

        test_set_obj: Optional[TestSet] = (
            dataset if isinstance(dataset, TestSet) else None
        )
        if test_set_obj is not None and test_set_obj.is_frozen:
            # Fail fast before spending LLM calls if a frozen TestSet was tampered in memory.
            test_set_obj.verify_integrity()
        run_items: Union[pd.DataFrame, Sequence[Dict[str, Any]]]
        if test_set_obj is not None:
            run_items = test_set_obj.to_dataset(split=split)
        elif isinstance(dataset, pd.DataFrame):
            run_items = dataset
        elif isinstance(dataset, (list, tuple)):
            run_items = dataset
        else:
            run_items = list(dataset)  # type: ignore[arg-type]

        per_run_calls, has_uncached_judge = self._estimate_per_run_judge_calls(
            run_items
        )
        n_runs = len(self.design.runs)
        judge_calls = n_runs * per_run_calls
        if judge_calls > 0 and has_uncached_judge:
            warnings.warn(
                f"[PromptPrism] Notice: This experiment includes LLM Judge metric(s) "
                f"without a JudgeCache configured. Estimated judge calls: {judge_calls} "
                f"({n_runs} runs x {per_run_calls} judge check(s)/run). "
                "Pass a JudgeCache to your judge metric(s) to minimize repeated judge costs.",
                UserWarning,
                stacklevel=2,
            )

        with contextlib.ExitStack() as stack:
            cache = (
                stack.enter_context(ResponseCache(db_path=cache_db))
                if cache_db
                else None
            )
            runner = ExperimentRunner(
                composer=self.composer,
                client=client,
                evaluator=self.evaluator,
                cache=cache,
                max_workers=max_workers,
                target_col=target_col,
                id_col=id_col,
            )

            self.last_results = runner.run(
                design=self.design,
                dataset=run_items,
                experiment_id=experiment_id,
                progress_callback=progress_callback,
            )

        eff_model_id = (
            model_id if model_id is not None else getattr(client, "model_id", None)
        )
        if eff_model_id:
            self.last_results.metadata["model_id"] = str(eff_model_id)

        if test_set_obj is not None:
            self._last_test_set = test_set_obj
            self._last_split = split
            self.last_results.metadata["test_set_sha256"] = (
                test_set_obj.manifest.cases_sha256
            )
            self.last_results.metadata["test_set_split"] = split
            self.last_results.metadata["coverage_source"] = test_set_obj.provenance
            self.last_results.metadata["judge_scored_fraction"] = (
                test_set_obj.judge_scored_fraction(split=split)
            )
            gen_model = test_set_obj.manifest.generator.get("model_id")
            if gen_model:
                self.last_results.metadata["generator_model_id"] = str(gen_model)
        else:
            self._last_test_set = None
            self._last_split = None

        return self.last_results

    def analyze(
        self,
        results: Optional[ExperimentResults] = None,
        target_metric: Optional[str] = None,
        block_by: Optional[str] = "sample_id",
        include_interactions: bool = False,
        alpha: float = 0.05,
        maximize: Optional[bool] = None,
        strategy: str = "additive",
    ) -> AnalysisReport:
        """
        Perform legacy exploratory ANOVA and Main Effects analysis using RCBD blocking.

        Deprecated in v2.1.0 (requires optional `'prompt-prism[legacy]'` extra);
        prefer ``Experiment.diagnose()`` for calibrated item-clustered attribution and TOST pruning.
        """
        from .reporting.reporter import AnalysisReport

        exp_res = results or self.last_results
        if exp_res is None:
            raise ValueError(
                "No experiment results provided or available. Run the experiment first."
            )

        metric_name = target_metric or self.target_metric
        name_map = dict(zip(self.factors.ids, self.factors.names))
        eff_maximize = self._resolve_maximize(metric_name, maximize)

        self.last_report = AnalysisReport.generate(
            experiment_results=exp_res,
            target_metric=metric_name,
            factor_name_map=name_map,
            block_col=block_by,
            include_interactions=include_interactions,
            alpha=alpha,
            title=f"{self.title} - ANOVA Analysis ({metric_name})",
            maximize=eff_maximize,
            strategy=strategy,
        )
        return self.last_report

    def diagnose(
        self,
        results: Optional[ExperimentResults] = None,
        target_metric: Optional[str] = None,
        *,
        sample_col: str = "sample_id",
        alpha: float = 0.05,
        maximize: Optional[bool] = None,
        equivalence_margin: float = 0.01,
        token_costs: Optional[Dict[str, int]] = None,
        n_sign_flip: int = 2000,
        seed: int = 42,
        test_set: Optional[TestSet] = None,
        split: Optional[SplitSelector] = None,
        allow_unfrozen: bool = False,
        coverage: Optional[Mapping[str, Collection[str]]] = None,
        coverage_spec: Optional[CoverageSpec] = None,
        require_tag_agreement: bool = True,
        baseline_sample_ids: Optional[Collection[str]] = None,
        min_targeted_items: int = 40,
        targeted_margin: Optional[float] = None,
        coverage_source: Optional[str] = None,
        test_set_sha256: Optional[str] = None,
        judge_scored_fraction: Optional[float] = None,
        generator_model_id: Optional[str] = None,
        model_id: Optional[str] = None,
        env_col: Optional[str] = None,
        ref_env: str = "ref",
        bounded_unit_interval: Optional[bool] = None,
        tost_method: Literal["auto", "gaffke", "student_t"] = "auto",
        overlap_policy: Literal["warn", "exclude_targeted", "error"] = "warn",
        strict_orthogonality: bool = False,
        max_cumulative_pruning_loss: Optional[float] = None,
        require_sign_flip_small_n: bool = True,
        small_n_threshold: int = 100,
    ) -> CalibratedAttributionAudit:
        """Run calibrated item-clustered attribution, noise-floor, TOST pruning, and coverage-gate audit.

        When ``token_costs`` is omitted, estimates incremental token count per binary factor
        (``max(0, ceil((len(lvl1) - len(lvl0)) / 4))``) from the configured Factor definitions,
        counting message ``"content"`` text for multi-turn ``Factor.demo`` payloads.
        When ``test_set`` is passed (or automatically retained from ``exp.run(test_set, ...)``),
        verifies frozen integrity, constructs a ``CoverageSpec`` via
        ``test_set.to_coverage_spec(split=..., require_tag_agreement=...)``, checks for split
        leakage, and attaches manifest provenance. Factor names in ``coverage``,
        ``coverage_spec``, ``targets_factors``, or ``token_costs`` are automatically resolved
        against ``self.factors`` to match ``design.factor_ids``.
        """
        from .analysis.diagnostics import run_calibrated_attribution_audit

        exp_res = results or self.last_results
        if exp_res is None:
            raise ValueError(
                "No experiment results provided or available. Run the experiment first."
            )

        eff_test_set: Optional[TestSet] = (
            test_set
            if test_set is not None
            else (self._last_test_set if results is None else None)
        )
        recorded_split = exp_res.metadata.get("test_set_split")
        eff_split: SplitSelector = (
            split
            if split is not None
            else recorded_split
            or (self._last_split if results is None else None)
            or "discovery"
        )

        eff_coverage_spec = coverage_spec
        if eff_test_set is not None:
            if not eff_test_set.is_frozen and not allow_unfrozen:
                raise ValueError(
                    "TestSet must be frozen before running diagnose(). "
                    "Call test_set.freeze() or pass allow_unfrozen=True."
                )
            if eff_test_set.is_frozen:
                eff_test_set.verify_integrity()
            if eff_coverage_spec is None:
                eff_coverage_spec = eff_test_set.to_coverage_spec(
                    split=eff_split,
                    require_tag_agreement=require_tag_agreement,
                )

        factor_name_map = {f.id: f.name for f in self.factors}
        if eff_coverage_spec is not None:
            merged_names = {
                **factor_name_map,
                **eff_coverage_spec.factor_id_to_name,
            }
            if merged_names != eff_coverage_spec.factor_id_to_name:
                eff_coverage_spec = eff_coverage_spec.model_copy(
                    update={"factor_id_to_name": merged_names}
                )

        eff_coverage_source = (
            coverage_source
            if coverage_source is not None
            else (
                None
                if eff_coverage_spec is not None
                and eff_coverage_spec.source is not None
                else exp_res.metadata.get("coverage_source")
            )
        )
        eff_test_set_sha = (
            test_set_sha256
            if test_set_sha256 is not None
            else (
                None
                if eff_coverage_spec is not None
                and eff_coverage_spec.test_set_sha256 is not None
                else exp_res.metadata.get("test_set_sha256")
            )
        )
        eff_judge_frac = (
            judge_scored_fraction
            if judge_scored_fraction is not None
            else (
                None
                if eff_coverage_spec is not None
                and eff_coverage_spec.judge_scored_fraction is not None
                else exp_res.metadata.get("judge_scored_fraction")
            )
        )
        eff_gen_model = (
            generator_model_id
            if generator_model_id is not None
            else (
                None
                if eff_coverage_spec is not None
                and eff_coverage_spec.generator_model_id is not None
                else exp_res.metadata.get("generator_model_id")
            )
        )
        eff_split_arg: Optional[str] = (
            split
            if split is not None
            else (
                eff_coverage_spec.split
                if eff_coverage_spec is not None and eff_coverage_spec.split is not None
                else recorded_split
            )
        )

        metric_name = target_metric or self.target_metric
        eff_maximize = self._resolve_maximize(metric_name, maximize)

        factor_ids = [str(fid) for fid in exp_res.design.factor_ids]
        factor_id_set = set(factor_ids)
        alias_to_col: Dict[str, str] = {fid: fid for fid in factor_ids}
        for factor in self.factors:
            if factor.id in factor_id_set and factor.name not in factor_id_set:
                alias_to_col[factor.name] = factor.id
            elif factor.name in factor_id_set and factor.id not in factor_id_set:
                alias_to_col[factor.id] = factor.name

        eff_token_costs: Dict[str, int] = {}
        if token_costs is not None:
            for k, v in token_costs.items():
                eff_token_costs[alias_to_col.get(str(k), str(k))] = int(v)
        else:
            for factor in self.factors:
                if len(factor.levels) >= 2:
                    c0 = _content_char_length(factor.get_level(0).content)
                    c1 = _content_char_length(factor.get_level(1).content)
                    key = alias_to_col.get(factor.id, factor.id)
                    eff_token_costs[key] = max(0, (c1 - c0 + 3) // 4)

        df = exp_res.to_dataframe()
        resolved_coverage: Optional[Dict[str, Set[str]]] = None
        if coverage is not None:
            resolved_coverage = {}
            for k, sids in coverage.items():
                if isinstance(sids, (str, bytes)):
                    raise TypeError(
                        f"coverage[{k!r}] must be a collection of sample IDs, "
                        f"not a bare {type(sids).__name__}: {sids!r}"
                    )
                target_key = alias_to_col.get(str(k), str(k))
                resolved_coverage.setdefault(target_key, set()).update(
                    str(v) for v in sids
                )
        elif eff_coverage_spec is None and "targets_factors" in df.columns:
            df = df.copy()
            df["targets_factors"] = [
                [alias_to_col.get(tag, tag) for tag in _parse_targets_cell(val)]
                for val in df["targets_factors"]
            ]

        eff_model_id = (
            model_id if model_id is not None else exp_res.metadata.get("model_id")
        )

        eff_bounded: Optional[bool] = bounded_unit_interval
        if eff_bounded is None:
            for m in self.evaluator.metrics:
                if m.name == metric_name:
                    eff_bounded = getattr(m, "bounded_unit_interval", None)
                    break
            if eff_bounded is None and metric_name == "latency_ms":
                eff_bounded = False

        from .design.aliasing import AliasStructure

        eff_alias_structure: Optional[AliasStructure] = None
        if exp_res.design.generators:
            try:
                eff_alias_structure = AliasStructure(
                    exp_res.design.generators, exp_res.design.factor_ids
                )
            except ValueError:
                eff_alias_structure = None
        design_res = exp_res.design.resolution

        audit = run_calibrated_attribution_audit(
            data=df,
            factor_cols=factor_ids,
            target_col=metric_name,
            sample_col=sample_col,
            alpha=alpha,
            maximize=eff_maximize,
            equivalence_margin=equivalence_margin,
            token_costs=eff_token_costs or None,
            n_sign_flip=n_sign_flip,
            seed=seed,
            coverage=resolved_coverage,
            coverage_spec=eff_coverage_spec,
            baseline_sample_ids=baseline_sample_ids,
            min_targeted_items=min_targeted_items,
            targeted_margin=targeted_margin,
            coverage_source=eff_coverage_source,
            test_set_sha256=eff_test_set_sha,
            judge_scored_fraction=eff_judge_frac,
            generator_model_id=eff_gen_model,
            model_id=eff_model_id,
            env_col=env_col,
            ref_env=ref_env,
            factor_name_map=factor_name_map,
            bounded_unit_interval=eff_bounded,
            split=eff_split_arg,
            tost_method=tost_method,
            overlap_policy=overlap_policy,
            alias_structure=eff_alias_structure,
            design_resolution=design_res,
            strict_orthogonality=strict_orthogonality,
            require_sign_flip_small_n=require_sign_flip_small_n,
            small_n_threshold=small_n_threshold,
            max_cumulative_pruning_loss=max_cumulative_pruning_loss,
        )

        if (
            eff_test_set is not None
            and sample_col in df.columns
            and eff_test_set.detect_split_leakage(df[sample_col].astype(str).unique())
        ):
            audit.warnings.append(
                "Split leakage detected: evaluated results mix both 'discovery' and "
                "'confirmation' items from the TestSet."
            )

        if (
            split is not None
            and recorded_split is not None
            and str(split) != str(recorded_split)
        ):
            audit.warnings.append(
                f"Split mismatch: diagnose() requested split={split!r}, "
                f"but ExperimentResults recorded split={recorded_split!r}."
            )

        if (
            design_res is not None
            and design_res <= 3
            and not any(f"Resolution {design_res}" in w for w in audit.warnings)
        ):
            audit.warnings.append(
                f"Resolution {design_res} screening design ({exp_res.design.plan_id}): "
                "main effects are confounded with 2-factor interactions. "
                "Treat attribution verdicts as screening candidates and confirm with a "
                "Resolution >= IV/V or fold-over design before deployment."
            )

        self.last_audit = audit
        return audit

    def _materialize_static_template(
        self, factor_levels: Mapping[str, int]
    ) -> PromptTemplate:
        """Build a deep-copied static PromptTemplate for fixed ``factor_levels``.

        Never mutates ``self.template``. Clears ``factor_id = None`` on every section
        and expands multi-turn ``Factor.demo`` list payloads into role-tagged sections.
        """
        if self.template.master_template is not None:
            req_vars = self.template.required_data_variables(self.factors)
            has_dynamic_control_flow = False
            control_flow_vars: Set[str] = set()
            if req_vars:
                from jinja2 import nodes as jinja2_nodes

                try:
                    parsed_ast = _SANDBOX_ENV.parse(self.template.master_template)
                    for ctrl_node in parsed_ast.find_all(
                        (jinja2_nodes.If, jinja2_nodes.CondExpr, jinja2_nodes.For)
                    ):
                        exprs = []
                        if isinstance(
                            ctrl_node, (jinja2_nodes.If, jinja2_nodes.CondExpr)
                        ):
                            exprs.append(ctrl_node.test)
                        elif isinstance(ctrl_node, jinja2_nodes.For):
                            exprs.append(ctrl_node.iter)
                            if ctrl_node.test is not None:
                                exprs.append(ctrl_node.test)
                        for expr in exprs:
                            if (
                                isinstance(expr, jinja2_nodes.Name)
                                and expr.name in req_vars
                            ):
                                control_flow_vars.add(expr.name)
                            for name_node in expr.find_all(jinja2_nodes.Name):
                                if name_node.name in req_vars:
                                    control_flow_vars.add(name_node.name)
                    if control_flow_vars:
                        has_dynamic_control_flow = True
                except Exception:
                    has_dynamic_control_flow = False

            if has_dynamic_control_flow:
                warnings.warn(
                    f"Cannot safely fold master_template statically because Jinja control flow "
                    f"(if/for) references runtime data variable(s) {sorted(control_flow_vars)}; "
                    "returning an unmutated copy of master_template.",
                    UserWarning,
                    stacklevel=3,
                )
                rendered_master = self.template.master_template
            else:
                context: Dict[str, Any] = {var: f"{{{{ {var} }}}}" for var in req_vars}
                for factor in self.factors:
                    lvl_code = factor_levels.get(
                        factor.id,
                        factor_levels.get(factor.name, factor.default_level_code),
                    )
                    lvl = factor.get_level(lvl_code)
                    context[factor.name] = lvl.content
                    context[f"{factor.name}_level"] = lvl_code
                    context[f"{factor.name}_name"] = lvl.name
                    if factor.id:
                        context[factor.id] = lvl.content
                        context[f"{factor.id}_level"] = lvl_code
                try:
                    rendered_master = _compile_template(
                        self.template.master_template
                    ).render(**context)
                except Exception:
                    warnings.warn(
                        "Could not statically fold master_template expressions; "
                        "returning an unmutated copy of master_template.",
                        UserWarning,
                        stacklevel=3,
                    )
                    rendered_master = self.template.master_template
            return PromptTemplate(
                master_template=rendered_master,
                default_role=self.template.default_role,
                delimiter=self.template.delimiter,
                mode=self.template.mode,
                tools=copy.deepcopy(self.template.tools),
                tool_choice=copy.deepcopy(self.template.tool_choice),
            )

        new_sections: List[PromptSection] = []
        next_pos = 0
        for sec in sorted(self.template.sections, key=lambda s: s.position):
            if not sec.factor_id:
                new_sections.append(
                    sec.model_copy(deep=True, update={"position": next_pos})
                )
                next_pos += 1
                continue

            sec_factor = self.factors.get(sec.factor_id)
            if sec_factor is None:
                new_sections.append(
                    sec.model_copy(
                        deep=True,
                        update={"factor_id": None, "position": next_pos},
                    )
                )
                next_pos += 1
                continue

            lvl_code = factor_levels.get(
                sec_factor.id,
                factor_levels.get(sec_factor.name, sec_factor.default_level_code),
            )
            lvl = sec_factor.get_level(lvl_code)
            lvl_content = lvl.content

            if isinstance(lvl_content, list):
                for turn_idx, turn in enumerate(lvl_content):
                    if not isinstance(turn, dict):
                        continue
                    turn_role = str(
                        turn.get("role") or sec.role or self.template.default_role
                    )
                    turn_text = (
                        "" if turn.get("content") is None else str(turn.get("content"))
                    )
                    has_tool_fields = (
                        turn_role in ("tool", "function")
                        or turn.get("tool_calls") is not None
                        or turn.get("tool_call_id") is not None
                        or turn.get("name") is not None
                    )
                    if not turn_text.strip() and not has_tool_fields:
                        continue
                    new_sections.append(
                        sec.model_copy(
                            deep=True,
                            update={
                                "id": f"{sec.id}_turn_{turn_idx}",
                                "factor_id": None,
                                "content": turn_text,
                                "role": turn_role,
                                "position": next_pos,
                                "tool_call_id": turn.get("tool_call_id"),
                                "tool_calls": copy.deepcopy(turn.get("tool_calls")),
                                "name": turn.get("name"),
                            },
                        )
                    )
                    next_pos += 1
                continue

            content_str = "" if lvl_content is None else str(lvl_content)
            if not content_str.strip():
                # Pruned / empty factor level contributes no text; omit from static template.
                continue

            new_sections.append(
                sec.model_copy(
                    deep=True,
                    update={
                        "factor_id": None,
                        "content": content_str,
                        "position": next_pos,
                    },
                )
            )
            next_pos += 1

        return PromptTemplate(
            sections=new_sections,
            default_role=self.template.default_role,
            delimiter=self.template.delimiter,
            mode=self.template.mode,
            tools=copy.deepcopy(self.template.tools),
            tool_choice=copy.deepcopy(self.template.tool_choice),
        )

    def build_prompt_template(
        self,
        audit: Optional[CalibratedAttributionAudit] = None,
        *,
        prune_harmful: bool = True,
        prune_safe: bool = True,
        keep_inconclusive: bool = True,
    ) -> PromptTemplate:
        """Build a deep-copied static ``PromptTemplate`` directly from a ``CalibratedAttributionAudit``.

        Never mutates ``self.template``. Every returned section has ``factor_id=None``,
        and multi-turn ``Factor.demo`` list payloads are expanded into individual
        role-tagged sections.

        Verdict-to-level mapping:
          - ``KEEP``, ``KEEP_TARGETED``, ``CONFLICT_REVIEW``: kept at Level ``1``
            (``CONFLICT_REVIEW`` is retained conservatively for manual review).
          - ``REMOVE_HARMFUL``: pruned to Level ``0`` when ``prune_harmful=True``, else ``1``.
          - ``SAFE_TO_PRUNE``: pruned to Level ``0`` when ``prune_safe=True``, else ``1``.
          - ``UNTESTED``, ``INCONCLUSIVE_NEED_MORE_ITEMS`` (and factors absent from ``audit``):
            kept at Level ``1`` when ``keep_inconclusive=True`` (conservative default), else ``0``.
        """
        eff_audit = audit if audit is not None else self.last_audit
        if eff_audit is None:
            eff_audit = self.diagnose()

        verdict_by_key: Dict[str, str] = {}
        for diag in eff_audit.factors:
            verdict_by_key[str(diag.factor_id)] = diag.pruning_verdict
            if diag.factor_name and str(diag.factor_name) not in verdict_by_key:
                verdict_by_key[str(diag.factor_name)] = diag.pruning_verdict

        chosen_levels: Dict[str, int] = {}
        for factor in self.factors:
            verdict = verdict_by_key.get(
                factor.id, verdict_by_key.get(factor.name, "UNTESTED")
            )
            if verdict in ("KEEP", "KEEP_TARGETED", "CONFLICT_REVIEW"):
                chosen_levels[factor.id] = 1
            elif verdict == "REMOVE_HARMFUL":
                chosen_levels[factor.id] = 0 if prune_harmful else 1
            elif verdict == "SAFE_TO_PRUNE":
                chosen_levels[factor.id] = 0 if prune_safe else 1
            else:
                # UNTESTED / INCONCLUSIVE_NEED_MORE_ITEMS -> conservative keep by default
                chosen_levels[factor.id] = 1 if keep_inconclusive else 0

        return self._materialize_static_template(chosen_levels)

    def suggest_confirmation_design(
        self,
        audit: Optional[CalibratedAttributionAudit] = None,
        report: Optional[AnalysisReport] = None,
        max_runs: Optional[int] = 16,
    ) -> DesignMatrix:
        """Suggest a Resolution >= V or Full Factorial confirmation design over surviving factors.

        Accepts a ``CalibratedAttributionAudit`` directly (recommended) or a legacy
        ``AnalysisReport`` for backward compatibility.

        Selection and fallback behavior:
          - **Audit mode (default):** Selects every factor in ``self.factors`` whose
            ``pruning_verdict`` is not ``SAFE_TO_PRUNE`` or ``REMOVE_HARMFUL``, preserving
            deterministic ``self.factors`` ordering. If every factor was pruned, falls back
            to all factors in ``self.factors``.
          - **Legacy report mode:** Selects significant positive and negative drivers from
            ``report.optimal_recommendation`` (padding up to 3 factors with top neutral
            main effects if fewer than 3 are significant, or falling back to all factors in
            ``self.factors`` if none are selected), preserving ``self.factors`` order.
          - Delegates to ``recommend_design(factors=surviving_factors, max_runs=max_runs,
            min_resolution=5)``, which raises ``ValueError`` if ``max_runs`` cannot fit a
            Resolution >= V or Full Factorial design for the surviving factor count.
        """
        # Backward compatibility: accept legacy AnalysisReport passed positionally as first arg
        if (
            audit is not None
            and report is None
            and hasattr(audit, "anova_result")
            and hasattr(audit, "optimal_recommendation")
        ):
            report = audit  # type: ignore[assignment]
            audit = None

        eff_audit = audit
        eff_report = report
        if eff_audit is None and eff_report is None:
            if self.last_audit is not None:
                eff_audit = self.last_audit
            elif self.last_report is not None:
                eff_report = self.last_report
            else:
                eff_audit = self.diagnose()

        if eff_audit is not None:
            pruned_keys: Set[str] = set()
            for diag in eff_audit.factors:
                if diag.pruning_verdict in {"SAFE_TO_PRUNE", "REMOVE_HARMFUL"}:
                    pruned_keys.add(str(diag.factor_id))
                    if diag.factor_name:
                        pruned_keys.add(str(diag.factor_name))

            surviving_factors = [
                f
                for f in self.factors
                if f.id not in pruned_keys and f.name not in pruned_keys
            ]
            if not surviving_factors:
                surviving_factors = list(self.factors)
        else:
            if eff_report is None:
                raise ValueError("No analysis report available.")
            opt = eff_report.optimal_recommendation
            if not opt:
                raise ValueError("No optimal recommendation available in report.")

            candidate_fids: Set[str] = set()
            for d in opt.significant_positive_drivers:
                candidate_fids.add(d.factor_id)
            for d in opt.harmful_negative_factors:
                candidate_fids.add(d.factor_id)

            # If too few, include top neutral factors
            if len(candidate_fids) < 3 and eff_report.anova_result:
                for eff in eff_report.anova_result.main_effects:
                    candidate_fids.add(eff.factor_id)
                    if len(candidate_fids) >= 3:
                        break

            # Preserve deterministic self.factors ordering (never set() hash order)
            surviving_factors = [f for f in self.factors if f.id in candidate_fids]
            if not surviving_factors:
                surviving_factors = list(self.factors)

        return recommend_design(
            factors=surviving_factors,
            max_runs=max_runs,
            min_resolution=5,
        )

    def get_optimal_prompt_template(
        self,
        report: Optional[AnalysisReport] = None,
        target_metric: Optional[str] = None,
        maximize: Optional[bool] = None,
    ) -> PromptTemplate:
        """
        Return a deep-copied static PromptTemplate configured from a legacy ANOVA AnalysisReport.

        Deprecated in v2.1.0 and scheduled for removal in v3.0.0; use
        ``Experiment.build_prompt_template(audit)`` instead.

        Args:
            report: An existing report to read. Defaults to the last one analyzed.
            target_metric: Re-analyze for this metric. Ignored when ``report`` is passed
                explicitly, since that report is the caller's chosen input.
            maximize: Re-analyze in this direction. As above.
        """
        warnings.warn(
            "Experiment.get_optimal_prompt_template() is deprecated and scheduled for "
            "removal in v3.0.0; use Experiment.build_prompt_template(audit) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        rep = report or self.last_report

        # An explicit override must not be silently dropped just because a report is cached.
        if (
            report is None
            and rep is not None
            and rep.anova_result is not None
            and (target_metric or maximize is not None)
        ):
            wanted_metric = target_metric or rep.anova_result.target_metric
            wanted_maximize = (
                maximize
                if maximize is not None
                else rep.anova_result.metadata.get("maximize", True)
            )
            if (
                wanted_metric != rep.anova_result.target_metric
                or wanted_maximize != rep.anova_result.metadata.get("maximize", True)
            ):
                rep = self.analyze(target_metric=target_metric, maximize=maximize)

        if rep is None:
            rep = self.analyze(target_metric=target_metric, maximize=maximize)

        opt_rec = rep.optimal_recommendation
        if not opt_rec:
            raise ValueError("Could not find optimal recommendation in report.")

        return self._materialize_static_template(opt_rec.optimal_factor_levels)

    def selection_report(
        self,
        report: Optional[AnalysisReport] = None,
        *,
        strategy: str = "additive",
        confirmation_scores: Optional[Sequence[float]] = None,
        confirmation_envelope: Optional[OperatingEnvelopeSpec] = None,
        stability_certificate: Optional[PromptStabilityCertificate] = None,
        request_envelope: Optional[OperatingEnvelopeSpec] = None,
    ) -> PromptSelectionReport:
        """Return a legacy ``PromptSelectionReport`` distinguishing ``predicted``,
        ``confirmation-validated``, and ``stability-certified`` evidence states.

        Deprecated in v2.1.0 and scheduled for removal in v3.0.0; prefer
        ``Experiment.diagnose()`` and ``evaluate_simultaneous_perturbation_certificate()``.
        """
        from .analysis.selection import build_selection_report_from_recommendation

        rep = report
        if rep is None:
            if self.last_report is not None and (
                self.last_report.optimal_recommendation is not None
                and self.last_report.optimal_recommendation.strategy == strategy
            ):
                rep = self.last_report
            else:
                rep = self.analyze(
                    strategy=strategy,
                    include_interactions=(strategy == "interaction_2fi"),
                )

        if rep.optimal_recommendation is None:
            raise ValueError(
                "No optimal recommendation available to build selection report."
            )

        return build_selection_report_from_recommendation(
            rep.optimal_recommendation,
            confirmation_scores=confirmation_scores,
            confirmation_envelope=confirmation_envelope,
            stability_certificate=stability_certificate,
            request_envelope=request_envelope,
        )

    def experimental_select_two_stage(
        self,
        *,
        validation_scores_by_env: Dict[str, Dict[int, Sequence[float]]],
        experimental_opt_in: bool = False,
        screen_results: Optional[ExperimentResults] = None,
        target_metric: Optional[str] = None,
        group_ids: Optional[Sequence[str]] = None,
        confirmation_scores: Optional[Sequence[float]] = None,
        confirmation_envelope: Optional[OperatingEnvelopeSpec] = None,
        stability_certificate: Optional[PromptStabilityCertificate] = None,
        request_envelope: Optional[OperatingEnvelopeSpec] = None,
        max_candidates: int = 4,
    ) -> PromptSelectionReport:
        """Deprecated experimental opt-in two-stage screen -> multi-environment validation selector.

        Scheduled for removal in v3.0.0; requires ``experimental_opt_in=True``.
        """
        from .analysis.selection import ExperimentalTwoStageSelector

        selector = ExperimentalTwoStageSelector(
            experimental_opt_in=experimental_opt_in,
            max_candidates=max_candidates,
        )
        exp_res = screen_results or self.last_results
        if exp_res is None:
            raise ValueError(
                "No screening ExperimentResults available. Run `experiment.run(...)` first."
            )

        metric_name = target_metric or self.target_metric
        eff_maximize = self._resolve_maximize(metric_name, None)

        df = exp_res.to_dataframe()
        run_levels = {int(r.run_id): dict(r.factor_levels) for r in exp_res.design.runs}
        screen_scores = {
            int(rid): grp.sort_values("sample_id")[metric_name].astype(float).tolist()
            for rid, grp in df.groupby("run_id")
        }
        cands = selector.generate_candidates_from_screen(
            factor_ids=self.factors.ids,
            run_factor_levels=run_levels,
            screen_scores_by_run=screen_scores,
            maximize=eff_maximize,
        )
        return selector.select_on_validation(
            candidates=cands,
            validation_scores_by_env=validation_scores_by_env,
            group_ids=group_ids,
            maximize=eff_maximize,
            confirmation_scores=confirmation_scores,
            confirmation_envelope=confirmation_envelope,
            stability_certificate=stability_certificate,
            request_envelope=request_envelope,
        )
