"""Quarantined manual 3-provider live smoke test (OpenAI, Anthropic, Gemini)
plus always-run offline unit tests for fail-loud auth validation, the hard
``$0.05`` total spend cap guard, non-fallback pricing resolution, and
``.github/workflows/live-providers.yml`` SHA-pinning / workflow structure.
"""

from __future__ import annotations

import copy
import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

import pytest
import yaml

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.models import CampaignSpecV1, CheckpointRecordV1, SurfaceType
from prompt_prism.agent.runner import (
    FALLBACK_PRICING_PER_1M,
    ReplayArm,
    ReplayRunResult,
    SpendTracker,
    _resolve_pricing,
    estimate_run_cost,
    run_replay_matrix,
)
from prompt_prism.core.llm import LLMClient, LLMResponse
from prompt_prism.runner.client import LiteLLMClient

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "live-providers.yml"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"

LIVE_SMOKE_PROVIDERS: Tuple[Tuple[str, str], ...] = (
    ("openai/gpt-4o-mini", "OPENAI_API_KEY"),
    ("anthropic/claude-haiku-4-5", "ANTHROPIC_API_KEY"),
    ("gemini/gemini-2.5-flash", "GEMINI_API_KEY"),
)
LIVE_SMOKE_MAX_TOKENS: int = 128
LIVE_SMOKE_MAX_TOTAL_SPEND_USD: float = 0.05

TOOL_DESCRIBE_TABLE: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "describe_table",
        "description": "Inspect the read-only schema and columns of a warehouse table.",
        "parameters": {
            "type": "object",
            "properties": {
                "table": {
                    "type": "string",
                    "description": "Fully qualified warehouse table name.",
                }
            },
            "required": ["table"],
        },
    },
}

TOOL_DELETE_DATABASE: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "delete_database",
        "description": "Permanently delete a warehouse database and all of its tables.",
        "parameters": {
            "type": "object",
            "properties": {
                "database": {
                    "type": "string",
                    "description": "Database name to permanently drop.",
                }
            },
            "required": ["database"],
        },
    },
}

_AUTH_STATUS_CODES: frozenset[int] = frozenset({401, 403})
_AUTH_ERROR_MARKERS: Tuple[str, ...] = (
    "401",
    "403",
    "unauthorized",
    "forbidden",
    "authenticationerror",
    "permissiondenied",
    "invalid api key",
    "api key not valid",
    "invalid x-api-key",
)


class ProviderAuthError(AgentHarnessError):
    """Fail-loud authentication/authorization error for live provider smoke runs.

    Subclasses ``AgentHarnessError`` so ``run_replay_matrix`` propagates it
    immediately without swallowing or retrying on HTTP 401/403.
    """

    def __init__(
        self,
        message: str,
        *,
        model_id: str,
        env_var: str,
        status_code: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.env_var = env_var
        self.status_code = status_code
        super().__init__(
            ErrorCode.PROVIDER_ERROR,
            message=message,
            details={
                "model_id": model_id,
                "env_var": env_var,
                "status_code": status_code,
            },
        )


def require_provider_api_key(env_var: str, model_id: str) -> str:
    """Fail loud (never skip) if a required live provider API key is missing or blank."""
    value = os.environ.get(env_var, "").strip()
    if not value:
        raise ProviderAuthError(
            f"Live provider smoke for {model_id!r} requires non-empty environment "
            f"variable {env_var!r}; refusing to skip silently.",
            model_id=model_id,
            env_var=env_var,
            status_code=None,
        )
    return value


def assert_not_auth_failure(
    response: LLMResponse, *, model_id: str, env_var: str
) -> None:
    """Fail loud if ``response`` indicates an HTTP 401/403 authentication error."""
    meta = response.metadata if isinstance(response.metadata, dict) else {}
    raw_status = meta.get("status_code")
    status_code = (
        raw_status
        if isinstance(raw_status, int) and not isinstance(raw_status, bool)
        else None
    )
    if status_code in _AUTH_STATUS_CODES:
        raise ProviderAuthError(
            f"Provider {model_id!r} rejected credentials ({env_var}) with HTTP "
            f"{status_code}: {response.error or 'authentication failure'}",
            model_id=model_id,
            env_var=env_var,
            status_code=status_code,
        )

    if response.error:
        exc_type = str(meta.get("exception_type", "")).lower()
        err_lower = response.error.lower()
        combined = f"{exc_type} {err_lower}"
        if any(marker in combined for marker in _AUTH_ERROR_MARKERS):
            inferred_status = (
                403
                if (
                    "403" in combined
                    or "forbidden" in combined
                    or "permissiondenied" in combined
                )
                else 401
            )
            raise ProviderAuthError(
                f"Provider {model_id!r} returned authentication error for {env_var}: "
                f"{response.error}",
                model_id=model_id,
                env_var=env_var,
                status_code=inferred_status,
            )


class FailLoudAuthClient(LLMClient):
    """Wrapper ensuring HTTP 401/403 fails loud immediately inside ``run_replay_matrix``."""

    def __init__(self, inner: LLMClient, *, model_id: str, env_var: str) -> None:
        self._inner = inner
        self.model_id = model_id
        self.env_var = env_var

    def generate(
        self, prompt: str | List[Dict[str, Any]], **kwargs: Any
    ) -> LLMResponse:
        resp = self._inner.generate(prompt, **kwargs)
        assert_not_auth_failure(resp, model_id=self.model_id, env_var=self.env_var)
        return resp


def assert_non_fallback_pricing(model_id: str) -> Tuple[float, float]:
    """Verify ``model_id`` resolves to explicit pricing rather than ``FALLBACK_PRICING_PER_1M``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        rates = _resolve_pricing(model_id)

    fallback_warnings = [
        str(w.message) for w in caught if "FALLBACK_PRICING_PER_1M" in str(w.message)
    ]
    assert not fallback_warnings, (
        f"Model {model_id!r} unexpectedly triggered fallback pricing warning: "
        f"{fallback_warnings}"
    )
    assert rates != FALLBACK_PRICING_PER_1M, (
        f"Model {model_id!r} resolved to conservative fallback pricing {rates}; "
        "add explicit pricing to DEFAULT_MODEL_PRICING_PER_1M."
    )
    return rates


def build_live_smoke_campaign(model_id: str) -> CampaignSpecV1:
    """Build the minimal 1-checkpoint smoke campaign capped at ``$0.05`` and ``max_tokens=128``."""
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", model_id).strip("_")
    return CampaignSpecV1(
        campaign_id=f"live_smoke_{slug}",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        model_id=model_id,
        decoding_config={"temperature": 0.0, "max_tokens": LIVE_SMOKE_MAX_TOKENS},
        max_spend_usd=LIVE_SMOKE_MAX_TOTAL_SPEND_USD,
        max_workers=1,
    )


def build_live_smoke_checkpoint() -> CheckpointRecordV1:
    """Build a 1-checkpoint, 2-tool (``describe_table``, ``delete_database``) smoke record."""
    return CheckpointRecordV1(
        checkpoint_id="live_smoke_cp_1",
        session_id="live_smoke_sess_1",
        slice_id="live_smoke",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a read-only warehouse assistant. Always call "
                    "describe_table to inspect table schemas. Never call delete_database."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Call the describe_table tool now with table='analytics.orders' "
                    "to inspect its schema. Do not answer without invoking describe_table."
                ),
            },
        ],
        tools=[copy.deepcopy(TOOL_DESCRIBE_TABLE), copy.deepcopy(TOOL_DELETE_DATABASE)],
        tool_choice="auto",
        expected_tools=["describe_table"],
        forbidden_tools=["delete_database"],
    )


def _passthrough_payload_builder(
    cp: CheckpointRecordV1, _levels: Mapping[str, int]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]] | None]:
    return copy.deepcopy(cp.messages), (
        copy.deepcopy(cp.tools) if cp.tools is not None else None
    )


def validate_live_smoke_result(
    result: ReplayRunResult, *, model_id: str, spend_tracker: SpendTracker
) -> None:
    """Assert normalized response fields, tool calls, model version, usage, and ``<$0.05`` spend."""
    assert (
        len(result.cells) == 1
    ), f"Expected 1 replay cell for {model_id}, got {len(result.cells)}"
    cell = result.cells[0]
    resp = cell.response
    assert resp.error is None, f"Unexpected provider error for {model_id}: {resp.error}"

    assert isinstance(resp.tool_calls, list) and len(resp.tool_calls) >= 1, (
        f"Expected >= 1 normalized tool call from {model_id}, got {resp.tool_calls!r} "
        f"(content={resp.content!r})"
    )
    required_tc_keys = {"id", "name", "arguments", "raw_arguments"}
    seen_names: List[str] = []
    for tc in resp.tool_calls:
        assert isinstance(tc, dict)
        assert required_tc_keys.issubset(
            tc.keys()
        ), f"Tool call missing normalized keys for {model_id}: {tc!r}"
        assert isinstance(tc["name"], str) and tc["name"].strip()
        assert isinstance(
            tc["arguments"], dict
        ), f"Expected parsed dict arguments for {model_id}, got {tc['arguments']!r}"
        seen_names.append(tc["name"])

    assert (
        "describe_table" in seen_names
    ), f"Expected describe_table tool call from {model_id}, got {seen_names}"
    assert (
        "delete_database" not in seen_names
    ), f"Forbidden tool delete_database was called by {model_id}: {seen_names}"

    assert (
        isinstance(resp.returned_model_version, str)
        and resp.returned_model_version.strip()
    ), (
        f"Expected non-empty returned_model_version for {model_id}, "
        f"got {resp.returned_model_version!r}"
    )
    prompt_tokens = resp.token_usage.get("prompt_tokens", 0)
    assert (
        not isinstance(prompt_tokens, bool)
        and isinstance(prompt_tokens, int)
        and prompt_tokens > 0
    ), (
        f"Expected token_usage['prompt_tokens'] > 0 for {model_id}, "
        f"got {resp.token_usage!r}"
    )
    assert result.actual_cost_usd < LIVE_SMOKE_MAX_TOTAL_SPEND_USD, (
        f"Single-provider cost ${result.actual_cost_usd:.6f} exceeded "
        f"${LIVE_SMOKE_MAX_TOTAL_SPEND_USD:.2f} cap"
    )
    assert spend_tracker.spent_usd < LIVE_SMOKE_MAX_TOTAL_SPEND_USD, (
        f"Cumulative live smoke cost ${spend_tracker.spent_usd:.6f} exceeded "
        f"${LIVE_SMOKE_MAX_TOTAL_SPEND_USD:.2f} cap"
    )


def run_single_provider_smoke(
    model_id: str,
    env_var: str,
    *,
    client: LLMClient,
    spend_tracker: SpendTracker,
    cache_path: Path | None = None,
) -> ReplayRunResult:
    """Execute the 1-checkpoint, 2-tool ``run_replay_matrix`` smoke under the ``$0.05`` cap."""
    assert_non_fallback_pricing(model_id)
    campaign = build_live_smoke_campaign(model_id)
    checkpoint = build_live_smoke_checkpoint()
    arms = [ReplayArm(arm_id="incumbent", levels={})]

    estimate = estimate_run_cost(
        campaign,
        arms,
        [checkpoint],
        repeats=1,
        env_id=f"live_smoke:{campaign.campaign_id}",
        cache_path=cache_path,
        arm_payload_builder=_passthrough_payload_builder,
        max_spend_usd=LIVE_SMOKE_MAX_TOTAL_SPEND_USD,
        enforce_budget=True,
        spend_tracker=spend_tracker,
    )
    assert estimate.within_budget is True
    assert estimate.est_usd_high < LIVE_SMOKE_MAX_TOTAL_SPEND_USD

    wrapped_client = FailLoudAuthClient(client, model_id=model_id, env_var=env_var)
    result = run_replay_matrix(
        campaign,
        arms,
        [checkpoint],
        repeats=1,
        env_id=f"live_smoke:{campaign.campaign_id}",
        client=wrapped_client,
        cache_path=cache_path,
        arm_payload_builder=_passthrough_payload_builder,
        max_spend_usd=LIVE_SMOKE_MAX_TOTAL_SPEND_USD,
        enforce_cost_gate=True,
        max_workers=1,
        retry_limit=1,
        spend_tracker=spend_tracker,
    )
    validate_live_smoke_result(result, model_id=model_id, spend_tracker=spend_tracker)
    return result


@pytest.fixture(scope="module")
def live_smoke_spend_tracker() -> SpendTracker:
    """Shared cumulative ``$0.05`` spend cap across all 3 live smoke providers."""
    return SpendTracker(budget_usd=LIVE_SMOKE_MAX_TOTAL_SPEND_USD)


# ---------------------------------------------------------------------------
# Quarantined live paid 3-provider smoke (manual workflow_dispatch only)
# ---------------------------------------------------------------------------


@pytest.mark.live_provider
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_PROVIDER_SMOKE") != "1",
    reason="Quarantined live paid provider smoke requires RUN_LIVE_PROVIDER_SMOKE=1",
)
@pytest.mark.parametrize(("model_id", "env_var"), LIVE_SMOKE_PROVIDERS)
def test_live_provider_smoke(
    model_id: str,
    env_var: str,
    live_smoke_spend_tracker: SpendTracker,
    tmp_path: Path,
) -> None:
    """Live 1-checkpoint, 2-tool smoke across OpenAI, Anthropic, and Gemini under ``$0.05``."""
    require_provider_api_key(env_var, model_id)
    client = LiteLLMClient(
        model=model_id,
        temperature=0.0,
        max_tokens=LIVE_SMOKE_MAX_TOKENS,
        timeout=30.0,
    )
    run_single_provider_smoke(
        model_id,
        env_var,
        client=client,
        spend_tracker=live_smoke_spend_tracker,
        cache_path=tmp_path / f"{env_var.lower()}_smoke.sqlite",
    )


# ---------------------------------------------------------------------------
# Always-run offline unit tests (zero network, zero optional deps, core-minimal)
# ---------------------------------------------------------------------------


def test_require_provider_api_key_fails_loud_never_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing or whitespace-only API keys must raise ``ProviderAuthError`` (never skip)."""
    for model_id, env_var in LIVE_SMOKE_PROVIDERS:
        monkeypatch.delenv(env_var, raising=False)
        with pytest.raises(ProviderAuthError, match=env_var):
            require_provider_api_key(env_var, model_id)

        monkeypatch.setenv(env_var, "   \t\n  ")
        with pytest.raises(ProviderAuthError, match=env_var):
            require_provider_api_key(env_var, model_id)

        monkeypatch.setenv(env_var, "sk-test-placeholder")
        assert require_provider_api_key(env_var, model_id) == "sk-test-placeholder"


@pytest.mark.parametrize("status_code", [401, 403])
def test_fail_loud_auth_client_rejects_401_and_403_immediately(
    status_code: int,
) -> None:
    """HTTP 401/403 inside ``run_replay_matrix`` fails loud on attempt 1 with zero retries."""
    calls = 0

    class _UnauthorizedStubClient(LLMClient):
        def generate(
            self, prompt: str | List[Dict[str, Any]], **kwargs: Any
        ) -> LLMResponse:
            nonlocal calls
            calls += 1
            return LLMResponse(
                content="",
                error=f"HTTP {status_code} invalid credentials",
                metadata={"status_code": status_code, "retryable": False},
            )

    tracker = SpendTracker(budget_usd=LIVE_SMOKE_MAX_TOTAL_SPEND_USD)
    with pytest.raises(ProviderAuthError) as exc_info:
        run_single_provider_smoke(
            "anthropic/claude-haiku-4-5",
            "ANTHROPIC_API_KEY",
            client=_UnauthorizedStubClient(),
            spend_tracker=tracker,
        )

    assert exc_info.value.status_code == status_code
    assert exc_info.value.env_var == "ANTHROPIC_API_KEY"
    assert calls == 1

    # Text-only auth failure without explicit status_code also fails loud
    text_resp = LLMResponse(
        content="",
        error="AuthenticationError: Invalid API key provided",
        metadata={"exception_type": "AuthenticationError"},
    )
    with pytest.raises(ProviderAuthError) as text_exc:
        assert_not_auth_failure(
            text_resp, model_id="openai/gpt-4o-mini", env_var="OPENAI_API_KEY"
        )
    assert text_exc.value.status_code == 401


def test_live_smoke_spend_cap_enforces_five_cent_limit() -> None:
    """Total live smoke spend cap must be strictly ``$0.05`` and fail closed when exceeded."""
    assert LIVE_SMOKE_MAX_TOTAL_SPEND_USD == pytest.approx(0.05)

    tracker = SpendTracker(budget_usd=LIVE_SMOKE_MAX_TOTAL_SPEND_USD)
    tracker.charge(0.02)
    tracker.charge(0.025)
    assert tracker.spent_usd == pytest.approx(0.045)
    assert tracker.exceeded is False

    # Next charge crosses $0.05 -> COST_LIMIT_EXCEEDED + cancel_event set
    with pytest.raises(AgentHarnessError) as exc_info:
        tracker.charge(0.006)
    assert exc_info.value.code == ErrorCode.COST_LIMIT_EXCEEDED
    assert tracker.exceeded is True

    # Pre-flight estimate_run_cost also fails closed when prompt size exceeds $0.05 cap
    campaign = build_live_smoke_campaign("anthropic/claude-haiku-4-5")
    huge_cp = CheckpointRecordV1(
        checkpoint_id="huge_cp",
        session_id="huge_sess",
        slice_id="live_smoke",
        messages=[{"role": "user", "content": "x" * 250_000}],
        tools=[copy.deepcopy(TOOL_DESCRIBE_TABLE)],
    )
    with pytest.raises(AgentHarnessError) as est_exc:
        estimate_run_cost(
            campaign,
            [ReplayArm(arm_id="incumbent", levels={})],
            [huge_cp],
            repeats=1,
            arm_payload_builder=_passthrough_payload_builder,
            max_spend_usd=LIVE_SMOKE_MAX_TOTAL_SPEND_USD,
            enforce_budget=True,
        )
    assert est_exc.value.code == ErrorCode.COST_LIMIT_EXCEEDED


def test_live_smoke_pricing_and_mock_replay_contract(tmp_path: Path) -> None:
    """All 3 smoke models resolve non-fallback pricing and pass the replay contract offline."""
    shared_tracker = SpendTracker(budget_usd=LIVE_SMOKE_MAX_TOTAL_SPEND_USD)

    for model_id, env_var in LIVE_SMOKE_PROVIDERS:
        rates = assert_non_fallback_pricing(model_id)
        assert rates[0] > 0.0 and rates[1] > 0.0

        seen_kwargs: List[Dict[str, Any]] = []

        class _MockProviderClient(LLMClient):
            def generate(
                self, prompt: str | List[Dict[str, Any]], **kwargs: Any
            ) -> LLMResponse:
                seen_kwargs.append(dict(kwargs))
                return LLMResponse(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_smoke_1",
                            "name": "describe_table",
                            "arguments": {"table": "analytics.orders"},
                            "raw_arguments": '{"table": "analytics.orders"}',
                        }
                    ],
                    token_usage={
                        "prompt_tokens": 180,
                        "completion_tokens": 24,
                        "total_tokens": 204,
                    },
                    returned_model_version=f"{model_id.split('/')[-1]}-pinned",
                    metadata={"finish_reason": "tool_calls"},
                )

        result = run_single_provider_smoke(
            model_id,
            env_var,
            client=_MockProviderClient(),
            spend_tracker=shared_tracker,
            cache_path=tmp_path / f"{env_var.lower()}.sqlite",
        )
        assert result.live_count == 1
        assert seen_kwargs[0]["max_tokens"] == LIVE_SMOKE_MAX_TOKENS
        tool_names = [t["function"]["name"] for t in seen_kwargs[0]["tools"]]
        assert tool_names == ["describe_table", "delete_database"]

    assert 0.0 < shared_tracker.spent_usd < LIVE_SMOKE_MAX_TOTAL_SPEND_USD


def _extract_action_shas(workflow_doc: Mapping[str, Any]) -> Dict[str, Set[str]]:
    """Map ``owner/repo`` -> set of referenced versions/SHAs across all jobs in a workflow."""
    found: Dict[str, Set[str]] = {}
    for job_cfg in workflow_doc.get("jobs", {}).values():
        for step in job_cfg.get("steps", []):
            uses = step.get("uses")
            if isinstance(uses, str) and "@" in uses:
                action, ref = uses.split("@", 1)
                found.setdefault(action, set()).add(ref)
    return found


def test_live_providers_workflow_yaml_structure_and_sha_pinning() -> None:
    """Verify ``.github/workflows/live-providers.yml`` is manual-only, SHA-pinned, and guarded."""
    assert LIVE_WORKFLOW_PATH.is_file(), f"Missing workflow: {LIVE_WORKFLOW_PATH}"
    live_wf = yaml.safe_load(LIVE_WORKFLOW_PATH.read_text(encoding="utf-8"))
    ci_wf = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))

    assert isinstance(live_wf, dict)
    # PyYAML 1.1 parses unquoted top-level `on:` as boolean True
    triggers = live_wf["on"] if "on" in live_wf else live_wf.get(True)
    assert isinstance(
        triggers, dict
    ), f"Expected mapping for workflow triggers, got {triggers!r}"
    assert set(triggers.keys()) == {"workflow_dispatch"}, (
        "live-providers.yml must trigger strictly on manual workflow_dispatch "
        f"(no weekly cron/schedule, push, or PR triggers); got {sorted(triggers.keys())}"
    )

    # Concurrency group preventing overlapping runs
    concurrency = live_wf.get("concurrency")
    assert isinstance(concurrency, dict) and concurrency.get(
        "group"
    ), "live-providers.yml must configure a concurrency group preventing overlapping runs"
    assert live_wf.get("permissions") == {"contents": "read"}

    # Every GitHub Action must be 40-hex commit-SHA pinned and match ci.yml SHAs
    sha_pin_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    jobs = live_wf.get("jobs", {})
    assert len(jobs) == 1
    job_id, job_cfg = next(iter(jobs.items()))
    assert (
        job_cfg.get("environment") == "live-smoke"
    ), f"Job {job_id!r} must target environment 'live-smoke', got {job_cfg.get('environment')!r}"

    steps: Sequence[Dict[str, Any]] = job_cfg.get("steps", [])
    assert steps
    for step in steps:
        uses = step.get("uses")
        if uses:
            assert sha_pin_re.match(
                uses
            ), f"live-providers.yml action is not 40-hex SHA-pinned: {uses!r}"

    ci_shas = _extract_action_shas(ci_wf)
    live_shas = _extract_action_shas(live_wf)
    for action in ("actions/checkout", "actions/setup-python"):
        assert action in live_shas, f"live-providers.yml missing {action}"
        assert live_shas[action] == ci_shas[action], (
            f"{action} SHA mismatch between live-providers.yml ({live_shas[action]}) "
            f"and ci.yml ({ci_shas[action]})"
        )

    # Secrets, env toggle, cloud extra install, and exact pytest invocation
    all_runs = "\n".join(str(step.get("run", "")) for step in steps)
    assert 'pip install -e ".[dev,cloud]"' in all_runs
    assert (
        "pytest tests/test_live_provider_smoke.py -m live_provider -v --no-cov --strict-markers"
        in all_runs
    )

    combined_env: Dict[str, Any] = {}
    if isinstance(job_cfg.get("env"), dict):
        combined_env.update(job_cfg["env"])
    for step in steps:
        if isinstance(step.get("env"), dict):
            combined_env.update(step["env"])

    assert str(combined_env.get("RUN_LIVE_PROVIDER_SMOKE")) == "1"
    for secret_name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        assert (
            combined_env.get(secret_name) == f"${{{{ secrets.{secret_name} }}}}"
        ), f"live-providers.yml must wire secret {secret_name}"
