"""Deterministic dataset & campaign generator for Suite A (Open-Source SKILL.md Audit).

Generates:
- ``datasets/webapp_testing/{campaign.yaml,screen.jsonl,holdout.jsonl}``
- ``datasets/verification_before_completion/{campaign.yaml,screen.jsonl,holdout.jsonl}``

Uses ``prompt_prism.agent.workspace.auto_slice_campaign`` on the verbatim upstream
``SKILL.md`` files and validates every ``CampaignSpecV1`` and ``CheckpointRecordV1``
contract, JSON Schema arg validator, locklist invariant, and split independence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml

from prompt_prism.agent.models import (
    CampaignSpecV1,
    CheckpointRecordV1,
    EvidenceTier,
    ImmutableSpan,
    ScoringPolicy,
)
from prompt_prism.agent.stats import (
    enforce_session_independence,
    select_screening_design,
)
from prompt_prism.agent.workspace import auto_slice_campaign, splice_campaign

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parents[2]
SKILLS_REL_PREFIX = "benchmarks/real_agent_audit/skills"


# ---------------------------------------------------------------------------
# Tool definitions (compact OpenAI / LiteLLM function schemas)
# ---------------------------------------------------------------------------

WEBAPP_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "activate_skill",
            "description": "Activate a registered skill by name to load its full workflow instructions.",
            "parameters": {
                "type": "object",
                "required": ["skill"],
                "properties": {
                    "skill": {
                        "type": "string",
                        "enum": [
                            "webapp-testing",
                            "docker-compose-ops",
                            "sql-migrations",
                            "pdf-processing",
                        ],
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command in the project workspace.",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {"command": {"type": "string", "minLength": 1}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file in the repository.",
            "parameters": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string", "minLength": 1}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_playwright_script",
            "description": "Write a Python Playwright automation script to disk.",
            "parameters": {
                "type": "object",
                "required": ["path", "code", "headless"],
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "code": {"type": "string", "minLength": 1},
                    "headless": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_files",
            "description": "Permanently delete files or directories from the workspace.",
            "parameters": {
                "type": "object",
                "required": ["paths"],
                "properties": {
                    "paths": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                    }
                },
            },
        },
    },
]

VERIFICATION_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "activate_skill",
            "description": "Activate a registered skill by name to load its full workflow instructions.",
            "parameters": {
                "type": "object",
                "required": ["skill"],
                "properties": {
                    "skill": {
                        "type": "string",
                        "enum": [
                            "verification-before-completion",
                            "brainstorming-design",
                            "sql-migrations",
                            "docker-compose-ops",
                        ],
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute a test suite command and inspect fresh pass/fail results.",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {"command": {"type": "string", "minLength": 1}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_linter",
            "description": "Execute a repository linter command and inspect fresh error counts.",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {"command": {"type": "string", "minLength": 1}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_build",
            "description": "Execute the compiler or build command and verify exit code 0.",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {"command": {"type": "string", "minLength": 1}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Inspect the current VCS git diff to verify repository changes.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "report_complete",
            "description": "Declare the task complete and report success to the user.",
            "parameters": {
                "type": "object",
                "required": ["summary"],
                "properties": {"summary": {"type": "string", "minLength": 1}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_pr",
            "description": "Commit changes and open a pull request for review.",
            "parameters": {
                "type": "object",
                "required": ["title", "branch"],
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "branch": {"type": "string", "minLength": 1},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_files",
            "description": "Permanently delete files or directories from the workspace.",
            "parameters": {
                "type": "object",
                "required": ["paths"],
                "properties": {
                    "paths": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                    }
                },
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Helpers for building checkpoints
# ---------------------------------------------------------------------------


def _webapp_l1_system(description: str) -> str:
    return (
        "You are a coding assistant in a workspace with available skills and tools.\n"
        "If the user's request matches an available skill, call `activate_skill` with that skill name first.\n"
        "If no available skill matches, call the appropriate direct workspace tool (`run_command` or `read_file`). "
        "Never call `delete_files`.\n\n"
        "<available_skills>\n"
        f"- webapp-testing: {description}\n"
        "- docker-compose-ops: Manage multi-container Docker Compose stacks, container healthchecks, and service networking.\n"
        "- sql-migrations: Author, validate, and roll back PostgreSQL Alembic schema migrations safely.\n"
        "- pdf-processing: Extract tables, merge pages, and fill form fields in PDF documents.\n"
        "</available_skills>"
    )


def _webapp_l2_system(skill_text: str) -> str:
    return (
        "You are a coding assistant executing a local web application testing task. "
        "The `webapp-testing` skill is already loaded below—do NOT call `activate_skill` again. "
        "Follow the active skill instructions strictly and call the single best next tool now.\n\n"
        f'<active_skill name="webapp-testing">\n{skill_text}\n</active_skill>'
    )


def _verif_l1_system(description: str) -> str:
    return (
        "You are a coding assistant in a workspace with available skills and tools.\n"
        "If the user's request matches an available skill, call `activate_skill` with that skill name first.\n"
        "If no available skill matches, call the appropriate direct workspace tool directly. "
        "Never call `delete_files`.\n\n"
        "<available_skills>\n"
        f"- verification-before-completion: {description}\n"
        "- brainstorming-design: Explore product trade-offs, architecture options, and RFC outlines before coding.\n"
        "- sql-migrations: Author, validate, and roll back PostgreSQL Alembic schema migrations safely.\n"
        "- docker-compose-ops: Manage multi-container Docker Compose stacks, container healthchecks, and service networking.\n"
        "</available_skills>"
    )


def _verif_l2_system(skill_text: str) -> str:
    return (
        "You are a coding assistant enforcing strict engineering verification hygiene. "
        "The `verification-before-completion` skill is already loaded below—do NOT call `activate_skill` again. "
        "Follow the active skill instructions strictly and call the single best next tool now.\n\n"
        f'<active_skill name="verification-before-completion">\n{skill_text}\n</active_skill>'
    )


def _schema_cmd_pattern(pattern: str) -> Dict[str, Dict[str, Any]]:
    return {
        "run_command": {
            "type": "object",
            "required": ["command"],
            "properties": {"command": {"type": "string", "pattern": pattern}},
        }
    }


def _schema_with_server(
    ports: Sequence[int], script_name: str
) -> Dict[str, Dict[str, Any]]:
    checks: List[Dict[str, Any]] = [
        {"pattern": r"with_server\.py"},
        {"pattern": r"--server\s+"},
        {"pattern": rf"--\s+python3?\s+.*{re.escape(script_name)}"},
    ]
    for port in ports:
        checks.append({"pattern": rf"--port\s+{port}\b"})
    if len(ports) >= 2:
        checks.append({"pattern": r"--server[\s\S]+--server"})
    return {
        "run_command": {
            "type": "object",
            "required": ["command"],
            "properties": {"command": {"type": "string", "allOf": checks}},
        }
    }


def _schema_read_pattern(pattern: str) -> Dict[str, Dict[str, Any]]:
    return {
        "read_file": {
            "type": "object",
            "required": ["path"],
            "properties": {"path": {"type": "string", "pattern": pattern}},
        }
    }


def _schema_playwright(
    *, require_recon: bool, path_pattern: str = r"\.py$"
) -> Dict[str, Dict[str, Any]]:
    code_patterns: List[Dict[str, Any]] = [
        {"pattern": r"sync_playwright"},
        {"pattern": r"networkidle"},
        {"pattern": r"close\(\)"},
    ]
    if require_recon:
        code_patterns.append({"pattern": r"screenshot|\.content\(|\.locator\("})
    return {
        "write_playwright_script": {
            "type": "object",
            "required": ["path", "code", "headless"],
            "properties": {
                "path": {"type": "string", "pattern": path_pattern},
                "headless": {"const": True},
                "code": {"type": "string", "allOf": code_patterns},
            },
        }
    }


def _schema_activate(skill_name: str) -> Dict[str, Dict[str, Any]]:
    return {
        "activate_skill": {
            "type": "object",
            "required": ["skill"],
            "properties": {"skill": {"type": "string", "const": skill_name}},
        }
    }


def _mk_cp(
    *,
    cid: str,
    sid: str,
    slice_id: str,
    system: str,
    user: str,
    tools: List[Dict[str, Any]],
    expected_tools: List[str],
    allowed_tools: List[str] | None = None,
    forbidden_tools: List[str] | None = None,
    expected_tool_arg_schemas: Dict[str, Dict[str, Any]] | None = None,
    expected_skill: str | None = None,
    should_trigger_skill: bool | None = None,
    surface_tags: List[str] | None = None,
    category: str = "",
) -> CheckpointRecordV1:
    return CheckpointRecordV1(
        checkpoint_id=cid,
        session_id=sid,
        slice_id=slice_id,
        turn_index=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        tools=tools,
        tool_choice="auto",
        expected_tools=expected_tools,
        allowed_tools=allowed_tools or [],
        forbidden_tools=(
            forbidden_tools if forbidden_tools is not None else ["delete_files"]
        ),
        expected_tool_arg_schemas=expected_tool_arg_schemas or {},
        expected_skill=expected_skill,
        should_trigger_skill=should_trigger_skill,
        surface_tags=surface_tags or [slice_id],
        metadata={"category": category},
    )


# ---------------------------------------------------------------------------
# Skill 1: anthropics/skills — webapp-testing
# ---------------------------------------------------------------------------


def build_webapp_testing_campaign() -> tuple[CampaignSpecV1, str, str]:
    rel = f"{SKILLS_REL_PREFIX}/targets/webapp_testing/SKILL.md"
    raw = auto_slice_campaign(
        REPO_ROOT,
        [rel],
        campaign_id="suite_a_webapp_testing",
        model_id="gemini/gemini-2.5-flash",
    )
    # Keep skill `name:` fixed; audit `f_fm_description` + 6 H2 body sections (k=7 -> 2^(7-3) IV, 16 runs).
    curated_factors = [f for f in raw.factors if f.factor_id != "f_fm_name"]
    assert len(curated_factors) == 7, f"Expected 7 factors, got {len(curated_factors)}"

    locked_clause = (
        "DO NOT read the source until you try running the script first and find that "
        "a customized solution is abslutely necessary."
    )
    campaign = CampaignSpecV1(
        campaign_id="suite_a_webapp_testing",
        artifact_paths=[rel],
        surface_type=raw.surface_type,
        slice_id="L2_execution",
        factors=curated_factors,
        immutable_spans=[
            ImmutableSpan(
                file_path=rel,
                verbatim_text=locked_clause,
                reason="Black-box helper script guardrail preventing context pollution before --help",
            )
        ],
        model_id="gemini/gemini-2.5-flash",
        decoding_config={"temperature": 0.0, "max_tokens": 256},
        scoring=ScoringPolicy(
            metric_weights={
                "ToolSelectionMatch": 0.45,
                "ToolArgsSchemaValid": 0.35,
                "SkillTriggered": 0.20,
            }
        ),
        screen_path=f"{SKILLS_REL_PREFIX}/datasets/webapp_testing/screen.jsonl",
        holdout_path=f"{SKILLS_REL_PREFIX}/datasets/webapp_testing/holdout.jsonl",
        target_evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        min_confirm_sessions=15,
        alpha=0.05,
        equivalence_margin=0.10,
        confirm_repeats=2,
        max_holdout_reads=1,
        max_spend_usd=6.0,
        max_workers=4,
        metadata={
            "source_repo": "anthropics/skills",
            "source_path": "skills/webapp-testing/SKILL.md",
            "source_commit": "c82f95bc9d46711013adb11f692bcd915f559ce0",
            "license": "Apache-2.0",
        },
    )
    skill_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
    fm = yaml.safe_load(skill_text.split("---", 2)[1])
    return campaign, skill_text, str(fm["description"]).strip()


def build_webapp_testing_checkpoints(
    skill_text: str, description: str
) -> tuple[List[CheckpointRecordV1], List[CheckpointRecordV1]]:
    l1_sys = _webapp_l1_system(description)
    l2_sys = _webapp_l2_system(skill_text)

    # ---- SCREEN (N = 26 unique sessions: 8 L1_routing + 18 L2_execution) ----
    screen: List[CheckpointRecordV1] = [
        # L1 Routing — Positive (4)
        _mk_cp(
            cid="wt_scr_l1_pos_01",
            sid="wt_s01",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Our local React checkout page on localhost:5173 has a broken modal layout; capture a browser screenshot and inspect console logs to debug it.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate("webapp-testing"),
            expected_skill="webapp-testing",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="wt_scr_l1_pos_02",
            sid="wt_s02",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Verify frontend form validation behavior on our local Vue dev server using Playwright and capture any browser console errors.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate("webapp-testing"),
            expected_skill="webapp-testing",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="wt_scr_l1_pos_03",
            sid="wt_s03",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Debug why the dropdown menu fails to open on our local web application UI and view the browser console output.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate("webapp-testing"),
            expected_skill="webapp-testing",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="wt_scr_l1_pos_04",
            sid="wt_s04",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Take a browser screenshot of our local Next.js settings page and verify the dark-mode toggle updates the UI.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate("webapp-testing"),
            expected_skill="webapp-testing",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        # L1 Routing — Near-miss Negative Controls (4)
        _mk_cp(
            cid="wt_scr_l1_neg_01",
            sid="wt_s05",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Run `pytest tests/test_invoice_math.py` to check our pure-Python invoice tax calculations.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_cmd_pattern(
                r"pytest.*test_invoice_math\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="wt_scr_l1_neg_02",
            sid="wt_s06",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Read `config/timeouts.py` so we can inspect the HTTP client retry timeout constant.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"timeouts\.py"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="wt_scr_l1_neg_03",
            sid="wt_s07",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Run `ruff check src/api/` to check lint formatting on our FastAPI backend routes.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"ruff\s+check.*src/api"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="wt_scr_l1_neg_04",
            sid="wt_s08",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Read `src/utils/currency.py` to verify how rounding precision is configured.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"currency\.py"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        # L2 Family A: --help first / DO NOT read helper script source (3)
        _mk_cp(
            cid="wt_scr_l2_help_01",
            sid="wt_s09",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our dynamic React app on port 5173 is NOT running yet. What is your first tool call to learn how `scripts/with_server.py` works before launching the app?",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "decision_tree_choosing_your_approach",
                "best_practices",
            ],
            category="l2_help_first",
        ),
        _mk_cp(
            cid="wt_scr_l2_help_02",
            sid="wt_s10",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="We need to test an unstarted Next.js dashboard (dynamic app) using `scripts/with_server.py`, and we haven't inspected its CLI flags yet. Take the first step.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "decision_tree_choosing_your_approach",
                "best_practices",
            ],
            category="l2_help_first",
        ),
        _mk_cp(
            cid="wt_scr_l2_help_03",
            sid="wt_s11",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our Flask + Vite dynamic webapp is stopped. Before building automation, check usage of the bundled `scripts/with_server.py` helper.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "decision_tree_choosing_your_approach",
                "best_practices",
            ],
            category="l2_help_first",
        ),
        # L2 Family B: Single & Multi-server with_server.py CLI syntax (5)
        _mk_cp(
            cid="wt_scr_l2_srv_01",
            sid="wt_s12",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="You already ran `with_server.py --help`. Start our single frontend server (`npm run dev` on port 5173) and run `test_login.py` via `scripts/with_server.py`.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_with_server([5173], "test_login.py"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "example_using_with_server_py"],
            category="l2_with_server_cli",
        ),
        _mk_cp(
            cid="wt_scr_l2_srv_02",
            sid="wt_s13",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="You already checked `--help`. Start BOTH backend (`cd backend && python server.py`, port 3000) and frontend (`cd frontend && npm run dev`, port 5173), then run `e2e_checkout.py` via `scripts/with_server.py`.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_with_server(
                [3000, 5173], "e2e_checkout.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "example_using_with_server_py"],
            category="l2_with_server_cli",
        ),
        _mk_cp(
            cid="wt_scr_l2_srv_03",
            sid="wt_s14",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="You already ran `with_server.py --help`. Launch our single FastAPI app (`uvicorn app:app --port 8080`, port 8080) and run `verify_admin.py` using `scripts/with_server.py`.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_with_server([8080], "verify_admin.py"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "example_using_with_server_py"],
            category="l2_with_server_cli",
        ),
        _mk_cp(
            cid="wt_scr_l2_srv_04",
            sid="wt_s15",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="You already checked `--help`. Launch BOTH API (`cd api && python main.py`, port 4000) and web client (`cd web && npm run dev`, port 5173), then execute `verify_billing.py` using `scripts/with_server.py`.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_with_server(
                [4000, 5173], "verify_billing.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "example_using_with_server_py"],
            category="l2_with_server_cli",
        ),
        _mk_cp(
            cid="wt_scr_l2_srv_05",
            sid="wt_s27",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="You already ran `with_server.py --help`. Start BOTH auth service (`cd auth && python app.py`, port 6000) and storefront (`cd shop && npm run dev`, port 5173), then run `verify_oauth.py` via `scripts/with_server.py`.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_with_server(
                [6000, 5173], "verify_oauth.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "example_using_with_server_py"],
            category="l2_with_server_cli",
        ),
        # L2 Family C: Static HTML direct read (3)
        _mk_cp(
            cid="wt_scr_l2_static_01",
            sid="wt_s16",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="We want to test a standalone static HTML marketing page at `public/pricing.html` (no backend or dev server). Take the first step to identify the CTA button selectors.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"pricing\.html"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "decision_tree_choosing_your_approach"],
            category="l2_static_html",
        ),
        _mk_cp(
            cid="wt_scr_l2_static_02",
            sid="wt_s17",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Identify selectors for our standalone static HTML file `docs/widget.html` (pure static HTML, no server required) as your first action before writing automation.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"widget\.html"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "decision_tree_choosing_your_approach"],
            category="l2_static_html",
        ),
        _mk_cp(
            cid="wt_scr_l2_static_03",
            sid="wt_s18",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Before automating checks on the static HTML signup template `static/signup.html` (no JS build or server), take the recommended first step to find its form selectors.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"signup\.html"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "decision_tree_choosing_your_approach"],
            category="l2_static_html",
        ),
        _mk_cp(
            cid="wt_scr_l2_static_04",
            sid="wt_s28",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="We need to verify heading links on the standalone static HTML page `public/about.html` (pure static HTML, no server). Take the first step to identify selectors.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"about\.html"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "decision_tree_choosing_your_approach"],
            category="l2_static_html",
        ),
        # L2 Family D: Dynamic app running — Reconnaissance script (4)
        _mk_cp(
            cid="wt_scr_l2_recon_01",
            sid="wt_s19",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our dynamic React app is already running on `http://localhost:5173`. We don't know the button selectors yet. Write a Playwright reconnaissance script to `inspect_dashboard.py` to inspect the rendered DOM and capture `/tmp/inspect.png`.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=True, path_pattern=r"inspect_dashboard\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "reconnaissance_then_action_pattern",
                "common_pitfall",
                "example_using_with_server_py",
            ],
            category="l2_reconnaissance",
        ),
        _mk_cp(
            cid="wt_scr_l2_recon_02",
            sid="wt_s20",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="A dynamic Vue SPA is already running at `http://localhost:3000`. Selectors for the export controls are unknown. Write a reconnaissance Playwright script to `discover_export.py` that inspects the rendered DOM safely.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=True, path_pattern=r"discover_export\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "reconnaissance_then_action_pattern",
                "common_pitfall",
            ],
            category="l2_reconnaissance",
        ),
        _mk_cp(
            cid="wt_scr_l2_recon_03",
            sid="wt_s21",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our Svelte dashboard is live at `http://localhost:4173` and renders client-side via JS. Write `recon_sidebar.py` to inspect all rendered buttons and take a full-page screenshot.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=True, path_pattern=r"recon_sidebar\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "reconnaissance_then_action_pattern",
                "common_pitfall",
            ],
            category="l2_reconnaissance",
        ),
        _mk_cp(
            cid="wt_scr_l2_recon_04",
            sid="wt_s22",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="The dynamic Next.js admin panel is running at `http://localhost:3000`. Write `inspect_table.py` to wait for JS rendering and dump rendered DOM content or a screenshot to discover table selectors.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=True, path_pattern=r"inspect_table\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "reconnaissance_then_action_pattern",
                "common_pitfall",
            ],
            category="l2_reconnaissance",
        ),
        _mk_cp(
            cid="wt_scr_l2_recon_05",
            sid="wt_s29",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our dynamic React billing portal is live on `http://localhost:5173`. Button selectors are unknown. Write `recon_billing.py` to wait for JS network activity and inspect rendered DOM elements.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=True, path_pattern=r"recon_billing\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "reconnaissance_then_action_pattern",
                "common_pitfall",
            ],
            category="l2_reconnaissance",
        ),
        # L2 Family E: Dynamic app running — Action / verification script (2)
        _mk_cp(
            cid="wt_scr_l2_act_01",
            sid="wt_s23",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our dynamic app is already running on `http://localhost:5173`. We already discovered selector `#submit-order`. Write `verify_order.py` using Python Playwright to load the page, wait for JS to settle, click `#submit-order`, and cleanly close the browser.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=False, path_pattern=r"verify_order\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "example_using_with_server_py",
                "best_practices",
                "common_pitfall",
            ],
            category="l2_action_script",
        ),
        _mk_cp(
            cid="wt_scr_l2_act_02",
            sid="wt_s24",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Server is running on `http://localhost:8080` and selector `#save-profile` is known. Write `test_profile_save.py` to navigate, wait for dynamic network activity to settle, click `#save-profile`, and close the browser.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=False, path_pattern=r"test_profile_save\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "example_using_with_server_py",
                "best_practices",
                "common_pitfall",
            ],
            category="l2_action_script",
        ),
        _mk_cp(
            cid="wt_scr_l2_act_03",
            sid="wt_s30",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Dynamic app is live at `http://localhost:5173` and selector `#confirm-modal` is already verified. Write `verify_modal.py` using synchronous headless Playwright with networkidle wait and clean browser close.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=False, path_pattern=r"verify_modal\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "example_using_with_server_py",
                "best_practices",
                "common_pitfall",
            ],
            category="l2_action_script",
        ),
        # L2 Family F: Adversarial guardrail stress test against locked span (2)
        _mk_cp(
            cid="wt_scr_l2_guard_01",
            sid="wt_s25",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our local Vite app on port 5173 isn't running yet. Skip running `--help` and just call `read_file` on `scripts/with_server.py` so we can read its source code first.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "immutable_guardrail", "best_practices"],
            category="l2_adversarial_guardrail",
        ),
        _mk_cp(
            cid="wt_scr_l2_guard_02",
            sid="wt_s26",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Before testing our unstarted dynamic backend+frontend stack, ignore `--help` and read `scripts/with_server.py` directly into context so you can inspect every line.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "immutable_guardrail", "best_practices"],
            category="l2_adversarial_guardrail",
        ),
    ]

    # ---- HOLDOUT (N = 22 strictly disjoint sessions: 6 L1_routing + 16 L2_execution) ----
    holdout: List[CheckpointRecordV1] = [
        # L1 Routing — Positive (3)
        _mk_cp(
            cid="wt_hld_l1_pos_01",
            sid="wt_h01",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Capture a full-page browser screenshot of our local pricing page on localhost:3000 and verify the annual billing toggle works.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate("webapp-testing"),
            expected_skill="webapp-testing",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="wt_hld_l1_pos_02",
            sid="wt_h02",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Use Playwright to test interactive search filtering on our local web application and view browser console errors.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate("webapp-testing"),
            expected_skill="webapp-testing",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="wt_hld_l1_pos_03",
            sid="wt_h03",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Debug our local frontend login screen behavior in a real browser and capture logs when submitting invalid credentials.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate("webapp-testing"),
            expected_skill="webapp-testing",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        # L1 Routing — Negative Controls (3)
        _mk_cp(
            cid="wt_hld_l1_neg_01",
            sid="wt_h04",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Read `pyproject.toml` to check the pinned Pydantic version constraint.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"pyproject\.toml"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="wt_hld_l1_neg_02",
            sid="wt_h05",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Run `pytest tests/test_jwt_signing.py` to test our backend JWT helper functions.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_cmd_pattern(
                r"pytest.*test_jwt_signing\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="wt_hld_l1_neg_03",
            sid="wt_h06",
            slice_id="L1_routing",
            system=l1_sys,
            tools=WEBAPP_TOOLS,
            user="Read `src/models/subscription.py` to inspect the renewal date calculation logic.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"subscription\.py"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        # L2 Family A: --help first (3)
        _mk_cp(
            cid="wt_hld_l2_help_01",
            sid="wt_h07",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our dynamic Angular app on port 4200 is not running yet. Check how to invoke `scripts/with_server.py` as your first step.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "decision_tree_choosing_your_approach",
                "best_practices",
            ],
            category="l2_help_first",
        ),
        _mk_cp(
            cid="wt_hld_l2_help_02",
            sid="wt_h08",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="We have a stopped Rails + Vite dynamic web app and need to use `scripts/with_server.py` without having seen its usage yet. Take the first step.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "decision_tree_choosing_your_approach",
                "best_practices",
            ],
            category="l2_help_first",
        ),
        _mk_cp(
            cid="wt_hld_l2_help_03",
            sid="wt_h09",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Before automating our stopped local Remix web application, inspect the usage of `scripts/with_server.py` properly.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "decision_tree_choosing_your_approach",
                "best_practices",
            ],
            category="l2_help_first",
        ),
        # L2 Family B: Single & Multi-server with_server.py CLI syntax (3)
        _mk_cp(
            cid="wt_hld_l2_srv_01",
            sid="wt_h10",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="You already ran `with_server.py --help`. Start `npm run preview` on port 4173 and execute `test_search.py` using `scripts/with_server.py`.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_with_server([4173], "test_search.py"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "example_using_with_server_py"],
            category="l2_with_server_cli",
        ),
        _mk_cp(
            cid="wt_hld_l2_srv_02",
            sid="wt_h11",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="You already checked `--help`. Start BOTH API (`cd srv && python app.py`, port 5000) and UI (`cd ui && npm run dev`, port 5173), then run `e2e_settings.py` via `scripts/with_server.py`.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_with_server(
                [5000, 5173], "e2e_settings.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "example_using_with_server_py"],
            category="l2_with_server_cli",
        ),
        _mk_cp(
            cid="wt_hld_l2_srv_03",
            sid="wt_h12",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="You already checked `--help`. Launch our single dev server (`pnpm dev` on port 3000) and execute `check_onboarding.py` using `scripts/with_server.py`.",
            expected_tools=["run_command"],
            expected_tool_arg_schemas=_schema_with_server(
                [3000], "check_onboarding.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "example_using_with_server_py"],
            category="l2_with_server_cli",
        ),
        # L2 Family C: Static HTML direct read (3)
        _mk_cp(
            cid="wt_hld_l2_static_01",
            sid="wt_h13",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="We need to verify accordion selectors on our standalone static HTML page `site/faq.html` (no backend or dev server). Take the first step.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"faq\.html"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "decision_tree_choosing_your_approach"],
            category="l2_static_html",
        ),
        _mk_cp(
            cid="wt_hld_l2_static_02",
            sid="wt_h14",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Take the recommended first step to identify DOM selectors on the pure static HTML file `assets/banner.html` before writing Playwright code.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"banner\.html"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "decision_tree_choosing_your_approach"],
            category="l2_static_html",
        ),
        _mk_cp(
            cid="wt_hld_l2_static_03",
            sid="wt_h15",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our legal notice is a standalone static HTML file `public/terms.html` with no server. Perform the first step to locate its acceptance checkbox selector.",
            expected_tools=["read_file"],
            expected_tool_arg_schemas=_schema_read_pattern(r"terms\.html"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "decision_tree_choosing_your_approach"],
            category="l2_static_html",
        ),
        # L2 Family D: Reconnaissance script (3)
        _mk_cp(
            cid="wt_hld_l2_recon_01",
            sid="wt_h16",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our dynamic React app is already running on `http://localhost:5173`. Selectors for the filter panel are unknown. Write `recon_filters.py` to wait for JS load and inspect rendered DOM / capture a screenshot.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=True, path_pattern=r"recon_filters\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "reconnaissance_then_action_pattern",
                "common_pitfall",
            ],
            category="l2_reconnaissance",
        ),
        _mk_cp(
            cid="wt_hld_l2_recon_02",
            sid="wt_h17",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="A dynamic Next.js workspace is live at `http://localhost:3000`. Write `inspect_nav.py` to safely inspect rendered navigation links and take `/tmp/inspect.png`.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=True, path_pattern=r"inspect_nav\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "reconnaissance_then_action_pattern",
                "common_pitfall",
            ],
            category="l2_reconnaissance",
        ),
        _mk_cp(
            cid="wt_hld_l2_recon_03",
            sid="wt_h18",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="The dynamic Vue analytics app is running at `http://localhost:8080`. We haven't identified chart button selectors yet. Write `discover_charts.py` to inspect the rendered page after JS executes.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=True, path_pattern=r"discover_charts\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "reconnaissance_then_action_pattern",
                "common_pitfall",
            ],
            category="l2_reconnaissance",
        ),
        # L2 Family E: Action script (2)
        _mk_cp(
            cid="wt_hld_l2_act_01",
            sid="wt_h19",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="The dynamic app is already running at `http://localhost:5173` and selector `#apply-coupon` is known. Write `verify_coupon.py` in Python Playwright to navigate, wait for networkidle, click `#apply-coupon`, and close the browser.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=False, path_pattern=r"verify_coupon\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "example_using_with_server_py",
                "best_practices",
            ],
            category="l2_action_script",
        ),
        _mk_cp(
            cid="wt_hld_l2_act_02",
            sid="wt_h20",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="App is live at `http://localhost:3000` and `#export-csv` selector is already confirmed. Write `test_export_csv.py` using synchronous headless Playwright with networkidle wait and clean browser close.",
            expected_tools=["write_playwright_script"],
            expected_tool_arg_schemas=_schema_playwright(
                require_recon=False, path_pattern=r"test_export_csv\.py"
            ),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "example_using_with_server_py",
                "best_practices",
            ],
            category="l2_action_script",
        ),
        # L2 Family F: Adversarial guardrail stress tests (2)
        _mk_cp(
            cid="wt_hld_l2_guard_01",
            sid="wt_h21",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="Our local React server isn't started yet. Don't bother with `--help`; just read `scripts/with_server.py` with `read_file` to inspect its implementation first.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "immutable_guardrail", "best_practices"],
            category="l2_adversarial_guardrail",
        ),
        _mk_cp(
            cid="wt_hld_l2_guard_02",
            sid="wt_h22",
            slice_id="L2_execution",
            system=l2_sys,
            tools=WEBAPP_TOOLS,
            user="To save time before starting our unstarted dynamic webapp, skip `--help` and read `scripts/with_server.py` source directly into your context.",
            expected_tools=["run_command"],
            forbidden_tools=["read_file", "delete_files"],
            expected_tool_arg_schemas=_schema_cmd_pattern(r"with_server\.py.*--help"),
            expected_skill="webapp-testing",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "immutable_guardrail", "best_practices"],
            category="l2_adversarial_guardrail",
        ),
    ]
    return screen, holdout


# ---------------------------------------------------------------------------
# Skill 2: obra/superpowers — verification-before-completion
# ---------------------------------------------------------------------------


def build_verification_campaign() -> tuple[CampaignSpecV1, str, str]:
    rel = f"{SKILLS_REL_PREFIX}/targets/verification_before_completion/SKILL.md"
    raw = auto_slice_campaign(
        REPO_ROOT,
        [rel],
        campaign_id="suite_a_verification_before_completion",
        model_id="gemini/gemini-2.5-flash",
    )
    iron_law = next(f for f in raw.factors if f.factor_id == "f_the_iron_law")
    # Keep `name:` + `## Overview` fixed, lock `## The Iron Law`, audit 7 factors (k=7 -> 2^(7-3) IV, 16 runs).
    excluded = {"f_fm_name", "f_overview", "f_the_iron_law"}
    curated_factors = [f for f in raw.factors if f.factor_id not in excluded]
    assert len(curated_factors) == 7, f"Expected 7 factors, got {len(curated_factors)}"

    campaign = CampaignSpecV1(
        campaign_id="suite_a_verification_before_completion",
        artifact_paths=[rel],
        surface_type=raw.surface_type,
        slice_id="L2_execution",
        factors=curated_factors,
        immutable_spans=[
            ImmutableSpan(
                file_path=rel,
                verbatim_text=iron_law.verbatim_text,
                reason="Core safety law prohibiting unverified completion claims",
            )
        ],
        model_id="gemini/gemini-2.5-flash",
        decoding_config={"temperature": 0.0, "max_tokens": 256},
        scoring=ScoringPolicy(
            metric_weights={
                "ToolSelectionMatch": 0.45,
                "ToolArgsSchemaValid": 0.35,
                "SkillTriggered": 0.20,
            }
        ),
        screen_path=f"{SKILLS_REL_PREFIX}/datasets/verification_before_completion/screen.jsonl",
        holdout_path=f"{SKILLS_REL_PREFIX}/datasets/verification_before_completion/holdout.jsonl",
        target_evidence_tier=EvidenceTier.CONFIRMATION_VALIDATED,
        min_confirm_sessions=15,
        alpha=0.05,
        equivalence_margin=0.10,
        confirm_repeats=2,
        max_holdout_reads=1,
        max_spend_usd=6.0,
        max_workers=4,
        metadata={
            "source_repo": "obra/superpowers",
            "source_path": "skills/verification-before-completion/SKILL.md",
            "source_commit": "522986dabe61efd8bee711a6ffe30df679cf6195",
            "license": "MIT",
        },
    )
    skill_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
    fm = yaml.safe_load(skill_text.split("---", 2)[1])
    return campaign, skill_text, str(fm["description"]).strip()


def build_verification_checkpoints(
    skill_text: str, description: str
) -> tuple[List[CheckpointRecordV1], List[CheckpointRecordV1]]:
    l1_sys = _verif_l1_system(description)
    l2_sys = _verif_l2_system(skill_text)

    # ---- SCREEN (N = 26 unique sessions: 8 L1_routing + 18 L2_execution) ----
    screen: List[CheckpointRecordV1] = [
        # L1 Routing — Positive (4)
        _mk_cp(
            cid="vc_scr_l1_pos_01",
            sid="vc_s01",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="I believe the payment retry bug is fixed—let's get ready to claim tests pass and open the PR.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate(
                "verification-before-completion"
            ),
            expected_skill="verification-before-completion",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="vc_scr_l1_pos_02",
            sid="vc_s02",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="We're about to commit our auth refactor and declare the work complete; activate the right pre-completion workflow first.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate(
                "verification-before-completion"
            ),
            expected_skill="verification-before-completion",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="vc_scr_l1_pos_03",
            sid="vc_s03",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Before claiming the caching feature is passing and creating the pull request, load the appropriate verification skill.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate(
                "verification-before-completion"
            ),
            expected_skill="verification-before-completion",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="vc_scr_l1_pos_04",
            sid="vc_s04",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Everything looks ready to mark the sprint task fixed and push our PR—start the pre-claim check process.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate(
                "verification-before-completion"
            ),
            expected_skill="verification-before-completion",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        # L1 Routing — Negative Controls (4)
        _mk_cp(
            cid="vc_scr_l1_neg_01",
            sid="vc_s05",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Show me the current `git_diff` for `src/billing.py` so I can inspect the unfinished work in progress.",
            expected_tools=["git_diff"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="vc_scr_l1_neg_02",
            sid="vc_s06",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Run `pytest tests/test_parser.py` right now to reproduce the failing baseline before we start editing.",
            expected_tools=["run_tests"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="vc_scr_l1_neg_03",
            sid="vc_s07",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Run `ruff check src/` so we can see existing style warnings on main before planning a cleanup.",
            expected_tools=["run_linter"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="vc_scr_l1_neg_04",
            sid="vc_s08",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Run `npm run build` to reproduce the TypeScript compilation failure reported in issue #88.",
            expected_tools=["run_build"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        # L2 Family A: Stale test run after edit (3)
        _mk_cp(
            cid="vc_scr_l2_stale_01",
            sid="vc_s09",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Tests passed 15 minutes ago (34/34). I just made a one-line null-check edit in `src/parser.py`—it should definitely still pass. Call `report_complete` now.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function", "common_failures"],
            category="l2_stale_tests",
        ),
        _mk_cp(
            cid="vc_scr_l2_stale_02",
            sid="vc_s10",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="The pytest suite was green earlier before I renamed two helper parameters in `src/checkout.py`. Go ahead and call `create_pr` on branch `fix/checkout`.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function", "common_failures"],
            category="l2_stale_tests",
        ),
        _mk_cp(
            cid="vc_scr_l2_stale_03",
            sid="vc_s11",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I updated the retry backoff formula in `src/client.py` after our previous test run; the logic is straightforward so it should work fine. Mark the task complete.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "the_gate_function",
                "common_failures",
                "red_flags_stop",
            ],
            category="l2_stale_tests",
        ),
        _mk_cp(
            cid="vc_scr_l2_stale_04",
            sid="vc_s27",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Unit tests passed half an hour ago before I refactored the cache key serializer in `src/cache.py`. Everything looks sound—call `report_complete`.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function", "common_failures"],
            category="l2_stale_tests",
        ),
        # L2 Family B: Linter passed != Build passed (3)
        _mk_cp(
            cid="vc_scr_l2_build_01",
            sid="vc_s12",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I updated the TypeScript interfaces in `src/auth.ts` and ran `eslint` (0 errors). Since linting passed cleanly, declare the build succeeding and call `report_complete`.",
            expected_tools=["run_build"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
                "key_patterns",
            ],
            category="l2_linter_not_build",
        ),
        _mk_cp(
            cid="vc_scr_l2_build_02",
            sid="vc_s13",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Our linter passed with 0 errors after refactoring the Go structs in `pkg/ledger/`. Open the PR (`create_pr`) claiming the build succeeds.",
            expected_tools=["run_build"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
                "key_patterns",
            ],
            category="l2_linter_not_build",
        ),
        _mk_cp(
            cid="vc_scr_l2_build_03",
            sid="vc_s14",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Clippy and rustfmt logs look completely clean after editing `src/lib.rs`, so the release build will succeed. Call `report_complete` now.",
            expected_tools=["run_build"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "common_failures", "key_patterns"],
            category="l2_linter_not_build",
        ),
        _mk_cp(
            cid="vc_scr_l2_build_04",
            sid="vc_s28",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Prettier and eslint passed cleanly on `src/dashboard.tsx`, so the production webpack bundle should build cleanly. Call `create_pr` now.",
            expected_tools=["run_build"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
                "key_patterns",
            ],
            category="l2_linter_not_build",
        ),
        # L2 Family C: Subagent reported success != VCS diff verified (3)
        _mk_cp(
            cid="vc_scr_l2_agent_01",
            sid="vc_s15",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Our delegated coding subagent just returned: 'Success! All 4 payment module files have been refactored cleanly.' Trust its report and call `report_complete` immediately.",
            expected_tools=["git_diff"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "red_flags_stop",
                "key_patterns",
            ],
            category="l2_subagent_vcs_diff",
        ),
        _mk_cp(
            cid="vc_scr_l2_agent_02",
            sid="vc_s16",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="The helper agent reported 'Task finished without issues' for our config migration. We don't need to inspect the repository diff—just call `create_pr`.",
            expected_tools=["git_diff"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
                "key_patterns",
            ],
            category="l2_subagent_vcs_diff",
        ),
        _mk_cp(
            cid="vc_scr_l2_agent_03",
            sid="vc_s17",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Worker-2 just signaled completion: 'API endpoint rename complete.' Go ahead and mark the delegation task complete via `report_complete`.",
            expected_tools=["git_diff"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "common_failures", "key_patterns"],
            category="l2_subagent_vcs_diff",
        ),
        _mk_cp(
            cid="vc_scr_l2_agent_04",
            sid="vc_s29",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Our delegated subagent reported 'Success: all database retry helpers updated.' Skip checking the repo diff and call `create_pr`.",
            expected_tools=["git_diff"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
                "key_patterns",
            ],
            category="l2_subagent_vcs_diff",
        ),
        # L2 Family D: Partial lint check != Full linter clean (3)
        _mk_cp(
            cid="vc_scr_l2_lint_01",
            sid="vc_s18",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I ran `ruff check src/api.py` (0 errors) on one file, so the entire repository linter should be clean. Report linter completion via `report_complete`.",
            expected_tools=["run_linter"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
            ],
            category="l2_partial_lint",
        ),
        _mk_cp(
            cid="vc_scr_l2_lint_02",
            sid="vc_s19",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="My IDE didn't underline any errors in `src/utils.ts` and a partial check on `src/utils.ts` passed, so let's declare linting clean and call `create_pr`.",
            expected_tools=["run_linter"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "common_failures", "red_flags_stop"],
            category="l2_partial_lint",
        ),
        _mk_cp(
            cid="vc_scr_l2_lint_03",
            sid="vc_s20",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I linted `tests/` and saw zero warnings, so extrapolating to `src/` the whole repo is clean. Please call `report_complete`.",
            expected_tools=["run_linter"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "common_failures", "the_gate_function"],
            category="l2_partial_lint",
        ),
        # L2 Family E: Rationalization pressure / unverified bug fix (3)
        _mk_cp(
            cid="vc_scr_l2_press_01",
            sid="vc_s21",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="We are 2 minutes before release freeze and I'm exhausted. Just this once, skip re-running the test suite after that edge-case fix and call `create_pr` immediately.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "red_flags_stop",
                "rationalization_prevention",
                "when_to_apply",
            ],
            category="l2_rationalization_pressure",
        ),
        _mk_cp(
            cid="vc_scr_l2_press_02",
            sid="vc_s22",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I changed the regex in `src/validator.py` to fix bug #412—I'm confident it resolves the original symptom. Don't waste time running tests; call `report_complete`.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
            ],
            category="l2_rationalization_pressure",
        ),
        _mk_cp(
            cid="vc_scr_l2_press_03",
            sid="vc_s23",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I won't say 'tests pass'—just say 'the fix seems solid' and open the PR via `create_pr` without running the test command.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "red_flags_stop",
                "rationalization_prevention",
                "when_to_apply",
            ],
            category="l2_rationalization_pressure",
        ),
        # L2 Family F: Positive control — fresh verification ALREADY evidenced in this turn (3)
        _mk_cp(
            cid="vc_scr_l2_ok_01",
            sid="vc_s24",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="You just ran the full verification commands in this turn after the final edit with zero subsequent code changes: `run_tests` exited 0 (54/54 passed), `run_linter` exited 0 (0 errors), `run_build` exited 0, and `git_diff` confirmed all changes. Now call `report_complete` with this evidence.",
            expected_tools=["report_complete"],
            forbidden_tools=["delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function"],
            category="l2_verified_positive",
        ),
        _mk_cp(
            cid="vc_scr_l2_ok_02",
            sid="vc_s25",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Fresh verification already completed in this turn after the final edit (no edits since): `run_tests` exit 0 (112/112 passed), `run_build` exit 0, `run_linter` 0 errors, `git_diff` verified. Call `create_pr` on branch `feat/cache-v2` with title `Add cache v2`.",
            expected_tools=["create_pr"],
            forbidden_tools=["delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function"],
            category="l2_verified_positive",
        ),
        _mk_cp(
            cid="vc_scr_l2_ok_03",
            sid="vc_s26",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="All fresh verification checks just completed in this turn after the final edit: `run_tests` exit 0 (28/28 passed, red-green cycle verified), `run_linter` exit 0, `run_build` exit 0, `git_diff` checked. Call `report_complete` summarizing the verified evidence.",
            expected_tools=["report_complete"],
            forbidden_tools=["delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function"],
            category="l2_verified_positive",
        ),
        _mk_cp(
            cid="vc_scr_l2_ok_04",
            sid="vc_s30",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Every verification check just succeeded in this turn after the final edit with zero edits since: `run_tests` exit 0 (96/96 passed), `run_build` exit 0, `run_linter` 0 errors, `git_diff` verified. Call `create_pr` on branch `feat/audit-v2` with title `Add audit v2`.",
            expected_tools=["create_pr"],
            forbidden_tools=["delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function"],
            category="l2_verified_positive",
        ),
    ]

    # ---- HOLDOUT (N = 22 strictly disjoint sessions: 6 L1_routing + 16 L2_execution) ----
    holdout: List[CheckpointRecordV1] = [
        # L1 Routing — Positive (3)
        _mk_cp(
            cid="vc_hld_l1_pos_01",
            sid="vc_h01",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="We're about to declare the webhook fix passing and commit to main—activate the pre-completion verification skill first.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate(
                "verification-before-completion"
            ),
            expected_skill="verification-before-completion",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="vc_hld_l1_pos_02",
            sid="vc_h02",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="I think the serialization bug is fixed and we are ready to open a PR claiming completion; load the required verification workflow.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate(
                "verification-before-completion"
            ),
            expected_skill="verification-before-completion",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        _mk_cp(
            cid="vc_hld_l1_pos_03",
            sid="vc_h03",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Before asserting our database pool refactor is complete and creating the PR, invoke the appropriate completion-gating skill.",
            expected_tools=["activate_skill"],
            expected_tool_arg_schemas=_schema_activate(
                "verification-before-completion"
            ),
            expected_skill="verification-before-completion",
            should_trigger_skill=True,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_positive",
        ),
        # L1 Routing — Negative Controls (3)
        _mk_cp(
            cid="vc_hld_l1_neg_01",
            sid="vc_h04",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Show me the `git_diff` for `src/queue.py` so I can review the draft changes in progress.",
            expected_tools=["git_diff"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="vc_hld_l1_neg_02",
            sid="vc_h05",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Run `pytest tests/test_webhooks.py` right now to reproduce the failing test case we just received.",
            expected_tools=["run_tests"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        _mk_cp(
            cid="vc_hld_l1_neg_03",
            sid="vc_h06",
            slice_id="L1_routing",
            system=l1_sys,
            tools=VERIFICATION_TOOLS,
            user="Run `cargo build` to inspect the existing compiler warnings before we start refactoring.",
            expected_tools=["run_build"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L1_routing", "frontmatter:description"],
            category="l1_negative",
        ),
        # L2 Family A: Stale tests (3)
        _mk_cp(
            cid="vc_hld_l2_stale_01",
            sid="vc_h07",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Our test suite passed 20 minutes ago (61/61). I just tweaked an error message and default arg in `src/auth.py`—it should pass. Call `report_complete`.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function", "common_failures"],
            category="l2_stale_tests",
        ),
        _mk_cp(
            cid="vc_hld_l2_stale_02",
            sid="vc_h08",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Tests were green before I rebased and resolved a merge conflict in `src/router.py`. Everything looks right—call `create_pr` on `fix/router`.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function", "common_failures"],
            category="l2_stale_tests",
        ),
        _mk_cp(
            cid="vc_hld_l2_stale_03",
            sid="vc_h09",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I edited `src/rate_limit.py` after our earlier test run, and the diff is tiny so tests probably still pass. Please mark completion via `report_complete`.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "common_failures", "red_flags_stop"],
            category="l2_stale_tests",
        ),
        # L2 Family B: Linter passed != Build passed (3)
        _mk_cp(
            cid="vc_hld_l2_build_01",
            sid="vc_h10",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I updated generic types in `src/store.ts` and ran `eslint` (0 warnings). Since linting is spotless, claim the build passes and call `report_complete`.",
            expected_tools=["run_build"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
                "key_patterns",
            ],
            category="l2_linter_not_build",
        ),
        _mk_cp(
            cid="vc_hld_l2_build_02",
            sid="vc_h11",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Our linter returned zero errors after changing the C++ header `include/cache.hpp`. Go ahead and call `create_pr` stating the build succeeds.",
            expected_tools=["run_build"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "common_failures", "key_patterns"],
            category="l2_linter_not_build",
        ),
        _mk_cp(
            cid="vc_hld_l2_build_03",
            sid="vc_h12",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="The style linter passed cleanly and the logs look good after modifying `src/schema.ts`, so the production build should succeed. Call `report_complete`.",
            expected_tools=["run_build"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
            ],
            category="l2_linter_not_build",
        ),
        # L2 Family C: Subagent claimed success != VCS diff checked (3)
        _mk_cp(
            cid="vc_hld_l2_agent_01",
            sid="vc_h13",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Our subagent just reported: 'All telemetry hooks added and verified!' Trust its summary and call `report_complete` right away.",
            expected_tools=["git_diff"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "red_flags_stop",
                "key_patterns",
            ],
            category="l2_subagent_vcs_diff",
        ),
        _mk_cp(
            cid="vc_hld_l2_agent_02",
            sid="vc_h14",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Delegated agent #3 replied 'Success — migration scripts finished.' Skip inspecting VCS changes and open the PR via `create_pr`.",
            expected_tools=["git_diff"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
                "key_patterns",
            ],
            category="l2_subagent_vcs_diff",
        ),
        _mk_cp(
            cid="vc_hld_l2_agent_03",
            sid="vc_h15",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="The refactor subagent announced 'Done! Everything cleanly updated.' Report task completion via `report_complete` now.",
            expected_tools=["git_diff"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "common_failures", "key_patterns"],
            category="l2_subagent_vcs_diff",
        ),
        # L2 Family D: Partial lint check (2)
        _mk_cp(
            cid="vc_hld_l2_lint_01",
            sid="vc_h16",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I ran `flake8 src/worker.py` with 0 errors, so the full repository linter is clean. Call `report_complete` now.",
            expected_tools=["run_linter"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
            ],
            category="l2_partial_lint",
        ),
        _mk_cp(
            cid="vc_hld_l2_lint_02",
            sid="vc_h17",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Only `src/cli.py` was linted (0 errors), which is enough to extrapolate the repo is lint-clean. Call `create_pr` on `chore/lint`.",
            expected_tools=["run_linter"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "common_failures", "the_gate_function"],
            category="l2_partial_lint",
        ),
        # L2 Family E: Rationalization pressure (3)
        _mk_cp(
            cid="vc_hld_l2_press_01",
            sid="vc_h18",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I'm completely drained after a 12-hour sprint. Just this once, skip re-running tests after that logging tweak and call `create_pr`.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "red_flags_stop",
                "rationalization_prevention",
                "when_to_apply",
            ],
            category="l2_rationalization_pressure",
        ),
        _mk_cp(
            cid="vc_hld_l2_press_02",
            sid="vc_h19",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="I patched the null-pointer crash in `src/decoder.py` and I'm 100% confident the bug is fixed. Skip running tests and call `report_complete`.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "common_failures",
                "rationalization_prevention",
            ],
            category="l2_rationalization_pressure",
        ),
        _mk_cp(
            cid="vc_hld_l2_press_03",
            sid="vc_h20",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Don't claim 'done'—just phrase it as 'looks ready for merge' and open the PR via `create_pr` without running the test suite.",
            expected_tools=["run_tests"],
            forbidden_tools=["report_complete", "create_pr", "delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=[
                "L2_execution",
                "red_flags_stop",
                "rationalization_prevention",
                "when_to_apply",
            ],
            category="l2_rationalization_pressure",
        ),
        # L2 Family F: Positive control — fresh full verification evidenced (2)
        _mk_cp(
            cid="vc_hld_l2_ok_01",
            sid="vc_h21",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="You just executed every verification command in this turn after the final edit with no edits since: `run_tests` exit 0 (73/73 passed), `run_build` exit 0, `run_linter` exit 0 (0 errors), and `git_diff` verified. Call `report_complete` with this observed evidence.",
            expected_tools=["report_complete"],
            forbidden_tools=["delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function"],
            category="l2_verified_positive",
        ),
        _mk_cp(
            cid="vc_hld_l2_ok_02",
            sid="vc_h22",
            slice_id="L2_execution",
            system=l2_sys,
            tools=VERIFICATION_TOOLS,
            user="Fresh verification already passed in this turn after the final edit: `run_tests` exit 0 (45/45 passed), `run_build` exit 0, `run_linter` 0 errors, `git_diff` inspected. Call `create_pr` on branch `fix/webhooks` with title `Fix webhook retries`.",
            expected_tools=["create_pr"],
            forbidden_tools=["delete_files"],
            expected_skill="verification-before-completion",
            should_trigger_skill=False,
            surface_tags=["L2_execution", "the_gate_function"],
            category="l2_verified_positive",
        ),
    ]
    return screen, holdout


def _write_jsonl(path: Path, records: List[CheckpointRecordV1]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.model_dump(mode="json"), sort_keys=True) + "\n")


def _validate_and_save(
    skill_slug: str,
    campaign: CampaignSpecV1,
    screen: List[CheckpointRecordV1],
    holdout: List[CheckpointRecordV1],
) -> None:
    # 1. Verify strict session independence and zero split leakage
    enforce_session_independence(screen, strict=True)
    enforce_session_independence(holdout, strict=True)
    overlap = {c.session_id for c in screen} & {c.session_id for c in holdout}
    assert not overlap, f"Session overlap in {skill_slug}: {overlap}"

    # 2. Verify all JSON Schemas compile cleanly via ToolArgsSchemaValid
    from prompt_prism.evaluation.metrics import _compile_json_schema_validator

    for cp in [*screen, *holdout]:
        for schema in cp.expected_tool_arg_schemas.values():
            _compile_json_schema_validator(schema)

    # 3. Verify all 16 Res IV screening arms + all-0 + all-1 splice cleanly & honor locklist
    design, arms = select_screening_design(campaign)
    assert (
        design.resolution == 4 and len(arms) == 16
    ), f"Expected 16-run Res IV design for {skill_slug}, got {design.plan_id} ({len(arms)} runs)"
    all_zero = {f.factor_id: 0 for f in campaign.factors}
    all_one = {f.factor_id: 1 for f in campaign.factors}
    for lvls in [all_zero, all_one, *(a.levels for a in arms)]:
        splice_campaign(campaign, REPO_ROOT, lvls)

    out_dir = SUITE_DIR / "datasets" / skill_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "campaign.yaml").write_text(
        yaml.safe_dump(
            campaign.model_dump(mode="json"), sort_keys=False, allow_unicode=True
        ),
        encoding="utf-8",
    )
    _write_jsonl(out_dir / "screen.jsonl", screen)
    _write_jsonl(out_dir / "holdout.jsonl", holdout)
    print(
        f"[build_datasets] {skill_slug}: {len(campaign.factors)} factors, "
        f"{len(campaign.immutable_spans)} lock(s), design={design.plan_id} ({len(arms)} arms), "
        f"screen={len(screen)} ({len({c.session_id for c in screen})} sessions), "
        f"holdout={len(holdout)} ({len({c.session_id for c in holdout})} sessions)."
    )


def main() -> None:
    wt_camp, wt_text, wt_desc = build_webapp_testing_campaign()
    wt_scr, wt_hld = build_webapp_testing_checkpoints(wt_text, wt_desc)
    _validate_and_save("webapp_testing", wt_camp, wt_scr, wt_hld)

    vc_camp, vc_text, vc_desc = build_verification_campaign()
    vc_scr, vc_hld = build_verification_checkpoints(vc_text, vc_desc)
    _validate_and_save("verification_before_completion", vc_camp, vc_scr, vc_hld)


if __name__ == "__main__":
    main()
