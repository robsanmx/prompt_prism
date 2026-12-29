"""Unit tests for declarative harness tool-error mapping in ``prompt_prism.agent.rubric_rules``."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.models import CheckpointRecordV1
from prompt_prism.agent.rubric_rules import (
    RubricRuleSet,
    RubricRuleSpec,
    apply_rubric_rules,
    load_rubric_rules,
)


def _make_checkpoint(
    checkpoint_id: str = "cp_1",
    *,
    session_id: str = "sess_1",
    slice_id: str = "default",
    prompt: str = "Run diagnostics on the repository.",
    expected_tools: list[str] | None = None,
    allowed_tools: list[str] | None = None,
    forbidden_tools: list[str] | None = None,
    surface_tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> CheckpointRecordV1:
    return CheckpointRecordV1(
        checkpoint_id=checkpoint_id,
        session_id=session_id,
        slice_id=slice_id,
        messages=[{"role": "user", "content": prompt}],
        expected_tools=list(expected_tools or []),
        allowed_tools=list(allowed_tools or []),
        forbidden_tools=list(forbidden_tools or []),
        surface_tags=list(surface_tags or []),
        metadata=copy.deepcopy(metadata or {}),
    )


def test_top_level_yaml_hooks_enrich_empty_rules_without_mutating_inputs(
    tmp_path: Path,
) -> None:
    rules_file = tmp_path / "eval_rules.yaml"
    rules_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0.0",
                "tool_error_patterns": [
                    r"Execution failed\.",
                    r"  \*\*Exit Code:\*\*\s*[1-9]\d*  ",
                    r"Execution failed\.",
                ],
                "ignored_tool_names": ["  read_file ", "grep", "read_file"],
                "rules": [],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_rubric_rules(rules_file)
    assert loaded.tool_error_patterns == [
        r"Execution failed\.",
        r"\*\*Exit Code:\*\*\s*[1-9]\d*",
    ]
    assert loaded.ignored_tool_names == ["read_file", "grep"]
    assert loaded.rules == []

    cp1 = _make_checkpoint("cp_a", metadata={"trace_source": "custom"})
    cp2 = _make_checkpoint(
        "cp_b",
        metadata={
            "tool_error_patterns": ["SandboxTimeout", "", "   ", 42],
            "ignored_tool_names": ["search_logs", None, "  "],
        },
    )
    cp1_before = cp1.model_dump(mode="python")
    cp2_before = cp2.model_dump(mode="python")

    enriched, matched_count = apply_rubric_rules([cp1, cp2], loaded)

    assert matched_count == 2
    assert len(enriched) == 2

    assert enriched[0].metadata["tool_error_patterns"] == [
        r"Execution failed\.",
        r"\*\*Exit Code:\*\*\s*[1-9]\d*",
    ]
    assert enriched[0].metadata["ignored_tool_names"] == ["read_file", "grep"]
    assert enriched[0].metadata["trace_source"] == "custom"
    assert "matched_rules" not in enriched[0].metadata

    assert enriched[1].metadata["tool_error_patterns"] == [
        "SandboxTimeout",
        r"Execution failed\.",
        r"\*\*Exit Code:\*\*\s*[1-9]\d*",
    ]
    assert enriched[1].metadata["ignored_tool_names"] == [
        "search_logs",
        "read_file",
        "grep",
    ]
    assert "matched_rules" not in enriched[1].metadata

    # Input checkpoints must remain completely immutable.
    assert cp1.model_dump(mode="python") == cp1_before
    assert cp2.model_dump(mode="python") == cp2_before
    enriched[0].metadata["tool_error_patterns"].append("mutated")
    assert "tool_error_patterns" not in cp1.metadata


def test_top_level_single_hook_only_sets_non_empty_metadata_key() -> None:
    cp = _make_checkpoint("cp_only_ignored")
    only_ignored_rules = RubricRuleSet(ignored_tool_names=["read_file"])

    enriched, matched = apply_rubric_rules([cp], only_ignored_rules)
    assert matched == 1
    assert enriched[0].metadata == {"ignored_tool_names": ["read_file"]}
    assert "tool_error_patterns" not in enriched[0].metadata
    assert "matched_rules" not in enriched[0].metadata

    only_pattern_rules = RubricRuleSet(
        tool_error_patterns=[r"Command exited with [1-9]"]
    )
    enriched_p, matched_p = apply_rubric_rules([cp], only_pattern_rules)
    assert matched_p == 1
    assert enriched_p[0].metadata == {
        "tool_error_patterns": [r"Command exited with [1-9]"]
    }
    assert "ignored_tool_names" not in enriched_p[0].metadata
    assert "matched_rules" not in enriched_p[0].metadata


def test_per_rule_hooks_scope_merge_and_deduplicate_with_prior_and_top_level() -> None:
    rules = RubricRuleSet(
        tool_error_patterns=[r"Execution failed\.", r"Fatal sandbox error"],
        ignored_tool_names=["read_file"],
        rules=[
            RubricRuleSpec(
                rule_id="shell_slice_rule",
                slice_id="shell_ops",
                add_expected_tools=["run_shell"],
                forbidden_tools=["drop_database"],
                tool_error_patterns=[
                    r"Fatal sandbox error",
                    r"nonzero exit status:\s*[1-9]\d*",
                ],
                ignored_tool_names=["grep", "read_file"],
            ),
            RubricRuleSpec(
                rule_id="sql_prompt_rule",
                prompt_regex=r"\bSELECT\b",
                tool_error_patterns=[r"SQLSTATE\[[0-9A-Z]+\]"],
                ignored_tool_names=["describe_table"],
            ),
        ],
    )

    cp_shell = _make_checkpoint(
        "cp_shell",
        slice_id="shell_ops",
        prompt="Run pytest on module.",
        metadata={
            "tool_error_patterns": [r"PriorError", r"Execution failed\."],
            "ignored_tool_names": ["list_dir", "grep"],
        },
    )
    cp_sql = _make_checkpoint(
        "cp_sql",
        slice_id="analytics",
        prompt="Run SELECT count(*) FROM events.",
    )
    cp_other = _make_checkpoint(
        "cp_other",
        slice_id="docs",
        prompt="Summarize the architecture guide.",
        metadata={"matched_rules": ["existing_rule"]},
    )

    enriched, matched_count = apply_rubric_rules([cp_shell, cp_sql, cp_other], rules)
    assert matched_count == 3

    # Shell checkpoint: prior -> top-level -> matched shell rule, order preserved & deduped.
    assert enriched[0].expected_tools == ["run_shell"]
    assert enriched[0].allowed_tools == ["run_shell"]
    assert enriched[0].forbidden_tools == ["drop_database"]
    assert enriched[0].metadata["matched_rules"] == ["shell_slice_rule"]
    assert enriched[0].metadata["tool_error_patterns"] == [
        r"PriorError",
        r"Execution failed\.",
        r"Fatal sandbox error",
        r"nonzero exit status:\s*[1-9]\d*",
    ]
    assert enriched[0].metadata["ignored_tool_names"] == [
        "list_dir",
        "grep",
        "read_file",
    ]

    # SQL checkpoint: top-level + SQL rule only (shell rule excluded).
    assert enriched[1].metadata["matched_rules"] == ["sql_prompt_rule"]
    assert enriched[1].metadata["tool_error_patterns"] == [
        r"Execution failed\.",
        r"Fatal sandbox error",
        r"SQLSTATE\[[0-9A-Z]+\]",
    ]
    assert enriched[1].metadata["ignored_tool_names"] == [
        "read_file",
        "describe_table",
    ]

    # Unmatched checkpoint still receives top-level hooks and preserves existing matched_rules.
    assert enriched[2].metadata["matched_rules"] == ["existing_rule"]
    assert enriched[2].metadata["tool_error_patterns"] == [
        r"Execution failed\.",
        r"Fatal sandbox error",
    ]
    assert enriched[2].metadata["ignored_tool_names"] == ["read_file"]


def test_per_rule_hooks_without_top_level_apply_only_to_matching_checkpoints() -> None:
    rules = RubricRuleSet(
        rules=[
            RubricRuleSpec(
                rule_id="only_shell",
                slice_id="shell_ops",
                tool_error_patterns=[r"Exit status [1-9]"],
                ignored_tool_names=["cat_file"],
            )
        ]
    )
    cp_match = _make_checkpoint("cp_match", slice_id="shell_ops")
    cp_skip = _make_checkpoint("cp_skip", slice_id="docs")

    enriched, matched_count = apply_rubric_rules([cp_match, cp_skip], rules)

    assert matched_count == 1
    assert enriched[0].metadata["matched_rules"] == ["only_shell"]
    assert enriched[0].metadata["tool_error_patterns"] == [r"Exit status [1-9]"]
    assert enriched[0].metadata["ignored_tool_names"] == ["cat_file"]
    assert enriched[1].metadata == {}
    assert enriched[1] is not cp_skip


def test_per_rule_match_preserves_overlap_guard_and_existing_behavior() -> None:
    cp = _make_checkpoint(
        "cp_overlap",
        expected_tools=["run_shell"],
        allowed_tools=["run_shell"],
    )
    bad_rules = RubricRuleSet(
        tool_error_patterns=[r"Execution failed\."],
        rules=[
            RubricRuleSpec(
                rule_id="ban_shell",
                forbidden_tools=["run_shell"],
                tool_error_patterns=[r"Permission denied"],
            )
        ],
    )
    with pytest.raises(AgentHarnessError) as exc_info:
        apply_rubric_rules([cp], bad_rules)
    assert exc_info.value.code == ErrorCode.INVALID_SCHEMA


@pytest.mark.parametrize(
    "bad_pattern",
    [
        r"(a+)+$",
        r"([a-z]+)*$",
        r"(a|aa)+$",
        r"[unclosed",
        r"(?P<broken",
    ],
)
def test_redos_and_invalid_regex_rejected_on_ruleset_and_rulespec(
    bad_pattern: str, tmp_path: Path
) -> None:
    with pytest.raises(ValidationError):
        RubricRuleSet(tool_error_patterns=[bad_pattern])

    with pytest.raises(ValidationError):
        RubricRuleSpec(rule_id="r_bad", tool_error_patterns=[bad_pattern])

    yaml_path = tmp_path / "bad_rules.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0.0",
                "tool_error_patterns": [bad_pattern],
                "rules": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AgentHarnessError) as exc_info:
        load_rubric_rules(yaml_path)
    assert exc_info.value.code == ErrorCode.INVALID_SCHEMA


def test_model_construct_bypass_fails_closed_in_apply_rubric_rules() -> None:
    cp = _make_checkpoint("cp_bypass")

    # 1. ReDoS pattern on top-level RubricRuleSet via model_construct
    bad_top_redos = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[],
        tool_error_patterns=[r"(a+)+$"],
        ignored_tool_names=[],
    )
    with pytest.raises(AgentHarnessError) as exc_top_redos:
        apply_rubric_rules([cp], bad_top_redos)
    assert exc_top_redos.value.code == ErrorCode.INVALID_SCHEMA

    # 2. Invalid syntax regex on top-level RubricRuleSet via model_construct
    bad_top_syntax = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[],
        tool_error_patterns=["[unclosed"],
        ignored_tool_names=[],
    )
    with pytest.raises(AgentHarnessError) as exc_top_syntax:
        apply_rubric_rules([cp], bad_top_syntax)
    assert exc_top_syntax.value.code == ErrorCode.INVALID_SCHEMA

    # 3. ReDoS pattern on per-rule RubricRuleSpec via model_construct
    bad_rule_redos = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[
            RubricRuleSpec.model_construct(
                rule_id="r_bypass",
                tool_error_patterns=[r"(a+)+$"],
            )
        ],
        tool_error_patterns=[],
        ignored_tool_names=[],
    )
    with pytest.raises(AgentHarnessError) as exc_rule_redos:
        apply_rubric_rules([cp], bad_rule_redos)
    assert exc_rule_redos.value.code == ErrorCode.INVALID_SCHEMA

    # 4. Non-sequence / whitespace entries via model_construct fail closed
    bad_top_ignored = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[],
        tool_error_patterns=[],
        ignored_tool_names=["   "],
    )
    with pytest.raises(AgentHarnessError) as exc_top_ignored:
        apply_rubric_rules([cp], bad_top_ignored)
    assert exc_top_ignored.value.code == ErrorCode.INVALID_SCHEMA

    bad_top_bare_str = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[],
        tool_error_patterns="not_a_list",  # type: ignore[arg-type]
        ignored_tool_names=[],
    )
    with pytest.raises(AgentHarnessError) as exc_bare:
        apply_rubric_rules([cp], bad_top_bare_str)
    assert exc_bare.value.code == ErrorCode.INVALID_SCHEMA

    bad_top_bytearray_patterns = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[],
        tool_error_patterns=bytearray(),  # type: ignore[arg-type]
        ignored_tool_names=[],
    )
    with pytest.raises(AgentHarnessError) as exc_ba_pat:
        apply_rubric_rules([cp], bad_top_bytearray_patterns)
    assert exc_ba_pat.value.code == ErrorCode.INVALID_SCHEMA

    bad_top_bytearray_ignored = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[],
        tool_error_patterns=[],
        ignored_tool_names=bytearray(),  # type: ignore[arg-type]
    )
    with pytest.raises(AgentHarnessError) as exc_ba_ign:
        apply_rubric_rules([cp], bad_top_bytearray_ignored)
    assert exc_ba_ign.value.code == ErrorCode.INVALID_SCHEMA

    bad_rule_ignored = RubricRuleSet.model_construct(
        schema_version="1.0.0",
        rules=[
            RubricRuleSpec.model_construct(
                rule_id="r_bad_ign",
                ignored_tool_names=[""],
            )
        ],
        tool_error_patterns=[],
        ignored_tool_names=[],
    )
    with pytest.raises(AgentHarnessError) as exc_rule_ign:
        apply_rubric_rules([cp], bad_rule_ignored)
    assert exc_rule_ign.value.code == ErrorCode.INVALID_SCHEMA


@pytest.mark.parametrize("bad_entry", ["", "   ", "\t\n"])
def test_empty_and_whitespace_entries_rejected_for_both_fields(
    bad_entry: str,
) -> None:
    with pytest.raises(ValidationError, match="tool_error_patterns"):
        RubricRuleSet(tool_error_patterns=[bad_entry])
    with pytest.raises(ValidationError, match="ignored_tool_names"):
        RubricRuleSet(ignored_tool_names=[bad_entry])
    with pytest.raises(ValidationError, match="tool_error_patterns"):
        RubricRuleSpec(rule_id="r1", tool_error_patterns=[bad_entry])
    with pytest.raises(ValidationError, match="ignored_tool_names"):
        RubricRuleSpec(rule_id="r1", ignored_tool_names=[bad_entry])


def test_backwards_compatibility_without_new_fields(tmp_path: Path) -> None:
    legacy_yaml = tmp_path / "legacy_rules.yaml"
    legacy_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0.0",
                "rules": [
                    {
                        "rule_id": "sql_only",
                        "slice_id": "analytics",
                        "add_expected_tools": ["run_sql"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_rubric_rules(legacy_yaml)
    assert loaded.tool_error_patterns == []
    assert loaded.ignored_tool_names == []
    assert loaded.rules[0].tool_error_patterns == []
    assert loaded.rules[0].ignored_tool_names == []

    cp_unmatched = _make_checkpoint("cp_unmatched", slice_id="other")
    enriched, matched_count = apply_rubric_rules([cp_unmatched], loaded)

    assert matched_count == 0
    assert enriched[0] == cp_unmatched
    assert enriched[0] is not cp_unmatched
    assert "tool_error_patterns" not in enriched[0].metadata
    assert "ignored_tool_names" not in enriched[0].metadata
    assert "matched_rules" not in enriched[0].metadata

    cp_matched = _make_checkpoint("cp_matched", slice_id="analytics")
    enriched_m, matched_m = apply_rubric_rules([cp_matched], loaded)

    assert matched_m == 1
    assert enriched_m[0].expected_tools == ["run_sql"]
    assert enriched_m[0].metadata == {"matched_rules": ["sql_only"]}
    assert "tool_error_patterns" not in enriched_m[0].metadata
    assert "ignored_tool_names" not in enriched_m[0].metadata
