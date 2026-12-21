"""Validation and workflow smoke tests for the portable PromptPrism coding-agent plugin."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

import yaml

import prompt_prism
from prompt_prism.agent.models import MAX_ROUND_SUMMARY_BYTES, RoundSummaryV1
from prompt_prism.cli.main import build_parser
from prompt_prism.cli.main import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_PATH = REPO_ROOT / "skills" / "prompt-prism" / "SKILL.md"
CLASSIC_REF_PATH = (
    REPO_ROOT / "skills" / "prompt-prism" / "references" / "classic_single_turn.md"
)
AGENTS_SKILL_DIR = REPO_ROOT / ".agents" / "skills" / "prompt-prism"
PLUGIN_JSON = REPO_ROOT / ".claude-plugin" / "plugin.json"
MARKETPLACE_JSON = REPO_ROOT / ".claude-plugin" / "marketplace.json"
EXAMPLE_DIR = REPO_ROOT / "examples" / "agent_skill_audit"
FIXTURE_DIR = REPO_ROOT / "prompt_prism" / "agent" / "fixtures" / "warehouse_query"
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[A-Za-z0-9.+-]*)?$")


def _agent_subcommand_flags() -> dict[str, set[str]]:
    parser = build_parser()
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict) and "agent" in choices:
            agent_parser = choices["agent"]
            for sub_action in agent_parser._actions:
                sub_choices = getattr(sub_action, "choices", None)
                if isinstance(sub_choices, dict):
                    return {
                        name: {
                            opt
                            for opt_act in sp._actions
                            for opt in opt_act.option_strings
                        }
                        for name, sp in sub_choices.items()
                    }
    raise AssertionError("prism agent subparser not registered")


def _extract_skill_cli_flags(markdown: str) -> list[tuple[str, list[str]]]:
    """Extract ``(subcommand, [--flags])`` pairs from bash code fences in ``SKILL.md``."""
    found: list[tuple[str, list[str]]] = []
    for block in re.findall(r"```bash\n(.*?)```", markdown, re.DOTALL):
        joined = re.sub(r"\\\n", " ", block)
        for line in joined.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = shlex.split(line)
            if (
                len(tokens) >= 3
                and tokens[0] in ("prism", "prompt-prism")
                and tokens[1] == "agent"
            ):
                subcmd = tokens[2]
                flags = [t for t in tokens[3:] if t.startswith("--")]
                found.append((subcmd, flags))
            elif len(tokens) >= 4 and tokens[:3] == ["uvx", "prompt-prism", "agent"]:
                subcmd = tokens[3]
                flags = [t for t in tokens[4:] if t.startswith("--")]
                found.append((subcmd, flags))

    # Also verify inline flag lists cited in prose sentences after each command section
    inline_subcmd_map = {
        "import": re.findall(r"For Claude Code[^\n]+", markdown),
        "init": re.findall(r"Inspect `campaign\.yaml`[^\n]+", markdown),
        "screen": re.findall(r"Optional screening flags:[^\n]+", markdown),
        "confirm": re.findall(r"Optional confirmation flags:[^\n]+", markdown),
    }
    for subcmd, snippets in inline_subcmd_map.items():
        for snippet in snippets:
            flags = re.findall(r"--[a-z][a-z0-9-]*", snippet)
            if flags:
                found.append((subcmd, flags))
    return found


def test_plugin_and_marketplace_manifests_valid():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    declared_version = pyproject["project"]["version"]
    assert SEMVER_RE.match(
        declared_version
    ), f"Non-SemVer version: {declared_version!r}"

    plugin = json.loads(PLUGIN_JSON.read_text(encoding="utf-8"))
    marketplace = json.loads(MARKETPLACE_JSON.read_text(encoding="utf-8"))

    assert plugin["name"] == "prompt-prism"
    assert plugin["version"] == prompt_prism.__version__ == declared_version
    assert isinstance(plugin["description"], str) and plugin["description"].strip()
    assert isinstance(plugin["repository"], str) and plugin["repository"].startswith(
        "https://"
    )
    assert isinstance(plugin["author"], dict) and plugin["author"].get("name")
    assert plugin["skills"] == ["./skills/prompt-prism"]
    for rel_skill in plugin["skills"]:
        skill_dir = (REPO_ROOT / rel_skill).resolve()
        assert skill_dir.is_dir() and (skill_dir / "SKILL.md").is_file()

    assert marketplace["version"] == declared_version
    assert isinstance(marketplace["owner"], dict) and marketplace["owner"].get("name")
    assert isinstance(marketplace["plugins"], list) and len(marketplace["plugins"]) >= 1
    entry = next(p for p in marketplace["plugins"] if p["name"] == "prompt-prism")
    assert entry["version"] == declared_version
    assert (REPO_ROOT / entry["source"]).resolve().is_dir()
    for rel_skill in entry["skills"]:
        assert ((REPO_ROOT / rel_skill) / "SKILL.md").is_file()


def test_unified_skills_and_demo_fixtures_byte_parity_and_no_stale_versions():
    # Byte-equality between skills/prompt-prism/ and .agents/skills/prompt-prism/
    for rel in ("SKILL.md", "references/classic_single_turn.md"):
        src = REPO_ROOT / "skills" / "prompt-prism" / rel
        mirror = AGENTS_SKILL_DIR / rel
        assert src.is_file(), f"Missing canonical skill file: {src}"
        assert mirror.is_file(), f"Missing mirrored .agents skill file: {mirror}"
        assert (
            src.read_bytes() == mirror.read_bytes()
        ), f"Skill mirror drift between {src} and {mirror}"

    # Byte-equality between packaged warehouse_query fixture and examples/agent_skill_audit
    for fname in ("SKILL.md", "screen.jsonl", "holdout.jsonl"):
        pkg_file = FIXTURE_DIR / fname
        ex_file = EXAMPLE_DIR / fname
        assert pkg_file.is_file(), f"Missing packaged fixture: {pkg_file}"
        assert ex_file.is_file(), f"Missing example fixture: {ex_file}"
        assert (
            pkg_file.read_bytes() == ex_file.read_bytes()
        ), f"Fixture mirror drift between {pkg_file} and {ex_file}"

    # Zero stale 2.1.0 strings anywhere under skills/ or .agents/skills/
    stale_hits: list[str] = []
    for root_dir in (REPO_ROOT / "skills", REPO_ROOT / ".agents" / "skills"):
        for path in sorted(root_dir.rglob("*")):
            if path.is_file() and "2.1.0" in path.read_text(encoding="utf-8"):
                stale_hits.append(str(path.relative_to(REPO_ROOT)))
    assert stale_hits == [], f"Stale 2.1.0 references found in skills: {stale_hits}"
    # Deprecated underscore skill path has been removed
    assert not (REPO_ROOT / ".agents" / "skills" / "prompt_prism").exists()


def test_skill_md_frontmatter_context_firewall_and_verified_cli_flags():
    text = SKILL_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert (
        len(lines) <= 220
    ), f"SKILL.md should stay concise (progressive disclosure), got {len(lines)} lines"

    match = re.match(r"\A---\n(.*?)\n---\n", text, re.DOTALL)
    assert match is not None, "SKILL.md missing YAML frontmatter"
    fm = yaml.safe_load(match.group(1))
    assert fm["name"] == "prompt-prism"
    desc = fm["description"]
    for keyword in (
        "SKILL.md",
        "CLAUDE.md",
        "AGENTS.md",
        "tools.json",
        ".agent-traces/",
    ):
        assert (
            keyword in desc
        ), f"Frontmatter description missing trigger keyword {keyword!r}"

    # Context firewall & non-mutation guardrails documented explicitly
    assert "4,096" in text and "RoundSummaryV1" in text
    assert "candidate.patch" in text and "verdict.json" in text
    assert "immutable_spans" in text

    # Every subcommand and --flag cited in SKILL.md must exist on the real argparse CLI!
    real_flags = _agent_subcommand_flags()
    extracted = _extract_skill_cli_flags(text)
    assert extracted, "No CLI commands found in SKILL.md"
    seen_subcmds: set[str] = set()
    for subcmd, flags in extracted:
        assert (
            subcmd in real_flags
        ), f"SKILL.md references unknown subcommand {subcmd!r}"
        seen_subcmds.add(subcmd)
        for flag in flags:
            assert flag in real_flags[subcmd], (
                f"SKILL.md references unverified flag {flag!r} for `prism agent {subcmd}` "
                f"(allowed: {sorted(real_flags[subcmd])})"
            )
    assert seen_subcmds == set(real_flags.keys())


def _all_cli_command_flags() -> dict[tuple[str, ...], set[str]]:
    """Walk ``build_parser()`` recursively and map command path tuples to valid ``--flags``."""
    parser = build_parser()
    result: dict[tuple[str, ...], set[str]] = {}

    def _walk(p: object, path: tuple[str, ...]) -> None:
        actions = getattr(p, "_actions", [])
        result[path] = {
            opt
            for opt_act in actions
            for opt in getattr(opt_act, "option_strings", [])
            if opt.startswith("--")
        }
        for action in actions:
            choices = getattr(action, "choices", None)
            if isinstance(choices, dict):
                for sub_name, sub_parser in choices.items():
                    _walk(sub_parser, (*path, str(sub_name)))

    _walk(parser, ())
    return result


def _extract_all_cli_invocations(
    markdown: str,
    known_paths: dict[tuple[str, ...], set[str]],
) -> list[tuple[tuple[str, ...], list[str]]]:
    """Extract every ``(command_path, [--flags])`` invocation from bash fences."""
    found: list[tuple[tuple[str, ...], list[str]]] = []
    for block in re.findall(r"```bash\n(.*?)```", markdown, re.DOTALL):
        joined = re.sub(r"\\\n", " ", block)
        for line in joined.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Strip trailing inline shell comments after whitespace + #
            cleaned = re.split(r"\s+#", line, maxsplit=1)[0].strip()
            if not cleaned:
                continue
            tokens = shlex.split(cleaned)
            if len(tokens) >= 2 and tokens[0] in ("prism", "prompt-prism"):
                rest = tokens[1:]
            elif len(tokens) >= 3 and tokens[:2] == ["uvx", "prompt-prism"]:
                rest = tokens[2:]
            else:
                continue

            # Greedily match longest valid command path in known_paths
            cmd_path: list[str] = []
            idx = 0
            while idx < len(rest) and not rest[idx].startswith("-"):
                cand = tuple([*cmd_path, rest[idx]])
                if cand in known_paths:
                    cmd_path.append(rest[idx])
                    idx += 1
                else:
                    break
            flags = [t for t in rest[idx:] if t.startswith("--")]
            found.append((tuple(cmd_path), flags))
    return found


def test_classic_single_turn_reference_cli_commands_verified_against_live_parser():
    """Verify every CLI command and --flag in classic_single_turn.md against build_parser()."""
    text = CLASSIC_REF_PATH.read_text(encoding="utf-8")
    known_paths = _all_cli_command_flags()
    invocations = _extract_all_cli_invocations(text, known_paths)
    assert invocations, "No CLI invocations found in classic_single_turn.md"

    seen_paths: set[tuple[str, ...]] = set()
    for cmd_path, flags in invocations:
        assert (
            cmd_path in known_paths
        ), f"classic_single_turn.md references unknown command path {cmd_path!r}"
        seen_paths.add(cmd_path)
        for flag in flags:
            assert flag in known_paths[cmd_path], (
                f"classic_single_turn.md references unverified flag {flag!r} "
                f"for `prompt-prism {' '.join(cmd_path)}` "
                f"(allowed: {sorted(known_paths[cmd_path])})"
            )

    # Confirm the core classic commands are exercised in the reference doc
    expected_classic_paths = {
        (),
        ("list-designs",),
        ("alias",),
        ("design",),
        ("list-metrics",),
        ("tests", "generate"),
        ("tests", "stats"),
        ("tests", "review", "export"),
        ("tests", "review", "import"),
        ("tests", "freeze"),
        ("diagnose",),
        ("certify",),
        ("verify-cert",),
    }
    assert expected_classic_paths.issubset(
        seen_paths
    ), f"Missing expected classic CLI paths: {expected_classic_paths - seen_paths}"


def test_skill_workflow_smoke_init_plan_screen_stays_under_4kb(tmp_path: Path, capsys):
    repo = tmp_path / "repo"
    shutil.copytree(EXAMPLE_DIR, repo)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "smoke@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Smoke"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True
    )

    orig_skill = (repo / "SKILL.md").read_text(encoding="utf-8")
    out_dir = tmp_path / "audit_out"
    campaign_path = out_dir / "campaign.yaml"
    cache_db = out_dir / "cache.db"

    # 1. prism agent init
    cli_main(
        [
            "agent",
            "init",
            "--repo",
            str(repo),
            "--artifacts",
            "SKILL.md",
            "--surface",
            "skill_md",
            "--screen",
            str(repo / "screen.jsonl"),
            "--holdout",
            str(repo / "holdout.jsonl"),
            "--target-tier",
            "confirmation-validated",
            "--out",
            str(campaign_path),
        ]
    )
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["ok"] is True
    assert Path(init_out["campaign_path"]).is_file()
    assert init_out["num_immutable_spans"] >= 1

    # 2. prism agent plan
    cli_main(
        [
            "agent",
            "plan",
            "--campaign",
            str(campaign_path),
            "--repo",
            str(repo),
            "--round-id",
            "round_01",
            "--cache-db",
            str(cache_db),
        ]
    )
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["ok"] is True
    assert plan_out["num_arms"] >= 2
    assert plan_out["n_screen_checkpoints"] == 30

    # 3. prism agent screen (using deterministic zero-network mock client)
    cli_main(
        [
            "agent",
            "screen",
            "--campaign",
            str(campaign_path),
            "--repo",
            str(repo),
            "--out-dir",
            str(out_dir),
            "--round-id",
            "round_01",
            "--cache-db",
            str(cache_db),
            "--mock",
            "--n-sign-flip",
            "50",
            "--seed",
            "42",
            "--max-workers",
            "1",
        ]
    )
    screen_stdout = capsys.readouterr().out.strip()
    assert len(screen_stdout.encode("utf-8")) <= MAX_ROUND_SUMMARY_BYTES
    summary = RoundSummaryV1.model_validate_json(screen_stdout)
    assert summary.summary_bytes <= MAX_ROUND_SUMMARY_BYTES

    summary_file_bytes = (out_dir / "round_summary.json").read_bytes()
    assert len(summary_file_bytes) <= MAX_ROUND_SUMMARY_BYTES
    assert (out_dir / "candidate.patch").is_file()
    # Live repo SKILL.md was never mutated on disk
    assert (repo / "SKILL.md").read_text(encoding="utf-8") == orig_skill
