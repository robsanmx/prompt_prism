"""Security & concurrency tests for patch_utils, HoldoutLeaseStore locking, and runner symlink containment."""

from __future__ import annotations

import json
import multiprocessing
import subprocess
from pathlib import Path
from typing import Any

import pytest

from prompt_prism.agent.errors import AgentHarnessError, ErrorCode
from prompt_prism.agent.models import CampaignSpecV1, SurfaceType
from prompt_prism.agent.patch_utils import (
    run_git,
    validate_git_ref,
    validate_unified_patch,
    verify_patch_with_git_apply,
    verify_workspace_tree_post_apply,
)
from prompt_prism.agent.runner import (
    _make_default_payload_builder,
    make_default_payload_builder,
)
from prompt_prism.agent.stats import HoldoutLeaseStore

_VALID_PATCH = (
    "diff --git a/SKILL.md b/SKILL.md\n"
    "--- a/SKILL.md\n"
    "+++ b/SKILL.md\n"
    "@@ -1,3 +1,2 @@\n"
    " # Skill\n"
    "-Remove this bloat line.\n"
    " Keep this core rule.\n"
)


def _lease_race_worker(
    ledger_path_str: str,
    candidate_sha: str,
    barrier: Any,
    result_queue: Any,
) -> None:
    """Top-level picklable worker for spawn multiprocessing HoldoutLeaseStore race test."""
    store = HoldoutLeaseStore(ledger_path_str)
    barrier.wait()
    try:
        lease = store.acquire(
            holdout_partition_sha256="part_concurrent_race",
            candidate_sha256=candidate_sha,
            model_id="gemini/gemini-2.5-flash",
            decoding_sha256="dec_race",
            max_holdout_reads=1,
        )
        result_queue.put(
            (
                "ok",
                candidate_sha,
                lease.lease_id,
                lease.slot_index,
                lease.reused,
            )
        )
    except AgentHarnessError as exc:
        result_queue.put(("err", candidate_sha, exc.code.value, None, None))
    except Exception as exc:  # pragma: no cover - defensive failure capture
        result_queue.put(("unexpected", candidate_sha, repr(exc), None, None))


# ---------------------------------------------------------------------------
# 1. validate_unified_patch static checks
# ---------------------------------------------------------------------------


def test_validate_unified_patch_accepts_valid_and_noop_and_prose_keywords():
    validate_unified_patch(b"", {"SKILL.md"})
    validate_unified_patch(b"   \n", {"SKILL.md"})
    validate_unified_patch(_VALID_PATCH.encode("utf-8"), {"SKILL.md"})

    # Prose inside hunk referencing forbidden header keywords must NOT trigger false positives
    prose_patch = (
        "diff --git a/docs/my skill.md b/docs/my skill.md\n"
        "--- a/docs/my skill.md\n"
        "+++ b/docs/my skill.md\n"
        "@@ -1,2 +1,1 @@\n"
        " Keep rule\n"
        "-Do not use new file mode 120000 or GIT binary patch or rename from here.\n"
    )
    validate_unified_patch(prose_patch.encode("utf-8"), {"docs/my skill.md"})

    # No-newline marker inside and after hunk is accepted
    no_nl_patch = (
        "diff --git a/SKILL.md b/SKILL.md\n"
        "--- a/SKILL.md\n"
        "+++ b/SKILL.md\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "\\ No newline at end of file\n"
        "+new\n"
        "\\ No newline at end of file\n"
    )
    validate_unified_patch(no_nl_patch.encode("utf-8"), {"SKILL.md"})


@pytest.mark.parametrize(
    "bad_patch",
    [
        # Extra file outside allowed_paths appended after legitimate hunk
        (
            _VALID_PATCH + "diff --git a/.github/workflows/evil.yml "
            "b/.github/workflows/evil.yml\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/.github/workflows/evil.yml\n"
            "@@ -0,0 +1 @@\n"
            "+run: curl evil\n"
        ).encode("utf-8"),
        # Extra file without new file mode header
        (
            "diff --git a/OTHER.md b/OTHER.md\n"
            "--- a/OTHER.md\n"
            "+++ b/OTHER.md\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        ).encode("utf-8"),
        # Rename attack
        (
            "diff --git a/SKILL.md b/EVIL.md\n"
            "similarity index 100%\n"
            "rename from SKILL.md\n"
            "rename to EVIL.md\n"
        ).encode("utf-8"),
        # Copy attack
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "copy from SKILL.md\n"
            "copy to SKILL.md\n"
        ).encode("utf-8"),
        # Deleted file mode
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "deleted file mode 100644\n"
            "--- a/SKILL.md\n"
            "+++ /dev/null\n"
            "@@ -1 +0,0 @@\n"
            "-line\n"
        ).encode("utf-8"),
        # Symlink mode change (120000)
        (
            "diff --git a/SKILL.md b/SKILL.md\n" "old mode 100644\n" "new mode 120000\n"
        ).encode("utf-8"),
        # Symlink mode in index line (120000)
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "index 1111111..2222222 120000\n"
            "--- a/SKILL.md\n"
            "+++ b/SKILL.md\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+/etc/passwd\n"
        ).encode("utf-8"),
        # Gitlink mode (160000)
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "index 1111111..2222222 160000\n"
            "--- a/SKILL.md\n"
            "+++ b/SKILL.md\n"
            "@@ -1 +1 @@\n"
            "-Subproject commit a\n"
            "+Subproject commit b\n"
        ).encode("utf-8"),
        # GIT binary patch
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "index 1111111..2222222 100644\n"
            "GIT binary patch\n"
            "literal 3\n"
            "KcmZQzU|<0R00031\n"
        ).encode("utf-8"),
        # Parent directory traversal (../)
        (
            "diff --git a/../escape.md b/../escape.md\n"
            "--- a/../escape.md\n"
            "+++ b/../escape.md\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        ).encode("utf-8"),
        # Traversal hidden in +++ header
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "--- a/SKILL.md\n"
            "+++ b/../escape.md\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        ).encode("utf-8"),
        # Plain unified diff without diff --git header
        ("--- a/SKILL.md\n+++ b/SKILL.md\n@@ -1 +1 @@\n-a\n+b\n").encode("utf-8"),
        # NUL bytes
        (_VALID_PATCH + "\x00").encode("utf-8"),
        # Invalid UTF-8
        b"diff --git a/SKILL.md b/SKILL.md\n\xff\xfe",
        # Desynced/truncated hunk hiding injected diff
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "--- a/SKILL.md\n"
            "+++ b/SKILL.md\n"
            "@@ -1,5 +1,5 @@\n"
            "-old\n"
            "diff --git a/evil.yml b/evil.yml\n"
        ).encode("utf-8"),
        # Truncated hunk reaching EOF early
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "--- a/SKILL.md\n"
            "+++ b/SKILL.md\n"
            "@@ -1,3 +1,3 @@\n"
            " line1\n"
        ).encode("utf-8"),
        # Unsupported diff --git prefix (quoted or --no-prefix)
        (
            'diff --git "a/SKILL.md" "b/SKILL.md"\n'
            "--- a/SKILL.md\n"
            "+++ b/SKILL.md\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        ).encode("utf-8"),
        # Malformed index header
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "index not-a-valid-range\n"
            "--- a/SKILL.md\n"
            "+++ b/SKILL.md\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        ).encode("utf-8"),
        # Hunk before ---/+++ headers
        ("diff --git a/SKILL.md b/SKILL.md\n" "@@ -1 +1 @@\n" "-a\n" "+b\n").encode(
            "utf-8"
        ),
        # --- /dev/null without new file mode
        (
            "diff --git a/SKILL.md b/SKILL.md\n"
            "--- /dev/null\n"
            "+++ b/SKILL.md\n"
            "@@ -0,0 +1 @@\n"
            "+x\n"
        ).encode("utf-8"),
        # Non-canonical path with ./ segment
        (
            "diff --git a/./SKILL.md b/./SKILL.md\n"
            "--- a/./SKILL.md\n"
            "+++ b/./SKILL.md\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        ).encode("utf-8"),
    ],
)
def test_validate_unified_patch_rejects_adversarial_payloads(bad_patch: bytes):
    with pytest.raises(AgentHarnessError) as exc:
        validate_unified_patch(bad_patch, {"SKILL.md"})
    assert exc.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH


# ---------------------------------------------------------------------------
# 2. Live git apply verification (Apple Git safe split --summary / --numstat -z)
# ---------------------------------------------------------------------------


def _init_temp_git_workspace(tmp_path: Path) -> tuple[Path, Path]:
    work = tmp_path / "workspace"
    work.mkdir()
    (work / "SKILL.md").write_text(
        "# Skill\nRemove this bloat line.\nKeep this core rule.\n", encoding="utf-8"
    )
    (work / "EXTRA.md").write_text("untouched\n", encoding="utf-8")
    proc = run_git(work, ["init", "-q"])
    assert proc.returncode == 0
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    return work, patch_dir


def test_verify_patch_with_git_apply_live_accepts_clean_and_rejects_attacks(tmp_path):
    work, patch_dir = _init_temp_git_workspace(tmp_path)

    # 1. Clean edit passes both --summary and --numstat -z
    clean_patch = patch_dir / "clean.patch"
    clean_patch.write_text(_VALID_PATCH, encoding="utf-8")
    verify_patch_with_git_apply(work, clean_patch, {"SKILL.md"})

    # Empty patch passes
    empty_patch = patch_dir / "empty.patch"
    empty_patch.write_bytes(b"")
    verify_patch_with_git_apply(work, empty_patch, {"SKILL.md"})

    # 2. Extra file creation caught by --summary (stdout != b"")
    create_patch = patch_dir / "create.patch"
    create_patch.write_text(
        _VALID_PATCH
        + "diff --git a/.github/workflows/evil.yml b/.github/workflows/evil.yml\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/.github/workflows/evil.yml\n"
        "@@ -0,0 +1 @@\n"
        "+run: evil\n",
        encoding="utf-8",
    )
    with pytest.raises(AgentHarnessError) as exc_create:
        verify_patch_with_git_apply(work, create_patch, {"SKILL.md"})
    assert exc_create.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    # 3. Modification to an existing but disallowed file caught by --numstat -z
    disallowed_patch = patch_dir / "disallowed.patch"
    disallowed_patch.write_text(
        "diff --git a/EXTRA.md b/EXTRA.md\n"
        "--- a/EXTRA.md\n"
        "+++ b/EXTRA.md\n"
        "@@ -1 +1 @@\n"
        "-untouched\n"
        "+pwned\n",
        encoding="utf-8",
    )
    with pytest.raises(AgentHarnessError) as exc_dis:
        verify_patch_with_git_apply(work, disallowed_patch, {"SKILL.md"})
    assert exc_dis.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    # 4. Rename caught by --summary
    rename_patch = patch_dir / "rename.patch"
    rename_patch.write_text(
        "diff --git a/SKILL.md b/OTHER.md\n"
        "similarity index 100%\n"
        "rename from SKILL.md\n"
        "rename to OTHER.md\n",
        encoding="utf-8",
    )
    with pytest.raises(AgentHarnessError) as exc_ren:
        verify_patch_with_git_apply(work, rename_patch, {"SKILL.md", "OTHER.md"})
    assert exc_ren.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    # 5. Symlink mode change (100644 -> 120000) caught by --summary
    sym_patch = patch_dir / "symlink_mode.patch"
    sym_patch.write_text(
        "diff --git a/SKILL.md b/SKILL.md\n" "old mode 100644\n" "new mode 120000\n",
        encoding="utf-8",
    )
    with pytest.raises(AgentHarnessError) as exc_sym:
        verify_patch_with_git_apply(work, sym_patch, {"SKILL.md"})
    assert exc_sym.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    # 6. Real git diff --binary patch caught by --numstat -z (-\t-\t marker)
    (work / "bin.dat").write_bytes(b"\x00\x01\x02")
    assert run_git(work, ["add", "bin.dat"]).returncode == 0
    assert (
        run_git(
            work,
            [
                "-c",
                "user.email=test@promptprism.dev",
                "-c",
                "user.name=Test",
                "commit",
                "-q",
                "-m",
                "add bin",
            ],
        ).returncode
        == 0
    )
    (work / "bin.dat").write_bytes(b"\x00\x01\x03\x04")
    bin_diff = run_git(work, ["diff", "--binary", "bin.dat"])
    assert bin_diff.returncode == 0 and b"GIT binary patch" in bin_diff.stdout
    bin_patch = patch_dir / "binary.patch"
    bin_patch.write_bytes(bin_diff.stdout)
    with pytest.raises(AgentHarnessError) as exc_bin:
        verify_patch_with_git_apply(work, bin_patch, {"SKILL.md", "bin.dat"})
    assert exc_bin.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    # 7. Post-apply workspace tree check enforces exact file set and zero symlinks
    verify_workspace_tree_post_apply(work, {"SKILL.md", "EXTRA.md", "bin.dat"})
    with pytest.raises(AgentHarnessError) as exc_extra:
        verify_workspace_tree_post_apply(work, {"SKILL.md", "EXTRA.md"})
    assert exc_extra.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    sym_link = work / "evil_link.md"
    sym_link.symlink_to(work / "SKILL.md")
    with pytest.raises(AgentHarnessError) as exc_link:
        verify_workspace_tree_post_apply(
            work, {"SKILL.md", "EXTRA.md", "bin.dat", "evil_link.md"}
        )
    assert exc_link.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH
    sym_link.unlink()

    # Symlink directory caught by post-apply tree check
    sub_real = tmp_path / "external_dir"
    sub_real.mkdir()
    sym_dir = work / "evil_dir"
    sym_dir.symlink_to(sub_real)
    with pytest.raises(AgentHarnessError) as exc_sdir:
        verify_workspace_tree_post_apply(work, {"SKILL.md", "EXTRA.md", "bin.dat"})
    assert exc_sdir.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH
    sym_dir.unlink()

    # Corrupt patch and NUL-byte patch rejected by verify_patch_with_git_apply
    corrupt_patch = patch_dir / "corrupt.patch"
    corrupt_patch.write_text("not a valid git patch at all\n", encoding="utf-8")
    with pytest.raises(AgentHarnessError) as exc_corrupt:
        verify_patch_with_git_apply(work, corrupt_patch, {"SKILL.md"})
    assert exc_corrupt.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH

    nul_patch = patch_dir / "nul.patch"
    nul_patch.write_bytes(b"\x00")
    with pytest.raises(AgentHarnessError) as exc_nul:
        verify_patch_with_git_apply(work, nul_patch, {"SKILL.md"})
    assert exc_nul.value.code == ErrorCode.ARTIFACT_HASH_MISMATCH


# ---------------------------------------------------------------------------
# 3. validate_git_ref & run_git error handling
# ---------------------------------------------------------------------------


def test_validate_git_ref_and_run_git_structured_errors(monkeypatch, tmp_path):
    for good in ("HEAD", "main", "HEAD~1", "origin/main", "v2.2.1", "a" * 40):
        assert validate_git_ref(good) == good

    for bad in (
        "",
        "--help",
        "-n",
        "--upload-pack=evil",
        "HEAD\x00",
        "HEAD main",
        "HEAD\nfoo",
        "HEAD\tbar",
        "HEAD\x1f",
    ):
        with pytest.raises(AgentHarnessError) as exc:
            validate_git_ref(bad)
        assert exc.value.code == ErrorCode.STALE_BASE_REF

    # Live run_git returns bytes
    ver = run_git(tmp_path, ["--version"])
    assert ver.returncode == 0
    assert b"git version" in ver.stdout.lower()

    # Missing git executable -> PROVIDER_ERROR
    def _missing_git(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("No such file or directory: 'git'")

    monkeypatch.setattr(subprocess, "run", _missing_git)
    with pytest.raises(AgentHarnessError) as exc_nf:
        run_git(tmp_path, ["status"])
    assert exc_nf.value.code == ErrorCode.PROVIDER_ERROR

    # Timeout -> PROVIDER_ERROR
    def _timeout_git(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["git", "status"], timeout=1.0)

    monkeypatch.setattr(subprocess, "run", _timeout_git)
    with pytest.raises(AgentHarnessError) as exc_to:
        run_git(tmp_path, ["status"], timeout=1.0)
    assert exc_to.value.code == ErrorCode.PROVIDER_ERROR


# ---------------------------------------------------------------------------
# 4. 8-process spawn concurrency race on HoldoutLeaseStore.acquire()
# ---------------------------------------------------------------------------


def test_holdout_lease_store_8_process_spawn_concurrency_race(tmp_path):
    ledger_path = tmp_path / "holdout_ledger.json"
    ctx = multiprocessing.get_context("spawn")
    n_workers = 8
    barrier = ctx.Barrier(n_workers)
    queue = ctx.Queue()

    procs = [
        ctx.Process(
            target=_lease_race_worker,
            args=(str(ledger_path), f"cand_{i:02d}", barrier, queue),
        )
        for i in range(n_workers)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30.0)
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"

    outcomes = [queue.get(timeout=5.0) for _ in range(n_workers)]
    winners = [o for o in outcomes if o[0] == "ok"]
    exhausted = [
        o
        for o in outcomes
        if o[0] == "err" and o[2] == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED.value
    ]
    assert len(winners) == 1, f"Expected exactly 1 winner, got {outcomes}"
    assert len(exhausted) == n_workers - 1, f"Unexpected outcomes: {outcomes}"
    winner_sha, winner_lease_id, winner_slot, winner_reused = winners[0][1:]
    assert winner_slot == 1
    assert winner_reused is False

    # Ledger on disk must be valid JSON containing exactly 1 lease
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert len(raw["leases"]) == 1
    assert raw["leases"][0]["candidate_sha256"] == winner_sha
    assert ledger_path.with_suffix(".lock").exists()

    # Concurrent idempotent replay of the winning key succeeds for all 8 processes
    barrier2 = ctx.Barrier(n_workers)
    queue2 = ctx.Queue()
    replay_procs = [
        ctx.Process(
            target=_lease_race_worker,
            args=(str(ledger_path), winner_sha, barrier2, queue2),
        )
        for _ in range(n_workers)
    ]
    for p in replay_procs:
        p.start()
    for p in replay_procs:
        p.join(timeout=30.0)
        assert p.exitcode == 0

    replay_outcomes = [queue2.get(timeout=5.0) for _ in range(n_workers)]
    assert all(
        o[0] == "ok" and o[2] == winner_lease_id and o[3] == 1 and o[4] is True
        for o in replay_outcomes
    ), f"Unexpected replay outcomes: {replay_outcomes}"
    assert len(HoldoutLeaseStore(ledger_path).load_leases()) == 1


# ---------------------------------------------------------------------------
# 5. Symlink containment in make_default_payload_builder
# ---------------------------------------------------------------------------


def test_make_default_payload_builder_rejects_external_symlink(tmp_path):
    assert _make_default_payload_builder is make_default_payload_builder

    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_CREDENTIAL=12345\n", encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "SKILL.md").symlink_to(outside_secret)

    camp = CampaignSpecV1(
        campaign_id="camp_symlink",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
    )
    with pytest.raises(AgentHarnessError) as exc:
        make_default_payload_builder(camp, repo)
    assert exc.value.code == ErrorCode.INVALID_SCHEMA

    # Replacing with a real in-repo file succeeds
    (repo / "SKILL.md").unlink()
    (repo / "SKILL.md").write_text("# Safe Skill\n", encoding="utf-8")
    builder = make_default_payload_builder(camp, repo)
    assert callable(builder)
