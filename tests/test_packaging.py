"""Packaging metadata, PEP 561 marker, MANIFEST.in, and CI/publish workflow tests."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Dict, List

import setuptools
import yaml

import prompt_prism
import prompt_prism._version as version_mod
from prompt_prism._version import __version__ as leaf_version

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _parse_req_map(specs: List[str]) -> Dict[str, str]:
    """Map normalized package name -> full requirement spec string."""
    result: Dict[str, str] = {}
    for raw in specs:
        match = re.match(r"^\s*([A-Za-z0-9_.-]+)", raw)
        assert match is not None, f"Unparseable dependency spec: {raw!r}"
        name = match.group(1).lower().replace("_", "-")
        result[name] = raw.strip()
    return result


SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[A-Za-z0-9.+-]*)?$")


def test_version_matches_pyproject_and_plugins_semver():
    pyproject = _load_pyproject()
    declared = pyproject["project"]["version"]
    assert SEMVER_RE.match(declared), f"Non-SemVer package version: {declared!r}"
    assert prompt_prism.__version__ == declared
    assert leaf_version == declared

    plugin_json = json.loads(
        (REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    marketplace_json = json.loads(
        (REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8")
    )
    assert plugin_json["version"] == declared
    assert marketplace_json["version"] == declared
    assert marketplace_json["plugins"]
    for entry in marketplace_json["plugins"]:
        assert entry["version"] == declared


def test_resolve_version_prefers_pyproject_over_stale_metadata(monkeypatch):
    declared = _load_pyproject()["project"]["version"]
    source_version_file = (REPO_ROOT / "prompt_prism" / "_version.py").resolve()
    monkeypatch.setattr(version_mod, "__file__", str(source_version_file))

    class _StaleDistribution:
        def locate_file(self, rel_path: str) -> Path:
            assert rel_path == "prompt_prism/_version.py"
            return source_version_file

    monkeypatch.setattr(
        importlib.metadata, "distribution", lambda _name: _StaleDistribution()
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "2.0.0")

    assert version_mod._resolve_version() == declared


def test_resolve_version_falls_back_to_installed_metadata_without_pyproject(
    monkeypatch, tmp_path
):
    wheel_version_file = tmp_path / "site-packages" / "prompt_prism" / "_version.py"
    with monkeypatch.context() as ctx:
        ctx.setattr(version_mod, "__file__", str(wheel_version_file))
        assert version_mod._version_from_pyproject() is None

    version_path = Path(version_mod.__file__).resolve()

    class _InstalledDistribution:
        def locate_file(self, rel_path: str) -> Path:
            assert rel_path == "prompt_prism/_version.py"
            return version_path

    monkeypatch.setattr(version_mod, "_version_from_pyproject", lambda: None)
    monkeypatch.setattr(
        importlib.metadata, "distribution", lambda _name: _InstalledDistribution()
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "2.9.9")

    assert version_mod._resolve_version() == "2.9.9"


def test_py_typed_marker_and_package_data():
    repo_marker = REPO_ROOT / "prompt_prism" / "py.typed"
    assert repo_marker.is_file()

    installed_marker = Path(prompt_prism.__file__).resolve().parent / "py.typed"
    assert installed_marker.is_file()

    pyproject = _load_pyproject()
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]
    assert "py.typed" in pkg_data["prompt_prism"]
    assert "agent/fixtures/**/*" in pkg_data["prompt_prism"]


def test_requirements_txt_removed():
    assert not (REPO_ROOT / "requirements.txt").exists()
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    manifest_text = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "requirements.txt" not in pyproject_text
    assert "requirements.txt" not in manifest_text


def test_core_dependencies_and_optional_extras():
    pyproject = _load_pyproject()
    core = _parse_req_map(pyproject["project"]["dependencies"])
    extras = pyproject["project"]["optional-dependencies"]

    # Core Python 3.11+ compatible floors with major-version upper caps
    expected_core = {
        "pandas": "pandas>=1.5.0,<3",
        "numpy": "numpy>=1.23.2,<3",
        "scipy": "scipy>=1.9.2,<2",
        "pydantic": "pydantic>=2.0.0,<3",
        "jinja2": "jinja2>=3.0.0,<4",
        "pyyaml": "pyyaml>=6.0,<7",
        "jsonschema": "jsonschema>=4.0.0,<5",
    }
    assert core == expected_core
    assert "tabulate" not in core
    assert "statsmodels" not in core
    # Every core dependency must declare an upper major-version cap
    for dep_name, dep_spec in core.items():
        assert re.search(
            r"<\s*\d+", dep_spec
        ), f"Core dependency {dep_name!r} lacks upper cap: {dep_spec!r}"

    # tabulate must not remain in any optional extra either
    for extra_name, extra_specs in extras.items():
        extra_map = _parse_req_map(extra_specs)
        assert "tabulate" not in extra_map, f"tabulate found in extra [{extra_name}]"

    # [legacy] extra has been retired; statsmodels lives solely under [research]
    assert "legacy" not in extras

    # [cloud] trimmed to litellm only with major cap
    cloud = _parse_req_map(extras["cloud"])
    assert cloud == {"litellm": "litellm>=1.0.0,<2"}
    for dep_name, dep_spec in cloud.items():
        assert re.search(
            r"<\s*\d+", dep_spec
        ), f"[cloud] dependency {dep_name!r} lacks upper cap: {dep_spec!r}"

    # [research] holds HTTP/env + archival Paper-1 statsmodels deps; [dev] holds testing/lint/typing/security tools
    research = _parse_req_map(extras["research"])
    assert set(research.keys()) == {"requests", "httpx", "python-dotenv", "statsmodels"}
    assert research["statsmodels"] == "statsmodels>=0.14.0,<1"
    dev = _parse_req_map(extras["dev"])
    for research_only in ("requests", "httpx", "python-dotenv"):
        assert research_only not in dev
    for dev_tool in (
        "pytest",
        "pytest-cov",
        "black",
        "isort",
        "flake8",
        "pyflakes",
        "mypy",
        "types-pyyaml",
        "types-jsonschema",
        "pandas-stubs",
        "bandit",
        "pip-audit",
    ):
        assert dev_tool in dev

    # [deepeval] floor & upper cap preserved
    deepeval = _parse_req_map(extras["deepeval"])
    assert deepeval == {"deepeval": "deepeval>=4.2.0,<5"}
    for dep_name, dep_spec in deepeval.items():
        assert re.search(
            r"<\s*\d+", dep_spec
        ), f"[deepeval] dependency {dep_name!r} lacks upper cap: {dep_spec!r}"

    # [viz] holds capped matplotlib
    viz = _parse_req_map(extras["viz"])
    assert viz == {"matplotlib": "matplotlib>=3.3.0,<4"}


def test_manifest_in_includes_py_typed_and_skill():
    manifest_text = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "prompt_prism/py.typed" in manifest_text
    assert "recursive-include skills *" in manifest_text
    assert "recursive-include .claude-plugin *.json" in manifest_text
    assert "recursive-include .agents/skills *" in manifest_text
    assert "recursive-include prompt_prism/agent/fixtures *" in manifest_text


def test_pytest_config_preserved_without_pytest_ini():
    assert not (REPO_ROOT / "pytest.ini").exists()
    pyproject = _load_pyproject()
    pytest_opts = pyproject["tool"]["pytest"]["ini_options"]
    assert pytest_opts["pythonpath"] == ["."]
    assert pytest_opts["testpaths"] == ["tests"]
    assert "error::RuntimeWarning" in pytest_opts.get("filterwarnings", [])
    marker_names = {entry.split(":", 1)[0].strip() for entry in pytest_opts["markers"]}
    assert {
        "research",
        "slow",
        "requires_local_data",
        "viz",
        "deepeval",
        "live_provider",
    }.issubset(marker_names)
    assert "legacy" not in marker_names

    cov_run = pyproject["tool"]["coverage"]["run"]
    assert cov_run["branch"] is True
    assert cov_run["source"] == ["prompt_prism"]


def test_ci_and_publish_workflows_valid_and_classifiers_match():
    pyproject = _load_pyproject()
    ci = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    publish = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "publish.yml").read_text(
            encoding="utf-8"
        )
    )

    assert isinstance(ci, dict) and "jobs" in ci
    assert isinstance(publish, dict) and "jobs" in publish

    # CI defines all required v2.3.0 jobs
    ci_jobs = ci["jobs"]
    required_ci_jobs = {
        "core-minimal",
        "core-tests",
        "extras",
        "research-tests",
        "typecheck",
        "security",
        "benchmarks-verify",
    }
    assert required_ci_jobs.issubset(ci_jobs.keys())

    # All GitHub Actions references in ci.yml and publish.yml are pinned to 40-hex commit SHAs
    sha_pin_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for wf_name, wf_doc in (("ci.yml", ci), ("publish.yml", publish)):
        for job_id, job_cfg in wf_doc["jobs"].items():
            for step in job_cfg.get("steps", []):
                uses = step.get("uses")
                if uses:
                    assert sha_pin_re.match(
                        uses
                    ), f"{wf_name}:{job_id} action is not SHA-pinned: {uses!r}"

    # Python version classifiers in pyproject.toml match ci.yml matrix exactly
    ci_matrix = ci_jobs["core-tests"]["strategy"]["matrix"]["python-version"]
    classifier_versions = []
    for clf in pyproject["project"]["classifiers"]:
        match = re.match(r"^Programming Language :: Python :: (3\.\d+)$", clf)
        if match:
            classifier_versions.append(match.group(1))
    assert classifier_versions == ci_matrix == ["3.11", "3.12", "3.13"]

    # core-minimal installs only .[dev], lints benchmarks/scripts, checks import purity, and uses marker discovery
    minimal_runs = "\n".join(
        step.get("run", "") for step in ci_jobs["core-minimal"]["steps"]
    )
    assert 'pip install -e ".[dev]"' in minimal_runs
    assert "matplotlib" in minimal_runs and "statsmodels" in minimal_runs
    assert "benchmarks scripts" in minimal_runs
    assert "not viz and not deepeval and not live_provider" in minimal_runs
    assert "not legacy" not in minimal_runs
    assert "--strict-markers" in minimal_runs

    # core-tests enforces >= 90% branch-enabled coverage floor, writes step summary, and uploads coverage.xml
    core_tests_runs = "\n".join(
        step.get("run", "") for step in ci_jobs["core-tests"]["steps"]
    )
    assert ",legacy" not in core_tests_runs
    assert "--cov-branch" in core_tests_runs
    assert "--cov-fail-under=90" in core_tests_runs
    assert "GITHUB_STEP_SUMMARY" in core_tests_runs
    assert "benchmarks scripts" in core_tests_runs
    assert any(
        "upload-artifact" in step.get("uses", "")
        and step.get("with", {}).get("path") == "coverage.xml"
        for step in ci_jobs["core-tests"]["steps"]
    )

    # typecheck runs repo-wide mypy --strict on prompt_prism and a downstream consumer mypy --strict check
    typecheck_runs = "\n".join(
        step.get("run", "") for step in ci_jobs["typecheck"]["steps"]
    )
    assert "mypy prompt_prism" in typecheck_runs
    assert "mypy --strict prompt_prism" in typecheck_runs

    # security runs bandit and pip-audit
    security_runs = "\n".join(
        step.get("run", "") for step in ci_jobs["security"]["steps"]
    )
    assert "bandit -c pyproject.toml -r prompt_prism" in security_runs
    assert "pip-audit" in security_runs

    # benchmarks-verify checks committed benchmarks and Paper 2 tables offline
    bench_runs = "\n".join(
        step.get("run", "") for step in ci_jobs["benchmarks-verify"]["steps"]
    )
    assert "benchmarks/real_agent_audit/verify_all.py" in bench_runs
    assert "research/analysis/regenerate_paper2_tables.py --check" in bench_runs

    # extras installs all extras and checks 0 skipped
    extras_runs = "\n".join(step.get("run", "") for step in ci_jobs["extras"]["steps"])
    assert "deepeval" in extras_runs and "cloud" in extras_runs
    assert "skipped == 0" in extras_runs
    assert "examples/deepeval_golden_dataset_optimization.py" in extras_runs

    # research-tests runs tests/research with [research] extra
    research_runs = "\n".join(
        step.get("run", "") for step in ci_jobs["research-tests"]["steps"]
    )
    assert "research" in research_runs
    assert "pytest tests/research" in research_runs

    # publish.yml build job checks release tag == v<version> and runs pytest on built wheel before upload
    build_steps = publish["jobs"]["build"]["steps"]
    tag_steps = [
        s
        for s in build_steps
        if s.get("if") == "github.event_name == 'release'"
        and "github.ref_name" in str(s.get("env", "")) + str(s.get("run", ""))
    ]
    assert tag_steps, "publish.yml must verify release tag matches installed version"

    step_names_and_runs = [
        (s.get("name", ""), s.get("run", ""), s.get("uses", "")) for s in build_steps
    ]
    upload_idx = next(
        i
        for i, (_, _, uses) in enumerate(step_names_and_runs)
        if "upload-artifact" in uses
    )
    pytest_indices = [
        i for i, (_, run, _) in enumerate(step_names_and_runs) if "pytest" in run
    ]
    assert pytest_indices and all(
        idx < upload_idx for idx in pytest_indices
    ), "publish.yml must run pytest against the built wheel before uploading artifacts"

    all_build_runs = "\n".join(run for _, run, _ in step_names_and_runs)
    assert "/tmp/wheel-test" in all_build_runs
    assert "pyflakes prompt_prism tests" in all_build_runs
    assert "twine check" in all_build_runs
    assert "python -m build" in all_build_runs
    assert "prism --version" in all_build_runs
    assert "python -m prompt_prism --version" in all_build_runs
    assert '-o pythonpath=""' in all_build_runs
    assert "not viz and not deepeval and not live_provider" in all_build_runs
    assert "not legacy" not in all_build_runs
    assert 'prism design --factors 5 --plan "2(5-1)V"' in all_build_runs
    assert "exp.diagnose" in all_build_runs
    assert "prompt_prism.agent" in all_build_runs
    assert (
        "python scripts/release_check.py --check-dist dist --verify-benchmarks"
        in all_build_runs
    )
    rel_check_indices = [
        i
        for i, (_, run, _) in enumerate(step_names_and_runs)
        if "scripts/release_check.py" in run
    ]
    assert rel_check_indices and all(
        idx < upload_idx for idx in rel_check_indices
    ), "publish.yml must run scripts/release_check.py before uploading artifacts"

    # Trusted Publishing job configuration (SHA-pinned pypa/gh-action-pypi-publish)
    pub_pypi = publish["jobs"]["publish-pypi"]
    assert pub_pypi["environment"]["name"] == "pypi"
    assert pub_pypi["permissions"]["id-token"] == "write"
    assert any(
        s.get("uses", "").startswith("pypa/gh-action-pypi-publish@")
        for s in pub_pypi["steps"]
    )


def test_agent_subpackage_packaged_and_lazy_exports():
    pyproject = _load_pyproject()
    find_cfg = pyproject["tool"]["setuptools"]["packages"]["find"]
    discovered = setuptools.find_packages(
        where=str(REPO_ROOT / find_cfg["where"][0]),
        include=find_cfg["include"],
    )
    assert "prompt_prism.agent" in discovered

    expected_submodules = (
        "__init__.py",
        "errors.py",
        "models.py",
        "workspace.py",
        "runner.py",
        "stats.py",
        "importers.py",
    )
    for fname in expected_submodules:
        assert (
            REPO_ROOT / "prompt_prism" / "agent" / fname
        ).is_file(), f"Missing {fname}"

    manifest_text = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "recursive-include prompt_prism *.py" in manifest_text

    # Import purity: importing prompt_prism.agent must not eagerly import litellm, matplotlib, statsmodels, or pandas
    script = (
        "import sys, prompt_prism.agent as a; "
        "assert 'litellm' not in sys.modules; "
        "assert 'matplotlib' not in sys.modules; "
        "assert 'statsmodels' not in sys.modules; "
        "assert 'pandas' not in sys.modules; "
        "missing = [n for n in a.__all__ if not hasattr(a, n)]; "
        "assert not missing, f'Missing lazy exports: {missing}'; "
        "assert 'litellm' not in sys.modules and 'matplotlib' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_codegraph_gitignored_and_rejected_by_release_check(tmp_path: Path):
    """Ensure ``.codegraph/`` is gitignored and blocked from built wheels & sdists."""
    import importlib.util
    import tarfile
    import zipfile

    gitignore_lines = [
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]
    assert ".codegraph/" in gitignore_lines
    assert "graphify-out/" in gitignore_lines

    spec = importlib.util.spec_from_file_location(
        "prompt_prism_release_check_pkg_test",
        REPO_ROOT / "scripts" / "release_check.py",
    )
    assert spec is not None and spec.loader is not None
    rc_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc_mod)

    assert ".codegraph" in rc_mod.FORBIDDEN_SEGMENTS

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()

    bad_whl = dist_dir / "prompt_prism-3.2.0-py3-none-any.whl"
    with zipfile.ZipFile(bad_whl, "w") as zf:
        for member in rc_mod.WHEEL_REQUIRED_PATHS:
            zf.writestr(member, "ok")
        zf.writestr(".codegraph/index.json", "{}")
        zf.writestr("prompt_prism/.codegraph/cache.meta", "bad")

    bad_sdist = dist_dir / "prompt_prism-3.2.0.tar.gz"
    with tarfile.open(bad_sdist, "w:gz") as tf:
        tmp_f = tmp_path / "member.txt"
        tmp_f.write_text("ok", encoding="utf-8")
        for member in rc_mod.SDIST_REQUIRED_PATHS:
            tf.add(tmp_f, arcname=f"prompt_prism-3.2.0/{member}")
        tf.add(tmp_f, arcname="prompt_prism-3.2.0/.codegraph/symbols.json")

    res = rc_mod.check_dist(dist_dir)
    assert res["ok"] is False
    by_kind = {a["kind"]: a for a in res["artifacts"]}
    assert by_kind["wheel"]["ok"] is False
    assert {c["path"] for c in by_kind["wheel"]["contaminated"]} == {
        ".codegraph/index.json",
        "prompt_prism/.codegraph/cache.meta",
    }
    assert all(
        c["reason"] == "forbidden directory '.codegraph'"
        for c in by_kind["wheel"]["contaminated"]
    )
    assert by_kind["sdist"]["ok"] is False
    assert by_kind["sdist"]["contaminated"] == [
        {
            "path": ".codegraph/symbols.json",
            "reason": "forbidden directory '.codegraph'",
        }
    ]


def test_pypi_readme_packaged_and_sanitizer_safe():
    """Ensure PyPI uses docs/pypi_readme.md with zero relative links or stripped tags."""
    pyproject = _load_pyproject()
    assert pyproject["project"]["readme"] == "docs/pypi_readme.md"

    pypi_readme = REPO_ROOT / "docs" / "pypi_readme.md"
    assert pypi_readme.is_file()

    manifest_text = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "include docs/pypi_readme.md" in manifest_text

    text = pypi_readme.read_text(encoding="utf-8")
    # PyPI strips <picture>/<source> and does not render Mermaid
    assert "<picture" not in text.lower()
    assert "<source" not in text.lower()
    assert "```mermaid" not in text.lower()

    # Every Markdown link or image outside fenced code blocks must use an absolute https:// URL
    in_fence = False
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in link_re.finditer(line):
            url = match.group(1)
            assert url.startswith(
                "https://"
            ), f"docs/pypi_readme.md:{lineno} contains non-absolute URL: {url!r}"

    # Sidebar URLs and Trove classifiers configured for rich PyPI metadata
    urls = pyproject["project"]["urls"]
    for key in (
        "Homepage",
        "Documentation",
        "Repository",
        "Changelog",
        "Issues",
        "Paper",
        "Benchmarks",
    ):
        assert key in urls and urls[key].startswith("https://")
    assert "Typing :: Typed" in pyproject["project"]["classifiers"]
