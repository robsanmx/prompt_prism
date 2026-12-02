"""Version metadata for prompt_prism."""

from __future__ import annotations

import importlib.metadata
import tomllib
from pathlib import Path

_FALLBACK_VERSION = "2.1.0"


def _version_from_pyproject() -> str | None:
    """Resolve package version from a sibling pyproject.toml in a source checkout."""
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if not pyproject_path.is_file():
        return None
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    project = data.get("project")
    if not isinstance(project, dict) or project.get("name") != "prompt-prism":
        return None
    declared = project.get("version")
    if isinstance(declared, str) and declared.strip():
        return declared.strip()
    return None


def _resolve_version() -> str:
    """Resolve package version from source pyproject.toml or installed metadata."""
    source_version = _version_from_pyproject()
    if source_version is not None:
        return source_version

    try:
        dist = importlib.metadata.distribution("prompt-prism")
        installed_version = importlib.metadata.version("prompt-prism")
    except importlib.metadata.PackageNotFoundError:
        return _FALLBACK_VERSION

    here = Path(__file__).resolve()
    try:
        dist_file = Path(str(dist.locate_file("prompt_prism/_version.py"))).resolve()
        if dist_file == here:
            return installed_version
    except Exception:
        pass
    return _FALLBACK_VERSION


__version__: str = _resolve_version()

__all__ = ["__version__"]
