"""Version metadata for prompt_prism."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

_FALLBACK_VERSION = "2.1.0"


def _resolve_version() -> str:
    """Resolve package version from importlib.metadata when installed at this path."""
    try:
        dist = distribution("prompt-prism")
        installed_version = version("prompt-prism")
    except PackageNotFoundError:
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
