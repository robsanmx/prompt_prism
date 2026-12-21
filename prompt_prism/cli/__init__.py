"""CLI package for ``prompt-prism``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .main import main as main

__all__ = ["main"]

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name == "main":
            from .main import main

            return main
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
