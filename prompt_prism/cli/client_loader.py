"""Thin CLI wrapper around ``prompt_prism.testgen.loaders`` client resolution.

Preserves strict import-path hygiene (never mutates ``sys.path`` with CWD) and
supports explicit sampling ``temperature`` for LiteLLM ``--model`` backends.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..core.llm import LLMClient


def load_client_from_spec(spec: str) -> LLMClient:
    """Resolve ``module.path:callable_or_client`` without mutating ``sys.path``."""
    from ..testgen.loaders import load_client_from_spec as _load_client_from_spec

    return _load_client_from_spec(spec)


def resolve_cli_client(
    *,
    client_spec: Optional[str] = None,
    model: Optional[str] = None,
    role: str = "generator",
    temperature: Optional[float] = None,
) -> LLMClient:
    """Resolve ``--client`` or ``--model`` into an ``LLMClient`` with optional temperature.

    When ``model`` is supplied and ``temperature`` is provided, forwards ``temperature``
    directly to :class:`prompt_prism.runner.client.LiteLLMClient`.
    """
    if temperature is not None:
        if (
            isinstance(temperature, bool)
            or not math.isfinite(float(temperature))
            or float(temperature) < 0.0
        ):
            raise ValueError(
                f"temperature must be a finite number >= 0.0, got {temperature!r}."
            )

    from ..testgen.loaders import resolve_cli_client as _resolve_cli_client

    if client_spec or not model or temperature is None:
        return _resolve_cli_client(
            client_spec=client_spec,
            model=model,
            role=role,
        )

    from ..runner.client import LiteLLMClient

    return LiteLLMClient(model=str(model), temperature=float(temperature))


__all__ = ["load_client_from_spec", "resolve_cli_client"]
