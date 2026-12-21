"""Thin CLI pass-through to :mod:`prompt_prism.runner.loader`.

Keeps top-level imports stdlib-only so CLI cold-start stays lightweight while
delegating all client/model resolution to a single canonical implementation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..core.llm import LLMClient


def load_client_from_spec(spec: str) -> LLMClient:
    """Resolve ``module.path:callable_or_client`` without mutating ``sys.path``."""
    from ..runner.loader import load_client_from_spec as _load_client_from_spec

    return _load_client_from_spec(spec)


def resolve_cli_client(
    *,
    client_spec: Optional[str] = None,
    model: Optional[str] = None,
    role: str = "generator",
    temperature: Optional[float] = None,
) -> LLMClient:
    """Resolve ``--client`` or ``--model`` into an ``LLMClient`` with optional temperature."""
    from ..runner.loader import resolve_cli_client as _resolve_cli_client

    return _resolve_cli_client(
        client_spec=client_spec,
        model=model,
        role=role,
        temperature=temperature,
    )


__all__ = ["load_client_from_spec", "resolve_cli_client"]
