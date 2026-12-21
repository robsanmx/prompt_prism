"""Canonical LLM client resolution for ``--client module:callable`` and ``--model`` backends."""

from __future__ import annotations

import importlib
import math
from typing import Any, Optional

from ..core.llm import CallableLLM, LLMClient
from .client import LiteLLMClient


def load_client_from_spec(spec: str) -> LLMClient:
    """Resolve a ``'module.path:callable_or_client'`` reference into an ``LLMClient``.

    Requires ``module.path`` to be importable from the normal Python module search
    path (installed package or ``PYTHONPATH``); does not mutate ``sys.path``.
    """
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(
            f"Invalid client spec {spec!r}; expected 'module.path:callable' "
            "(e.g. 'mypkg.clients:generator')."
        )
    module_name, attr_path = spec.split(":", 1)
    module_name = module_name.strip()
    attr_path = attr_path.strip()
    if not module_name or not attr_path:
        raise ValueError(
            f"Invalid client spec {spec!r}; expected non-empty 'module:callable'."
        )

    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Could not import client module '{module_name}' from spec {spec!r}: {exc}. "
            "Install the package or add its directory to PYTHONPATH "
            "(PromptPrism does not add the current working directory to sys.path)."
        ) from exc

    obj: Any = mod
    for part in attr_path.split("."):
        if not hasattr(obj, part):
            raise AttributeError(
                f"Attribute '{attr_path}' not found in module '{module_name}' (failed at '{part}')."
            )
        obj = getattr(obj, part)

    if isinstance(obj, LLMClient):
        return obj
    if isinstance(obj, type) and issubclass(obj, LLMClient):
        return obj()
    if callable(obj):
        return CallableLLM(obj)
    raise TypeError(
        f"Resolved client '{spec}' is neither an LLMClient instance nor a callable "
        f"(got {type(obj).__name__})."
    )


def resolve_cli_client(
    *,
    client_spec: Optional[str] = None,
    model: Optional[str] = None,
    role: str = "generator",
    temperature: Optional[float] = None,
) -> LLMClient:
    """Resolve ``--client module:callable`` or ``--model <name>`` into an ``LLMClient``.

    When ``model`` is supplied and ``temperature`` is provided, forwards ``temperature``
    directly to :class:`prompt_prism.runner.client.LiteLLMClient`.
    """
    if temperature is not None:
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or float(temperature) < 0.0
        ):
            raise ValueError(
                f"temperature must be a finite number >= 0.0, got {temperature!r}."
            )

    client_flag = "--tagger-client" if role == "tagger" else "--client"
    model_flag = "--tagger-model" if role == "tagger" else "--model"
    if client_spec and model:
        raise ValueError(
            f"Specify either {role} client ({client_flag}) or model ({model_flag}), not both."
        )
    if not client_spec and not model:
        raise ValueError(
            f"Must specify a {role} backend: pass {client_flag} module:callable "
            f"or {model_flag} <name> (requires 'prompt-prism[cloud]')."
        )
    if client_spec:
        return load_client_from_spec(client_spec)
    if temperature is not None:
        return LiteLLMClient(model=str(model), temperature=float(temperature))
    return LiteLLMClient(model=str(model))


__all__ = ["load_client_from_spec", "resolve_cli_client"]
