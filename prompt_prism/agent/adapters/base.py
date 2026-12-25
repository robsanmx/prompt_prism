"""Zero-SDK adapter protocols and lazy registry for ``prompt_prism.agent.adapters``."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, runtime_checkable

from ..errors import AgentHarnessError, ErrorCode
from ..models import FactorSpec, ImmutableSpan, SurfaceType

if TYPE_CHECKING:
    from ..importers import ImportReport


@runtime_checkable
class TraceAdapter(Protocol):
    """Protocol for framework-specific trace/session importers producing ``ImportReport``."""

    name: str

    def can_handle(self, source: Path | str) -> bool:
        """Return ``True`` if ``source`` appears to be a supported trace export for this adapter."""
        ...

    def import_traces(
        self,
        source: Path | str,
        *,
        tools_path: Path | str | None = None,
        rules_path: Path | str | None = None,
        slice_id: str = "default",
        deduplicate: bool = True,
        out_dir: Path | str | None = None,
        holdout_fraction: float = 0.5,
        seed: int = 42,
    ) -> ImportReport:
        """Import framework traces into session-clustered ``CheckpointRecordV1`` records."""
        ...


@runtime_checkable
class SurfaceAdapter(Protocol):
    """Protocol for framework-specific editable surfaces (auto-slice, splice, payload, verify)."""

    surface_type: SurfaceType

    def auto_slice(
        self,
        rel_path: str,
        text: str,
        *,
        used_ids: set[str] | None = None,
        extra_lock_patterns: Sequence[str] | None = None,
    ) -> tuple[list[FactorSpec], list[ImmutableSpan]]:
        """Auto-slice a repository surface file into binary factors and locked immutable spans."""
        ...

    def splice(
        self,
        rel_path: str,
        base_text: str,
        factors: Sequence[FactorSpec],
        locks: Sequence[ImmutableSpan],
        levels: Mapping[str, int],
    ) -> str:
        """Apply PRUNE/ADD/REPLACE factor levels to ``base_text`` under locklist & conflict guards."""
        ...

    def build_payload(
        self,
        rel_path: str,
        modified_text: str,
        base_text: str | None,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """Inject or replace the surface inside copied Mode-A replay ``(messages, tools)``."""
        ...

    def infer_levels(
        self,
        factors: Sequence[FactorSpec],
        patched_text: str,
    ) -> dict[str, int]:
        """Infer ``{factor_id: 0 | 1}`` offline from patched file text for ``verify-promotion``."""
        ...


_TRACE_ADAPTERS: dict[str, TraceAdapter] = {}
_SURFACE_ADAPTERS: dict[SurfaceType, SurfaceAdapter] = {}

_BUILTIN_TRACE_SPECS: dict[str, tuple[str, str]] = {
    "adk": (".adk", "ADKTraceAdapter"),
    "langgraph": (".langgraph", "LangGraphTraceAdapter"),
    "agentforce": (".agentforce", "AgentforceTraceAdapter"),
}
_BUILTIN_SURFACE_SPECS: dict[SurfaceType, tuple[str, str]] = {
    SurfaceType.ADK_MEMORY_JSON: (".adk", "ADKSurfaceAdapter"),
    SurfaceType.LANGMEM_STORE_JSON: (".langgraph", "LangMemSurfaceAdapter"),
    SurfaceType.AGENTFORCE_XML: (".agentforce", "AgentforceXMLSurfaceAdapter"),
}


def register_trace_adapter(adapter: TraceAdapter) -> None:
    """Register a custom or built-in :class:`TraceAdapter` by normalized ``adapter.name``."""
    key = str(adapter.name).strip().lower()
    if not key:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "TraceAdapter.name must be a non-empty string.",
        )
    _TRACE_ADAPTERS[key] = adapter


def register_surface_adapter(adapter: SurfaceAdapter) -> None:
    """Register a custom or built-in :class:`SurfaceAdapter` by ``adapter.surface_type``."""
    st = (
        adapter.surface_type
        if isinstance(adapter.surface_type, SurfaceType)
        else SurfaceType(str(adapter.surface_type))
    )
    _SURFACE_ADAPTERS[st] = adapter


def _load_builtin_adapter(module_rel: str, cls_name: str) -> Any:
    mod = importlib.import_module(module_rel, __package__)
    cls = getattr(mod, cls_name)
    return cls()


def resolve_trace_adapter(name: str) -> TraceAdapter:
    """Resolve a registered or built-in :class:`TraceAdapter` by name (fail-closed)."""
    key = str(name).strip().lower()
    if key in _TRACE_ADAPTERS:
        return _TRACE_ADAPTERS[key]
    if key in _BUILTIN_TRACE_SPECS:
        module_rel, cls_name = _BUILTIN_TRACE_SPECS[key]
        try:
            adapter: TraceAdapter = _load_builtin_adapter(module_rel, cls_name)
        except (ImportError, AttributeError) as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Built-in trace adapter {key!r} is unavailable: {exc}",
                {"adapter": key},
            ) from exc
        _TRACE_ADAPTERS[key] = adapter
        return adapter
    supported = sorted(set(_TRACE_ADAPTERS) | set(_BUILTIN_TRACE_SPECS))
    raise AgentHarnessError.from_code(
        ErrorCode.INVALID_SCHEMA,
        f"Unknown trace adapter {name!r}. Supported adapters: {supported}.",
        {"adapter": name, "supported": supported},
    )


def resolve_surface_adapter(
    surface_type: SurfaceType | str,
) -> SurfaceAdapter | None:
    """Resolve a registered or built-in :class:`SurfaceAdapter`, or ``None`` for core surfaces."""
    try:
        st = (
            surface_type
            if isinstance(surface_type, SurfaceType)
            else SurfaceType(str(surface_type))
        )
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Unsupported surface_type: {surface_type!r}.",
            {"surface_type": str(surface_type)},
        ) from exc
    if st in _SURFACE_ADAPTERS:
        return _SURFACE_ADAPTERS[st]
    if st in _BUILTIN_SURFACE_SPECS:
        module_rel, cls_name = _BUILTIN_SURFACE_SPECS[st]
        try:
            adapter: SurfaceAdapter = _load_builtin_adapter(module_rel, cls_name)
        except (ImportError, AttributeError) as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Built-in surface adapter for {st.value!r} is unavailable: {exc}",
                {"surface_type": st.value},
            ) from exc
        _SURFACE_ADAPTERS[st] = adapter
        return adapter
    return None


def list_trace_adapters() -> list[str]:
    """Return sorted names of all built-in and registered trace adapters."""
    return sorted(set(_TRACE_ADAPTERS) | set(_BUILTIN_TRACE_SPECS))


def list_surface_adapters() -> list[SurfaceType]:
    """Return all built-in and registered adapter-backed :class:`SurfaceType` values."""
    return sorted(
        set(_SURFACE_ADAPTERS) | set(_BUILTIN_SURFACE_SPECS),
        key=lambda st: st.value,
    )


__all__ = [
    "TraceAdapter",
    "SurfaceAdapter",
    "register_trace_adapter",
    "register_surface_adapter",
    "resolve_trace_adapter",
    "resolve_surface_adapter",
    "list_trace_adapters",
    "list_surface_adapters",
]
