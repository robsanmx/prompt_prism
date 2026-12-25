"""Zero-SDK multi-framework trace and surface adapters for ``prompt_prism.agent``."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .base import (
    SurfaceAdapter,
    TraceAdapter,
    list_surface_adapters,
    list_trace_adapters,
    register_surface_adapter,
    register_trace_adapter,
    resolve_surface_adapter,
    resolve_trace_adapter,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # adk.py
    "ADK_ROUTING_TOOL_NAMES": (".adk", "ADK_ROUTING_TOOL_NAMES"),
    "ADK_TRANSFER_ARG_KEYS": (".adk", "ADK_TRANSFER_ARG_KEYS"),
    "ADKTraceAdapter": (".adk", "ADKTraceAdapter"),
    "ADKSurfaceAdapter": (".adk", "ADKSurfaceAdapter"),
    "import_adk_traces": (".adk", "import_adk_traces"),
    "lock_adk_routing_spans": (".adk", "lock_adk_routing_spans"),
    # langgraph.py
    "LangGraphTraceAdapter": (".langgraph", "LangGraphTraceAdapter"),
    "LangMemSurfaceAdapter": (".langgraph", "LangMemSurfaceAdapter"),
    "import_langgraph_traces": (".langgraph", "import_langgraph_traces"),
    "export_store_snapshot": (".langgraph", "export_store_snapshot"),
    "apply_verified_store_patch": (".langgraph", "apply_verified_store_patch"),
    # agentforce.py
    "AgentforceTraceAdapter": (".agentforce", "AgentforceTraceAdapter"),
    "AgentforceXMLSurfaceAdapter": (".agentforce", "AgentforceXMLSurfaceAdapter"),
    "AgentforceSandboxCallable": (".agentforce", "AgentforceSandboxCallable"),
    "AgentforceSandboxClient": (".agentforce", "AgentforceSandboxClient"),
    "import_agentforce_stdm": (".agentforce", "import_agentforce_stdm"),
    "export_agentforce_testing_center": (
        ".agentforce",
        "export_agentforce_testing_center",
    ),
    "validate_agentforce_xml": (".agentforce", "validate_agentforce_xml"),
}

if TYPE_CHECKING:
    from .adk import (
        ADK_ROUTING_TOOL_NAMES,
        ADK_TRANSFER_ARG_KEYS,
        ADKSurfaceAdapter,
        ADKTraceAdapter,
        import_adk_traces,
        lock_adk_routing_spans,
    )
    from .agentforce import (
        AgentforceSandboxCallable,
        AgentforceSandboxClient,
        AgentforceTraceAdapter,
        AgentforceXMLSurfaceAdapter,
        export_agentforce_testing_center,
        import_agentforce_stdm,
        validate_agentforce_xml,
    )
    from .langgraph import (
        LangGraphTraceAdapter,
        LangMemSurfaceAdapter,
        apply_verified_store_patch,
        export_store_snapshot,
        import_langgraph_traces,
    )

__all__ = [
    # base.py
    "TraceAdapter",
    "SurfaceAdapter",
    "register_trace_adapter",
    "register_surface_adapter",
    "resolve_trace_adapter",
    "resolve_surface_adapter",
    "list_trace_adapters",
    "list_surface_adapters",
    # adk.py
    "ADK_ROUTING_TOOL_NAMES",
    "ADK_TRANSFER_ARG_KEYS",
    "ADKTraceAdapter",
    "ADKSurfaceAdapter",
    "import_adk_traces",
    "lock_adk_routing_spans",
    # langgraph.py
    "LangGraphTraceAdapter",
    "LangMemSurfaceAdapter",
    "import_langgraph_traces",
    "export_store_snapshot",
    "apply_verified_store_patch",
    # agentforce.py
    "AgentforceTraceAdapter",
    "AgentforceXMLSurfaceAdapter",
    "AgentforceSandboxCallable",
    "AgentforceSandboxClient",
    "import_agentforce_stdm",
    "export_agentforce_testing_center",
    "validate_agentforce_xml",
]

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name in _LAZY_EXPORTS:
            module_name, attr_name = _LAZY_EXPORTS[name]
            value = getattr(importlib.import_module(module_name, __name__), attr_name)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
