"""Static AST architecture-invariant tests for ``prompt_prism`` (ADR-0001).

Runs with stdlib ``ast`` only (zero optional dependencies; safe in ``core-minimal``)
and enforces:
  1. Zero subpackage import cycles across ``prompt_prism`` (Tarjan SCC + Kahn toposort).
  2. Strict acyclic layering boundaries (see ``docs/adr/0001-dual-facade-over-shared-core.md``).
  3. Zero ``statsmodels`` or retired Gen-1 module imports anywhere in ``prompt_prism/``.
  4. Zero duplicate ``def _is_retryable*`` helpers outside ``prompt_prism/core/retry.py``.
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Set, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PRISM_ROOT = REPO_ROOT / "prompt_prism"
ADR_0001_PATH = REPO_ROOT / "docs" / "adr" / "0001-dual-facade-over-shared-core.md"

EXPECTED_SUBPACKAGES: frozenset[str] = frozenset(
    {
        "core",
        "design",
        "template",
        "evaluation",
        "runner",
        "analysis",
        "visualization",
        "testgen",
        "agent",
        "cli",
    }
)

RETIRED_MODULE_PREFIXES: tuple[str, ...] = (
    "statsmodels",
    "prompt_prism.analysis.anova",
    "prompt_prism.analysis.effects",
    "prompt_prism.analysis.optimizer",
    "prompt_prism.reporting",
)

RETIRED_REPO_PATHS: tuple[str, ...] = (
    "prompt_prism/analysis/anova.py",
    "prompt_prism/analysis/effects.py",
    "prompt_prism/analysis/optimizer.py",
    "prompt_prism/reporting",
)

CLIENT_LOADER_SYMBOLS: frozenset[str] = frozenset(
    {
        "load_client_from_spec",
        "resolve_cli_client",
        "LiteLLMClient",
        "CallableLLM",
    }
)


def _discover_subpackages(pkg_root: Path) -> Set[str]:
    """Return all top-level Python subpackage directories under ``pkg_root``."""
    return {
        entry.name
        for entry in pkg_root.iterdir()
        if entry.is_dir()
        and not entry.name.startswith("_")
        and (entry / "__init__.py").is_file()
    }


def _resolve_import_from(
    file_path: Path, pkg_root: Path, node: ast.ImportFrom
) -> Tuple[str, List[str]]:
    """Resolve an ``ast.ImportFrom`` (absolute or relative at any depth) to canonical module names.

    Returns ``(base_module, candidate_modules)`` where ``candidate_modules`` includes
    ``base_module`` plus ``f"{base_module}.{alias.name}"`` for every imported name so
    both ``from prompt_prism.analysis import anova`` and ``from . import core`` are
    captured accurately.
    """
    rel_parts = file_path.relative_to(pkg_root).parts
    if node.level > 0:
        pkg_parts = ["prompt_prism", *rel_parts[:-1]]
        ascend = node.level - 1
        if ascend > len(pkg_parts):
            base_parts: List[str] = []
        elif ascend == 0:
            base_parts = list(pkg_parts)
        else:
            base_parts = list(pkg_parts[:-ascend])
        if node.module:
            base_parts.extend(node.module.split("."))
        base_mod = ".".join(base_parts)
    else:
        base_mod = node.module or ""

    candidates: List[str] = []
    if base_mod:
        candidates.append(base_mod)
    for alias in node.names:
        if alias.name == "*":
            continue
        if base_mod:
            candidates.append(f"{base_mod}.{alias.name}")
        else:
            candidates.append(alias.name)
    return base_mod, candidates


def _extract_target_subpackages(
    module_names: Iterable[str], known_subpackages: Set[str]
) -> Set[str]:
    """Extract referenced top-level ``prompt_prism.<subpackage>`` names."""
    targets: Set[str] = set()
    for mod in module_names:
        if not mod.startswith("prompt_prism."):
            continue
        parts = mod.split(".")
        if len(parts) >= 2 and parts[1] in known_subpackages:
            targets.add(parts[1])
    return targets


def _scan_package_ast(pkg_root: Path) -> Dict[str, object]:
    """Scan every ``.py`` file under ``pkg_root`` with stdlib ``ast`` only."""
    subpackages = _discover_subpackages(pkg_root)
    edges: Dict[str, Set[str]] = {sp: set() for sp in subpackages}
    edge_locations: Dict[Tuple[str, str], List[Tuple[str, int, str]]] = defaultdict(
        list
    )
    all_imports: List[Tuple[str, int, str, List[str], List[str]]] = []
    function_defs: List[Tuple[str, int, str]] = []

    for py_file in sorted(pkg_root.rglob("*.py")):
        rel_str = py_file.relative_to(pkg_root.parent).as_posix()
        rel_parts = py_file.relative_to(pkg_root).parts
        src_subpkg = (
            rel_parts[0] if len(rel_parts) > 1 and rel_parts[0] in subpackages else None
        )
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_str)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function_defs.append((rel_str, node.lineno, node.name))
            elif isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
                all_imports.append((rel_str, node.lineno, "", imported, imported))
                if src_subpkg is not None:
                    for tgt in _extract_target_subpackages(imported, subpackages):
                        if tgt != src_subpkg:
                            edges[src_subpkg].add(tgt)
                            edge_locations[(src_subpkg, tgt)].append(
                                (rel_str, node.lineno, ", ".join(imported))
                            )
            elif isinstance(node, ast.ImportFrom):
                base_mod, candidates = _resolve_import_from(py_file, pkg_root, node)
                names = [alias.name for alias in node.names]
                all_imports.append((rel_str, node.lineno, base_mod, names, candidates))
                if src_subpkg is not None:
                    for tgt in _extract_target_subpackages(candidates, subpackages):
                        if tgt != src_subpkg:
                            edges[src_subpkg].add(tgt)
                            edge_locations[(src_subpkg, tgt)].append(
                                (
                                    rel_str,
                                    node.lineno,
                                    base_mod or ", ".join(candidates),
                                )
                            )

    return {
        "subpackages": subpackages,
        "edges": edges,
        "edge_locations": dict(edge_locations),
        "all_imports": all_imports,
        "function_defs": function_defs,
    }


def _find_strongly_connected_components(
    graph: Mapping[str, Set[str]],
) -> List[List[str]]:
    """Compute Tarjan strongly connected components over a directed graph."""
    index = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    components: List[List[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in sorted(graph.get(node, set())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            comp: List[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                comp.append(member)
                if member == node:
                    break
            components.append(sorted(comp))

    for vertex in sorted(graph):
        if vertex not in indices:
            strongconnect(vertex)

    return components


def _topological_sort(graph: Mapping[str, Set[str]]) -> List[str]:
    """Return a Kahn topological ordering or raise ``ValueError`` if a cycle exists."""
    in_degree: Dict[str, int] = {node: 0 for node in graph}
    dependents: Dict[str, Set[str]] = {node: set() for node in graph}
    for src, targets in graph.items():
        for tgt in targets:
            if tgt not in in_degree:
                in_degree[tgt] = 0
                dependents[tgt] = set()
            dependents[tgt].add(src)
            in_degree[src] += 1

    queue: deque[str] = deque(sorted(n for n, deg in in_degree.items() if deg == 0))
    order: List[str] = []
    while queue:
        curr = queue.popleft()
        order.append(curr)
        for dep in sorted(dependents[curr]):
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(order) != len(in_degree):
        remaining = sorted(n for n, deg in in_degree.items() if deg > 0)
        raise ValueError(f"Import cycle detected among subpackages: {remaining}")
    return order


def _matches_prefix(module_name: str, prefix: str) -> bool:
    return module_name == prefix or module_name.startswith(f"{prefix}.")


def _find_retired_path_violations(target: Path) -> List[str]:
    """Return any live non-cache files at a retired repo path (tolerates stale ``__pycache__``)."""
    if not target.exists() and not target.is_symlink():
        return []
    if not target.is_dir() or target.is_symlink():
        return [target.as_posix()]
    violations: List[str] = []
    for entry in sorted(target.rglob("*")):
        if entry.is_dir() and not entry.is_symlink():
            continue
        rel_parts = entry.relative_to(target).parts
        if "__pycache__" in rel_parts and entry.suffix in {".pyc", ".pyo"}:
            continue
        violations.append(entry.as_posix())
    return violations


def test_subpackage_import_graph_is_strictly_acyclic() -> None:
    """Every subpackage under ``prompt_prism/`` must form a cycle-free DAG."""
    scan = _scan_package_ast(PROMPT_PRISM_ROOT)
    subpackages: Set[str] = scan["subpackages"]  # type: ignore[assignment]
    edges: Dict[str, Set[str]] = scan["edges"]  # type: ignore[assignment]
    edge_locations: Dict[Tuple[str, str], List[Tuple[str, int, str]]] = scan[
        "edge_locations"
    ]  # type: ignore[assignment]

    assert EXPECTED_SUBPACKAGES.issubset(
        subpackages
    ), f"Missing expected subpackages: {sorted(EXPECTED_SUBPACKAGES - subpackages)}"

    cyclic_sccs = [
        scc for scc in _find_strongly_connected_components(edges) if len(scc) > 1
    ]
    assert not cyclic_sccs, (
        f"Subpackage import cycle(s) detected: {cyclic_sccs}; "
        f"edge details={edge_locations}"
    )

    topo_order = _topological_sort(edges)
    assert set(topo_order) == subpackages
    # Layer 0 ``core`` must always appear before every subpackage that depends on it.
    assert topo_order.index("core") == 0 or all(
        "core" not in edges[sp] for sp in topo_order[: topo_order.index("core")]
    )


def test_strict_layering_boundaries() -> None:
    """Enforce ADR-0001 strict acyclic layering across all ``prompt_prism`` subpackages."""
    scan = _scan_package_ast(PROMPT_PRISM_ROOT)
    edges: Dict[str, Set[str]] = scan["edges"]  # type: ignore[assignment]
    edge_locations: Dict[Tuple[str, str], List[Tuple[str, int, str]]] = scan[
        "edge_locations"
    ]  # type: ignore[assignment]
    all_imports: List[Tuple[str, int, str, List[str], List[str]]] = scan[
        "all_imports"
    ]  # type: ignore[assignment]

    # 1. Layer 0: ``core`` never imports any higher subpackage.
    assert edges["core"] == set(), (
        f"prompt_prism.core must not import higher subpackages, found {edges['core']}: "
        f"{[edge_locations[('core', t)] for t in sorted(edges['core'])]}"
    )

    # 2. Layer 1 (design, template, evaluation): never import runner/analysis/visualization/agent/testgen/cli.
    forbidden_for_layer1 = {
        "runner",
        "analysis",
        "visualization",
        "testgen",
        "agent",
        "cli",
    }
    for sp in ("design", "template", "evaluation"):
        violations = edges[sp] & forbidden_for_layer1
        assert not violations, (
            f"prompt_prism.{sp} violated Layer-1 boundary by importing {sorted(violations)}: "
            f"{[edge_locations[(sp, t)] for t in sorted(violations)]}"
        )

    # 3. Layer 2 (runner, analysis): never import higher facades, visualization, testgen, or cli.
    forbidden_for_runner = {"analysis", "visualization", "testgen", "agent", "cli"}
    assert not (
        edges["runner"] & forbidden_for_runner
    ), f"prompt_prism.runner violated Layer-2 boundary: {sorted(edges['runner'] & forbidden_for_runner)}"
    forbidden_for_analysis = {"runner", "visualization", "testgen", "agent", "cli"}
    assert not (
        edges["analysis"] & forbidden_for_analysis
    ), f"prompt_prism.analysis violated Layer-2 boundary: {sorted(edges['analysis'] & forbidden_for_analysis)}"

    # 4. Layer 3 (agent, testgen, visualization): enforce dual-facade separation and CLI independence.
    forbidden_for_agent = {"cli", "template", "testgen", "visualization"}
    assert not (edges["agent"] & forbidden_for_agent), (
        f"prompt_prism.agent violated dual-facade boundary by importing "
        f"{sorted(edges['agent'] & forbidden_for_agent)}: "
        f"{[edge_locations[('agent', t)] for t in sorted(edges['agent'] & forbidden_for_agent)]}"
    )
    assert not (edges["testgen"] & {"agent", "analysis", "visualization", "cli"})
    assert not (edges["visualization"] & {"runner", "testgen", "agent", "cli"})

    # 5. No subpackage under prompt_prism/<subpkg> may import the root ``experiment`` facade.
    experiment_imports = [
        (rel_file, lineno, cand)
        for rel_file, lineno, _base, _names, cands in all_imports
        if rel_file.startswith("prompt_prism/") and len(Path(rel_file).parts) >= 3
        for cand in cands
        if _matches_prefix(cand, "prompt_prism.experiment")
    ]
    assert (
        not experiment_imports
    ), f"Subpackages must not import root facade prompt_prism.experiment: {experiment_imports}"

    # 6. CLI must never import ``testgen`` for client loading (must route through ``runner.loader``).
    cli_testgen_client_violations: List[Tuple[str, int, str, List[str]]] = []
    cli_client_loader_imports: List[Tuple[str, int, List[str]]] = []
    for rel_file, lineno, base_mod, names, cands in all_imports:
        if not rel_file.startswith("prompt_prism/cli/"):
            continue
        touches_testgen = any(_matches_prefix(c, "prompt_prism.testgen") for c in cands)
        if rel_file == "prompt_prism/cli/client_loader.py":
            cli_client_loader_imports.append((rel_file, lineno, cands))
            if touches_testgen:
                cli_testgen_client_violations.append(
                    (rel_file, lineno, base_mod, names)
                )
        elif touches_testgen and (set(names) & CLIENT_LOADER_SYMBOLS):
            cli_testgen_client_violations.append((rel_file, lineno, base_mod, names))

    assert not cli_testgen_client_violations, (
        "CLI must resolve LLM clients via prompt_prism.runner.loader, never prompt_prism.testgen: "
        f"{cli_testgen_client_violations}"
    )
    assert any(
        _matches_prefix(c, "prompt_prism.runner.loader")
        for _, _, cands in cli_client_loader_imports
        for c in cands
    ), "prompt_prism/cli/client_loader.py must delegate to prompt_prism.runner.loader"


def test_zero_statsmodels_or_retired_gen1_imports() -> None:
    """No file in ``prompt_prism/`` may import ``statsmodels`` or retired Gen-1 modules."""
    scan = _scan_package_ast(PROMPT_PRISM_ROOT)
    all_imports: List[Tuple[str, int, str, List[str], List[str]]] = scan[
        "all_imports"
    ]  # type: ignore[assignment]

    violations: List[Tuple[str, int, str]] = []
    for rel_file, lineno, _base, _names, cands in all_imports:
        for cand in cands:
            if any(
                _matches_prefix(cand, retired) for retired in RETIRED_MODULE_PREFIXES
            ):
                violations.append((rel_file, lineno, cand))

    assert (
        not violations
    ), f"Found forbidden statsmodels or retired Gen-1 imports in prompt_prism/: {violations}"

    for rel_path in RETIRED_REPO_PATHS:
        violations = _find_retired_path_violations(REPO_ROOT / rel_path)
        assert (
            not violations
        ), f"Retired Gen-1 artifact must not contain non-cache files: {rel_path} -> {violations}"


def test_zero_duplicate_is_retryable_functions_outside_core_retry() -> None:
    """Retryability predicates must live exclusively in ``prompt_prism/core/retry.py``."""
    scan = _scan_package_ast(PROMPT_PRISM_ROOT)
    function_defs: List[Tuple[str, int, str]] = scan[
        "function_defs"
    ]  # type: ignore[assignment]

    canonical_file = "prompt_prism/core/retry.py"
    duplicates = [
        (rel_file, lineno, name)
        for rel_file, lineno, name in function_defs
        if name.startswith(("_is_retryable", "is_retryable"))
        and rel_file != canonical_file
    ]
    assert (
        not duplicates
    ), f"Duplicate retryable helper(s) found outside {canonical_file}: {duplicates}"

    canonical_defs = [
        name
        for rel_file, _lineno, name in function_defs
        if rel_file == canonical_file and name == "is_retryable_response"
    ]
    assert canonical_defs == [
        "is_retryable_response"
    ], f"Expected canonical is_retryable_response in {canonical_file}"


def test_adr_0001_exists_and_references_shared_core_and_invariant_gate() -> None:
    """Verify ADR-0001 is present and documents the enforced dual-facade contract."""
    assert ADR_0001_PATH.is_file(), f"Missing ADR-0001 at {ADR_0001_PATH}"
    text = ADR_0001_PATH.read_text(encoding="utf-8")
    for required_token in (
        "Experiment",
        "PromptTemplate",
        "AgentAudit",
        "core/retry.py",
        "core/fs.py",
        "core/regex_safety.py",
        "core/tool_registry.py",
        "core/sqlite_kv.py",
        "analysis/_bounded_bounds.py",
        "runner/loader.py",
        "tests/test_architecture_invariants.py",
    ):
        assert (
            required_token in text
        ), f"ADR-0001 is missing required architectural reference: {required_token!r}"


def test_ast_invariant_detectors_catch_synthetic_violations() -> None:
    """Self-test proving cycle detection and nested relative-import resolution cannot silently pass."""
    cyclic_graph = {
        "core": {"runner"},
        "runner": {"analysis"},
        "analysis": {"core"},
        "design": {"core"},
    }
    cyclic_sccs = [
        scc for scc in _find_strongly_connected_components(cyclic_graph) if len(scc) > 1
    ]
    assert cyclic_sccs == [["analysis", "core", "runner"]]
    with pytest.raises(ValueError, match="Import cycle detected"):
        _topological_sort(cyclic_graph)

    # Nested package relative-import resolution (e.g. prompt_prism/cli/agent/init_plan.py)
    nested_file = PROMPT_PRISM_ROOT / "cli" / "agent" / "init_plan.py"
    parsed = ast.parse(
        "from ...agent.models import CampaignSpecV1\n" "from ...analysis import anova\n"
    )
    imp_agent, imp_anova = parsed.body[0], parsed.body[1]
    assert isinstance(imp_agent, ast.ImportFrom)
    assert isinstance(imp_anova, ast.ImportFrom)

    base_a, cands_a = _resolve_import_from(nested_file, PROMPT_PRISM_ROOT, imp_agent)
    assert base_a == "prompt_prism.agent.models"
    assert "prompt_prism.agent.models" in cands_a

    base_b, cands_b = _resolve_import_from(nested_file, PROMPT_PRISM_ROOT, imp_anova)
    assert base_b == "prompt_prism.analysis"
    assert "prompt_prism.analysis.anova" in cands_b


def test_retired_path_guard_tolerates_stale_pycache_and_rejects_live_files(
    tmp_path: Path,
) -> None:
    """Stale local ``__pycache__/*.pyc`` under retired dirs must pass while live files fail."""
    missing_dir = tmp_path / "reporting_missing"
    assert _find_retired_path_violations(missing_dir) == []

    stale_dir = tmp_path / "reporting"
    pycache = stale_dir / "__pycache__"
    pycache.mkdir(parents=True)
    assert _find_retired_path_violations(stale_dir) == []

    (pycache / "report.cpython-312.pyc").write_bytes(b"\x00\x00")
    assert _find_retired_path_violations(stale_dir) == []

    live_py = stale_dir / "report.py"
    live_py.write_text("# retired\n", encoding="utf-8")
    assert _find_retired_path_violations(stale_dir) == [live_py.as_posix()]
    live_py.unlink()

    sneaky_py = pycache / "sneaky.py"
    sneaky_py.write_text("# retired\n", encoding="utf-8")
    assert _find_retired_path_violations(stale_dir) == [sneaky_py.as_posix()]
    sneaky_py.unlink()

    non_cache = stale_dir / "README.txt"
    non_cache.write_text("leftover\n", encoding="utf-8")
    assert _find_retired_path_violations(stale_dir) == [non_cache.as_posix()]

    retired_file = tmp_path / "anova.py"
    retired_file.write_text("# retired\n", encoding="utf-8")
    assert _find_retired_path_violations(retired_file) == [retired_file.as_posix()]
