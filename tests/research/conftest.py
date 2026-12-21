"""Pytest configuration scoped strictly to ``tests/research/``.

Filters NumPy 2.x ``numpy.core.numeric`` deprecation warnings emitted when loading
historical ``Ys.pickle`` PromptEval matrices, without affecting non-research tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

_RESEARCH_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: List[pytest.Item]) -> None:
    marker = pytest.mark.filterwarnings(
        r"ignore:.*numpy\.core(\.numeric)?.*:DeprecationWarning"
    )
    for item in items:
        item_path = Path(str(getattr(item, "path", item.fspath))).resolve()
        if item_path.is_relative_to(_RESEARCH_DIR):
            item.add_marker(marker)
