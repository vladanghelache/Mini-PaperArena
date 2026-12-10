from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from smolagents import Tool

from tools.arxiv_search import ArxivSearchTool
from tools.code_executor import CodeExecutorTool
from tools.database_querier import DatabaseQuerierTool
from tools.pdf_search import PDFSearchTool
from tools.table_extractor import TableExtractorTool

TOOL_MAP: Dict[str, Tool] = {
    "pdf_search": PDFSearchTool(),
    "table_extractor": TableExtractorTool(),
    "database_querier": DatabaseQuerierTool(),
    "code_executor": CodeExecutorTool(),
    "arxiv_search": ArxivSearchTool(),
}


def get_tools(
    names: Optional[List[str]] = None,
    db_path: Optional[str | Path] = None,
) -> List[Tool]:
    active_map: Dict[str, Tool] = dict(TOOL_MAP)
    if db_path is not None:
        active_map["database_querier"] = DatabaseQuerierTool(db_path=db_path)

    if names is None:
        return list(active_map.values())

    selected: List[Tool] = []
    seen: set[str] = set()
    for name in names:
        key = str(name).strip()
        if key not in active_map:
            valid = ", ".join(active_map.keys())
            raise KeyError(f"Unknown tool '{key}'. Available tools: {valid}")
        if key not in seen:
            selected.append(active_map[key])
            seen.add(key)
    return selected


__all__ = [
    "TOOL_MAP",
    "get_tools",
    "PDFSearchTool",
    "TableExtractorTool",
    "DatabaseQuerierTool",
    "CodeExecutorTool",
    "ArxivSearchTool",
]
