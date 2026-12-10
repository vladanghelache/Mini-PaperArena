from __future__ import annotations

import re
from typing import List, Optional

import arxiv
from smolagents import Tool

import config

_ARXIV_ID_PATTERN = re.compile(r"^(?:arxiv\s*:\s*)?(\d{4}\.\d{4,5}(?:v\d+)?)$", re.IGNORECASE)


class ArxivSearchTool(Tool):

    name = "arxiv_search"
    description = (
        "Search the arXiv repository for scientific papers matching a query (title, author, "
        "arXiv ID, or topic). Returns title, authors, publication year, arXiv ID, and abstract "
        "(truncated to 600 characters)."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "Search query for arXiv (e.g., paper title, author name, or arXiv ID).",
        },
        "max_results": {
            "type": "integer",
            "description": "Maximum number of papers to return (default: 3).",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, query: str, max_results: Optional[int] = 3) -> str:
        try:
            if not query or not str(query).strip():
                return "ERROR [arxiv_search]: Parameter 'query' cannot be empty."

            limit = 3 if max_results is None else int(max_results)
            if limit <= 0:
                return "ERROR [arxiv_search]: Parameter 'max_results' must be a positive integer."
            limit = min(limit, 10)

            cleaned_query = str(query).strip()
            id_match = _ARXIV_ID_PATTERN.match(cleaned_query)

            client = arxiv.Client(page_size=limit, delay_seconds=1.0, num_retries=1)
            if id_match:
                search = arxiv.Search(id_list=[id_match.group(1)], max_results=1)
            else:
                search = arxiv.Search(
                    query=cleaned_query,
                    max_results=limit,
                    sort_by=arxiv.SortCriterion.Relevance,
                )

            results = list(client.results(search))
            if not results:
                return f"No arXiv papers found for query: '{query}'."

            max_abs = config.ARXIV_ABSTRACT_MAX_CHARS
            formatted: List[str] = []
            for idx, paper in enumerate(results, start=1):
                title = re.sub(r"\s+", " ", (paper.title or "").strip())
                authors = ", ".join(a.name for a in (paper.authors or [])[:6])
                if paper.authors and len(paper.authors) > 6:
                    authors += ", et al."
                year = paper.published.year if getattr(paper, "published", None) else "Unknown"
                short_id = (
                    paper.get_short_id()
                    if hasattr(paper, "get_short_id")
                    else str(getattr(paper, "entry_id", "")).rsplit("/", 1)[-1]
                )
                abstract = re.sub(r"\s+", " ", (paper.summary or "").strip())
                if len(abstract) > max_abs:
                    abstract = abstract[: max_abs - 3].rstrip() + "..."

                formatted.append(
                    f"{idx}. {title}\n"
                    f"   Authors: {authors}\n"
                    f"   Year: {year} | arXiv ID: {short_id}\n"
                    f"   Abstract: {abstract}"
                )

            return "\n\n".join(formatted)
        except Exception as exc:
            return f"ERROR [arxiv_search]: {exc}"
