from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz
from rank_bm25 import BM25Okapi
from smolagents import Tool

import config

_PDF_INDEX_CACHE: Dict[Tuple[str, int, int, int, int], Tuple[List[Dict[str, Any]], BM25Okapi]] = {}


def clear_pdf_cache() -> None:
    _PDF_INDEX_CACHE.clear()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[^\W_]+(?:[.-][^\W_]+)*", text.lower(), flags=re.UNICODE)


def _chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    step = max(1, chunk_size - overlap)
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def _get_or_build_index(
    resolved_path: Path,
    chunk_size: int = config.PDF_CHUNK_SIZE,
    overlap: int = config.PDF_CHUNK_OVERLAP,
) -> Tuple[List[Dict[str, Any]], BM25Okapi]:
    resolved_abs = resolved_path.resolve()
    stat = resolved_abs.stat()
    cache_key = (str(resolved_abs), stat.st_mtime_ns, stat.st_size, chunk_size, overlap)
    if cache_key in _PDF_INDEX_CACHE:
        return _PDF_INDEX_CACHE[cache_key]

    chunks: List[Dict[str, Any]] = []
    with fitz.open(str(resolved_abs)) as doc:
        for page_idx in range(len(doc)):
            page_text = doc[page_idx].get_text("text") or ""
            for chunk_str in _chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
                chunks.append({"page": page_idx + 1, "text": chunk_str})

    if not chunks:
        raise ValueError(f"No extractable text found in PDF: {resolved_abs.name}")

    tokenized_corpus = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    stale_keys = [k for k in _PDF_INDEX_CACHE if k[0] == str(resolved_abs)]
    for sk in stale_keys:
        del _PDF_INDEX_CACHE[sk]

    _PDF_INDEX_CACHE[cache_key] = (chunks, bm25)
    return chunks, bm25


class PDFSearchTool(Tool):

    name = "pdf_search"
    description = (
        "Search for relevant text passages inside a scientific PDF file using BM25 lexical retrieval. "
        "Returns the top-k passages formatted with page numbers '[Page X] ...'."
    )
    inputs = {
        "pdf_path": {
            "type": "string",
            "description": "Path or filename of the PDF file (absolute, relative, or inside data/papers/).",
        },
        "query": {
            "type": "string",
            "description": "Search query keywords or phrase to retrieve relevant passages.",
        },
        "top_k": {
            "type": "integer",
            "description": "Maximum number of top matching passages to return (default: 4, max: 20).",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, pdf_path: str, query: str, top_k: Optional[int] = 4) -> str:
        try:
            if not pdf_path or not str(pdf_path).strip():
                return "ERROR [pdf_search]: Parameter 'pdf_path' cannot be empty."
            if not query or not str(query).strip():
                return "ERROR [pdf_search]: Parameter 'query' cannot be empty."

            k = 4 if top_k is None else int(top_k)
            if k <= 0:
                return "ERROR [pdf_search]: Parameter 'top_k' must be a positive integer."
            k = min(k, config.PDF_MAX_TOP_K)

            resolved = config.resolve_pdf_path(str(pdf_path).strip())
            if not resolved.is_file():
                return f"ERROR [pdf_search]: PDF file not found: '{pdf_path}'."
            if resolved.suffix.lower() != ".pdf":
                return f"ERROR [pdf_search]: File is not a PDF: '{resolved.name}'."

            chunks, bm25 = _get_or_build_index(resolved)
            query_tokens = _tokenize(str(query))
            if not query_tokens:
                return "ERROR [pdf_search]: Query contains no searchable tokens."

            scores = bm25.get_scores(query_tokens)
            max_score = max((float(s) for s in scores), default=0.0)
            if max_score <= 0.0:
                return f"No matching passages found for query '{query}' in '{resolved.name}'."

            ranked_indices = sorted(
                (i for i in range(len(chunks)) if float(scores[i]) > 0.0),
                key=lambda i: float(scores[i]),
                reverse=True,
            )
            top_indices = ranked_indices[: min(k, len(ranked_indices))]

            formatted_passages: List[str] = []
            for idx in top_indices:
                chunk = chunks[idx]
                formatted_passages.append(f"[Page {chunk['page']}] {chunk['text']}")

            return "\n\n---\n\n".join(formatted_passages)
        except Exception as exc:
            return f"ERROR [pdf_search]: {exc}"
