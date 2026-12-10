from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
import pymupdf as fitz
from smolagents import Tool

import config

_PDF_TABLES_CACHE: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}

_TABLE_CAPTION_RE = re.compile(r"\btable\s+\d+\s*[.:]", re.IGNORECASE)
_TABLE_REF_RE = re.compile(r"\btable\s+\d+\b", re.IGNORECASE)


def clear_table_cache() -> None:
    _PDF_TABLES_CACHE.clear()


def _clean_cell(cell: Any) -> str:
    if cell is None:
        return ""
    text = str(cell).replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text.replace("|", "\\|")


def _rows_to_markdown(raw_table: List[List[Any]]) -> Optional[str]:
    cleaned_rows: List[List[str]] = []
    for row in raw_table:
        if not row:
            continue
        cleaned = [_clean_cell(c) for c in row]
        if any(cell != "" for cell in cleaned):
            cleaned_rows.append(cleaned)

    if len(cleaned_rows) < 2:
        return None

    col_count = max(len(r) for r in cleaned_rows)
    if col_count < 2:
        return None

    padded_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = padded_rows[0]
    separator = ["---"] * col_count
    body = padded_rows[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _extract_nearby_caption(page: Any, bbox: Tuple[float, float, float, float]) -> str:
    try:
        x0, top, x1, bottom = bbox
        pad_x = 40.0
        above_top = max(0.0, top - 65.0)
        below_bot = min(float(page.height), bottom + 45.0)
        crop_x0 = max(0.0, x0 - pad_x)
        crop_x1 = min(float(page.width), x1 + pad_x)

        parts: List[str] = []
        if top > above_top + 2:
            txt = page.crop((crop_x0, above_top, crop_x1, top)).extract_text() or ""
            if txt.strip():
                parts.append(txt.strip())
        if below_bot > bottom + 2:
            txt = page.crop((crop_x0, bottom, crop_x1, below_bot)).extract_text() or ""
            if txt.strip():
                parts.append(txt.strip())
        return " ".join(parts).lower()
    except Exception:
        return ""


def _parse_page_tables(
    page: Any, table_settings: Optional[Dict[str, Any]] = None
) -> List[Tuple[str, str]]:
    found = (
        page.find_tables(table_settings=table_settings)
        if table_settings
        else page.find_tables()
    ) or []
    valid: List[Tuple[str, str]] = []
    for tbl in found:
        raw = tbl.extract()
        md = _rows_to_markdown(raw)
        if md:
            caption = _extract_nearby_caption(page, tbl.bbox)
            valid.append((md, caption))
    return valid


def _extract_booktabs_tables(page: Any) -> List[Tuple[str, str]]:
    hlines = sorted(
        [
            ln
            for ln in (page.lines or [])
            if abs(ln["top"] - ln["bottom"]) < 2.5
            and (ln["x1"] - ln["x0"]) > 110
            and ln["top"] > 65
        ],
        key=lambda ln: ln["top"],
    )
    if len(hlines) < 2:
        return []

    groups: List[List[Dict[str, Any]]] = []
    for ln in hlines:
        placed = False
        for grp in groups:
            if (
                abs(grp[-1]["x0"] - ln["x0"]) < 28
                and abs(grp[-1]["x1"] - ln["x1"]) < 28
                and (ln["top"] - grp[-1]["top"]) < 95
            ):
                grp.append(ln)
                placed = True
                break
        if not placed:
            groups.append([ln])

    valid: List[Tuple[str, str]] = []
    for grp in groups:
        if len(grp) < 2:
            continue
        bbox = (
            max(0.0, min(ln["x0"] for ln in grp) - 4.0),
            max(0.0, min(ln["top"] for ln in grp) - 2.0),
            min(float(page.width), max(ln["x1"] for ln in grp) + 4.0),
            min(float(page.height), max(ln["bottom"] for ln in grp) + 2.0),
        )
        if bbox[3] - bbox[1] < 18.0:
            continue
        try:
            crop = page.crop(bbox)
            raw_tables = crop.extract_tables(
                {"vertical_strategy": "text", "horizontal_strategy": "text"}
            ) or []
        except Exception:
            continue
        caption = _extract_nearby_caption(page, bbox)
        for raw in raw_tables:
            md = _rows_to_markdown(raw)
            if md:
                valid.append((md, caption))
    return valid


def _fast_page_texts(resolved_abs: Path) -> List[str]:
    texts: List[str] = []
    with fitz.open(str(resolved_abs)) as doc:
        for idx in range(len(doc)):
            texts.append((doc[idx].get_text("text") or "").lower())
    return texts


def _extract_tables_cached(resolved: Path) -> List[Dict[str, Any]]:
    resolved_abs = resolved.resolve()
    stat = resolved_abs.stat()
    cache_key = (str(resolved_abs), stat.st_mtime_ns, stat.st_size)
    if cache_key in _PDF_TABLES_CACHE:
        return _PDF_TABLES_CACHE[cache_key]

    page_texts = _fast_page_texts(resolved_abs)
    total_pages = len(page_texts)

    if total_pages > 5:
        candidate_indices = [
            i for i, txt in enumerate(page_texts) if _TABLE_CAPTION_RE.search(txt)
        ]
        if not candidate_indices:
            candidate_indices = [
                i for i, txt in enumerate(page_texts) if _TABLE_REF_RE.search(txt)
            ]
        if not candidate_indices:
            candidate_indices = list(range(total_pages))
    else:
        candidate_indices = list(range(total_pages))

    extracted: List[Dict[str, Any]] = []
    with pdfplumber.open(str(resolved_abs)) as pdf:
        for zero_idx in candidate_indices:
            if zero_idx >= len(pdf.pages):
                continue
            page = pdf.pages[zero_idx]
            page_idx = zero_idx + 1
            page_text = page_texts[zero_idx]
            has_caption = bool(_TABLE_CAPTION_RE.search(page_text))

            valid_tables = _parse_page_tables(page)

            if not valid_tables and has_caption:
                valid_tables = _parse_page_tables(
                    page,
                    table_settings={
                        "vertical_strategy": "text",
                        "horizontal_strategy": "lines",
                    },
                )
            if not valid_tables and has_caption:
                valid_tables = _extract_booktabs_tables(page)

            page_caption_nums = [
                int(m.group(1))
                for m in re.finditer(r"(?:^|\n)\s*table\s+(\d+)\s*[:\.]", page_text)
            ]
            for table_num_on_page, (md_table, caption_text) in enumerate(valid_tables, start=1):
                cap_match = re.search(r"\btable\s+(\d+)\s*[:\.]", caption_text or "")
                if cap_match:
                    display_num = int(cap_match.group(1))
                elif table_num_on_page - 1 < len(page_caption_nums):
                    display_num = page_caption_nums[table_num_on_page - 1]
                else:
                    display_num = table_num_on_page

                label = f"[Page {page_idx} - Table {display_num}]"
                cap_line = ""
                if caption_text:
                    cap_snippet = re.sub(r"\s+", " ", caption_text).strip()[:160]
                    if cap_snippet:
                        cap_line = f"Caption: {cap_snippet}\n"

                extracted.append(
                    {
                        "page": page_idx,
                        "index": table_num_on_page,
                        "markdown": f"{label}\n{cap_line}{md_table}",
                        "md_lower": md_table.lower(),
                        "caption_lower": caption_text,
                        "page_text": page_text,
                    }
                )

    stale_keys = [k for k in _PDF_TABLES_CACHE if k[0] == str(resolved_abs)]
    for sk in stale_keys:
        del _PDF_TABLES_CACHE[sk]

    _PDF_TABLES_CACHE[cache_key] = extracted
    return extracted


def _score_table_relevance(entry: Dict[str, Any], keyword: str) -> int:
    kw = keyword.strip().lower()
    if not kw:
        return 1

    md_lower = entry["md_lower"]
    caption_lower = entry.get("caption_lower", "")
    page_text = entry["page_text"]

    score = 0
    if kw in md_lower:
        score += 12 + md_lower.count(kw) * 3
    if kw in caption_lower:
        score += 8 + caption_lower.count(kw) * 2
    elif kw in page_text:
        score += 3 + page_text.count(kw)

    if score > 0:
        return score

    words = [w for w in kw.split() if len(w) > 2]
    if len(words) >= 2:
        table_hits = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", md_lower))
        cap_hits = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", caption_lower))
        page_hits = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", page_text))
        if table_hits > 0 or cap_hits > 0 or page_hits >= max(2, len(words)):
            return table_hits * 4 + cap_hits * 3 + page_hits

    return 0


class TableExtractorTool(Tool):

    name = "table_extractor"
    description = (
        "Extract structured tables from a PDF document and convert them to clean Markdown "
        "labeled as '[Page X - Table Y]'. Optionally filter and rank tables by a keyword."
    )
    inputs = {
        "pdf_path": {
            "type": "string",
            "description": "Path or filename of the PDF file (absolute, relative, or inside data/papers/).",
        },
        "keyword": {
            "type": "string",
            "description": "Optional case-insensitive keyword to filter/prioritize relevant tables.",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, pdf_path: str, keyword: Optional[str] = "") -> str:
        try:
            if not pdf_path or not str(pdf_path).strip():
                return "ERROR [table_extractor]: Parameter 'pdf_path' cannot be empty."

            resolved = config.resolve_pdf_path(str(pdf_path).strip())
            if not resolved.is_file():
                return f"ERROR [table_extractor]: PDF file not found: '{pdf_path}'."
            if resolved.suffix.lower() != ".pdf":
                return f"ERROR [table_extractor]: File is not a PDF: '{resolved.name}'."

            extracted_tables = _extract_tables_cached(resolved)
            if not extracted_tables:
                return f"No structured tables found in '{resolved.name}'."

            kw = (keyword or "").strip()
            if kw:
                scored = [
                    (score, t)
                    for t in extracted_tables
                    if (score := _score_table_relevance(t, kw)) > 0
                ]
                if scored:
                    scored.sort(key=lambda pair: (-pair[0], pair[1]["page"], pair[1]["index"]))
                    selected = [t for _, t in scored]
                else:
                    return (
                        f"No tables matching keyword '{keyword}' found in '{resolved.name}' "
                        f"({len(extracted_tables)} total table(s) available)."
                    )
            else:
                selected = extracted_tables

            combined = "\n\n".join(t["markdown"] for t in selected)
            max_chars = config.TABLE_MAX_OUTPUT_CHARS
            if len(combined) > max_chars:
                suffix = f"\n\n... [output truncated to {max_chars} characters]"
                combined = combined[: max_chars - len(suffix)] + suffix

            return combined
        except Exception as exc:
            return f"ERROR [table_extractor]: {exc}"
