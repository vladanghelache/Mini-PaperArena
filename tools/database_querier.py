from __future__ import annotations

from contextlib import closing
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from smolagents import Tool

import config

_LOCAL_PDF_TITLE_INDEX: Optional[Dict[str, str]] = None


def _norm_title_for_pdf(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _lookup_local_official_pdf(title: str) -> Optional[str]:
    global _LOCAL_PDF_TITLE_INDEX
    if _LOCAL_PDF_TITLE_INDEX is None:
        idx: Dict[str, str] = {}
        if config.OFFICIAL_PAPERS_DIR.is_dir():
            for pdf in config.OFFICIAL_PAPERS_DIR.glob("*.pdf"):
                stem_title = pdf.stem.split("_", 1)[1] if "_" in pdf.stem else pdf.stem
                nt = _norm_title_for_pdf(stem_title)
                if nt:
                    idx[nt] = pdf.name
        _LOCAL_PDF_TITLE_INDEX = idx

    if not _LOCAL_PDF_TITLE_INDEX:
        return None
    nt = _norm_title_for_pdf(title)
    if not nt:
        return None
    if nt in _LOCAL_PDF_TITLE_INDEX:
        return _LOCAL_PDF_TITLE_INDEX[nt]
    if len(nt) >= 25:
        for k, fname in _LOCAL_PDF_TITLE_INDEX.items():
            if k.startswith(nt[:30]) or nt.startswith(k[:30]):
                return fname
    return None

CONFERENCE_ALIASES = {
    "nips": "neurips",
    "neurips": "neurips",
    "iclr": "iclr",
    "icml": "icml",
    "cvpr": "cvpr",
    "www": "www",
}


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class DatabaseQuerierTool(Tool):

    name = "database_querier"
    description = (
        "Query the local SQLite conference database (NeurIPS, ICLR, ICML, CVPR, WWW 2024-2025) "
        "by conference name, publication year, status, and keyword in title/abstract. "
        "Returns 'Total matches: N', conference/status breakdowns, and up to 'limit' matching papers."
    )
    inputs = {
        "conference": {
            "type": "string",
            "description": "Optional conference name filter (e.g., 'NeurIPS', 'ICLR', 'ICML', 'CVPR', 'WWW').",
            "nullable": True,
        },
        "year": {
            "type": "integer",
            "description": "Optional publication year filter (e.g., 2024 or 2025; use 0 for all years).",
            "nullable": True,
        },
        "keyword": {
            "type": "string",
            "description": "Optional case-insensitive keyword matched against paper titles (and abstracts unless title_only=True).",
            "nullable": True,
        },
        "status": {
            "type": "string",
            "description": "Optional acceptance status filter (e.g., 'Oral', 'Spotlight', 'Highlight', 'Award Candidate', 'Poster').",
            "nullable": True,
        },
        "title_only": {
            "type": "boolean",
            "description": "If true, match 'keyword' against paper titles only instead of title+abstract (default: false).",
            "nullable": True,
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of matching papers to return in detail (default: 10, max: 100).",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, db_path: str | Path | None = None):
        super().__init__()
        self.db_path = Path(db_path) if db_path is not None else config.DB_PATH

    def forward(
        self,
        conference: Optional[str] = "",
        year: Optional[int] = 0,
        keyword: Optional[str] = "",
        status: Optional[str] = "",
        title_only: Optional[bool] = False,
        limit: Optional[int] = 10,
    ) -> str:
        try:
            if not self.db_path.is_file():
                return f"ERROR [database_querier]: SQLite database not found at '{self.db_path}'."

            lim = 10 if limit is None else int(limit)
            if lim <= 0:
                return "ERROR [database_querier]: Parameter 'limit' must be a positive integer."
            lim = min(lim, config.DB_MAX_LIMIT)

            yr = 0 if year is None else int(year)
            if yr < 0:
                return "ERROR [database_querier]: Parameter 'year' cannot be negative."

            conf_raw = (conference or "").strip().lower()
            conf_norm = CONFERENCE_ALIASES.get(conf_raw, conf_raw)
            kw = (keyword or "").strip().lower()
            st_filter = (status or "").strip().lower()
            if st_filter in ("accepted", "all", "any"):
                st_filter = ""
            only_title = bool(title_only)

            base_clauses: List[str] = []
            base_params: List[Any] = []
            if conf_norm:
                base_clauses.append("LOWER(conference) LIKE ? ESCAPE '\\'")
                base_params.append(f"%{_escape_like(conf_norm)}%")
            if yr > 0:
                base_clauses.append("year = ?")
                base_params.append(yr)

            clauses: List[str] = list(base_clauses)
            params: List[Any] = list(base_params)
            if st_filter:
                clauses.append("LOWER(status) LIKE ? ESCAPE '\\'")
                params.append(f"%{_escape_like(st_filter)}%")
            if kw:
                escaped_kw = f"%{_escape_like(kw)}%"
                if only_title:
                    clauses.append("LOWER(title) LIKE ? ESCAPE '\\'")
                    params.append(escaped_kw)
                else:
                    clauses.append(
                        "(LOWER(title) LIKE ? ESCAPE '\\' OR LOWER(abstract) LIKE ? ESCAPE '\\')"
                    )
                    params.extend([escaped_kw, escaped_kw])

            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

            with closing(sqlite3.connect(str(self.db_path))) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()

                cur.execute(f"SELECT COUNT(*) FROM papers {where_sql}", params)
                total_matches = int(cur.fetchone()[0])

                scope_total_all_statuses: Optional[int] = None
                if st_filter:
                    scope_clauses = list(base_clauses)
                    scope_params = list(base_params)
                    if kw:
                        escaped_kw = f"%{_escape_like(kw)}%"
                        if only_title:
                            scope_clauses.append("LOWER(title) LIKE ? ESCAPE '\\'")
                            scope_params.append(escaped_kw)
                        else:
                            scope_clauses.append(
                                "(LOWER(title) LIKE ? ESCAPE '\\' OR LOWER(abstract) LIKE ? ESCAPE '\\')"
                            )
                            scope_params.extend([escaped_kw, escaped_kw])
                    scope_where = f"WHERE {' AND '.join(scope_clauses)}" if scope_clauses else ""
                    cur.execute(f"SELECT COUNT(*) FROM papers {scope_where}", scope_params)
                    scope_total_all_statuses = int(cur.fetchone()[0])

                title_only_total: Optional[int] = None
                title_only_conf_counts: List[tuple[str, int, int]] = []
                if kw and not only_title:
                    t_clauses = list(base_clauses)
                    t_params = list(base_params)
                    if st_filter:
                        t_clauses.append("LOWER(status) LIKE ? ESCAPE '\\'")
                        t_params.append(f"%{_escape_like(st_filter)}%")
                    t_clauses.append("LOWER(title) LIKE ? ESCAPE '\\'")
                    t_params.append(f"%{_escape_like(kw)}%")
                    t_where = f"WHERE {' AND '.join(t_clauses)}"
                    cur.execute(f"SELECT COUNT(*) FROM papers {t_where}", t_params)
                    title_only_total = int(cur.fetchone()[0])
                    if not conf_norm and title_only_total > 0:
                        cur.execute(
                            f"SELECT conference, year, COUNT(*) FROM papers {t_where} GROUP BY conference, year ORDER BY COUNT(*) DESC",
                            t_params,
                        )
                        title_only_conf_counts = [
                            (str(r[0]), int(r[1]), int(r[2])) for r in cur.fetchall()
                        ]

                cur.execute(
                    f"""
                    SELECT id, title, authors, conference, year, status, abstract
                    FROM papers
                    {where_sql}
                    ORDER BY year DESC, id ASC
                    LIMIT ?
                    """,
                    [*params, lim],
                )
                rows = cur.fetchall()

                conf_counts: List[tuple[str, int, int]] = []
                status_counts: dict[str, int] = {}
                if rows:
                    if not conf_norm:
                        cur.execute(
                            f"SELECT conference, year, COUNT(*) FROM papers {where_sql} GROUP BY conference, year ORDER BY COUNT(*) DESC",
                            params,
                        )
                        conf_counts = [
                            (str(r[0]), int(r[1]), int(r[2])) for r in cur.fetchall()
                        ]
                    cur.execute(
                        f"SELECT status, COUNT(*) FROM papers {where_sql} GROUP BY status ORDER BY status",
                        params,
                    )
                    for st_row in cur.fetchall():
                        status_counts[str(st_row[0])] = int(st_row[1])

            lines = [f"Total matches: {total_matches}"]
            if scope_total_all_statuses is not None:
                lines.append(
                    f"Total papers in scope (all statuses): {scope_total_all_statuses}"
                )
            if title_only_total is not None:
                t_line = f"Title-only matches: {title_only_total}"
                if title_only_conf_counts:
                    t_break = ", ".join(
                        f"{c} {y}: {n}" for c, y, n in title_only_conf_counts
                    )
                    t_line += f" ({t_break})"
                lines.append(t_line)

            if not rows:
                lines.append("No matching papers found for the given filters.")
                return "\n".join(lines)

            if conf_counts:
                c_break = ", ".join(f"{c} {y}: {n}" for c, y, n in conf_counts)
                lines.append(f"Conference breakdown: {c_break}")

            if status_counts:
                breakdown = ", ".join(f"{k}: {v}" for k, v in status_counts.items())
                lines.append(f"Status breakdown: {breakdown}")

            lines.append("")
            is_official_db = self.db_path.resolve() == config.OFFICIAL_DB_PATH.resolve()
            for idx, row in enumerate(rows, start=1):
                abstract = str(row["abstract"])
                if len(abstract) > 220:
                    abstract = abstract[:217] + "..."
                local_pdf_tag = ""
                if is_official_db:
                    matched_pdf = _lookup_local_official_pdf(str(row["title"]))
                    if matched_pdf:
                        local_pdf_tag = f" [Local PDF: {matched_pdf}]"
                lines.append(
                    f"{idx}. [{row['conference']} {row['year']} | {row['status']}] "
                    f"{row['title']} — {row['authors']}{local_pdf_tag}\n"
                    f"   Abstract: {abstract}"
                )

            return "\n".join(lines)
        except Exception as exc:
            return f"ERROR [database_querier]: {exc}"
