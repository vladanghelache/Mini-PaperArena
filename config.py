from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, TypeVar
import urllib.parse
import urllib.request

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
PAPERS_DIR: Path = DATA_DIR / "papers"
DB_PATH: Path = DATA_DIR / "conferences.db"
BENCHMARK_PATH: Path = DATA_DIR / "benchmark.json"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
BASELINE_RESULTS_PATH: Path = RESULTS_DIR / "baseline_results.json"
ADAPTIVE_RESULTS_PATH: Path = RESULTS_DIR / "adaptive_results.json"

OFFICIAL_HF_DATASET_ID: str = "Melmaphother/PaperArena-Data"
OFFICIAL_DATA_DIR: Path = DATA_DIR / "paperarena_official"
OFFICIAL_PAPERS_DIR: Path = OFFICIAL_DATA_DIR / "papers"
OFFICIAL_SELECTED_DIR: Path = OFFICIAL_DATA_DIR / "selected_papers"
OFFICIAL_DB_PATH: Path = OFFICIAL_DATA_DIR / "conferences_official.db"
OFFICIAL_BENCHMARK_PATH: Path = OFFICIAL_DATA_DIR / "benchmark_official.json"
OFFICIAL_BASELINE_RESULTS_PATH: Path = RESULTS_DIR / "baseline_official_results.json"
OFFICIAL_ADAPTIVE_RESULTS_PATH: Path = RESULTS_DIR / "adaptive_official_results.json"
OFFICIAL_HARD_BENCHMARK_PATH: Path = OFFICIAL_DATA_DIR / "benchmark_official_hard.json"
OFFICIAL_HARD_BASELINE_RESULTS_PATH: Path = RESULTS_DIR / "baseline_official_hard_results.json"
OFFICIAL_HARD_ADAPTIVE_RESULTS_PATH: Path = RESULTS_DIR / "adaptive_official_hard_results.json"
OFFICIAL_ULTRA_HARD_BENCHMARK_PATH: Path = OFFICIAL_DATA_DIR / "benchmark_official_ultra_hard.json"
OFFICIAL_ULTRA_HARD_BASELINE_RESULTS_PATH: Path = RESULTS_DIR / "baseline_official_ultra_hard_results.json"
OFFICIAL_ULTRA_HARD_ADAPTIVE_RESULTS_PATH: Path = RESULTS_DIR / "adaptive_official_ultra_hard_results.json"


def sanitize_model_slug(model_id: str) -> str:
    raw = str(model_id or "").strip()
    if not raw or raw in (MOCK_MODEL_LABEL, "mock"):
        return "mock"
    for prefix in ("ollama_chat/", "ollama/", "gemini/", "openai/"):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix) :]
            break
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_").lower()
    return slug or "model"


def get_dataset_paths(
    dataset: str = "mini",
    model_id: str | None = None,
) -> Dict[str, Path]:
    ds_key = str(dataset).strip().lower()
    if ds_key not in ("mini", "official", "official_hard", "official_ultra_hard"):
        ds_key = "mini"

    if ds_key == "official_ultra_hard":
        papers_dir = OFFICIAL_PAPERS_DIR
        db_path = OFFICIAL_DB_PATH
        benchmark_path = OFFICIAL_ULTRA_HARD_BENCHMARK_PATH
        default_base = OFFICIAL_ULTRA_HARD_BASELINE_RESULTS_PATH
        default_adap = OFFICIAL_ULTRA_HARD_ADAPTIVE_RESULTS_PATH
    elif ds_key == "official_hard":
        papers_dir = OFFICIAL_PAPERS_DIR
        db_path = OFFICIAL_DB_PATH
        benchmark_path = OFFICIAL_HARD_BENCHMARK_PATH
        default_base = OFFICIAL_HARD_BASELINE_RESULTS_PATH
        default_adap = OFFICIAL_HARD_ADAPTIVE_RESULTS_PATH
    elif ds_key == "official":
        papers_dir = OFFICIAL_PAPERS_DIR
        db_path = OFFICIAL_DB_PATH
        benchmark_path = OFFICIAL_BENCHMARK_PATH
        default_base = OFFICIAL_BASELINE_RESULTS_PATH
        default_adap = OFFICIAL_ADAPTIVE_RESULTS_PATH
    else:
        papers_dir = PAPERS_DIR
        db_path = DB_PATH
        benchmark_path = BENCHMARK_PATH
        default_base = BASELINE_RESULTS_PATH
        default_adap = ADAPTIVE_RESULTS_PATH

    if model_id is not None:
        slug = sanitize_model_slug(model_id)
        base_out = RESULTS_DIR / f"baseline_{ds_key}_{slug}.json"
        adap_out = RESULTS_DIR / f"adaptive_{ds_key}_{slug}.json"
    else:
        base_out = default_base
        adap_out = default_adap

    return {
        "papers_dir": papers_dir,
        "db_path": db_path,
        "benchmark_path": benchmark_path,
        "baseline_results_path": base_out,
        "adaptive_results_path": adap_out,
    }

load_dotenv(PROJECT_ROOT / ".env", override=False)

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

OLLAMA_API_BASE: str = os.getenv("OLLAMA_API_BASE", "http://localhost:11434").rstrip("/")
OLLAMA_DEFAULT_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b").strip()
OLLAMA_THINK: bool = os.getenv("OLLAMA_THINK", "false").strip().lower() in ("1", "true", "yes")
OLLAMA_MAX_TOKENS: int = int(os.getenv("OLLAMA_MAX_TOKENS", "1024"))
OLLAMA_REQUEST_TIMEOUT_SEC: float = float(os.getenv("OLLAMA_REQUEST_TIMEOUT_SEC", "90"))
OLLAMA_DEFAULT_ID: str = (
    OLLAMA_DEFAULT_MODEL
    if OLLAMA_DEFAULT_MODEL.startswith(("ollama/", "ollama_chat/"))
    else f"ollama_chat/{OLLAMA_DEFAULT_MODEL}"
)

CUSTOM_OPENAI_DEFAULT_BASE_URL: str = "https://api.llm.acc.unibuc.ro/v1"
CUSTOM_OPENAI_DEFAULT_MODEL: str = "Qwen3.8-27B"
CUSTOM_OPENAI_MODEL: str = (
    os.getenv("CUSTOM_OPENAI_MODEL", CUSTOM_OPENAI_DEFAULT_MODEL).strip()
    or CUSTOM_OPENAI_DEFAULT_MODEL
)
CUSTOM_OPENAI_BASE_URL: str = (
    os.getenv("CUSTOM_OPENAI_BASE_URL", CUSTOM_OPENAI_DEFAULT_BASE_URL)
    .strip()
    .rstrip("/")
)
CUSTOM_OPENAI_REASONING_EFFORT: str = (
    os.getenv("CUSTOM_OPENAI_REASONING_EFFORT", "low").strip().lower()
)
CUSTOM_OPENAI_REQUEST_TIMEOUT_SEC: float = float(
    os.getenv("CUSTOM_OPENAI_REQUEST_TIMEOUT_SEC", "120")
)

MOCK_MODEL_LABEL: str = "Mock (Offline Demo)"
MODEL_OPTIONS: list[str] = [
    MOCK_MODEL_LABEL,
    CUSTOM_OPENAI_MODEL,
    OLLAMA_DEFAULT_ID,
    "gpt-4o-mini",
    "gemini-3.5-flash-lite",
]
DEFAULT_JUDGE_MODEL: str = "gpt-4o-mini"

DEFAULT_FALLBACK_PRICING: Dict[str, float] = {"input": 0.15, "output": 0.60}
MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini/gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini/gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "mock": {"input": 0.15, "output": 0.60},
    MOCK_MODEL_LABEL: {"input": 0.15, "output": 0.60},
}

PDF_CHUNK_SIZE: int = 800
PDF_CHUNK_OVERLAP: int = 150
PDF_MAX_TOP_K: int = 20
TABLE_MAX_OUTPUT_CHARS: int = 4000
DB_MAX_LIMIT: int = 100
ARXIV_ABSTRACT_MAX_CHARS: int = 600
TOOL_OUTPUT_PREVIEW_CHARS: int = 500
CODE_EXEC_TIMEOUT_SEC: int = 5
CODE_EXEC_MAX_OUTPUT_CHARS: int = 4000

DEFAULT_BASELINE_MAX_STEPS: int = 10
ADAPTIVE_STEPS_BY_COMPLEXITY: Dict[str, int] = {
    "simple": 4,
    "medium": 6,
    "complex": 9,
}

LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "4"))
LLM_RETRY_BASE_DELAY_SEC: float = float(os.getenv("LLM_RETRY_BASE_DELAY_SEC", "2.0"))
GEMINI_BENCHMARK_DELAY_SEC: float = float(os.getenv("GEMINI_BENCHMARK_DELAY_SEC", "20.0"))

_T = TypeVar("_T")


def is_transient_llm_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if any(k in name for k in ("ratelimit", "serviceunavailable", "timeout", "apiconnection")):
        return True
    return any(
        k in msg
        for k in (
            "429",
            "503",
            "too many requests",
            "rate limit",
            "resource_exhausted",
            "service unavailable",
            "overloaded",
            "temporarily unavailable",
        )
    )


def call_with_retry(
    fn: Callable[[], _T],
    max_retries: int | None = None,
    base_delay_sec: float | None = None,
) -> _T:
    retries = LLM_MAX_RETRIES if max_retries is None else max(0, max_retries)
    base_delay = LLM_RETRY_BASE_DELAY_SEC if base_delay_sec is None else max(0.0, base_delay_sec)
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= retries or not is_transient_llm_error(exc):
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0.0, 0.5)
            time.sleep(delay)
            attempt += 1

TOOL_NAMES: list[str] = [
    "pdf_search",
    "table_extractor",
    "database_querier",
    "code_executor",
    "arxiv_search",
]

TOOL_METADATA: Dict[str, Dict[str, str]] = {
    "pdf_search": {
        "label": "PDF Search (BM25)",
        "short_desc": "BM25 lexical search over PDF pages and chunks (PyMuPDF).",
    },
    "table_extractor": {
        "label": "Table Extractor",
        "short_desc": "Extracts structured tables from PDFs as Markdown (pdfplumber).",
    },
    "database_querier": {
        "label": "Database Querier",
        "short_desc": "Queries the local SQLite database of AI conference metadata.",
    },
    "code_executor": {
        "label": "Code Executor",
        "short_desc": "Runs Python snippets in an isolated subprocess (5s timeout).",
    },
    "arxiv_search": {
        "label": "arXiv Search",
        "short_desc": "Searches arXiv API for external papers and cross-paper references.",
    },
}

CATEGORIES: list[str] = [
    "multi_step",
    "multimodal_table",
    "cross_paper",
    "database",
]
CATEGORY_LABELS: Dict[str, str] = {
    "multi_step": "Multi-Step",
    "multimodal_table": "Table",
    "cross_paper": "Cross-Paper",
    "database": "Database",
}

DIFFICULTIES: list[str] = ["easy", "medium", "hard"]
DIFFICULTY_LABELS: Dict[str, str] = {
    "easy": "Easy",
    "medium": "Medium",
    "hard": "Hard",
}


_STANDARD_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-")


def is_ollama_model(model_id: str) -> bool:
    return model_id.strip().lower().startswith(("ollama/", "ollama_chat/"))


def is_custom_openai_model(model_id: str) -> bool:
    raw = str(model_id or "").strip()
    lower = raw.lower()
    if not lower or raw in (MOCK_MODEL_LABEL, "mock"):
        return False
    if is_ollama_model(raw) or "gemini" in lower:
        return False

    bare = lower[len("openai/") :] if lower.startswith("openai/") else lower
    configured_custom = (
        os.getenv("CUSTOM_OPENAI_MODEL", CUSTOM_OPENAI_MODEL).strip().lower()
    )
    if configured_custom and bare == configured_custom:
        return True
    if bare.startswith(_STANDARD_OPENAI_PREFIXES):
        return False
    if lower.startswith("openai/") or "/" not in lower:
        return True
    return False


def get_custom_openai_credentials() -> tuple[str, str, str]:
    api_key = (
        os.getenv("CUSTOM_OPENAI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    api_base = (
        os.getenv("CUSTOM_OPENAI_BASE_URL", "").strip()
        or os.getenv("OPENAI_BASE_URL", "").strip()
        or CUSTOM_OPENAI_DEFAULT_BASE_URL
    ).rstrip("/")
    reasoning_effort = (
        os.getenv("CUSTOM_OPENAI_REASONING_EFFORT", CUSTOM_OPENAI_REASONING_EFFORT)
        .strip()
        .lower()
    )
    return api_key, api_base, reasoning_effort


def calculate_cost(model_id: str, input_tokens: int, output_tokens: int) -> float:
    if is_ollama_model(model_id) or is_custom_openai_model(model_id):
        return 0.0
    pricing = MODEL_PRICING_PER_1M.get(
        model_id,
        MODEL_PRICING_PER_1M.get(model_id.lower(), DEFAULT_FALLBACK_PRICING),
    )
    cost = (input_tokens / 1_000_000.0) * pricing["input"] + (
        output_tokens / 1_000_000.0
    ) * pricing["output"]
    return round(cost, 6)


def normalize_litellm_model_id(model_id: str) -> str:
    if model_id.startswith("ollama/"):
        return f"ollama_chat/{model_id[len('ollama/'):]}"
    if model_id.startswith("gemini-") and not model_id.startswith("gemini/"):
        return f"gemini/{model_id}"
    if is_custom_openai_model(model_id) and not model_id.lower().startswith("openai/"):
        return f"openai/{model_id}"
    return model_id


def list_ollama_models(api_base: str | None = None, timeout_sec: float = 1.5) -> List[str]:
    base = (api_base or OLLAMA_API_BASE).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=timeout_sec) as resp:
            if resp.status != 200:
                return []
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", [])
        return [
            f"ollama_chat/{m['name']}"
            for m in models
            if isinstance(m, dict) and m.get("name")
        ]
    except Exception:
        return []


def get_api_key_status(model_id: str) -> tuple[bool, str]:
    if model_id in (MOCK_MODEL_LABEL, "mock"):
        return True, "Offline mode (no API key required)"
    if is_ollama_model(model_id):
        base = OLLAMA_API_BASE
        try:
            with urllib.request.urlopen(f"{base}/api/tags", timeout=1.5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            pulled = {
                str(m.get("name", ""))
                for m in payload.get("models", [])
                if isinstance(m, dict)
            }
            short_name = model_id.split("/", 1)[1] if "/" in model_id else model_id
            if short_name in pulled or f"{short_name}:latest" in pulled:
                return True, f"Ollama ready at {base} ({short_name})"
            return (
                True,
                f"Ollama reachable at {base} (model '{short_name}' not pulled yet)",
            )
        except Exception:
            return (
                False,
                f"Ollama not reachable at {base} (start container in projects/ollama)",
            )
    if "gemini" in model_id.lower():
        if os.getenv("GEMINI_API_KEY"):
            return True, "GEMINI_API_KEY detected"
        return False, "Missing GEMINI_API_KEY in .env or environment"
    if is_custom_openai_model(model_id):
        api_key, api_base, _ = get_custom_openai_credentials()
        if api_key:
            return True, f"Custom OpenAI endpoint ready ({api_base})"
        return (
            False,
            "Missing CUSTOM_OPENAI_API_KEY (or OPENAI_API_KEY) in .env or environment",
        )
    if os.getenv("OPENAI_API_KEY"):
        return True, "OPENAI_API_KEY detected"
    return False, "Missing OPENAI_API_KEY in .env or environment"


def _normalize_pdf_key(filename: str) -> str:
    return re.sub(r"[\s_\-]+", "_", filename.strip().lower())


def resolve_pdf_path(pdf_path: str, papers_dir: Path | None = None) -> Path:
    candidates_raw = [pdf_path]
    unquoted = urllib.parse.unquote(pdf_path)
    if unquoted != pdf_path:
        candidates_raw.append(unquoted)

    search_dirs: List[Path] = []
    if papers_dir is not None:
        search_dirs.append(Path(papers_dir))
    search_dirs.extend([PAPERS_DIR, OFFICIAL_PAPERS_DIR])

    for raw in candidates_raw:
        candidate = Path(raw)
        if candidate.is_file():
            return candidate.resolve()

        for d in search_dirs:
            in_dir = d / raw
            if in_dir.is_file():
                return in_dir.resolve()
            by_name = d / candidate.name
            if by_name.is_file():
                return by_name.resolve()

        in_root = PROJECT_ROOT / raw
        if in_root.is_file():
            return in_root.resolve()

        if not raw.lower().endswith(".pdf"):
            for d in search_dirs:
                with_ext = d / f"{raw}.pdf"
                if with_ext.is_file():
                    return with_ext.resolve()

    target_keys = {
        _normalize_pdf_key(Path(raw).name if raw.lower().endswith(".pdf") else f"{Path(raw).name}.pdf")
        for raw in candidates_raw
        if raw.strip()
    }
    for d in search_dirs:
        if not d.is_dir():
            continue
        for existing in d.glob("*.pdf"):
            if _normalize_pdf_key(existing.name) in target_keys:
                return existing.resolve()

    norm_queries = [
        re.sub(r"[^a-z0-9]+", " ", Path(raw).stem.lower()).strip()
        for raw in candidates_raw
        if raw.strip()
    ]
    for q in norm_queries:
        if len(q) < 4:
            continue
        q_tokens = {tok for tok in q.split() if len(tok) > 1}
        best_path: Path | None = None
        best_score = 0.0
        for d in search_dirs:
            if not d.is_dir():
                continue
            for existing in d.glob("*.pdf"):
                stem_no_prefix = existing.stem.split("_", 1)[1] if "_" in existing.stem else existing.stem
                norm_title = re.sub(r"[^a-z0-9]+", " ", stem_no_prefix.lower()).strip()
                if q == norm_title or (len(q) >= 6 and (q in norm_title or norm_title in q)):
                    return existing.resolve()
                if q_tokens:
                    t_tokens = {tok for tok in norm_title.split() if len(tok) > 1}
                    overlap = len(q_tokens & t_tokens) / max(1, len(q_tokens))
                    if overlap >= 0.75 and overlap > best_score:
                        best_score = overlap
                        best_path = existing
        if best_path is not None:
            return best_path.resolve()

    return Path(pdf_path)
