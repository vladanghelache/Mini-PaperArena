from __future__ import annotations

from contextlib import closing
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from schemas import BenchmarkItem

SAMPLE_CONFERENCE_PAPERS: List[Dict[str, Any]] = [
    {
        "title": "Certified Gradient Ascent for Scalable Machine Unlearning",
        "authors": "A. Mehta, L. Chen, R. Gupta",
        "conference": "NeurIPS",
        "year": 2024,
        "status": "Spotlight",
        "abstract": "We propose a certified gradient ascent algorithm for machine unlearning in deep neural networks that guarantees bounded deletion error without full retraining.",
    },
    {
        "title": "Evaluating Membership Privacy After Machine Unlearning in Vision Models",
        "authors": "S. Park, J. Kim",
        "conference": "NeurIPS",
        "year": 2024,
        "status": "Poster",
        "abstract": "This paper introduces a rigorous membership inference audit benchmark for machine unlearning methods applied to large-scale image classifiers.",
    },
    {
        "title": "Fisher Information Pruning for Fast Machine Unlearning",
        "authors": "D. Rossi, E. Novak, T. Weber",
        "conference": "NeurIPS",
        "year": 2024,
        "status": "Poster",
        "abstract": "We leverage diagonal Fisher approximations to perform selective parameter updates for machine unlearning under strict latency budgets.",
    },
    {
        "title": "Leveraging Per-Instance Differential Privacy for Certified Machine Unlearning",
        "authors": "R. Patel, K. Morales, H. Zhao",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Oral",
        "abstract": "We formulate per-instance differential privacy guarantees for certified machine unlearning, achieving 90.8% CIFAR-10 accuracy with 33x faster unlearning than retraining.",
    },
    {
        "title": "Selective Layer Localization for LLM Machine Unlearning",
        "authors": "Y. Liu, W. Zhang, M. Cheng",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Spotlight",
        "abstract": "We identify knowledge-critical transformer layers to accelerate machine unlearning in billion-parameter language models while preserving general reasoning.",
    },
    {
        "title": "Adversarial Robustness of Approximate Machine Unlearning",
        "authors": "C. Alvarez, P. Singh",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Poster",
        "abstract": "We demonstrate relearning attacks against approximate machine unlearning and propose weight-space regularization that prevents forgotten concepts from resurfacing.",
    },
    {
        "title": "Continual Machine Unlearning Under Sequential Deletion Requests",
        "authors": "N. Okafor, F. Bauer",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Poster",
        "abstract": "Real-world deployments receive continuous deletion streams; we establish stability bounds for sequential machine unlearning without catastrophic utility collapse.",
    },
    {
        "title": "Concept-Level Machine Unlearning in Diffusion Generators",
        "authors": "H. Watanabe, G. Bell",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Spotlight",
        "abstract": "We introduce cross-attention projection editing for concept-level machine unlearning in text-to-image diffusion models with minimal FID degradation.",
    },
    {
        "title": "Verifiable Proof-of-Unlearning for Federated Machine Unlearning",
        "authors": "L. Popescu, A. Ionescu",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Poster",
        "abstract": "We combine cryptographic commitments with gradient checkpoints to audit federated machine unlearning across untrusted client nodes.",
    },
    {
        "title": "Evaluating Foundation Models for Long-Horizon Multivariate Time Series Forecasting",
        "authors": "M. Tan, Q. Liu, S. Yu",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Oral",
        "abstract": "We systematically evaluate LLM-based and transformer baselines on long-horizon multivariate time series forecasting benchmarks including ETTh1 and Weather.",
    },
    {
        "title": "Frequency-Aware Patch Attention for Non-Stationary Time Series Forecasting",
        "authors": "Z. Wang, B. Lin",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Spotlight",
        "abstract": "We integrate wavelet spectral filtering into patch transformers for robust non-stationary time series forecasting across energy and traffic domains.",
    },
    {
        "title": "Probabilistic Conformal Calibration in Multi-Step Time Series Forecasting",
        "authors": "E. Lindqvist, A. Costa",
        "conference": "NeurIPS",
        "year": 2025,
        "status": "Poster",
        "abstract": "We provide distribution-free prediction intervals for multi-step time series forecasting with adaptive coverage guarantees under temporal shift.",
    },
    {
        "title": "Scaling Laws for Test-Time Compute in Mathematical Reasoning",
        "authors": "T. Hoffman, K. Patel, J. Wu",
        "conference": "NeurIPS",
        "year": 2024,
        "status": "Oral",
        "abstract": "We analyze compute-optimal test-time search and verifier-guided decoding on competition mathematics benchmarks.",
    },
    {
        "title": "Sparse Mixture-of-Experts Routing Stability at Trillion-Token Scale",
        "authors": "X. Zhou, D. Huang",
        "conference": "NeurIPS",
        "year": 2024,
        "status": "Spotlight",
        "abstract": "We propose auxiliary-loss-free load balancing for sparse mixture-of-experts architectures, improving throughput and convergence.",
    },
    {
        "title": "Causal Representation Learning from Interventional Graphs",
        "authors": "M. Becker, S. Verma",
        "conference": "NeurIPS",
        "year": 2024,
        "status": "Poster",
        "abstract": "We establish identifiability conditions for latent causal variables observed under partial soft interventions.",
    },
    {
        "title": "Energy-Based Trajectory Planning for Offline Reinforcement Learning",
        "authors": "J. Silva, R. Morales",
        "conference": "NeurIPS",
        "year": 2024,
        "status": "Poster",
        "abstract": "We train energy-based sequence models to stitch high-return trajectories from suboptimal offline reinforcement learning datasets.",
    },
    {
        "title": "Adaptive Chunking Policies for Retrieval-Augmented Generation",
        "authors": "A. Nair, P. Kumar",
        "conference": "ICLR",
        "year": 2024,
        "status": "Poster",
        "abstract": "We learn document-aware chunk boundaries that improve recall and faithfulness in retrieval-augmented generation pipelines.",
    },
    {
        "title": "Mitigating Context Distraction in Multi-Hop Retrieval-Augmented Generation",
        "authors": "S. Yu, M. Cheng, Q. Liu",
        "conference": "ICLR",
        "year": 2024,
        "status": "Spotlight",
        "abstract": "We propose multi-source knowledge pruning to remove irrelevant passages during multi-hop retrieval-augmented generation.",
    },
    {
        "title": "Graph-Guided Reranking for Scientific Retrieval-Augmented Generation",
        "authors": "F. Meyer, K. Takahashi",
        "conference": "ICLR",
        "year": 2025,
        "status": "Oral",
        "abstract": "We construct citation-aware passage graphs to boost multi-document retrieval-augmented generation accuracy on academic QA benchmarks.",
    },
    {
        "title": "Speculative Verification in Streaming Retrieval-Augmented Generation",
        "authors": "V. Stoica, C. Radu",
        "conference": "ICLR",
        "year": 2025,
        "status": "Spotlight",
        "abstract": "We overlap retrieval prefetching with speculative decoding to cut end-to-end latency in retrieval-augmented generation by 41%.",
    },
    {
        "title": "Calibrated Abstention for Low-Evidence Retrieval-Augmented Generation",
        "authors": "B. Evans, L. Nguyen",
        "conference": "ICLR",
        "year": 2025,
        "status": "Poster",
        "abstract": "We train evidence sufficiency detectors so retrieval-augmented generation systems abstain when retrieved passages contradict or lack facts.",
    },
    {
        "title": "Compressed KV-Cache Indexing for Long-Context Retrieval-Augmented Generation",
        "authors": "H. Zhao, Y. Sun",
        "conference": "ICLR",
        "year": 2025,
        "status": "Poster",
        "abstract": "We store quantized key-value representations of frequent corpora to accelerate retrieval-augmented generation over million-token libraries.",
    },
    {
        "title": "Faithfulness Attribution Benchmarks for Retrieval-Augmented Generation",
        "authors": "R. Oliveira, M. Santos",
        "conference": "ICLR",
        "year": 2025,
        "status": "Poster",
        "abstract": "We present fine-grained citation faithfulness metrics for evaluating retrieval-augmented generation across legal and biomedical corpora.",
    },
    {
        "title": "Adaptive Tool Routing for Cost-Efficient Scientific Agents",
        "authors": "L. Chen, M. Popa, A. Dumitrescu",
        "conference": "ICLR",
        "year": 2025,
        "status": "Oral",
        "abstract": "We introduce a lightweight complexity router that selects minimal tool subsets for scientific reasoning agents, reducing latency and token costs by 50%.",
    },
    {
        "title": "Structured Chart Reasoning with Multimodal Vision-Language Agents",
        "authors": "Z. Wang, M. Xia, L. He",
        "conference": "ICLR",
        "year": 2025,
        "status": "Oral",
        "abstract": "We evaluate multimodal vision-language models on complex scientific charts and propose programmatic coordinate verification.",
    },
    {
        "title": "Cross-Modal Alignment for Multimodal Scientific Table Understanding",
        "authors": "Y. Zhou, Q. Mao, E. Chen",
        "conference": "ICLR",
        "year": 2025,
        "status": "Spotlight",
        "abstract": "We benchmark multimodal encoders on dense chemical and ML experimental tables, showing HTML serialization outperforms raw crops.",
    },
    {
        "title": "Unified Multimodal Tokenization for Document Layout Parsing",
        "authors": "J. Gao, R. Zhu",
        "conference": "ICLR",
        "year": 2025,
        "status": "Poster",
        "abstract": "We train a unified multimodal transformer that jointly emits hierarchical Markdown headers, equations, and bounding boxes.",
    },
    {
        "title": "Benchmarking Hallucination in Multimodal Scientific Figure Captioning",
        "authors": "K. Lee, S. Park",
        "conference": "ICLR",
        "year": 2025,
        "status": "Poster",
        "abstract": "We analyze numerical hallucination rates in multimodal LLMs when interpreting multi-panel scientific figures and error bars.",
    },
    {
        "title": "Efficient Token Merging for High-Resolution Multimodal Document QA",
        "authors": "T. Nguyen, D. Tran",
        "conference": "ICLR",
        "year": 2025,
        "status": "Poster",
        "abstract": "We propose layout-preserving token merging for high-resolution multimodal PDF question answering without losing small table numerals.",
    },
    {
        "title": "Low-Rank Adaptation Dynamics Under Multi-Task Fine-Tuning",
        "authors": "P. Gomez, A. Fischer",
        "conference": "ICLR",
        "year": 2024,
        "status": "Spotlight",
        "abstract": "We study subspace interference between task-specific LoRA adapters and propose orthogonal rank allocation.",
    },
    {
        "title": "Direct Preference Optimization with Length-Controlled Margins",
        "authors": "E. Kim, J. Choi",
        "conference": "ICLR",
        "year": 2024,
        "status": "Oral",
        "abstract": "We show standard preference optimization induces verbosity bias and introduce margin-calibrated length normalization.",
    },
    {
        "title": "PaperArena: Evaluating Tool-Augmented Agentic Reasoning on Scientific Literature",
        "authors": "D. Wang, M. Cheng, S. Yu, Z. Liu",
        "conference": "ICML",
        "year": 2025,
        "status": "Oral",
        "abstract": "We introduce a tool-augmented agentic benchmark spanning multi-step reasoning, multimodal parsing, cross-paper synthesis, and database interfacing.",
    },
    {
        "title": "Hybrid BM25 and Dense Reranking for Long Scientific Document Retrieval",
        "authors": "A. Kovacs, I. Varga, M. Horvath",
        "conference": "ICML",
        "year": 2025,
        "status": "Spotlight",
        "abstract": "We combine sparse BM25 scoring with dense cross-encoder reranking for long scientific papers, achieving 86.4% Recall@5 on SciFact at 42ms latency.",
    },
    {
        "title": "Mitigating Tool Usage Imbalance in Tool-Augmented Agentic Workflows",
        "authors": "S. Li, H. Wang, Q. Chen",
        "conference": "ICML",
        "year": 2025,
        "status": "Oral",
        "abstract": "We diagnose over-reliance on code execution and web search in tool-augmented agentic systems and introduce cost-aware trajectory regularization.",
    },
    {
        "title": "Sandboxed Execution Traces for Self-Correcting Tool-Augmented Agentic Planners",
        "authors": "O. Hassan, M. Ali",
        "conference": "ICML",
        "year": 2025,
        "status": "Spotlight",
        "abstract": "We equip tool-augmented agentic planners with structured error-recovery memory that cuts parameter errors by 38%.",
    },
    {
        "title": "Item Response Theory Diagnostics for Tool-Augmented Agentic Benchmarks",
        "authors": "Z. Liu, J. Li, Q. Liu",
        "conference": "ICML",
        "year": 2025,
        "status": "Poster",
        "abstract": "We apply 2-parameter logistic item response theory to disentangle item difficulty and latent model ability across tool-augmented agentic evaluations.",
    },
    {
        "title": "Quantization-Aware Training for 4-Bit Scientific Language Models",
        "authors": "R. Zhang, C. Xu",
        "conference": "ICML",
        "year": 2024,
        "status": "Poster",
        "abstract": "We preserve mathematical reasoning precision in 4-bit quantized language models using Hessian-weighted activation clipping.",
    },
    {
        "title": "Diffusion Bridge Matching for Molecular Conformation Generation",
        "authors": "H. Sato, K. Ito",
        "conference": "ICML",
        "year": 2024,
        "status": "Oral",
        "abstract": "We introduce SE(3)-equivariant diffusion bridges that accelerate 3D molecular conformation sampling by 5x.",
    },
    {
        "title": "Continual Pretraining Without Catastrophic Forgetting on Code Corpora",
        "authors": "M. Novak, L. Kral",
        "conference": "ICML",
        "year": 2024,
        "status": "Spotlight",
        "abstract": "We evaluate replay schedules and learning-rate re-warming for continual pretraining of code generation transformers.",
    },
    {
        "title": "Differentiable Theorem Proving with Symbolic Verifier Feedback",
        "authors": "A. Banerjee, N. Roy",
        "conference": "ICML",
        "year": 2024,
        "status": "Poster",
        "abstract": "We pair neural tactic generators with formal Lean verifier feedback to synthesize multi-step mathematical proofs.",
    },
]


def init_sample_db(db_path: str | Path = config.DB_PATH, force_reset: bool = False) -> int:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(str(path))) as conn:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    authors TEXT NOT NULL,
                    conference TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    abstract TEXT NOT NULL
                )
                """
            )

            if force_reset:
                cursor.execute("DELETE FROM papers")

            cursor.execute("SELECT COUNT(*) FROM papers")
            existing_count = int(cursor.fetchone()[0])

            if existing_count == 0:
                cursor.executemany(
                    """
                    INSERT INTO papers (title, authors, conference, year, status, abstract)
                    VALUES (:title, :authors, :conference, :year, :status, :abstract)
                    """,
                    SAMPLE_CONFERENCE_PAPERS,
                )
                existing_count = len(SAMPLE_CONFERENCE_PAPERS)

    return existing_count


def _parse_conference_from_stem(stem: str) -> tuple[str, int]:
    import re

    lower = stem.strip().lower()
    m = re.match(r"^([a-z_-]+?)(\d{4})$", lower)
    raw_conf = m.group(1) if m else lower
    year = int(m.group(2)) if m else 2025
    name_map = {
        "nips": "NeurIPS",
        "neurips": "NeurIPS",
        "iclr": "ICLR",
        "icml": "ICML",
        "cvpr": "CVPR",
        "www": "WWW",
    }
    return name_map.get(raw_conf, raw_conf.upper()), year


def build_official_conference_db(
    selected_dir: str | Path = config.OFFICIAL_SELECTED_DIR,
    db_path: str | Path = config.OFFICIAL_DB_PATH,
) -> int:
    src_dir = Path(selected_dir)
    json_files = sorted(src_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No conference JSON files found in {src_dir}")

    rows: List[Dict[str, Any]] = []
    for jf in json_files:
        conf_name, year = _parse_conference_from_stem(jf.stem)
        with open(jf, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, list):
            continue
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            raw_authors = entry.get("authors") or entry.get("author") or ""
            if isinstance(raw_authors, list):
                authors = ", ".join(str(a).strip() for a in raw_authors if str(a).strip())
            else:
                authors = str(raw_authors).strip()
            status = str(entry.get("status") or "Accepted").strip()
            abstract = str(entry.get("abstract") or "").strip()
            track = str(entry.get("track") or "").strip()
            primary_area = str(entry.get("primary_area") or "").strip()
            paper_id = str(entry.get("id") or "").strip()
            rows.append(
                {
                    "title": title,
                    "authors": authors,
                    "conference": conf_name,
                    "year": year,
                    "status": status,
                    "abstract": abstract,
                    "track": track,
                    "primary_area": primary_area,
                    "paper_id": paper_id,
                }
            )

    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    with closing(sqlite3.connect(str(tmp_db))) as conn:
        with conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    authors TEXT NOT NULL,
                    conference TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    track TEXT NOT NULL DEFAULT '',
                    primary_area TEXT NOT NULL DEFAULT '',
                    paper_id TEXT NOT NULL DEFAULT ''
                )
                """
            )
            cur.executemany(
                """
                INSERT INTO papers
                    (title, authors, conference, year, status, abstract, track, primary_area, paper_id)
                VALUES
                    (:title, :authors, :conference, :year, :status, :abstract, :track, :primary_area, :paper_id)
                """,
                rows,
            )
            cur.execute("CREATE INDEX idx_papers_conf_year ON papers(conference, year)")
            cur.execute("CREATE INDEX idx_papers_status ON papers(status)")

    tmp_db.replace(target)
    return len(rows)


def _draw_pdf_document(
    output_path: Path,
    title: str,
    authors: str,
    venue: str,
    sections: List[tuple[str, str]],
    tables: List[Dict[str, Any]],
) -> None:
    import pymupdf as fitz

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    margin_x = 50
    max_width = 495
    y = 55.0

    def ensure_space(needed: float) -> None:
        nonlocal page, y
        if y + needed > 785:
            page = doc.new_page(width=595, height=842)
            y = 55.0

    def write_wrapped(text: str, fontsize: float = 10.5, bold: bool = False, spacing: float = 4.0) -> None:
        nonlocal page, y
        fontname = "hebo" if bold else "helv"
        line_height = fontsize * 1.38
        chars_per_line = max(40, int(max_width / (fontsize * 0.52)))
        for paragraph in text.split("\n"):
            paragraph = paragraph.strip()
            if not paragraph:
                y += line_height * 0.5
                continue
            words = paragraph.split()
            line = ""
            for word in words:
                candidate = f"{line} {word}".strip()
                if len(candidate) <= chars_per_line:
                    line = candidate
                else:
                    ensure_space(line_height + 4)
                    page.insert_text((margin_x, y), line, fontsize=fontsize, fontname=fontname)
                    y += line_height
                    line = word
            if line:
                ensure_space(line_height + 4)
                page.insert_text((margin_x, y), line, fontsize=fontsize, fontname=fontname)
                y += line_height
        y += spacing

    write_wrapped(title, fontsize=15.0, bold=True, spacing=6.0)
    write_wrapped(authors, fontsize=10.5, bold=False, spacing=2.0)
    write_wrapped(venue, fontsize=9.5, bold=False, spacing=10.0)
    page.draw_line((margin_x, y - 4), (margin_x + max_width, y - 4), color=(0.3, 0.3, 0.3), width=0.8)
    y += 8.0

    for heading, body in sections:
        ensure_space(36)
        write_wrapped(heading, fontsize=12.0, bold=True, spacing=3.0)
        write_wrapped(body, fontsize=10.0, bold=False, spacing=8.0)

    for table_spec in tables:
        caption: str = table_spec["caption"]
        headers: List[str] = table_spec["headers"]
        rows: List[List[str]] = table_spec["rows"]
        col_widths: List[float] = table_spec.get(
            "col_widths", [max_width / len(headers)] * len(headers)
        )
        row_h = 22.0
        total_h = 24.0 + row_h * (len(rows) + 1) + 14.0
        ensure_space(total_h)

        write_wrapped(caption, fontsize=10.5, bold=True, spacing=4.0)
        table_top = y
        all_rows = [headers] + rows

        for r_idx, row in enumerate(all_rows):
            x = margin_x
            row_top = table_top + r_idx * row_h
            row_bot = row_top + row_h
            for c_idx, cell_val in enumerate(row):
                cw = col_widths[c_idx]
                rect = fitz.Rect(x, row_top, x + cw, row_bot)
                fill = (0.91, 0.94, 0.98) if r_idx == 0 else None
                page.draw_rect(rect, color=(0.25, 0.25, 0.25), fill=fill, width=0.7)
                fontname = "hebo" if r_idx == 0 else "helv"
                page.insert_text(
                    (x + 4, row_top + 14.5),
                    str(cell_val),
                    fontsize=8.8,
                    fontname=fontname,
                )
                x += cw

        y = table_top + len(all_rows) * row_h + 16.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    doc.close()


def ensure_sample_pdfs(papers_dir: str | Path = config.PAPERS_DIR) -> List[Path]:
    target_dir = Path(papers_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    real_pdf_src = config.PROJECT_ROOT / "2510.10909v4.pdf"
    real_pdf_dst = target_dir / "paperarena_2510.10909v4.pdf"
    if real_pdf_src.is_file() and not real_pdf_dst.is_file():
        shutil.copy2(real_pdf_src, real_pdf_dst)
    if real_pdf_dst.is_file():
        created.append(real_pdf_dst)

    p2 = target_dir / "adaptive_tool_routing_2025.pdf"
    if not p2.is_file():
        _draw_pdf_document(
            output_path=p2,
            title="Adaptive Tool Routing for Cost-Efficient Scientific Agents",
            authors="Lin Chen, Mihai Popa, Andrei Dumitrescu",
            venue="Published at ICLR 2025 (Oral Presentation)",
            sections=[
                (
                    "Abstract",
                    "Tool-augmented LLM agents achieve strong scientific QA results but suffer from severe tool usage imbalance, frequently calling expensive general-purpose tools such as code executors and web searchers on simple lookup queries. We propose Adaptive Tool Routing (ATR), a two-stage framework that classifies question complexity into simple, medium, or complex tiers, selects a minimal tool subset, allocates a dynamic step budget, and invokes a full-toolset fallback only when confidence drops. On SciBench-Agent, ATR improves accuracy from 64.2% to 68.5% while cutting average latency by 50.0% and cost by 50.0%.",
                ),
                (
                    "1. Introduction and Motivation",
                    "Standard ReAct agents (Yao et al., 2023) expose every tool at every step. Empirically, exposing all five research tools inflates prompt tokens and encourages unnecessary trial-and-error calls. Prior work such as Toolformer (Schick et al., 2023) learns self-supervised tool invocation APIs, but does not dynamically prune toolsets per query complexity. Our router acts as a lightweight pre-execution controller.",
                ),
                (
                    "2. Adaptive Routing Objective",
                    "Given a research query q, the router predicts complexity tier c in {simple, medium, complex} and assigns max_steps budgets of 4, 6, and 9 respectively. To compare agents across accuracy and API expense, we define the Cost-Efficiency Utility in Equation (1) as: U = alpha * Accuracy_ratio - beta * Cost_per_100_queries, where alpha = 1.0, beta = 0.25, Accuracy_ratio is accuracy in [0, 1], and Cost_per_100_queries is total USD cost for 100 queries (i.e., 100 * cost_per_query). For example, an agent with 0.685 accuracy and $0.021 per query has Cost_per_100_queries = $2.10 and utility U = 1.0 * 0.685 - 0.25 * 2.10 = 0.160.",
                ),
                (
                    "3. Fallback Policy and Experimental Setup",
                    "If the selected tool subset returns an execution error or fails to locate supporting evidence within the allocated step budget, ATR triggers a fallback pass exposing all 5 tools. In our experiments, fallback is triggered on 14% of medium and hard queries, recovering 6.4 percentage points of accuracy relative to the no-fallback ablation.",
                ),
                (
                    "References",
                    "[1] Yao, S., Zhao, J., Yu, D., et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. ICLR 2023. arXiv:2210.03629.\n[2] Schick, T., Dwivedi-Yu, J., Dessi, R., et al. (2023). Toolformer: Language Models Can Teach Themselves to Use Tools. NeurIPS 2023. arXiv:2302.04761.",
                ),
            ],
            tables=[
                {
                    "caption": "Table 1. Main comparison on SciBench-Agent across accuracy, reasoning steps, latency, and per-query API cost.",
                    "headers": ["Method", "Accuracy (%)", "Avg Steps", "Latency (s)", "Cost/Query ($)"],
                    "rows": [
                        ["Baseline ReAct", "64.2", "8.4", "12.6", "0.042"],
                        ["Static-Subset", "58.0", "4.1", "5.8", "0.019"],
                        ["Adaptive Router", "68.5", "4.6", "6.3", "0.021"],
                    ],
                    "col_widths": [135, 90, 85, 90, 95],
                },
                {
                    "caption": "Table 2. Ablation study of Adaptive Tool Routing components on SciBench-Agent.",
                    "headers": ["Variant", "Accuracy (%)", "Avg Steps", "Efficiency (%)"],
                    "rows": [
                        ["ATR w/o Fallback", "62.1", "4.2", "74.5"],
                        ["ATR w/o Step Budget", "66.0", "6.1", "61.8"],
                        ["Full Adaptive Router", "68.5", "4.6", "79.2"],
                    ],
                    "col_widths": [165, 110, 110, 110],
                },
            ],
        )
    created.append(p2)

    p3 = target_dir / "time_series_llm_forecasting_2025.pdf"
    if not p3.is_file():
        _draw_pdf_document(
            output_path=p3,
            title="Evaluating Foundation Models for Long-Horizon Multivariate Time Series Forecasting",
            authors="Minghao Tan, Qi Liu, Shuo Yu",
            venue="Published at NeurIPS 2025 (Oral Presentation)",
            sections=[
                (
                    "Abstract",
                    "Large language models have recently been adapted for multivariate time series forecasting through cross-modal reprogramming. However, careful ablations reveal that replacing the frozen LLM backbone with a lightweight linear attention layer often matches or surpasses full LLM variants at a fraction of the compute cost. We evaluate PatchTST, Time-LLM, Time-LLM w/o LLM, and Chronos-Base across ETTh1 and Weather benchmarks.",
                ),
                (
                    "1. Benchmark Protocol and Metrics",
                    "All models are evaluated using rolling forecast horizons H in {96, 192, 336, 720} with input lookback window L = 512. We report mean squared error (MSE) and mean absolute error (MAE) averaged across all four horizons. To measure relative gains over the strongest non-LLM transformer baseline PatchTST (Nie et al., 2023), Equation (2) defines Normalized Forecasting Gain: NFG = ((Metric_base - Metric_new) / Metric_base) * 100%.",
                ),
                (
                    "2. Key Ablation Findings",
                    "On ETTh1, removing the frozen LLM backbone (Time-LLM w/o LLM) lowers average MSE from 0.379 (PatchTST) to 0.372 and lowers MAE from 0.400 to 0.390. Moreover, inference throughput increases by 6.8x because token reprogramming and 7B-parameter forward passes are eliminated. These findings corroborate recent debates questioning whether general language pretraining transfers effectively to numerical series.",
                ),
                (
                    "References",
                    "[1] Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST). ICLR 2023. arXiv:2211.14730.\n[2] Jin, M., Wang, S., Ma, L., et al. (2024). Time-LLM: Time Series Forecasting by Reprogramming Large Language Models. ICLR 2024. arXiv:2310.01728.",
                ),
            ],
            tables=[
                {
                    "caption": "Table 1. Average long-horizon forecasting MSE and MAE on ETTh1 and Weather datasets.",
                    "headers": ["Model", "ETTh1 MSE", "ETTh1 MAE", "Weather MSE", "Weather MAE"],
                    "rows": [
                        ["PatchTST", "0.379", "0.400", "0.226", "0.264"],
                        ["Time-LLM", "0.376", "0.398", "0.224", "0.262"],
                        ["Time-LLM w/o LLM", "0.372", "0.390", "0.221", "0.258"],
                        ["Chronos-Base", "0.388", "0.405", "0.235", "0.271"],
                    ],
                    "col_widths": [135, 90, 90, 90, 90],
                }
            ],
        )
    created.append(p3)

    p4 = target_dir / "machine_unlearning_privacy_2025.pdf"
    if not p4.is_file():
        _draw_pdf_document(
            output_path=p4,
            title="Leveraging Per-Instance Differential Privacy for Certified Machine Unlearning",
            authors="Rohan Patel, Karen Morales, Hao Zhao",
            venue="Published at NeurIPS 2025 (Oral Presentation)",
            sections=[
                (
                    "Abstract",
                    "Data protection regulations grant individuals the right to request deletion of their training records from deployed machine learning models. Exact retraining from scratch is prohibitively expensive for modern deep architectures. We propose PerInstance-MU, a certified machine unlearning algorithm grounded in per-instance differential privacy that reduces unlearning runtime from 420.0 seconds to 12.6 seconds on CIFAR-10 while maintaining 90.8% test accuracy.",
                ),
                (
                    "1. Related Work",
                    "The first paragraph of Related Work highlights machine unlearning as a topic of rapidly growing interest across premier AI conferences such as NeurIPS. Early partition-based approaches such as SISA (Bourtoule et al., 2021) shard training datasets into isolated slices to limit retraining scope, but suffer accuracy degradation as shard counts increase. Approximate gradient-ascent methods are faster yet lack formal deletion certificates.",
                ),
                (
                    "2. Certified Privacy Bound (Theorem 1)",
                    "Theorem 1 proves that under L2-clipped per-sample sensitivity Delta, Gaussian noise scale sigma, and failure probability delta, the certified unlearning privacy parameter satisfies Equation (3): epsilon_unlearn = (Delta * sqrt(2 * ln(1.25 / delta))) / sigma. In our default CIFAR-10 configuration, Delta = 0.5, delta = 1e-5, and sigma = 2.0.",
                ),
                (
                    "References",
                    "[1] Bourtoule, L., Chandrasekaran, V., Choquette-Choo, C. A., et al. (2021). Machine Unlearning (SISA). IEEE Symposium on Security and Privacy. arXiv:1912.03817.\n[2] Sekhari, A., Acharya, J., Kamath, G., & Suresh, A. T. (2021). Remember What You Want to Forget: Algorithms for Machine Unlearning. NeurIPS 2021. arXiv:2103.03279.",
                ),
            ],
            tables=[
                {
                    "caption": "Table 1. Unlearning accuracy, runtime, and membership inference audit (MIA) gap on CIFAR-10 (ResNet-18).",
                    "headers": ["Method", "Test Acc (%)", "Unlearn Time (s)", "MIA Gap (%)"],
                    "rows": [
                        ["Exact Retraining", "91.4", "420.0", "0.0"],
                        ["SISA (5 shards)", "89.2", "84.5", "1.2"],
                        ["Gradient Ascent", "86.5", "9.8", "3.8"],
                        ["PerInstance-MU", "90.8", "12.6", "0.4"],
                    ],
                    "col_widths": [155, 110, 125, 105],
                }
            ],
        )
    created.append(p4)

    p5 = target_dir / "retrieval_augmented_science_2025.pdf"
    if not p5.is_file():
        _draw_pdf_document(
            output_path=p5,
            title="Hybrid BM25 and Dense Reranking for Long Scientific Document Retrieval",
            authors="Adam Kovacs, Istvan Varga, Marta Horvath",
            venue="Published at ICML 2025 (Spotlight)",
            sections=[
                (
                    "Abstract",
                    "Scientific question answering requires locating precise mathematical definitions, experimental hyperparameters, and citations inside 15-to-30-page PDFs. Pure dense embeddings frequently miss rare technical acronyms and numerical identifiers, while lexical BM25 misses conceptual paraphrases. We evaluate a two-stage hybrid retriever combining BM25 candidate selection with lightweight cross-encoder reranking across SciFact and QASPER.",
                ),
                (
                    "1. Background on Retrieval-Augmented Generation",
                    "Since the foundational introduction of retrieval-augmented generation (Lewis et al., 2020), the topic of retrieval-augmented generation has expanded dramatically at venues such as ICLR. In scientific settings, chunk size and overlap strongly govern evidence recall; we adopt 800-character chunks with 150-character overlap to preserve full equation contexts and table captions.",
                ),
                (
                    "2. Hybrid Scoring Formula",
                    "Given normalized lexical score S_BM25 in [0, 1] and normalized dense score S_dense in [0, 1], our fusion score in Equation (1) is defined as: S_hybrid = lambda * S_BM25 + (1 - lambda) * S_dense, where the validated default mixing weight is lambda = 0.35. Higher lambda prioritizes exact formula and entity tokens, whereas lower lambda emphasizes semantic paraphrases.",
                ),
                (
                    "References",
                    "[1] Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020. arXiv:2005.11401.\n[2] Dasigi, P., Lo, K., Beltagy, I., et al. (2021). A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers (QASPER). NAACL 2021. arXiv:2105.03011.",
                ),
            ],
            tables=[
                {
                    "caption": "Table 1. Retrieval Recall@5 (%) and median query latency (ms) on SciFact and QASPER.",
                    "headers": ["Retriever", "SciFact R@5 (%)", "QASPER R@5 (%)", "Latency (ms)"],
                    "rows": [
                        ["BM25-Only", "74.0", "68.5", "18"],
                        ["Dense-Only", "79.2", "73.1", "95"],
                        ["Hybrid-Rerank", "86.4", "81.7", "42"],
                    ],
                    "col_widths": [145, 120, 120, 110],
                }
            ],
        )
    created.append(p5)

    return created


def load_benchmark(path: str | Path = config.BENCHMARK_PATH) -> List[BenchmarkItem]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, list):
        raise ValueError(f"Expected a JSON list in {file_path}, got {type(raw_data).__name__}")

    return [BenchmarkItem.model_validate(entry) for entry in raw_data]


def load_paperarena_json_dir(qa_dir: str | Path) -> List[BenchmarkItem]:
    tool_alias_map = {
        "pdf parser": "pdf_search",
        "context retriever": "pdf_search",
        "rag": "pdf_search",
        "table analyzer": "table_extractor",
        "data analyzer": "table_extractor",
        "figure analyzer": "table_extractor",
        "database querier": "database_querier",
        "paper database query": "database_querier",
        "code executor": "code_executor",
        "cross-ref searcher": "arxiv_search",
        "cross-ref lookup": "arxiv_search",
        "web searcher": "arxiv_search",
        "web search": "arxiv_search",
    }

    items: List[BenchmarkItem] = []
    for json_file in sorted(Path(qa_dir).glob("*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        pdf_file = f"{json_file.stem}.pdf"
        for qa in data.get("qa", []):
            raw_chain = qa.get("tool_chain", [])
            mapped_chain: List[str] = []
            prev_raw_norm: Optional[str] = None
            for raw_tool in raw_chain:
                raw_norm = str(raw_tool).strip().lower()
                mapped = tool_alias_map.get(raw_norm, "pdf_search")
                if mapped_chain and mapped_chain[-1] == mapped and prev_raw_norm != raw_norm:
                    prev_raw_norm = raw_norm
                    continue
                mapped_chain.append(mapped)
                prev_raw_norm = raw_norm
            if "database_querier" in mapped_chain:
                category = "database"
            elif "arxiv_search" in mapped_chain:
                category = "cross_paper"
            elif "table_extractor" in mapped_chain:
                category = "multimodal_table"
            else:
                category = "multi_step"

            difficulty = str(qa.get("difficulty", "medium")).strip().lower()
            if difficulty not in config.DIFFICULTIES:
                difficulty = "medium"

            items.append(
                BenchmarkItem(
                    id=f"{json_file.stem}_qa{qa.get('qa_id', len(items) + 1)}",
                    question=str(qa.get("question", "")),
                    pdf_file=pdf_file,
                    category=category,
                    difficulty=difficulty,
                    ground_truth=str(qa.get("answer", "")),
                    minimal_tool_chain=mapped_chain or ["pdf_search"],
                )
            )
    return items


def ensure_sample_assets() -> Dict[str, Any]:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    db_count = init_sample_db(config.DB_PATH)
    pdf_paths = ensure_sample_pdfs(config.PAPERS_DIR)
    benchmark_count = 0
    if config.BENCHMARK_PATH.is_file():
        benchmark_count = len(load_benchmark(config.BENCHMARK_PATH))

    return {
        "db_papers": db_count,
        "pdf_count": len(pdf_paths),
        "benchmark_items": benchmark_count,
    }


if __name__ == "__main__":
    summary = ensure_sample_assets()
    print(f"Sample assets ready: {summary}")
