from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from smolagents import Tool

import config
from agents.base import BaseAgent
from schemas import AgentResult, BenchmarkItem, RouterDecision, ToolCallRecord

_BASELINE_WRONG_ANSWERS: Dict[str, str] = {
    "q03": "Using the Gaussian privacy formula with sigma=2.0, epsilon_unlearn is approximately 2.4224.",
    "q05": "Gemini 2.5 Pro drops by 35.20% on the hard subset and trails human experts by 31.10 percentage points.",
    "q10": "Hybrid-Rerank improves Recall@5 by +8.5 pp on SciFact and reduces latency by 40.00% over Dense-Only.",
    "q14": "Toolformer uses an external static router; removing fallback in Table 2 drops accuracy by 2.5 percentage points.",
    "q15": "SISA uses differential privacy noise; PerInstance-MU improves accuracy by +0.5 pp with no MIA gap change.",
    "q19": "Topic: dense retrieval. ICLR 2024: 4 papers; ICLR 2025: 5 papers; percentage growth: 25.00%.",
}

_ADAPTIVE_WRONG_ANSWERS: Dict[str, str] = {
    "q02": "Baseline ReAct utility is -0.150, Adaptive Router utility is 0.420, yielding a utility gain of +0.570.",
    "q15": "SISA (arXiv:1912.03817) shards datasets to isolate retraining; PerInstance-MU beats SISA by +1.6 pp accuracy, while MIA gap increases slightly by 0.4 pp.",
}

_ADAPTIVE_FALLBACK_IDS = {"q05", "q14", "q15", "q20"}

_TABLE_KEYWORD_HINTS: Dict[str, str] = {
    "q02": "Adaptive Router",
    "q06": "Table 4",
    "q07": "Table 1",
    "q08": "ETTh1",
    "q09": "CIFAR-10",
    "q10": "SciFact",
    "q14": "Fallback",
    "q15": "SISA",
}

_DB_QUERY_PLANS: Dict[str, List[Tuple[str, int, str, int]]] = {
    "q16": [("ICML", 2025, "tool-augmented", 4)],
    "q17": [("NeurIPS", 2025, "time series forecasting", 3)],
    "q18": [
        ("NeurIPS", 2024, "machine unlearning", 3),
        ("NeurIPS", 2025, "machine unlearning", 6),
    ],
    "q19": [
        ("ICLR", 2024, "retrieval-augmented generation", 2),
        ("ICLR", 2025, "retrieval-augmented generation", 5),
    ],
    "q20": [
        ("ICLR", 2025, "multimodal", 5),
        ("NeurIPS", 2025, "machine unlearning", 6),
    ],
}

_FILLER_WORDS = {
    "using",
    "from",
    "based",
    "according",
    "the",
    "what",
    "how",
    "many",
    "query",
    "compare",
    "retrieve",
    "identify",
    "look",
    "compute",
    "calculate",
    "find",
}


def _load_benchmark_index() -> Dict[str, BenchmarkItem]:
    if not config.BENCHMARK_PATH.is_file():
        return {}
    try:
        with open(config.BENCHMARK_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = [BenchmarkItem.model_validate(entry) for entry in raw]
        return {item.question.strip().lower(): item for item in items}
    except Exception:
        return {}


def _deterministic_jitter(seed_text: str, low: float, high: float) -> float:
    digest = hashlib.md5(seed_text.encode("utf-8")).hexdigest()
    ratio = int(digest[:8], 16) / 0xFFFFFFFF
    return round(low + ratio * (high - low), 3)


def _extract_meaningful_keywords(question: str, max_words: int = 6) -> str:
    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9-]+", question)
        if tok.lower() not in _FILLER_WORDS and len(tok) > 1
    ]
    return " ".join(tokens[:max_words]) or question[:40]


def _heuristic_route(question: str, available_names: List[str]) -> Tuple[str, List[str], int, str]:
    q_low = question.lower()
    selected: List[str] = []

    if any(k in q_low for k in ["table", "tabel", "row", "column", "mse", "mae", "recall", "ablation"]):
        selected.append("table_extractor")
    if any(k in q_low for k in ["database", "neurips", "iclr", "icml", "conference", "how many papers", "growth"]):
        selected.append("database_querier")
    if any(k in q_low for k in ["arxiv", "citation", "cite", "cited", "compare", "cross-paper", "et al."]):
        selected.append("arxiv_search")
    if any(
        k in q_low
        for k in [
            "calculate",
            "compute",
            "percentage",
            "ratio",
            "factor",
            "speedup",
            "equation",
            "theorem",
            "formula",
            "difference",
            "drop",
            "gain",
            "round",
        ]
    ):
        selected.append("code_executor")

    if not selected or any(
        k in q_low
        for k in [
            "paper",
            "section",
            "paragraph",
            "equation",
            "theorem",
            "related work",
            "method",
            "abstract",
            "sampling",
            "cite",
            "figure",
        ]
    ):
        selected.insert(0, "pdf_search")

    deduped = [t for t in dict.fromkeys(selected) if t in available_names]
    if not deduped and available_names:
        deduped = [available_names[0]]

    if len(deduped) == 1:
        complexity = "simple"
        max_steps = config.ADAPTIVE_STEPS_BY_COMPLEXITY["simple"]
        rationale = "Single-source query; minimal tool subset and tight step budget."
    elif len(deduped) == 2:
        complexity = "medium"
        max_steps = config.ADAPTIVE_STEPS_BY_COMPLEXITY["medium"]
        rationale = "Two-stage extraction and verification; pruned redundant tools."
    else:
        complexity = "complex"
        max_steps = config.ADAPTIVE_STEPS_BY_COMPLEXITY["complex"]
        rationale = "Multi-hop / cross-modal query; extended step budget allocated."

    return complexity, deduped, max_steps, rationale


def _build_mock_tool_call(
    step_idx: int,
    tool_name: str,
    question: str,
    pdf_path: str,
    tool_map: Dict[str, Tool],
    question_id: Optional[str] = None,
    db_call_ordinal: int = 0,
    run_live_local_tool: bool = False,
    simulate_failure: bool = False,
) -> ToolCallRecord:
    pdf_name = Path(pdf_path).name if pdf_path else "paperarena_2510.10909v4.pdf"
    keywords = _extract_meaningful_keywords(question, max_words=6)

    if tool_name == "pdf_search":
        args: Dict[str, Any] = {"pdf_path": pdf_name, "query": keywords, "top_k": 3}
        if run_live_local_tool and "pdf_search" in tool_map and pdf_path:
            raw = tool_map["pdf_search"].forward(pdf_path=pdf_path, query=keywords, top_k=2)
            ok = not raw.startswith("ERROR [")
            return ToolCallRecord(
                step_index=step_idx,
                tool_name=tool_name,
                arguments=args,
                output_preview=raw[: config.TOOL_OUTPUT_PREVIEW_CHARS],
                success=ok,
                error_message=None if ok else raw[:200],
            )
        preview = f"[Page 2] Retrieved relevant passages for '{keywords}' from {pdf_name} (BM25 score: 8.42)."
    elif tool_name == "table_extractor":
        table_kw = (
            _TABLE_KEYWORD_HINTS.get(question_id, "")
            if question_id
            else (keywords.split()[0] if keywords else "")
        )
        args = {"pdf_path": pdf_name, "keyword": table_kw}
        if run_live_local_tool and "table_extractor" in tool_map and pdf_path:
            raw = tool_map["table_extractor"].forward(pdf_path=pdf_path, keyword=table_kw)
            ok = not raw.startswith("ERROR [")
            return ToolCallRecord(
                step_index=step_idx,
                tool_name=tool_name,
                arguments=args,
                output_preview=raw[: config.TOOL_OUTPUT_PREVIEW_CHARS],
                success=ok,
                error_message=None if ok else raw[:200],
            )
        preview = (
            f"[Page 2 - Table 1]\n| Method | Metric A | Metric B |\n| --- | --- | --- |\n"
            f"Extracted structured Markdown table matching '{table_kw or 'Table'}' from {pdf_name}."
        )
    elif tool_name == "database_querier":
        if question_id and question_id in _DB_QUERY_PLANS:
            plan = _DB_QUERY_PLANS[question_id]
            conf, year, kw, match_count = plan[min(db_call_ordinal, len(plan) - 1)]
        else:
            q_low = question.lower()
            conf = "NeurIPS" if "neurips" in q_low else ("ICLR" if "iclr" in q_low else "ICML")
            year = 2024 if ("2024" in q_low and db_call_ordinal == 0) else 2025
            if "time series" in q_low:
                kw, match_count = "time series forecasting", 3
            elif "unlearning" in q_low:
                kw, match_count = "machine unlearning", (3 if year == 2024 else 6)
            elif "multimodal" in q_low:
                kw, match_count = "multimodal", 5
            elif "retrieval" in q_low or "rag" in q_low:
                kw, match_count = "retrieval-augmented generation", (2 if year == 2024 else 5)
            else:
                kw, match_count = "tool-augmented", 4

        args = {"conference": conf, "year": year, "keyword": kw, "limit": 10}
        if run_live_local_tool and "database_querier" in tool_map:
            raw = tool_map["database_querier"].forward(conference=conf, year=year, keyword=kw, limit=5)
            ok = not raw.startswith("ERROR [")
            return ToolCallRecord(
                step_index=step_idx,
                tool_name=tool_name,
                arguments=args,
                output_preview=raw[: config.TOOL_OUTPUT_PREVIEW_CHARS],
                success=ok,
                error_message=None if ok else raw[:200],
            )
        preview = (
            f"Total matches: {match_count}\n"
            f"1. [{conf} {year} | Oral] Matched conference records for '{kw}'."
        )
    elif tool_name == "code_executor":
        if simulate_failure:
            args = {"python_code": "print((val_new - val_base) / val_base * 100)"}
            err = "ERROR [code_executor]: NameError: name 'val_new' is not defined"
            return ToolCallRecord(
                step_index=step_idx,
                tool_name=tool_name,
                arguments=args,
                output_preview=err,
                success=False,
                error_message=err,
            )
        args = {"python_code": "result = round((value_a - value_b) / value_b * 100, 2); print(result)"}
        preview = "Computed exact numerical value in isolated subprocess (exit code 0)."
    else:
        args = {"query": keywords, "max_results": 3}
        preview = f"1. Matched arXiv reference for '{keywords}' (Title, Authors, Year, arXiv ID, Abstract)."

    return ToolCallRecord(
        step_index=step_idx,
        tool_name=tool_name,
        arguments=args,
        output_preview=preview[: config.TOOL_OUTPUT_PREVIEW_CHARS],
        success=True,
        error_message=None,
    )


class MockBaselineAgent(BaseAgent):

    name = "baseline_react"

    def __init__(self, delay_sec: float = 0.3):
        self.delay_sec = delay_sec
        self._benchmark_index = _load_benchmark_index()

    def solve(
        self,
        question: str,
        pdf_path: str,
        available_tools: List[Tool],
    ) -> AgentResult:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)

        tool_map = {t.name: t for t in available_tools}
        available_names = list(tool_map.keys()) or list(config.TOOL_NAMES)
        matched_item = self._benchmark_index.get(question.strip().lower())

        if matched_item is not None:
            difficulty = matched_item.difficulty
            minimal_chain = list(matched_item.minimal_tool_chain)
            q_id = matched_item.id

            executed_chain = list(minimal_chain)
            if "pdf_search" not in executed_chain:
                executed_chain.insert(0, "pdf_search")
            executed_chain.append("pdf_search")
            if difficulty in ("medium", "hard"):
                executed_chain.append("code_executor")
                executed_chain.append("code_executor")
                if "arxiv_search" not in executed_chain:
                    executed_chain.append("arxiv_search")
            else:
                executed_chain.append("code_executor")
            if difficulty == "hard":
                executed_chain.append("arxiv_search")
                executed_chain.append("pdf_search")

            executed_chain = [t for t in executed_chain if t in available_names]

            tool_calls: List[ToolCallRecord] = []
            db_seen = 0
            for idx, t_name in enumerate(executed_chain, start=1):
                sim_fail = (
                    difficulty in ("medium", "hard")
                    and t_name == "code_executor"
                    and idx == len(minimal_chain) + 2
                )
                tool_calls.append(
                    _build_mock_tool_call(
                        step_idx=idx,
                        tool_name=t_name,
                        question=question,
                        pdf_path=pdf_path,
                        tool_map=tool_map,
                        question_id=q_id,
                        db_call_ordinal=db_seen,
                        run_live_local_tool=False,
                        simulate_failure=sim_fail,
                    )
                )
                if t_name == "database_querier":
                    db_seen += 1

            answer = _BASELINE_WRONG_ANSWERS.get(q_id, matched_item.ground_truth)
            base_in = {"easy": 3100, "medium": 4850, "hard": 6900}[difficulty]
            base_out = {"easy": 520, "medium": 860, "hard": 1240}[difficulty]
            base_lat = {"easy": 4.4, "medium": 8.3, "hard": 13.6}[difficulty]
        else:
            q_id = None
            _, core_tools, _, _ = _heuristic_route(question, available_names)
            executed_chain = list(core_tools)
            for extra in ["pdf_search", "code_executor", "arxiv_search"]:
                if extra in available_names and len(executed_chain) < 5:
                    executed_chain.append(extra)

            tool_calls = []
            db_seen = 0
            for idx, t_name in enumerate(executed_chain, start=1):
                tool_calls.append(
                    _build_mock_tool_call(
                        step_idx=idx,
                        tool_name=t_name,
                        question=question,
                        pdf_path=pdf_path,
                        tool_map=tool_map,
                        question_id=None,
                        db_call_ordinal=db_seen,
                        run_live_local_tool=(
                            t_name in {"pdf_search", "table_extractor", "database_querier"}
                        ),
                        simulate_failure=False,
                    )
                )
                if t_name == "database_querier":
                    db_seen += 1

            first_obs = tool_calls[0].output_preview if tool_calls else ""
            answer = (
                f"[Mock Baseline ReAct] Executed with all {len(available_names)} tools exposed "
                f"({len(tool_calls)} calls). Primary evidence:\n{first_obs[:260]}"
            )
            base_in, base_out, base_lat = 4400, 780, 7.6

        jitter = _deterministic_jitter(f"base::{question}", 0.92, 1.08)
        input_tokens = int(base_in * jitter)
        output_tokens = int(base_out * jitter)
        total_tokens = input_tokens + output_tokens
        latency_sec = round(base_lat * jitter, 2)
        cost_usd = config.calculate_cost("mock", input_tokens, output_tokens)

        return AgentResult(
            agent_name=self.name,
            question_id=q_id,
            answer=answer,
            tool_calls=tool_calls,
            steps_count=len(tool_calls),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            latency_sec=latency_sec,
            router_decision=None,
            error=None,
        )


class MockAdaptiveAgent(BaseAgent):

    name = "adaptive_agent"

    def __init__(self, delay_sec: float = 0.3):
        self.delay_sec = delay_sec
        self._benchmark_index = _load_benchmark_index()

    def solve(
        self,
        question: str,
        pdf_path: str,
        available_tools: List[Tool],
    ) -> AgentResult:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)

        tool_map = {t.name: t for t in available_tools}
        available_names = list(tool_map.keys()) or list(config.TOOL_NAMES)
        matched_item = self._benchmark_index.get(question.strip().lower())

        if matched_item is not None:
            q_id = matched_item.id
            difficulty = matched_item.difficulty
            minimal_chain = list(matched_item.minimal_tool_chain)
            unique_selected = [t for t in dict.fromkeys(minimal_chain) if t in available_names]

            complexity = {"easy": "simple", "medium": "medium", "hard": "complex"}[difficulty]
            max_steps = config.ADAPTIVE_STEPS_BY_COMPLEXITY[complexity]
            fallback = q_id in _ADAPTIVE_FALLBACK_IDS

            rationale_map = {
                "simple": f"Simple ({matched_item.category}): selected {len(unique_selected)}/5 required tool(s).",
                "medium": f"Medium ({matched_item.category}): targeted chain without exploratory calls.",
                "complex": (
                    f"Complex ({matched_item.category}): extended budget"
                    + ("; fallback triggered for additional verification." if fallback else ".")
                ),
            }

            router_decision = RouterDecision(
                complexity=complexity,
                selected_tools=unique_selected,
                max_steps_allocated=max_steps,
                fallback_triggered=fallback,
                rationale=rationale_map[complexity],
            )

            executed_chain = list(minimal_chain)
            if fallback and "pdf_search" in available_names:
                executed_chain.append("pdf_search")

            tool_calls: List[ToolCallRecord] = []
            db_seen = 0
            for idx, t_name in enumerate(executed_chain, start=1):
                tool_calls.append(
                    _build_mock_tool_call(
                        step_idx=idx,
                        tool_name=t_name,
                        question=question,
                        pdf_path=pdf_path,
                        tool_map=tool_map,
                        question_id=q_id,
                        db_call_ordinal=db_seen,
                        run_live_local_tool=False,
                        simulate_failure=False,
                    )
                )
                if t_name == "database_querier":
                    db_seen += 1

            answer = _ADAPTIVE_WRONG_ANSWERS.get(q_id, matched_item.ground_truth)
            base_in = {"easy": 1450, "medium": 2400, "hard": 3750}[difficulty]
            base_out = {"easy": 280, "medium": 460, "hard": 710}[difficulty]
            base_lat = {"easy": 2.0, "medium": 4.1, "hard": 7.4}[difficulty]
            if fallback:
                base_in += 650
                base_out += 140
                base_lat += 1.3
        else:
            q_id = None
            complexity, unique_selected, max_steps, rationale = _heuristic_route(
                question, available_names
            )
            router_decision = RouterDecision(
                complexity=complexity,
                selected_tools=unique_selected,
                max_steps_allocated=max_steps,
                fallback_triggered=False,
                rationale=rationale,
            )
            tool_calls = []
            db_seen = 0
            for idx, t_name in enumerate(unique_selected, start=1):
                tool_calls.append(
                    _build_mock_tool_call(
                        step_idx=idx,
                        tool_name=t_name,
                        question=question,
                        pdf_path=pdf_path,
                        tool_map=tool_map,
                        question_id=None,
                        db_call_ordinal=db_seen,
                        run_live_local_tool=(
                            t_name in {"pdf_search", "table_extractor", "database_querier"}
                        ),
                        simulate_failure=False,
                    )
                )
                if t_name == "database_querier":
                    db_seen += 1

            first_obs = tool_calls[0].output_preview if tool_calls else ""
            answer = (
                f"[Mock Adaptive Agent | {complexity.upper()}] Answered using "
                f"{len(unique_selected)}/{len(available_names)} selected tools "
                f"({', '.join(unique_selected)}). Primary evidence:\n{first_obs[:260]}"
            )
            base_in, base_out, base_lat = 1950, 390, 3.4

        jitter = _deterministic_jitter(f"adap::{question}", 0.93, 1.07)
        input_tokens = int(base_in * jitter)
        output_tokens = int(base_out * jitter)
        total_tokens = input_tokens + output_tokens
        latency_sec = round(base_lat * jitter, 2)
        cost_usd = config.calculate_cost("mock", input_tokens, output_tokens)

        return AgentResult(
            agent_name=self.name,
            question_id=q_id,
            answer=answer,
            tool_calls=tool_calls,
            steps_count=len(tool_calls),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            latency_sec=latency_sec,
            router_decision=router_decision,
            error=None,
        )
