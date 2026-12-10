from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import config
from schemas import EvaluatedItem

_STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "to",
    "for",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "by",
    "on",
    "at",
    "with",
    "from",
    "as",
    "that",
    "this",
    "it",
    "its",
    "be",
    "has",
    "have",
    "vs",
    "per",
}

_NEGATION_RE = re.compile(r"\b(not|no|never|cannot|can't|false|incorrect|wrong)\b", re.IGNORECASE)


def calculate_tool_efficiency(
    executed_tools: List[str],
    minimal_chain: List[str],
) -> float:
    exec_clean = [str(t).strip() for t in executed_tools if str(t).strip()]
    min_clean = [str(t).strip() for t in minimal_chain if str(t).strip()]

    if not exec_clean and not min_clean:
        return 1.0
    if not exec_clean:
        return 0.0

    overlap = sum((Counter(exec_clean) & Counter(min_clean)).values())
    return round(overlap / len(exec_clean), 4)


def _extract_numbers(text: str) -> List[float]:
    cleaned = re.sub(r"(\d),(\d{3})\b", r"\1\2", text)
    cleaned = re.sub(r"[$%]", " ", cleaned)
    cleaned = re.sub(r"(\d(?:\.\d+)?)[xX]\b", r"\1", cleaned)
    pattern = r"(?<![a-zA-Z0-9_/-])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![a-zA-Z0-9_])"
    nums: List[float] = []
    for match in re.findall(pattern, cleaned):
        try:
            nums.append(float(match))
        except ValueError:
            continue
    return nums


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[^\W_]+(?:[._-][^\W_]+)*", text.lower(), flags=re.UNICODE)
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _mock_judge_answer(
    question: str,
    ground_truth: str,
    predicted_answer: str,
) -> Tuple[bool, str]:
    gt = (ground_truth or "").strip()
    pred = (predicted_answer or "").strip()

    if not pred:
        return False, "Predicted answer is empty and does not address the question."

    gt_norm = re.sub(r"\s+", " ", gt.lower())
    pred_norm = re.sub(r"\s+", " ", pred.lower())

    gt_has_neg = bool(_NEGATION_RE.search(gt_norm))
    pred_has_neg = bool(_NEGATION_RE.search(pred_norm))
    if pred_has_neg != gt_has_neg:
        return (
            False,
            "Answer polarity conflicts with ground truth (negation mismatch detected).",
        )

    if gt_norm == pred_norm or gt_norm in pred_norm:
        return True, "Predicted answer matches the ground truth accurately and completely."

    gt_nums = _extract_numbers(gt)
    pred_nums = _extract_numbers(pred)

    if gt_nums:
        matched_nums = 0
        for g_num in gt_nums:
            tol = max(0.02, abs(g_num) * 0.01) if abs(g_num) >= 0.01 else abs(g_num) * 0.02 + 1e-9
            if any(abs(p_num - g_num) <= tol for p_num in pred_nums):
                matched_nums += 1
        num_recall = matched_nums / len(gt_nums)
    else:
        num_recall = 1.0

    gt_tokens = _content_tokens(gt)
    pred_tokens = _content_tokens(pred)
    token_recall = (
        len(gt_tokens & pred_tokens) / len(gt_tokens) if gt_tokens else 1.0
    )

    if num_recall >= 0.85 and token_recall >= 0.65:
        return (
            True,
            f"Key numerical values ({num_recall:.0%}) and factual terms ({token_recall:.0%}) align with ground truth.",
        )

    return (
        False,
        f"Answer diverges from ground truth (numeric alignment: {num_recall:.0%}, factual term overlap: {token_recall:.0%}).",
    )


def judge_answer(
    question: str,
    ground_truth: str,
    predicted_answer: str,
    model_id: str = config.DEFAULT_JUDGE_MODEL,
    mock: bool = False,
) -> Tuple[bool, str]:
    if mock or model_id in (config.MOCK_MODEL_LABEL, "mock"):
        return _mock_judge_answer(question, ground_truth, predicted_answer)

    ok, status_msg = config.get_api_key_status(model_id)
    if not ok:
        return False, f"ERROR [judge_answer]: {status_msg}"

    prompt = f"""You are an expert scientific benchmark evaluator (LLM-as-a-Judge for PaperArena).
Determine whether the predicted answer is factually correct with respect to the ground truth.

Evaluation rules:
- Prioritize factual validity and numerical precision over exact wording or formatting.
- Accept valid paraphrases, synonyms, and equivalent phrasing (e.g., "settings" vs "generation", or extra accurate context) as CORRECT.
- Accept minor numerical rounding differences within ~1% when the underlying values and method are right.
- Mark as INCORRECT if any required sub-question is unanswered, contains unfilled placeholders (e.g., `[value]`), or if any key entity/method name or numerical value contradicts the ground truth.

Question: {question}
Ground Truth: {ground_truth}
Predicted Answer: {predicted_answer}

Respond ONLY with a strict JSON object (no markdown fences, no extra text):
{{"is_correct": true or false, "rationale": "1-2 concise sentences explaining the verdict."}}"""

    try:
        import litellm

        litellm.drop_params = True
        litellm_id = config.normalize_litellm_model_id(model_id)
        kwargs: Dict[str, Any] = {
            "model": litellm_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 1500,
            "response_format": {"type": "json_object"},
        }
        if config.is_ollama_model(litellm_id):
            kwargs["api_base"] = config.OLLAMA_API_BASE
            kwargs["reasoning_effort"] = "none"
            kwargs["timeout"] = config.OLLAMA_REQUEST_TIMEOUT_SEC
        elif "gemini" in litellm_id.lower() and os.getenv("GEMINI_API_KEY"):
            kwargs["api_key"] = os.getenv("GEMINI_API_KEY")
        elif config.is_custom_openai_model(model_id):
            api_key, api_base, reasoning_effort = config.get_custom_openai_credentials()
            if api_key:
                kwargs["api_key"] = api_key
            if api_base:
                kwargs["api_base"] = api_base
            if reasoning_effort and reasoning_effort not in ("default", "off", "unset"):
                kwargs["reasoning_effort"] = reasoning_effort
            kwargs["timeout"] = config.CUSTOM_OPENAI_REQUEST_TIMEOUT_SEC
        elif os.getenv("OPENAI_API_KEY"):
            kwargs["api_key"] = os.getenv("OPENAI_API_KEY")
            if os.getenv("OPENAI_BASE_URL"):
                kwargs["api_base"] = os.getenv("OPENAI_BASE_URL")

        def _invoke_judge() -> Any:
            try:
                return litellm.completion(**kwargs)
            except Exception as exc:
                err_l = str(exc).lower()
                if any(k in err_l for k in ("response_format", "json_object", "reasoning_effort", "think", "unsupported")):
                    kwargs.pop("response_format", None)
                    kwargs.pop("reasoning_effort", None)
                    return litellm.completion(**kwargs)
                raise

        response = config.call_with_retry(_invoke_judge)

        raw_text = (response.choices[0].message.content or "").strip()
        if "</think>" in raw_text:
            raw_text = raw_text.rsplit("</think>", 1)[-1].strip()

        start_idx = raw_text.find("{")
        end_idx = raw_text.rfind("}")
        if start_idx == -1 or end_idx == -1:
            raise ValueError(f"Judge output did not contain JSON: {raw_text[:200]}")

        parsed = json.loads(raw_text[start_idx : end_idx + 1])
        raw_correct = parsed.get("is_correct")
        if isinstance(raw_correct, bool):
            is_correct = raw_correct
        elif isinstance(raw_correct, str):
            is_correct = raw_correct.strip().lower() == "true"
        else:
            is_correct = bool(raw_correct)

        rationale = str(parsed.get("rationale", "No rationale returned.")).strip()
        return is_correct, rationale
    except Exception as exc:
        return False, f"LLM-as-a-Judge error: {exc}"


def _subset_metrics(subset: List[EvaluatedItem]) -> Dict[str, Any]:
    n = len(subset)
    if n == 0:
        return {
            "count": 0,
            "correct": 0,
            "accuracy_pct": 0.0,
            "avg_steps": 0.0,
            "avg_efficiency_pct": 0.0,
            "avg_latency_sec": 0.0,
            "avg_tokens": 0.0,
            "total_cost_usd": 0.0,
        }

    correct = sum(1 for e in subset if e.is_correct)
    return {
        "count": n,
        "correct": correct,
        "accuracy_pct": round((correct / n) * 100.0, 2),
        "avg_steps": round(sum(e.result.steps_count for e in subset) / n, 2),
        "avg_efficiency_pct": round(
            (sum(e.tool_efficiency for e in subset) / n) * 100.0, 2
        ),
        "avg_latency_sec": round(sum(e.result.latency_sec for e in subset) / n, 2),
        "avg_tokens": round(sum(e.result.total_tokens for e in subset) / n, 1),
        "total_cost_usd": round(sum(e.result.cost_usd for e in subset), 6),
    }


def compute_aggregate_metrics(evaluated_items: List[EvaluatedItem]) -> Dict[str, Any]:
    overall = _subset_metrics(evaluated_items)
    n = overall["count"]

    tool_usage_counts: Dict[str, int] = {name: 0 for name in config.TOOL_NAMES}
    minimal_tool_counts: Dict[str, int] = {name: 0 for name in config.TOOL_NAMES}
    fallback_count = 0

    for ev in evaluated_items:
        for tc in ev.result.tool_calls:
            tool_usage_counts[tc.tool_name] = tool_usage_counts.get(tc.tool_name, 0) + 1
        for min_tool in ev.item.minimal_tool_chain:
            minimal_tool_counts[min_tool] = minimal_tool_counts.get(min_tool, 0) + 1
        if ev.result.router_decision and ev.result.router_decision.fallback_triggered:
            fallback_count += 1

    by_difficulty = {
        diff: _subset_metrics(
            [e for e in evaluated_items if e.item.difficulty.lower() == diff]
        )
        for diff in config.DIFFICULTIES
    }
    by_category = {
        cat: _subset_metrics(
            [e for e in evaluated_items if e.item.category.lower() == cat]
        )
        for cat in config.CATEGORIES
    }

    total_tokens = sum(e.result.total_tokens for e in evaluated_items)
    avg_cost = round(overall["total_cost_usd"] / n, 6) if n > 0 else 0.0
    fallback_rate = round((fallback_count / n) * 100.0, 2) if n > 0 else 0.0

    return {
        "total_items": n,
        "correct_count": overall["correct"],
        "accuracy_pct": overall["accuracy_pct"],
        "avg_steps": overall["avg_steps"],
        "avg_efficiency_pct": overall["avg_efficiency_pct"],
        "avg_latency_sec": overall["avg_latency_sec"],
        "avg_tokens": overall["avg_tokens"],
        "total_tokens": total_tokens,
        "total_cost_usd": overall["total_cost_usd"],
        "avg_cost_usd": avg_cost,
        "fallback_count": fallback_count,
        "fallback_rate_pct": fallback_rate,
        "by_difficulty": by_difficulty,
        "by_category": by_category,
        "tool_usage_counts": tool_usage_counts,
        "minimal_tool_counts": minimal_tool_counts,
    }
