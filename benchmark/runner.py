from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Optional

import config
from agents.base import BaseAgent
from agents.dummy_agent import MockAdaptiveAgent, MockBaselineAgent
from agents.react_agents import AdaptiveToolAgent, BaselineReactAgent
from benchmark.dataset import ensure_sample_assets, load_benchmark
from benchmark.evaluator import (
    calculate_tool_efficiency,
    compute_aggregate_metrics,
    judge_answer,
)
from schemas import AgentResult, BenchmarkItem, EvaluatedItem
from tools import get_tools


def save_evaluated_items(
    evaluated_items: List[EvaluatedItem],
    output_path: str | Path,
) -> None:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [item.model_dump() for item in evaluated_items]

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}_",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def load_evaluated_items(path: str | Path) -> List[EvaluatedItem]:
    file_path = Path(path)
    if not file_path.is_file():
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        return []
    return [EvaluatedItem.model_validate(entry) for entry in raw]


def run_benchmark(
    agent: BaseAgent,
    items: List[BenchmarkItem],
    output_path: str | Path,
    use_mock_judge: bool = False,
    judge_model_id: str = config.DEFAULT_JUDGE_MODEL,
    progress_callback: Optional[Callable[[int, int, EvaluatedItem], None]] = None,
    inter_question_delay_sec: Optional[float] = None,
    papers_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    resume: bool = False,
) -> List[EvaluatedItem]:
    tools = get_tools(db_path=db_path)
    evaluated: List[EvaluatedItem] = []
    done_ids: set[str] = set()
    if resume:
        existing = load_evaluated_items(output_path)
        item_ids = {it.id for it in items}
        evaluated = [ev for ev in existing if ev.item.id in item_ids]
        done_ids = {ev.item.id for ev in evaluated}
    total = len(items)
    resolved_papers_dir = Path(papers_dir) if papers_dir is not None else None

    if inter_question_delay_sec is None:
        agent_model = str(getattr(agent, "model_id", "") or "").lower()
        judge_m = "" if use_mock_judge else str(judge_model_id or "").lower()
        if "gemini" in agent_model:
            effective_delay = config.GEMINI_BENCHMARK_DELAY_SEC
        elif "gemini" in judge_m:
            effective_delay = min(config.GEMINI_BENCHMARK_DELAY_SEC, 4.0)
        else:
            effective_delay = 0.0
    else:
        effective_delay = max(0.0, float(inter_question_delay_sec))

    for idx, item in enumerate(items, start=1):
        if item.id in done_ids:
            continue
        pdf_path = str(config.resolve_pdf_path(item.pdf_file, papers_dir=resolved_papers_dir))
        t0 = time.perf_counter()
        try:
            agent_result = agent.solve(
                question=item.question,
                pdf_path=pdf_path,
                available_tools=tools,
            )
            agent_result.question_id = item.id
        except Exception as exc:
            agent_result = AgentResult(
                agent_name=getattr(agent, "name", "unknown_agent"),
                question_id=item.id,
                answer=f"ERROR: Agent raised unhandled exception: {exc}",
                tool_calls=[],
                steps_count=0,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                cost_usd=0.0,
                latency_sec=round(time.perf_counter() - t0, 3),
                router_decision=None,
                error=str(exc),
            )

        executed_tool_names = [tc.tool_name for tc in agent_result.tool_calls]
        efficiency = calculate_tool_efficiency(
            executed_tool_names, item.minimal_tool_chain
        )
        is_correct, rationale = judge_answer(
            question=item.question,
            ground_truth=item.ground_truth,
            predicted_answer=agent_result.answer,
            model_id=judge_model_id,
            mock=use_mock_judge,
        )

        ev_item = EvaluatedItem(
            item=item,
            result=agent_result,
            is_correct=is_correct,
            judge_rationale=rationale,
            tool_efficiency=efficiency,
        )
        evaluated.append(ev_item)

        save_evaluated_items(evaluated, output_path)

        if progress_callback is not None:
            progress_callback(idx, total, ev_item)

        if effective_delay > 0 and idx < total:
            time.sleep(effective_delay)

    return evaluated


def _print_summary(agent_label: str, evaluated: List[EvaluatedItem], out_path: Path) -> None:
    metrics = compute_aggregate_metrics(evaluated)
    print(f"\n=== Benchmark Summary: {agent_label} ===")
    print(f"Saved to       : {out_path}")
    print(f"Items evaluated: {metrics['total_items']}")
    print(f"Accuracy       : {metrics['accuracy_pct']:.2f}% ({metrics['correct_count']}/{metrics['total_items']})")
    print(f"Avg Steps      : {metrics['avg_steps']:.2f}")
    print(f"Avg Efficiency : {metrics['avg_efficiency_pct']:.2f}%")
    print(f"Avg Latency    : {metrics['avg_latency_sec']:.2f}s")
    print(f"Avg Tokens     : {metrics['avg_tokens']:.1f}")
    print(f"Total Cost     : ${metrics['total_cost_usd']:.6f}")


def _resolve_agent(
    agent_key: str,
    model_id: str,
    delay_sec: float,
    dataset_paths: Optional[dict[str, Path]] = None,
) -> tuple[BaseAgent, Path]:
    paths = dataset_paths or config.get_dataset_paths("mini")
    if agent_key == "dummy_baseline":
        return MockBaselineAgent(delay_sec=delay_sec), paths["baseline_results_path"]
    if agent_key == "dummy_adaptive":
        return MockAdaptiveAgent(delay_sec=delay_sec), paths["adaptive_results_path"]
    if agent_key == "baseline_react":
        return BaselineReactAgent(model_id=model_id), paths["baseline_results_path"]
    if agent_key == "adaptive_agent":
        return AdaptiveToolAgent(model_id=model_id), paths["adaptive_results_path"]
    raise ValueError(f"Unsupported agent key: {agent_key}")


def _run_model_check(model_id: str) -> None:
    import litellm

    litellm.drop_params = True
    litellm_id = config.normalize_litellm_model_id(model_id)
    ok, status_msg = config.get_api_key_status(model_id)
    print(f"Model      : {model_id} (LiteLLM: {litellm_id})")
    print(f"Credential : {status_msg}")
    if not ok:
        raise SystemExit(1)

    kwargs: dict = {
        "model": litellm_id,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "temperature": 0.0,
        "max_tokens": 64,
    }
    if config.is_ollama_model(litellm_id):
        kwargs["api_base"] = config.OLLAMA_API_BASE
        kwargs["reasoning_effort"] = "none"
        kwargs["timeout"] = config.OLLAMA_REQUEST_TIMEOUT_SEC
    elif config.is_custom_openai_model(model_id):
        api_key, api_base, reasoning_effort = config.get_custom_openai_credentials()
        kwargs["api_key"] = api_key
        kwargs["api_base"] = api_base
        if reasoning_effort and reasoning_effort not in ("default", "off", "unset"):
            kwargs["reasoning_effort"] = reasoning_effort
        kwargs["timeout"] = config.CUSTOM_OPENAI_REQUEST_TIMEOUT_SEC
    elif "gemini" in litellm_id.lower() and os.getenv("GEMINI_API_KEY"):
        kwargs["api_key"] = os.getenv("GEMINI_API_KEY")
    elif os.getenv("OPENAI_API_KEY"):
        kwargs["api_key"] = os.getenv("OPENAI_API_KEY")
        if os.getenv("OPENAI_BASE_URL"):
            kwargs["api_base"] = os.getenv("OPENAI_BASE_URL")

    try:
        try:
            resp = litellm.completion(**kwargs)
        except Exception as exc:
            err_l = str(exc).lower()
            if "reasoning_effort" in kwargs and any(
                k in err_l for k in ("reasoning_effort", "reasoning", "unsupported", "unrecognized")
            ):
                print("Note       : Server rejected reasoning_effort; retrying without it...")
                kwargs.pop("reasoning_effort", None)
                resp = litellm.completion(**kwargs)
            else:
                raise
        text = (resp.choices[0].message.content or "").strip()
        print(f"Chat test  : SUCCESS -> {text[:120]!r}")
    except Exception as exc:
        print(f"Chat test  : FAILED -> {exc}")
        raise SystemExit(1)

    tool_kwargs = dict(kwargs)
    tool_kwargs["messages"] = [
        {"role": "user", "content": "Call the ping tool with text='hello'."}
    ]
    tool_kwargs["tools"] = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Echo a short string.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
        }
    ]
    try:
        t_resp = litellm.completion(**tool_kwargs)
        t_msg = t_resp.choices[0].message
        t_calls = getattr(t_msg, "tool_calls", None) or []
        if t_calls:
            fn = getattr(t_calls[0], "function", None)
            print(f"Tool test  : SUCCESS -> {getattr(fn, 'name', '?')}({getattr(fn, 'arguments', '')})")
        else:
            print(f"Tool test  : RESPONDED WITHOUT TOOL CALL -> {(t_msg.content or '').strip()[:120]!r}")
    except Exception as exc:
        print(f"Tool test  : FAILED -> {exc}")
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Mini-PaperArena Hub benchmark evaluation."
    )
    parser.add_argument(
        "--agent",
        choices=[
            "dummy_baseline",
            "dummy_adaptive",
            "baseline_react",
            "adaptive_agent",
            "both_dummy",
        ],
        default="dummy_baseline",
        help="Agent implementation to evaluate.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="LLM model ID when using real agents or live judge.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional dedicated LLM judge model ID (defaults to --model).",
    )
    parser.add_argument(
        "--check-model",
        action="store_true",
        help="Send a single connectivity + tool-calling test request to --model and exit.",
    )
    parser.add_argument(
        "--dataset",
        default="mini",
        help="Dataset preset ('mini', 'official', 'official_hard', or 'official_ultra_hard') or custom path to a benchmark JSON file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional positive maximum number of questions to evaluate.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional custom output JSON path (applies to single-agent runs).",
    )
    parser.add_argument(
        "--mock-judge",
        action="store_true",
        help="Force offline deterministic judge (auto-enabled for dummy_* agents unless --live-judge is passed).",
    )
    parser.add_argument(
        "--live-judge",
        action="store_true",
        help="Force LLM-as-a-Judge API calls even for dummy_* agents.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.3,
        help="Simulated delay in seconds for mock agents (default: 0.3).",
    )
    parser.add_argument(
        "--question-delay",
        type=float,
        default=None,
        help="Optional pause in seconds between consecutive benchmark questions to avoid overloading shared LLM servers.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output JSON by skipping already-evaluated question IDs.",
    )
    args = parser.parse_args()

    if args.check_model:
        _run_model_check(args.model)
        return

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer.")

    if args.output and args.agent == "both_dummy":
        print(
            "Warning: --output is ignored for '--agent both_dummy'; "
            "using default paths results/baseline_results.json and results/adaptive_results.json."
        )

    ensure_sample_assets()
    ds_arg = str(args.dataset).strip()
    if ds_arg.lower() in ("mini", "official", "official_hard", "official_ultra_hard"):
        ds_paths = config.get_dataset_paths(ds_arg.lower())
        benchmark_file = ds_paths["benchmark_path"]
    else:
        ds_paths = config.get_dataset_paths("mini")
        benchmark_file = Path(ds_arg)

    items = load_benchmark(benchmark_file)
    if args.limit is not None:
        items = items[: args.limit]

    agent_keys = (
        ["dummy_baseline", "dummy_adaptive"]
        if args.agent == "both_dummy"
        else [args.agent]
    )

    for key in agent_keys:
        effective_model_for_path = "mock" if key.startswith("dummy_") else args.model
        key_paths = (
            config.get_dataset_paths(ds_arg.lower(), model_id=effective_model_for_path)
            if ds_arg.lower() in ("mini", "official", "official_hard", "official_ultra_hard")
            else ds_paths
        )
        agent, default_out = _resolve_agent(key, args.model, args.delay, key_paths)
        out_path = Path(args.output) if (args.output and len(agent_keys) == 1) else default_out
        use_mock = args.mock_judge or (key.startswith("dummy_") and not args.live_judge)

        print(f"\nRunning {key} on {len(items)} questions (dataset={ds_arg}, mock_judge={use_mock})...")

        def _log_progress(idx: int, total: int, ev: EvaluatedItem) -> None:
            mark = "OK" if ev.is_correct else "WRONG"
            print(
                f"  [{idx:02d}/{total:02d}] {ev.item.id} ({ev.item.category}/{ev.item.difficulty}) -> "
                f"{mark} | steps={ev.result.steps_count} | eff={ev.tool_efficiency*100:.1f}%"
            )

        evaluated = run_benchmark(
            agent=agent,
            items=items,
            output_path=out_path,
            use_mock_judge=use_mock,
            judge_model_id=args.judge_model or args.model,
            progress_callback=_log_progress,
            inter_question_delay_sec=args.question_delay,
            papers_dir=ds_paths["papers_dir"],
            db_path=ds_paths["db_path"],
            resume=args.resume,
        )
        _print_summary(agent.name, evaluated, out_path)


if __name__ == "__main__":
    main()
