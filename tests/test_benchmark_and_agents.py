from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from smolagents.memory import ActionStep, ToolCall
from smolagents.monitoring import Timing, TokenUsage
from smolagents.utils import AgentMaxStepsError, AgentToolCallError

import config
from agents.base import BaseAgent, extract_smolagents_trace
from agents.dummy_agent import MockAdaptiveAgent, MockBaselineAgent
from agents.react_agents import AdaptiveToolAgent, BaselineReactAgent
from benchmark.dataset import load_benchmark, load_paperarena_json_dir
from benchmark.evaluator import (
    _extract_numbers,
    calculate_tool_efficiency,
    compute_aggregate_metrics,
    judge_answer,
)
from benchmark.runner import load_evaluated_items, run_benchmark
from schemas import AgentResult, EvaluatedItem
from tools import get_tools


def test_calculate_tool_efficiency_normal_and_edge_cases():
    assert calculate_tool_efficiency([], []) == 1.0
    assert calculate_tool_efficiency([], ["pdf_search"]) == 0.0
    assert calculate_tool_efficiency(["pdf_search"], []) == 0.0
    assert (
        calculate_tool_efficiency(
            ["pdf_search", "code_executor"], ["pdf_search", "code_executor"]
        )
        == 1.0
    )
    assert (
        calculate_tool_efficiency(
            ["database_querier", "database_querier", "code_executor"],
            ["database_querier", "database_querier", "code_executor"],
        )
        == 1.0
    )
    assert (
        calculate_tool_efficiency(
            ["pdf_search", "pdf_search", "code_executor", "arxiv_search"],
            ["pdf_search", "code_executor"],
        )
        == 0.5
    )


def test_extract_numbers_and_mock_judge_edge_cases():
    nums = _extract_numbers("On CIFAR-10 with ResNet-18, delta=1e-5 gives 1.2112.")
    assert pytest.approx(1e-5) in nums
    assert pytest.approx(1.2112) in nums
    assert 10.0 not in nums
    assert 18.0 not in nums

    ok, rationale = judge_answer(
        question="What is epsilon?",
        ground_truth="1.2112",
        predicted_answer="The certified privacy loss epsilon_unlearn is 1.2112.",
        mock=True,
    )
    assert ok is True
    assert len(rationale) > 5

    neg_ok, neg_rat = judge_answer(
        question="What is epsilon?",
        ground_truth="1.2112",
        predicted_answer="The privacy loss is NOT 1.2112.",
        mock=True,
    )
    assert neg_ok is False
    assert "negation" in neg_rat.lower()

    safe_ok, _ = judge_answer(
        question="Q",
        ground_truth="42",
        predicted_answer="42",
        model_id=config.MOCK_MODEL_LABEL,
        mock=False,
    )
    assert safe_ok is True


def test_live_judge_with_mocked_litellm():
    fake_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"is_correct": true, "rationale": "Exact numerical match."}'
                )
            )
        ]
    )
    with patch("config.get_api_key_status", return_value=(True, "OK")), patch(
        "litellm.completion", return_value=fake_resp
    ) as mock_comp:
        ok, rat = judge_answer("Q?", "1.2112", "1.2112", model_id="gpt-4o-mini", mock=False)
        assert ok is True
        assert rat == "Exact numerical match."
        assert mock_comp.call_args.kwargs["temperature"] == 0.0
        assert mock_comp.call_args.kwargs["response_format"] == {"type": "json_object"}


def test_extract_smolagents_trace_parallel_errors_and_code_agent():
    parallel_step = ActionStep(
        step_number=1,
        timing=Timing(start_time=0.0, end_time=1.0),
        tool_calls=[
            ToolCall(name="code_executor", arguments={"python_code": "1/0"}, id="c1"),
            ToolCall(name="pdf_search", arguments={"pdf_path": "p.pdf", "query": "x"}, id="c2"),
        ],
        observations="ERROR [code_executor]: ZeroDivisionError\n[Page 2] Found value 42.",
        token_usage=TokenUsage(input_tokens=500, output_tokens=100),
    )

    logger_mock = MagicMock()
    err_step = ActionStep(
        step_number=2,
        timing=Timing(start_time=1.0, end_time=1.5),
        tool_calls=None,
        error=AgentToolCallError("Tool 'arxiv_search' is not available", logger_mock),
        token_usage=TokenUsage(input_tokens=300, output_tokens=50),
    )

    code_step = ActionStep(
        step_number=3,
        timing=Timing(start_time=1.5, end_time=2.5),
        tool_calls=[ToolCall(name="python_interpreter", arguments="code", id="c3")],
        code_action=(
            "a = database_querier(conference='NeurIPS', year=2024)\n"
            "b = database_querier(conference='NeurIPS', year=2025)\n"
            "c = code_executor(python_code='print(100)')"
        ),
        observations="100",
        token_usage=TokenUsage(input_tokens=400, output_tokens=80),
    )

    fake_agent = SimpleNamespace(
        memory=SimpleNamespace(steps=[parallel_step, err_step, code_step])
    )
    records, in_tok, out_tok = extract_smolagents_trace(fake_agent)

    assert in_tok == 1200
    assert out_tok == 230
    assert [r.tool_name for r in records] == [
        "code_executor",
        "pdf_search",
        "arxiv_search",
        "database_querier",
        "database_querier",
        "code_executor",
    ]
    assert records[0].success is False
    assert records[1].success is True
    assert records[2].success is False
    assert records[2].error_message is not None


def test_adaptive_agent_router_dedup_and_max_steps_fallback():
    router_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "complexity": "simple",
                            "selected_tools": ["pdf_search", "pdf_search"],
                            "rationale": "Only PDF search needed.",
                        }
                    )
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
    )

    logger_mock = MagicMock()
    primary_agent_mock = MagicMock()
    primary_agent_mock.memory = SimpleNamespace(
        steps=[
            ActionStep(
                step_number=1,
                timing=Timing(start_time=0.0, end_time=0.5),
                tool_calls=[ToolCall(name="pdf_search", arguments={"pdf_path": "p.pdf", "query": "q"}, id="1")],
                observations="[Page 1] partial text",
                token_usage=TokenUsage(input_tokens=200, output_tokens=40),
            ),
            ActionStep(
                step_number=2,
                timing=Timing(start_time=0.5, end_time=1.0),
                error=AgentMaxStepsError("Reached max steps.", logger_mock),
                token_usage=TokenUsage(input_tokens=150, output_tokens=30),
            ),
        ]
    )
    primary_agent_mock.run.return_value = SimpleNamespace(
        output="Partial guess without table.", state="max_steps_error"
    )

    fallback_agent_mock = MagicMock()
    fallback_agent_mock.memory = SimpleNamespace(
        steps=[
            ActionStep(
                step_number=1,
                timing=Timing(start_time=0.0, end_time=0.5),
                tool_calls=[ToolCall(name="table_extractor", arguments={"pdf_path": "p.pdf"}, id="2")],
                observations="| Metric | 68.5 |",
                token_usage=TokenUsage(input_tokens=400, output_tokens=60),
            )
        ]
    )
    fallback_agent_mock.run.return_value = SimpleNamespace(
        output="Final grounded answer: 68.5%", state="success"
    )

    with patch("config.get_api_key_status", return_value=(True, "OK")), patch(
        "litellm.completion", return_value=router_resp
    ), patch("agents.react_agents._create_litellm_model", return_value=MagicMock()), patch(
        "agents.react_agents.ToolCallingAgent",
        side_effect=[primary_agent_mock, fallback_agent_mock],
    ):
        agent = AdaptiveToolAgent(model_id="gpt-4o-mini")
        res = agent.solve("Question?", "p.pdf", get_tools())

    assert res.router_decision is not None
    assert res.router_decision.selected_tools == ["pdf_search"]
    assert res.router_decision.fallback_triggered is True
    assert res.answer == "Final grounded answer: 68.5%"
    assert [tc.tool_name for tc in res.tool_calls] == ["pdf_search", "table_extractor"]
    assert res.input_tokens == 120 + 200 + 150 + 400
    assert res.output_tokens == 30 + 40 + 30 + 60


def test_baseline_agent_preserves_partial_trace_on_exception():
    failing_agent_mock = MagicMock()
    failing_agent_mock.memory = SimpleNamespace(
        steps=[
            ActionStep(
                step_number=1,
                timing=Timing(start_time=0.0, end_time=0.5),
                tool_calls=[ToolCall(name="pdf_search", arguments={"pdf_path": "p.pdf", "query": "q"}, id="1")],
                observations="[Page 1] text",
                token_usage=TokenUsage(input_tokens=300, output_tokens=50),
            )
        ]
    )
    failing_agent_mock.run.side_effect = RuntimeError("API rate limit exceeded")

    with patch("config.get_api_key_status", return_value=(True, "OK")), patch(
        "agents.react_agents._create_litellm_model", return_value=MagicMock()
    ), patch("agents.react_agents.ToolCallingAgent", return_value=failing_agent_mock):
        agent = BaselineReactAgent(model_id="gpt-4o-mini")
        res = agent.solve("Q?", "p.pdf", get_tools())

    assert res.error is not None and "rate limit" in res.error
    assert res.steps_count == 1
    assert res.input_tokens == 300
    assert res.output_tokens == 50
    assert res.cost_usd > 0.0


def test_runner_atomic_save_and_failing_agent_resilience():
    class CrashingAgent(BaseAgent):
        name = "crashing_agent"

        def solve(self, question, pdf_path, available_tools):
            raise ValueError("Simulated crash inside custom agent")

    items = load_benchmark(config.BENCHMARK_PATH)[:2]
    tmp_dir = Path(tempfile.mkdtemp(prefix="mini_pa_run_"))
    out_file = tmp_dir / "out.json"
    try:
        evaluated = run_benchmark(
            agent=CrashingAgent(),
            items=items,
            output_path=out_file,
            use_mock_judge=True,
        )
        assert len(evaluated) == 2
        assert all(ev.result.error is not None for ev in evaluated)
        reloaded = load_evaluated_items(out_file)
        assert len(reloaded) == 2
        assert reloaded[0].item.id == items[0].id
    finally:
        if out_file.exists():
            out_file.unlink()
        if tmp_dir.exists():
            tmp_dir.rmdir()


def test_load_paperarena_json_dir_collapses_mapped_duplicates():
    tmp_dir = Path(tempfile.mkdtemp(prefix="mini_pa_compat_"))
    sample_file = tmp_dir / "sample_paper.json"
    try:
        sample_file.write_text(
            json.dumps(
                {
                    "title": "Sample Paper",
                    "qa": [
                        {
                            "qa_id": 1,
                            "question": "Compare 2024 vs 2025 counts.",
                            "answer": "100%",
                            "difficulty": "Medium",
                            "tool_chain": [
                                "PDF Parser",
                                "Context Retriever",
                                "Database Querier",
                                "Database Querier",
                                "Code Executor",
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        loaded = load_paperarena_json_dir(tmp_dir)
        assert len(loaded) == 1
        assert loaded[0].minimal_tool_chain == [
            "pdf_search",
            "database_querier",
            "database_querier",
            "code_executor",
        ]
    finally:
        if sample_file.exists():
            sample_file.unlink()
        if tmp_dir.exists():
            tmp_dir.rmdir()


def test_mock_agents_and_aggregate_metrics():
    items = load_benchmark(config.BENCHMARK_PATH)[:4]
    assert len(items) == 4
    tools = get_tools()

    baseline = MockBaselineAgent(delay_sec=0.0)
    adaptive = MockAdaptiveAgent(delay_sec=0.0)

    eval_base = []
    eval_adap = []
    for item in items:
        pdf_path = str(config.resolve_pdf_path(item.pdf_file))
        res_b = baseline.solve(item.question, pdf_path, tools)
        res_a = adaptive.solve(item.question, pdf_path, tools)

        assert isinstance(res_b, AgentResult)
        assert isinstance(res_a, AgentResult)
        assert res_b.router_decision is None
        assert res_a.router_decision is not None
        assert res_a.steps_count <= res_b.steps_count
        assert res_a.total_tokens < res_b.total_tokens

        eff_b = calculate_tool_efficiency(
            [t.tool_name for t in res_b.tool_calls], item.minimal_tool_chain
        )
        eff_a = calculate_tool_efficiency(
            [t.tool_name for t in res_a.tool_calls], item.minimal_tool_chain
        )
        ok_b, rat_b = judge_answer(item.question, item.ground_truth, res_b.answer, mock=True)
        ok_a, rat_a = judge_answer(item.question, item.ground_truth, res_a.answer, mock=True)

        eval_base.append(
            EvaluatedItem(
                item=item,
                result=res_b,
                is_correct=ok_b,
                judge_rationale=rat_b,
                tool_efficiency=eff_b,
            )
        )
        eval_adap.append(
            EvaluatedItem(
                item=item,
                result=res_a,
                is_correct=ok_a,
                judge_rationale=rat_a,
                tool_efficiency=eff_a,
            )
        )

    m_b = compute_aggregate_metrics(eval_base)
    m_a = compute_aggregate_metrics(eval_adap)
    assert m_b["total_items"] == 4
    assert m_a["avg_efficiency_pct"] > m_b["avg_efficiency_pct"]
    assert set(m_a["tool_usage_counts"].keys()) == set(config.TOOL_NAMES)


def test_ollama_local_model_config_and_routing():
    assert config.is_ollama_model("ollama/qwen2.5vl:3b") is True
    assert config.is_ollama_model("ollama_chat/qwen2.5vl:3b") is True
    assert config.is_ollama_model("gpt-4o-mini") is False

    assert config.normalize_litellm_model_id("ollama/qwen2.5vl:3b") == "ollama_chat/qwen2.5vl:3b"
    assert config.calculate_cost("ollama_chat/qwen2.5vl:3b", 10000, 2000) == 0.0

    fake_tags_resp = MagicMock()
    fake_tags_resp.status = 200
    fake_tags_resp.read.return_value = json.dumps(
        {"models": [{"name": "qwen2.5vl:3b"}]}
    ).encode("utf-8")
    fake_tags_resp.__enter__.return_value = fake_tags_resp

    with patch("urllib.request.urlopen", return_value=fake_tags_resp):
        assert config.list_ollama_models() == ["ollama_chat/qwen2.5vl:3b"]
        ok, msg = config.get_api_key_status("ollama_chat/qwen2.5vl:3b")
        assert ok is True
        assert "Ollama ready" in msg

    with patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
        ok_down, msg_down = config.get_api_key_status("ollama_chat/qwen2.5vl:3b")
        assert ok_down is False
        assert "not reachable" in msg_down

    fake_judge = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"is_correct": true, "rationale": "Matched."}'
                )
            )
        ]
    )
    with patch("config.get_api_key_status", return_value=(True, "Ollama ready")), patch(
        "litellm.completion", return_value=fake_judge
    ) as mock_comp:
        ok_j, _ = judge_answer("Q?", "42", "42", model_id="ollama/qwen2.5vl:3b", mock=False)
        assert ok_j is True
        assert mock_comp.call_args.kwargs["model"] == "ollama_chat/qwen2.5vl:3b"
        assert mock_comp.call_args.kwargs["api_base"] == config.OLLAMA_API_BASE
        assert mock_comp.call_args.kwargs["reasoning_effort"] == "none"
        assert mock_comp.call_args.kwargs["max_tokens"] == 1500


def test_transient_llm_error_retry_in_judge():
    fake_judge = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"is_correct": true, "rationale": "Recovered after retry."}'
                )
            )
        ]
    )
    attempts = {"n": 0}

    def flaky_completion(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("429 Too Many Requests: RESOURCE_EXHAUSTED")
        if attempts["n"] == 2:
            raise RuntimeError("503 Service Unavailable")
        return fake_judge

    with patch("config.get_api_key_status", return_value=(True, "OK")), patch(
        "litellm.completion", side_effect=flaky_completion
    ), patch("config.time.sleep"):
        ok_j, rationale = judge_answer(
            "Q?", "42", "42", model_id="gemini-3.5-flash-lite", mock=False
        )
        assert ok_j is True
        assert "Recovered" in rationale
        assert attempts["n"] == 3


def test_strip_think_block_prevents_json_collision():
    from agents.react_agents import _strip_think_block

    raw = (
        'Okay let me draft {"name": "wrong"} first.\n'
        '</think>\n\n'
        'Action:\n{"name": "final_answer", "arguments": {"answer": "42"}}'
    )
    cleaned = _strip_think_block(raw)
    assert "</think>" not in cleaned
    assert '"wrong"' not in cleaned
    assert cleaned.startswith("Action:")


def test_calling_tools_python_list_recovered_in_parse_tool_calls():
    from smolagents.models import ChatMessage, MessageRole
    from agents.react_agents import _ThinkingSafeLiteLLMModel

    model = _ThinkingSafeLiteLLMModel(model_id="ollama_chat/qwen2.5:3b")
    msg = ChatMessage(
        role=MessageRole.ASSISTANT,
        content=(
            "Calling tools:\n"
            "[{'id': 'call_1', 'type': 'function', 'function': "
            "{'name': 'pdf_search', 'arguments': {'pdf_path': 'a.pdf', 'query': 'TARFLOW'}}}]"
        ),
        tool_calls=None,
    )
    parsed = model.parse_tool_calls(msg)
    assert parsed.tool_calls is not None
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].function.name == "pdf_search"
    assert parsed.tool_calls[0].function.arguments["query"] == "TARFLOW"

    repeated_msg = ChatMessage(
        role=MessageRole.ASSISTANT,
        content=(
            "Calling tools:\n"
            "[{'id': 'c1', 'type': 'function', 'function': {'name': 'pdf_search', 'arguments': {'pdf_path': 'a.pdf', 'query': 'q'}}}, "
            "{'id': 'c2', 'type': 'function', 'function': {'name': 'final_answer', 'arguments': {'answer': 'JUICE'}}}]\n"
            "Calling tools:\n"
            "[{'id': 'c1', 'type': 'function', 'function': {'name': 'pdf_search', 'arguments': {'pdf_path': 'a.pdf', 'query': 'q'}}}]"
        ),
        tool_calls=None,
    )
    parsed2 = model.parse_tool_calls(repeated_msg)
    assert parsed2.tool_calls is not None
    assert len(parsed2.tool_calls) == 1
    assert parsed2.tool_calls[0].function.name == "final_answer"
    assert parsed2.tool_calls[0].function.arguments["answer"] == "JUICE"


def test_per_dataset_and_per_model_result_paths():
    p_mock = config.get_dataset_paths("mini", model_id=config.MOCK_MODEL_LABEL)
    assert p_mock["baseline_results_path"].name == "baseline_mini_mock.json"
    assert p_mock["adaptive_results_path"].name == "adaptive_mini_mock.json"

    p_ollama = config.get_dataset_paths("official", model_id="ollama_chat/qwen2.5:3b")
    assert p_ollama["baseline_results_path"].name == "baseline_official_qwen2.5_3b.json"
    assert p_ollama["adaptive_results_path"].name == "adaptive_official_qwen2.5_3b.json"

    p_hard = config.get_dataset_paths("official_hard", model_id="gemini-3.5-flash-lite")
    assert p_hard["benchmark_path"].name == "benchmark_official_hard.json"
    assert p_hard["baseline_results_path"].name == "baseline_official_hard_gemini-3.5-flash-lite.json"
    assert p_hard["adaptive_results_path"].name == "adaptive_official_hard_gemini-3.5-flash-lite.json"


def test_custom_openai_endpoint_model_support(monkeypatch):
    from agents.react_agents import _create_litellm_model, _ThinkingSafeLiteLLMModel

    monkeypatch.setenv("CUSTOM_OPENAI_API_KEY", "test-unibuc-key")
    monkeypatch.setenv("CUSTOM_OPENAI_BASE_URL", "https://api.llm.acc.unibuc.ro/v1/")
    monkeypatch.setenv("CUSTOM_OPENAI_MODEL", "Qwen3.8-27B")
    monkeypatch.setenv("CUSTOM_OPENAI_REASONING_EFFORT", "low")

    assert config.is_custom_openai_model("Qwen3.8-27B") is True
    assert config.is_custom_openai_model("openai/Qwen3.8-27B") is True
    assert config.is_custom_openai_model("gpt-4o-mini") is False
    assert config.is_custom_openai_model("ollama_chat/qwen3:4b") is False
    assert config.is_custom_openai_model("gemini-3.5-flash-lite") is False

    assert config.normalize_litellm_model_id("Qwen3.8-27B") == "openai/Qwen3.8-27B"
    assert config.normalize_litellm_model_id("openai/Qwen3.8-27B") == "openai/Qwen3.8-27B"
    assert config.calculate_cost("Qwen3.8-27B", 50000, 5000) == 0.0

    p_unibuc = config.get_dataset_paths("official_hard", model_id="Qwen3.8-27B")
    assert p_unibuc["baseline_results_path"].name == "baseline_official_hard_qwen3.8-27b.json"
    assert p_unibuc["adaptive_results_path"].name == "adaptive_official_hard_qwen3.8-27b.json"

    ok, msg = config.get_api_key_status("Qwen3.8-27B")
    assert ok is True
    assert "api.llm.acc.unibuc.ro/v1" in msg

    model = _create_litellm_model("Qwen3.8-27B")
    assert isinstance(model, _ThinkingSafeLiteLLMModel)
    assert model.model_id == "openai/Qwen3.8-27B"
    assert model.api_base == "https://api.llm.acc.unibuc.ro/v1"
    assert model.kwargs.get("reasoning_effort") == "low"

    fake_judge = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"is_correct": true, "rationale": "Exact match."}'
                )
            )
        ]
    )
    with patch("litellm.completion", return_value=fake_judge) as mock_comp:
        ok_j, _ = judge_answer("Q?", "42", "42", model_id="Qwen3.8-27B", mock=False)
        assert ok_j is True
        assert mock_comp.call_args.kwargs["model"] == "openai/Qwen3.8-27B"
        assert mock_comp.call_args.kwargs["api_base"] == "https://api.llm.acc.unibuc.ro/v1"
        assert mock_comp.call_args.kwargs["api_key"] == "test-unibuc-key"
        assert mock_comp.call_args.kwargs["reasoning_effort"] == "low"
