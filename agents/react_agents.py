from __future__ import annotations

import ast
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from smolagents import LiteLLMModel, Tool, ToolCallingAgent
from smolagents.utils import AgentMaxStepsError

import config
from agents.base import BaseAgent, extract_smolagents_trace
from agents.dummy_agent import MockAdaptiveAgent, MockBaselineAgent
from schemas import AgentResult, RouterDecision, ToolCallRecord


def _build_question_prompt(question: str, pdf_path: str) -> str:
    return (
        "You are an expert scientific research assistant operating on PaperArena-Hub.\n"
        f"Source PDF path: {pdf_path}\n\n"
        f"Question: {question}\n\n"
        "Instructions:\n"
        "- Use the provided tools carefully to verify every number, citation, table cell, or database count.\n"
        "- Think step by step and avoid redundant tool calls.\n"
        "- Provide a concise, accurate, evidence-grounded final answer."
    )


def _strip_think_block(text: Optional[str]) -> Optional[str]:
    if not text or "</think>" not in text:
        return text
    return text.rsplit("</think>", 1)[-1].strip()


def _extract_balanced_bracket_blocks(text: str) -> List[str]:
    blocks: List[str] = []
    depth = 0
    start = -1
    in_quote: Optional[str] = None
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == "[":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                blocks.append(text[start : idx + 1])
                start = -1
    return blocks


def _sanitize_mixed_final_answer_calls(tool_calls: Optional[List[Any]]) -> Optional[List[Any]]:
    if not tool_calls or len(tool_calls) <= 1:
        return tool_calls
    for tc in tool_calls:
        fn = getattr(tc, "function", None)
        if getattr(fn, "name", None) == "final_answer":
            return [tc]
    return tool_calls


class _ThinkingSafeLiteLLMModel(LiteLLMModel):

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if config.is_ollama_model(str(self.model_id or "")) and kwargs.get("stop_sequences"):
            filtered = [s for s in kwargs["stop_sequences"] if s != "Calling tools:"]
            kwargs["stop_sequences"] = filtered or None
        try:
            msg = super().generate(*args, **kwargs)
        except Exception as exc:
            err_l = str(exc).lower()
            if (
                isinstance(getattr(self, "kwargs", None), dict)
                and "reasoning_effort" in self.kwargs
                and any(k in err_l for k in ("reasoning_effort", "reasoning", "unsupported", "unrecognized"))
            ):
                self.kwargs.pop("reasoning_effort", None)
                msg = super().generate(*args, **kwargs)
            else:
                raise
        if getattr(msg, "content", None):
            msg.content = _strip_think_block(msg.content)
        if getattr(msg, "tool_calls", None):
            msg.tool_calls = _sanitize_mixed_final_answer_calls(msg.tool_calls)
        return msg

    def parse_tool_calls(self, message: Any) -> Any:
        try:
            parsed_msg = super().parse_tool_calls(message)
            if getattr(parsed_msg, "tool_calls", None):
                parsed_msg.tool_calls = _sanitize_mixed_final_answer_calls(parsed_msg.tool_calls)
            return parsed_msg
        except Exception:
            text = (_strip_think_block(getattr(message, "content", None)) or "").strip()
            if not getattr(message, "tool_calls", None) and "[" in text and "]" in text:
                from smolagents.models import (
                    ChatMessageToolCall,
                    ChatMessageToolCallFunction,
                )

                for raw_list in _extract_balanced_bracket_blocks(text):
                    parsed_list: Any = None
                    try:
                        parsed_list = json.loads(raw_list)
                    except Exception:
                        try:
                            parsed_list = ast.literal_eval(raw_list)
                        except Exception:
                            parsed_list = None

                    if not isinstance(parsed_list, list) or not parsed_list:
                        continue

                    recovered: List[Any] = []
                    for i, entry in enumerate(parsed_list):
                        if not isinstance(entry, dict):
                            continue
                        fn_obj = entry.get("function") if isinstance(entry.get("function"), dict) else entry
                        name = fn_obj.get("name")
                        args_val = fn_obj.get("arguments", {})
                        if isinstance(args_val, str):
                            try:
                                args_val = json.loads(args_val)
                            except Exception:
                                pass
                        if isinstance(name, str) and name.strip():
                            recovered.append(
                                ChatMessageToolCall(
                                    id=str(entry.get("id") or f"call_recovered_{i}"),
                                    type="function",
                                    function=ChatMessageToolCallFunction(
                                        name=name.strip(),
                                        arguments=args_val if isinstance(args_val, dict) else {},
                                    ),
                                )
                            )
                    if recovered:
                        message.tool_calls = _sanitize_mixed_final_answer_calls(recovered)
                        return message
            raise


def _create_litellm_model(model_id: str, temperature: float = 0.2) -> LiteLLMModel:
    import litellm

    litellm.drop_params = True
    litellm_id = config.normalize_litellm_model_id(model_id)
    kwargs: Dict[str, Any] = {
        "model_id": litellm_id,
        "temperature": temperature,
        "num_retries": config.LLM_MAX_RETRIES,
    }
    if config.is_ollama_model(litellm_id):
        kwargs["api_base"] = config.OLLAMA_API_BASE
        kwargs["reasoning_effort"] = "medium" if config.OLLAMA_THINK else "none"
        kwargs["max_tokens"] = config.OLLAMA_MAX_TOKENS
        kwargs["timeout"] = config.OLLAMA_REQUEST_TIMEOUT_SEC
        kwargs["num_retries"] = 1
    elif "gemini" in litellm_id.lower():
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            kwargs["api_key"] = api_key
    elif config.is_custom_openai_model(model_id):
        api_key, api_base, reasoning_effort = config.get_custom_openai_credentials()
        if api_key:
            kwargs["api_key"] = api_key
        if api_base:
            kwargs["api_base"] = api_base
        if reasoning_effort and reasoning_effort not in ("default", "off", "unset"):
            kwargs["reasoning_effort"] = reasoning_effort
        kwargs["timeout"] = config.CUSTOM_OPENAI_REQUEST_TIMEOUT_SEC
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = os.getenv("OPENAI_BASE_URL")
        if api_key:
            kwargs["api_key"] = api_key
        if api_base:
            kwargs["api_base"] = api_base
    return _ThinkingSafeLiteLLMModel(**kwargs)


def _run_agent_safely(agent: Any, prompt: str) -> Tuple[str, str]:
    try:
        run_res = agent.run(prompt, return_full_result=True)
    except TypeError:
        raw = agent.run(prompt)
        return ("" if raw is None else str(raw)), "success"

    if hasattr(run_res, "output") and hasattr(run_res, "state"):
        out = "" if run_res.output is None else str(run_res.output)
        return out, str(run_res.state)
    return ("" if run_res is None else str(run_res)), "success"


def _agent_needs_fallback(
    agent: Any,
    answer_str: str,
    run_state: str,
    tool_calls: List[ToolCallRecord],
) -> bool:
    if run_state == "max_steps_error":
        return True

    memory = getattr(agent, "memory", None)
    steps = getattr(memory, "steps", []) if memory is not None else []
    step_errors = [
        getattr(s, "error", None)
        for s in steps
        if getattr(s, "error", None) is not None
    ]
    if any(isinstance(err, AgentMaxStepsError) for err in step_errors):
        return True

    if step_errors and (not tool_calls or all(not tc.success for tc in tool_calls)):
        return True

    if not answer_str.strip():
        return True

    if tool_calls and all(not tc.success for tc in tool_calls):
        return True

    return False


class BaselineReactAgent(BaseAgent):

    name = "baseline_react"

    def __init__(
        self,
        model_id: str = "gpt-4o-mini",
        max_steps: int = config.DEFAULT_BASELINE_MAX_STEPS,
    ):
        self.model_id = model_id
        self.max_steps = max_steps

    def solve(
        self,
        question: str,
        pdf_path: str,
        available_tools: List[Tool],
    ) -> AgentResult:
        start = time.perf_counter()
        ok, status_msg = config.get_api_key_status(self.model_id)
        if not ok:
            return AgentResult(
                agent_name=self.name,
                answer=f"Cannot run {self.model_id}: {status_msg}.",
                tool_calls=[],
                steps_count=0,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                cost_usd=0.0,
                latency_sec=round(time.perf_counter() - start, 3),
                router_decision=None,
                error=status_msg,
            )

        agent: Optional[ToolCallingAgent] = None
        try:
            model = _create_litellm_model(self.model_id)
            agent = ToolCallingAgent(
                tools=list(available_tools),
                model=model,
                max_steps=self.max_steps,
                verbosity_level=0,
            )
            prompt = _build_question_prompt(question, pdf_path)
            answer_str, _ = _run_agent_safely(agent, prompt)
            tool_calls, in_tok, out_tok = extract_smolagents_trace(agent)
            latency = round(time.perf_counter() - start, 3)
            cost = config.calculate_cost(self.model_id, in_tok, out_tok)

            return AgentResult(
                agent_name=self.name,
                answer=answer_str,
                tool_calls=tool_calls,
                steps_count=len(tool_calls),
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                cost_usd=cost,
                latency_sec=latency,
                router_decision=None,
                error=None,
            )
        except Exception as exc:
            tool_calls, in_tok, out_tok = (
                extract_smolagents_trace(agent) if agent is not None else ([], 0, 0)
            )
            cost = config.calculate_cost(self.model_id, in_tok, out_tok)
            return AgentResult(
                agent_name=self.name,
                answer=f"Baseline agent execution error: {exc}",
                tool_calls=tool_calls,
                steps_count=len(tool_calls),
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                cost_usd=cost,
                latency_sec=round(time.perf_counter() - start, 3),
                router_decision=None,
                error=str(exc),
            )


class AdaptiveToolAgent(BaseAgent):

    name = "adaptive_agent"

    def __init__(self, model_id: str = "gpt-4o-mini"):
        self.model_id = model_id

    def _route_question(
        self,
        question: str,
        available_tools: List[Tool],
        pdf_path: str = "",
    ) -> Tuple[RouterDecision, int, int]:
        tool_descriptions = "\n".join(
            f"- {t.name}: {t.description}" for t in available_tools
        )
        valid_names = [t.name for t in available_tools]
        pdf_label = os.path.basename(pdf_path) if pdf_path else "attached_paper.pdf"

        router_prompt = f"""You are a cost-aware tool router for a scientific QA agent.
IMPORTANT: The source paper PDF (`{pdf_label}`) is ALREADY attached locally. Do NOT use arxiv_search to read the attached paper!

Tool selection rules:
- Use `pdf_search` to read text, methodology, sampling strategies, algorithms, formulas, or citations inside the attached PDF (`{pdf_label}`).
- Use `table_extractor` to read tables (e.g. Table 1, Table 4, numerical results) inside the attached PDF.
- Use `database_querier` ONLY to count or filter NeurIPS/ICLR/ICML 2024-2025 conference papers in the local SQLite database.
- Use `arxiv_search` ONLY to look up *other* external/cited papers not in `{pdf_label}`.
- Use `code_executor` ONLY when exact arithmetic, percentages, speedups, or formula computation is required.

Available tools:
{tool_descriptions}

Question: {question}

Respond ONLY with valid JSON:
{{
  "complexity": "simple" | "medium" | "complex",
  "selected_tools": ["tool_name_1", ...],
  "rationale": "1 concise sentence explaining why these tools suffice."
}}"""

        litellm_id = config.normalize_litellm_model_id(self.model_id)
        completion_kwargs: Dict[str, Any] = {
            "model": litellm_id,
            "messages": [{"role": "user", "content": router_prompt}],
            "temperature": 0.0,
            "max_tokens": 1500,
            "response_format": {"type": "json_object"},
        }
        if config.is_ollama_model(litellm_id):
            completion_kwargs["api_base"] = config.OLLAMA_API_BASE
            completion_kwargs["reasoning_effort"] = "none"
            completion_kwargs["timeout"] = config.OLLAMA_REQUEST_TIMEOUT_SEC
        elif "gemini" in litellm_id.lower() and os.getenv("GEMINI_API_KEY"):
            completion_kwargs["api_key"] = os.getenv("GEMINI_API_KEY")
        elif config.is_custom_openai_model(self.model_id):
            api_key, api_base, reasoning_effort = config.get_custom_openai_credentials()
            if api_key:
                completion_kwargs["api_key"] = api_key
            if api_base:
                completion_kwargs["api_base"] = api_base
            if reasoning_effort and reasoning_effort not in ("default", "off", "unset"):
                completion_kwargs["reasoning_effort"] = reasoning_effort
            completion_kwargs["timeout"] = config.CUSTOM_OPENAI_REQUEST_TIMEOUT_SEC
        elif os.getenv("OPENAI_API_KEY"):
            completion_kwargs["api_key"] = os.getenv("OPENAI_API_KEY")
            if os.getenv("OPENAI_BASE_URL"):
                completion_kwargs["api_base"] = os.getenv("OPENAI_BASE_URL")

        import litellm

        litellm.drop_params = True

        def _invoke_router() -> Any:
            try:
                return litellm.completion(**completion_kwargs)
            except Exception as exc:
                err_l = str(exc).lower()
                if any(k in err_l for k in ("response_format", "json_object", "reasoning_effort", "think", "unsupported")):
                    completion_kwargs.pop("response_format", None)
                    completion_kwargs.pop("reasoning_effort", None)
                    return litellm.completion(**completion_kwargs)
                raise

        response = config.call_with_retry(_invoke_router)

        content = (_strip_think_block(response.choices[0].message.content) or "").strip()
        usage = getattr(response, "usage", None)
        r_in = int(getattr(usage, "prompt_tokens", 0) or 0)
        r_out = int(getattr(usage, "completion_tokens", 0) or 0)

        start_idx = content.find("{")
        end_idx = content.rfind("}")
        if start_idx == -1 or end_idx == -1:
            raise ValueError(f"Router response did not contain JSON: {content[:160]}")
        parsed = json.loads(content[start_idx : end_idx + 1])

        complexity = str(parsed.get("complexity", "medium")).strip().lower()
        if complexity not in config.ADAPTIVE_STEPS_BY_COMPLEXITY:
            complexity = "medium"

        raw_tools = parsed.get("selected_tools", [])
        if not isinstance(raw_tools, list):
            raw_tools = []
        selected = list(dict.fromkeys(t for t in raw_tools if t in valid_names))
        if not selected:
            selected = [valid_names[0]] if valid_names else []

        decision = RouterDecision(
            complexity=complexity,
            selected_tools=selected,
            max_steps_allocated=config.ADAPTIVE_STEPS_BY_COMPLEXITY[complexity],
            fallback_triggered=False,
            rationale=str(parsed.get("rationale", "")).strip() or None,
        )
        return decision, r_in, r_out

    def solve(
        self,
        question: str,
        pdf_path: str,
        available_tools: List[Tool],
    ) -> AgentResult:
        start = time.perf_counter()
        ok, status_msg = config.get_api_key_status(self.model_id)
        if not ok:
            return AgentResult(
                agent_name=self.name,
                answer=f"Cannot run {self.model_id}: {status_msg}.",
                tool_calls=[],
                steps_count=0,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                cost_usd=0.0,
                latency_sec=round(time.perf_counter() - start, 3),
                router_decision=None,
                error=status_msg,
            )

        tool_by_name = {t.name: t for t in available_tools}
        total_in = 0
        total_out = 0
        decision: RouterDecision

        try:
            decision, r_in, r_out = self._route_question(
                question, available_tools, pdf_path=pdf_path
            )
            total_in += r_in
            total_out += r_out
        except Exception as exc:
            decision = RouterDecision(
                complexity="complex",
                selected_tools=[t.name for t in available_tools],
                max_steps_allocated=config.DEFAULT_BASELINE_MAX_STEPS,
                fallback_triggered=True,
                rationale=f"Router fallback triggered due to error: {exc}",
            )

        selected_tool_objs = [
            tool_by_name[name] for name in decision.selected_tools if name in tool_by_name
        ] or list(available_tools)

        prompt = _build_question_prompt(question, pdf_path)
        tool_calls: List[ToolCallRecord] = []
        answer_str = ""
        error_str: Optional[str] = None
        can_fallback = len(selected_tool_objs) < len(available_tools)
        trigger_fallback = False

        model: Optional[LiteLLMModel] = None
        primary_agent: Optional[ToolCallingAgent] = None

        try:
            model = _create_litellm_model(self.model_id)
            primary_agent = ToolCallingAgent(
                tools=selected_tool_objs,
                model=model,
                max_steps=decision.max_steps_allocated,
                verbosity_level=0,
            )
            answer_str, run_state = _run_agent_safely(primary_agent, prompt)
            tool_calls, e_in, e_out = extract_smolagents_trace(primary_agent)
            total_in += e_in
            total_out += e_out

            if can_fallback and _agent_needs_fallback(
                primary_agent, answer_str, run_state, tool_calls
            ):
                trigger_fallback = True
        except Exception as exc:
            if primary_agent is not None:
                p_calls, p_in, p_out = extract_smolagents_trace(primary_agent)
                tool_calls.extend(p_calls)
                total_in += p_in
                total_out += p_out
            if can_fallback:
                trigger_fallback = True
            else:
                error_str = str(exc)
                answer_str = f"Adaptive agent execution error: {exc}"

        if trigger_fallback:
            decision.fallback_triggered = True
            fb_agent: Optional[ToolCallingAgent] = None
            try:
                if model is None:
                    model = _create_litellm_model(self.model_id)
                fb_agent = ToolCallingAgent(
                    tools=list(available_tools),
                    model=model,
                    max_steps=config.DEFAULT_BASELINE_MAX_STEPS,
                    verbosity_level=0,
                )
                fb_answer, _ = _run_agent_safely(fb_agent, prompt)
                if fb_answer.strip():
                    answer_str = fb_answer
                fb_calls, fb_in, fb_out = extract_smolagents_trace(fb_agent)
                offset = len(tool_calls)
                for fc in fb_calls:
                    fc.step_index += offset
                    tool_calls.append(fc)
                total_in += fb_in
                total_out += fb_out
            except Exception as fb_exc:
                if fb_agent is not None:
                    fb_calls, fb_in, fb_out = extract_smolagents_trace(fb_agent)
                    offset = len(tool_calls)
                    for fc in fb_calls:
                        fc.step_index += offset
                        tool_calls.append(fc)
                    total_in += fb_in
                    total_out += fb_out
                error_str = str(fb_exc)
                if not answer_str.strip():
                    answer_str = f"Adaptive fallback error: {fb_exc}"

        latency = round(time.perf_counter() - start, 3)
        cost = config.calculate_cost(self.model_id, total_in, total_out)

        return AgentResult(
            agent_name=self.name,
            answer=answer_str,
            tool_calls=tool_calls,
            steps_count=len(tool_calls),
            input_tokens=total_in,
            output_tokens=total_out,
            total_tokens=total_in + total_out,
            cost_usd=cost,
            latency_sec=latency,
            router_decision=decision,
            error=error_str,
        )


def create_agent_pair(
    model_choice: str,
    mock_delay_sec: float = 0.3,
) -> Tuple[BaseAgent, BaseAgent]:
    if model_choice in (config.MOCK_MODEL_LABEL, "mock"):
        return (
            MockBaselineAgent(delay_sec=mock_delay_sec),
            MockAdaptiveAgent(delay_sec=mock_delay_sec),
        )
    return (
        BaselineReactAgent(model_id=model_choice),
        AdaptiveToolAgent(model_id=model_choice),
    )
