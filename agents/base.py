from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from smolagents import Tool
from smolagents.memory import ActionStep
from smolagents.utils import AgentMaxStepsError

import config
from schemas import AgentResult, ToolCallRecord

_CODE_TOOL_PATTERN = re.compile(
    rf"\b({'|'.join(re.escape(name) for name in config.TOOL_NAMES)})\s*\("
)


class BaseAgent(ABC):

    name: str

    @abstractmethod
    def solve(
        self,
        question: str,
        pdf_path: str,
        available_tools: List[Tool],
    ) -> AgentResult:
        raise NotImplementedError


def _truncate_preview(text: Any, max_chars: int = config.TOOL_OUTPUT_PREVIEW_CHARS) -> str:
    rendered = "" if text is None else str(text).strip()
    if len(rendered) <= max_chars:
        return rendered
    return rendered[: max_chars - 3].rstrip() + "..."


def _normalize_arguments(raw_args: Any) -> Dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {"input": stripped}
    return {"value": str(raw_args)}


def _extract_error_line_for_tool(obs_str: str, tool_name: str) -> Optional[str]:
    marker = f"ERROR [{tool_name}]"
    for line in obs_str.splitlines():
        if marker in line:
            return line.strip()
    return None


def _split_parallel_observations(
    obs_str: str,
    tool_calls: List[Any],
) -> List[str]:
    n = len(tool_calls)
    if n <= 1:
        return [obs_str]

    lines = [ln for ln in obs_str.splitlines() if ln.strip()]
    if len(lines) == n:
        return lines

    non_error_lines = [ln for ln in lines if not ln.lstrip().startswith("ERROR [")]
    per_call: List[str] = []
    for tc in tool_calls:
        tc_name = str(getattr(tc, "name", "") or "").strip()
        err_line = _extract_error_line_for_tool(obs_str, tc_name)
        if err_line:
            per_call.append(err_line)
        elif non_error_lines:
            per_call.append("\n".join(non_error_lines))
        else:
            per_call.append(obs_str)
    return per_call


def _infer_tool_from_error(err_text: str) -> str:
    lower = err_text.lower()
    for tool_name in config.TOOL_NAMES:
        if tool_name in lower:
            return tool_name
    return "tool_call_error"


def extract_smolagents_trace(agent: Any) -> Tuple[List[ToolCallRecord], int, int]:
    tool_calls: List[ToolCallRecord] = []
    total_input_tokens = 0
    total_output_tokens = 0
    step_counter = 0

    memory = getattr(agent, "memory", None)
    steps = getattr(memory, "steps", []) if memory is not None else []

    for mem_step in steps:
        token_usage = getattr(mem_step, "token_usage", None)
        if token_usage is not None:
            total_input_tokens += int(getattr(token_usage, "input_tokens", 0) or 0)
            total_output_tokens += int(getattr(token_usage, "output_tokens", 0) or 0)

        if not isinstance(mem_step, ActionStep):
            continue

        obs_text = getattr(mem_step, "observations", None)
        if obs_text is None:
            obs_text = getattr(mem_step, "action_output", "")
        obs_str = "" if obs_text is None else str(obs_text)
        step_error = getattr(mem_step, "error", None)

        raw_calls = getattr(mem_step, "tool_calls", None) or []
        non_final_calls = [
            tc
            for tc in raw_calls
            if str(getattr(tc, "name", "") or "").strip() not in ("", "final_answer")
        ]

        recorded_for_step = False
        is_parallel = len(non_final_calls) > 1
        call_observations = _split_parallel_observations(obs_str, non_final_calls)

        for idx_in_step, tc in enumerate(non_final_calls):
            tc_name = str(getattr(tc, "name", "") or "").strip()

            if tc_name == "python_interpreter":
                code_str = str(getattr(mem_step, "code_action", "") or "")
                matches = [m.group(1) for m in _CODE_TOOL_PATTERN.finditer(code_str)]
                if matches:
                    for matched in matches:
                        step_counter += 1
                        matched_err = _extract_error_line_for_tool(obs_str, matched)
                        is_err = (step_error is not None) or (matched_err is not None)
                        err_msg = (
                            str(step_error)
                            if step_error is not None
                            else (_truncate_preview(matched_err, 200) if matched_err else None)
                        )
                        tool_calls.append(
                            ToolCallRecord(
                                step_index=step_counter,
                                tool_name=matched,
                                arguments={"code_action": _truncate_preview(code_str, 240)},
                                output_preview=_truncate_preview(matched_err or obs_str),
                                success=not is_err,
                                error_message=err_msg,
                            )
                        )
                        recorded_for_step = True
                    continue

            step_counter += 1
            args_dict = _normalize_arguments(getattr(tc, "arguments", {}))
            call_obs = call_observations[idx_in_step] if idx_in_step < len(call_observations) else obs_str
            tool_err_line = _extract_error_line_for_tool(call_obs, tc_name)

            if is_parallel:
                is_err = (step_error is not None) or (tool_err_line is not None)
            else:
                is_err = (
                    (step_error is not None)
                    or (tool_err_line is not None)
                    or call_obs.lstrip().startswith("ERROR [")
                )

            err_msg: Optional[str] = None
            if step_error is not None:
                err_msg = _truncate_preview(str(step_error), 200)
            elif tool_err_line is not None:
                err_msg = _truncate_preview(tool_err_line, 200)
            elif is_err:
                err_msg = _truncate_preview(call_obs, 200)

            tool_calls.append(
                ToolCallRecord(
                    step_index=step_counter,
                    tool_name=tc_name,
                    arguments=args_dict,
                    output_preview=_truncate_preview(call_obs),
                    success=not is_err,
                    error_message=err_msg,
                )
            )
            recorded_for_step = True

        if not recorded_for_step:
            code_action = str(getattr(mem_step, "code_action", "") or "")
            matches = [m.group(1) for m in _CODE_TOOL_PATTERN.finditer(code_action)]
            for matched in matches:
                step_counter += 1
                matched_err = _extract_error_line_for_tool(obs_str, matched)
                is_err = (step_error is not None) or (matched_err is not None)
                err_msg = (
                    _truncate_preview(str(step_error), 200)
                    if step_error is not None
                    else (_truncate_preview(matched_err, 200) if matched_err else None)
                )
                tool_calls.append(
                    ToolCallRecord(
                        step_index=step_counter,
                        tool_name=matched,
                        arguments={"code_action": _truncate_preview(code_action, 240)},
                        output_preview=_truncate_preview(matched_err or obs_str),
                        success=not is_err,
                        error_message=err_msg,
                    )
                )
                recorded_for_step = True

        if (
            not recorded_for_step
            and step_error is not None
            and not isinstance(step_error, AgentMaxStepsError)
        ):
            step_counter += 1
            err_str = str(step_error)
            inferred_tool = _infer_tool_from_error(err_str)
            tool_calls.append(
                ToolCallRecord(
                    step_index=step_counter,
                    tool_name=inferred_tool,
                    arguments={},
                    output_preview=_truncate_preview(err_str),
                    success=False,
                    error_message=_truncate_preview(err_str, 200),
                )
            )

    return tool_calls, total_input_tokens, total_output_tokens
