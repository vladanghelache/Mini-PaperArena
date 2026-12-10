from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    step_index: int = Field(ge=1)
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    output_preview: str
    success: bool
    error_message: Optional[str] = None


class RouterDecision(BaseModel):
    complexity: Literal["simple", "medium", "complex"]
    selected_tools: List[str]
    max_steps_allocated: int = Field(ge=1)
    fallback_triggered: bool = False
    rationale: Optional[str] = None


class AgentResult(BaseModel):
    agent_name: str
    question_id: Optional[str] = None
    answer: str
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    steps_count: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    latency_sec: float = Field(ge=0.0)
    router_decision: Optional[RouterDecision] = None
    error: Optional[str] = None


class BenchmarkItem(BaseModel):
    id: str
    question: str
    pdf_file: str
    category: Literal["multi_step", "multimodal_table", "cross_paper", "database"]
    difficulty: Literal["easy", "medium", "hard"]
    ground_truth: str
    minimal_tool_chain: List[str]


class EvaluatedItem(BaseModel):
    item: BenchmarkItem
    result: AgentResult
    is_correct: bool
    judge_rationale: str
    tool_efficiency: float = Field(
        ge=0.0, le=1.0
    )
