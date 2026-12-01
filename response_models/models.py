from pydantic import BaseModel
from typing import Literal


class BankResponse(BaseModel):
    answer: str
    is_banking: bool
    category: Literal[
        "account",
        "transfer",
        "interest_rate",
        "fees",
        "other_banking",
        "unrelated"
    ]
    needs_more_information: bool


class AgentMetrics(BaseModel):
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    duration_seconds: float = 0.0


class AgentResponse(BaseModel):
    answer: str
    metrics: AgentMetrics
