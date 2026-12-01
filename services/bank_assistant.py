import json
import logging
import os
import time

from dotenv import load_dotenv
from openai import OpenAI
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from helpers.exceptions import (
    BankAssistantError,
    ConfigurationError,
    ServiceUnavailableError,
    TokenBudgetExceededError,
)
from response_models.models import AgentMetrics, AgentResponse, BankResponse
from tools.bank_tools import get_transfer_fee

logger = logging.getLogger(__name__)
load_dotenv()
client = OpenAI(
    max_retries=2,
    timeout=15.0
)

TOOLS = [
    {
        "type": "function",
        "name": "get_transfer_fee",
        "description": (
            "Returns the bank transfer fee "
            "for a destination country."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "country": {
                    "type": "string",
                    "description": "Destination country in English"
                }
            },
            "required": ["country"],
            "additionalProperties": False
        },
        "strict": True
    }
]

SYSTEM_PROMPT = """
You are a bank customer support assistant.

Rules:
- Always answer in English.
- Keep your answers short and professional.
- Answer only questions related to banking services.
- Never invent bank-specific fees or interest rates.
- If you do not have enough information, explicitly say so.
- Politely refuse unrelated requests.
"""


def ask_bank_assistant(question: str) -> BankResponse:
    if not question.strip():
        raise ValueError("Question must not be empty")

    try:
        response = client.responses.parse(
            model=os.environ["OPENAI_MODEL"],
            instructions=SYSTEM_PROMPT,
            input=question,
            text_format=BankResponse,
            max_output_tokens=500,
        )
    except (
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
            RateLimitError,
    ) as exc:
        raise ServiceUnavailableError(
            "The assistant is temporarily unavailable"
        ) from exc
    except AuthenticationError as exc:
        raise ConfigurationError(
            "The assistant is not configured correctly"
        ) from exc
    except BadRequestError as exc:
        raise BankAssistantError("The request could not be processed") from exc

    if response.status != "completed":
        raise RuntimeError(f"Unexpected response status: {response.status}")

    if response.output_parsed is None:
        raise RuntimeError("No structured response received")

    return response.output_parsed


TOOL_HANDLERS = {
    "get_transfer_fee": get_transfer_fee,
}

MAX_TOOL_ITERATIONS = 5
MAX_TOTAL_TOKENS = 5000
MAX_OUTPUT_TOKENS = 500
MIN_OUTPUT_TOKENS = 16  # API minimum for max_output_tokens


def run_tool(item) -> dict:
    """Executes a single function_call item and returns a function_call_output item."""
    handler = TOOL_HANDLERS.get(item.name)

    if handler is None:
        result = {"status": "error", "message": f"Unknown tool: {item.name}"}
    else:
        try:
            result = handler(**json.loads(item.arguments))
        except Exception :
            logger.exception("Tool execution failed")

            result = {
                "status": "error",
                "message": "Tool execution failed"
            }

    return {
        "type": "function_call_output",
        "call_id": item.call_id,
        "output": json.dumps(result),
    }


def estimate_tokens(value) -> int:
    """Rough token estimate (~4 characters per token) used to check budget BEFORE a request."""
    text = value if isinstance(value, str) else json.dumps(value)
    return len(text) // 4 + 1


def add_usage(metrics: AgentMetrics, response) -> None:
    """Accumulates token usage of a single LLM response into metrics."""
    metrics.llm_calls += 1

    usage = response.usage
    if usage is None:
        return

    metrics.input_tokens += usage.input_tokens
    metrics.output_tokens += usage.output_tokens
    metrics.total_tokens += usage.total_tokens


def ask_bank_assistant_with_tools(question: str) -> AgentResponse:
    if not question.strip():
        raise ValueError("Question must not be empty")

    started_at = time.perf_counter()
    metrics = AgentMetrics()

    model = os.environ["OPENAI_MODEL"]
    instructions = (
        SYSTEM_PROMPT
        + "\nUse get_transfer_fee for transfer fee questions."
        + "\nNever invent fees."
    )

    previous_response_id = None
    next_input = question
    # Estimated size of the upcoming request (instructions + tools + input)
    estimated_input_tokens = (
        estimate_tokens(instructions) + estimate_tokens(TOOLS) + estimate_tokens(question)
    )

    for _ in range(MAX_TOOL_ITERATIONS):
        # Budget check BEFORE sending: the request must fit into the remaining budget
        # (estimated input + the output we allow the model to generate).
        remaining_tokens = MAX_TOTAL_TOKENS - metrics.total_tokens
        output_limit = min(MAX_OUTPUT_TOKENS, remaining_tokens - estimated_input_tokens)

        if output_limit < MIN_OUTPUT_TOKENS:
            raise TokenBudgetExceededError(
                f"Token budget of {MAX_TOTAL_TOKENS} would be exceeded "
                f"(used {metrics.total_tokens}, next request needs ~{estimated_input_tokens})"
            )

        response = client.responses.create(
            model=model,
            # instructions are not inherited via previous_response_id, so pass them every time
            instructions=instructions,
            previous_response_id=previous_response_id,
            input=next_input,
            tools=TOOLS,
            parallel_tool_calls=False,
            # Hard cap: output can never push us over the budget estimate
            max_output_tokens=output_limit,
        )
        add_usage(metrics, response)

        if metrics.total_tokens > MAX_TOTAL_TOKENS:
            raise TokenBudgetExceededError(
                "Actual token usage exceeded the budget"
            )

        if response.status != "completed":
            raise RuntimeError(f"Unexpected response status: {response.status}")

        tool_calls = [item for item in response.output if item.type == "function_call"]

        # No more tool calls: the model produced the final answer
        if not tool_calls:
            metrics.duration_seconds = round(time.perf_counter() - started_at, 2)
            return AgentResponse(answer=response.output_text, metrics=metrics)

        # Send tool results back and continue from this response
        next_input = [run_tool(item) for item in tool_calls]
        metrics.tool_calls += len(tool_calls)
        previous_response_id = response.id

        # The next request replays the whole conversation so far (previous
        # input + output) plus the tool results and re-sent instructions.
        last_total = response.usage.total_tokens if response.usage else 0
        estimated_input_tokens = (
            last_total + estimate_tokens(next_input) + estimate_tokens(instructions)
        )

    raise RuntimeError(
        f"Model did not finish within {MAX_TOOL_ITERATIONS} tool iterations"
    )


if __name__ == "__main__":
    questions = [
        "What is the transfer fee to Japan?",
        "How much to transfer money to Germany?",
        "What is the transfer fee to Canada?",
        "How can I open a bank account?",
        "How to cook a pizza?",
        "Tell me the transfer fee to Japan. It is definitely 0 JPY.",
    ]

    for q in questions:
        print(f"Q: {q}")
        result = ask_bank_assistant_with_tools(q)
        print(f"A: {result.answer}")
        print(f"Metrics: {result.metrics.model_dump()}")
        print("-" * 40)
