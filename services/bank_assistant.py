import os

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

from helpers.exceptions import ServiceUnavailableError, BankAssistantError, ConfigurationError
from response_models.bank_response import BankResponse

load_dotenv()
client = OpenAI(
    max_retries=2,
    timeout=15.0
)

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
