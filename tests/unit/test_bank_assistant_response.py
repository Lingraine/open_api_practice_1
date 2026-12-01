import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from helpers.exceptions import ServiceUnavailableError, ConfigurationError, BankAssistantError
from services.bank_assistant import ask_bank_assistant

REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")


def make_status_error(error_cls, status_code):
    """Errors (4xx/5xx) require httpx.Response."""
    response = httpx.Response(status_code, request=REQUEST)
    return error_cls("test error", response=response, body=None)


@pytest.mark.parametrize(
    ("openai_error", "expected_exception"),
    [
        pytest.param(
            APITimeoutError(request=REQUEST),
            ServiceUnavailableError,
            id="timeout",
        ),
        pytest.param(
            APIConnectionError(request=REQUEST),
            ServiceUnavailableError,
            id="connection",
        ),
        pytest.param(
            make_status_error(InternalServerError, 500),
            ServiceUnavailableError,
            id="internal-server-error",
        ),
        pytest.param(
            make_status_error(RateLimitError, 429),
            ServiceUnavailableError,
            id="rate-limit",
        ),
        pytest.param(
            make_status_error(AuthenticationError, 401),
            ConfigurationError,
            id="authentication",
        ),
        pytest.param(
            make_status_error(BadRequestError, 400),
            BankAssistantError,
            id="bad-request",
        ),
    ],
)
def test_openai_errors_are_translated(
        mock_client, openai_error, expected_exception
):
    mock_client.responses.parse.side_effect = openai_error

    with pytest.raises(expected_exception) as exc_info:
        ask_bank_assistant("How can I open an account?")

    assert type(exc_info.value) is expected_exception
    assert exc_info.value.__cause__ is openai_error
