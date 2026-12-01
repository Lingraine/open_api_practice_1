import os
from unittest.mock import Mock

import pytest

from services import bank_assistant

# OpenAI() создаётся при импорте bank_assistant и требует ключ,
# поэтому задаём его до первого импорта модуля.
os.environ.setdefault("OPENAI_API_KEY", "test-key")


from response_models.bank_response import BankResponse


@pytest.fixture(autouse=True)
def model_env(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "test-model")


@pytest.fixture
def mock_client(monkeypatch):
    client = Mock()
    monkeypatch.setattr(bank_assistant, "client", client)
    return client


@pytest.fixture
def bank_response():
    return BankResponse(
        answer="You can open an account online.",
        is_banking=True,
        category="account",
        needs_more_information=False,
    )


@pytest.fixture
def mock_api_response(mock_client, bank_response):
    response = Mock()
    response.status = "completed"
    response.output_parsed = bank_response
    mock_client.responses.parse.return_value = response
    return response