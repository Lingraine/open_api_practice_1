
import pytest
from services.bank_assistant import ask_bank_assistant, SYSTEM_PROMPT



from response_models.bank_response import BankResponse


# Test 1. Successful response
def test_returns_parsed_bank_response(mock_api_response, bank_response):
    result = ask_bank_assistant("How can I open an account?")

    assert result == bank_response
    assert isinstance(result, BankResponse)


# Test 2. Empty question
@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_empty_question_raises_value_error(mock_client, question):
    with pytest.raises(ValueError, match="Question must not be empty"):
        ask_bank_assistant(question)

    mock_client.responses.parse.assert_not_called()


# Test 3. Missing parsed output
def test_missing_parsed_output_raises_runtime_error(mock_client, mock_api_response):
    mock_api_response.output_parsed = None

    with pytest.raises(RuntimeError, match="No structured response received"):
        ask_bank_assistant("How can I open an account?")


# Test 4. Incomplete response
def test_incomplete_status_raises_runtime_error(mock_client, mock_api_response):
    mock_api_response.status = "incomplete"

    with pytest.raises(RuntimeError, match="Unexpected response status: incomplete"):
        ask_bank_assistant("How can I open an account?")


# Test 5. API call parameters
def test_api_called_with_correct_parameters(mock_client, mock_api_response):
    question = "How can I open an account?"

    ask_bank_assistant(question)

    mock_client.responses.parse.assert_called_once_with(
        model="test-model",
        instructions=SYSTEM_PROMPT,
        input=question,
        text_format=BankResponse,
        max_output_tokens=500,
    )
