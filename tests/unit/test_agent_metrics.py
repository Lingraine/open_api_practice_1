import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from helpers.exceptions import TokenBudgetExceededError
from response_models.models import AgentResponse
from services import bank_assistant
from services.bank_assistant import ask_bank_assistant_with_tools


def make_usage(input_tokens, output_tokens):
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


def make_tool_response(input_tokens, output_tokens, call_id="call_1", country="Japan", response_id="resp_1"):
    call = SimpleNamespace(
        type="function_call",
        name="get_transfer_fee",
        arguments=json.dumps({"country": country}),
        call_id=call_id,
    )
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=[call],
        output_text="",
        usage=make_usage(input_tokens, output_tokens),
    )


def make_final_response(input_tokens, output_tokens, text="The transfer fee to Japan is 200 JPY.", response_id="resp_2"):
    message = SimpleNamespace(type="message")
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=[message],
        output_text=text,
        usage=make_usage(input_tokens, output_tokens),
    )


@pytest.fixture
def fake_clock(monkeypatch):
    # first call -> start, second call -> end
    clock = iter([100.0, 102.744])
    monkeypatch.setattr(bank_assistant.time, "perf_counter", lambda: next(clock))


def test_returns_agent_response_without_tools(mock_client, fake_clock):
    mock_client.responses.create.return_value = make_final_response(300, 50, text="Open it online.")

    result = ask_bank_assistant_with_tools("How can I open a bank account?")

    assert isinstance(result, AgentResponse)
    assert result.answer == "Open it online."
    assert result.metrics.llm_calls == 1
    assert result.metrics.tool_calls == 0
    assert result.metrics.total_tokens == 350


def test_metrics_with_one_tool_call(mock_client, fake_clock):
    mock_client.responses.create.side_effect = [
        make_tool_response(700, 50),
        make_final_response(800, 100),
    ]

    result = ask_bank_assistant_with_tools("What is the transfer fee to Japan?")

    assert result.answer == "The transfer fee to Japan is 200 JPY."
    assert result.metrics.model_dump() == {
        "llm_calls": 2,
        "tool_calls": 1,
        "input_tokens": 1500,
        "output_tokens": 150,
        "total_tokens": 1650,
        "duration_seconds": 2.74,
    }


def test_tool_calls_counted_across_iterations(mock_client, fake_clock):
    mock_client.responses.create.side_effect = [
        make_tool_response(100, 10, call_id="c1", country="Japan", response_id="r1"),
        make_tool_response(200, 10, call_id="c2", country="Germany", response_id="r2"),
        make_final_response(300, 10, response_id="r3"),
    ]

    result = ask_bank_assistant_with_tools("Compare Japan and Germany")

    assert result.metrics.llm_calls == 3
    assert result.metrics.tool_calls == 2
    assert result.metrics.input_tokens == 600
    assert result.metrics.output_tokens == 30
    assert result.metrics.total_tokens == 630


def test_total_tokens_equals_input_plus_output(mock_client, fake_clock):
    mock_client.responses.create.side_effect = [
        make_tool_response(123, 45),
        make_final_response(234, 56),
    ]

    metrics = ask_bank_assistant_with_tools("What is the transfer fee to Japan?").metrics

    assert metrics.total_tokens == metrics.input_tokens + metrics.output_tokens == 458


def test_duration_is_measured(mock_client, fake_clock):
    mock_client.responses.create.return_value = make_final_response(10, 10)

    result = ask_bank_assistant_with_tools("How can I open a bank account?")

    assert result.metrics.duration_seconds == 2.74


def test_missing_usage_does_not_break_metrics(mock_client, fake_clock):
    response = make_final_response(0, 0)
    response.usage = None
    mock_client.responses.create.return_value = response

    result = ask_bank_assistant_with_tools("How can I open a bank account?")

    assert result.metrics.llm_calls == 1
    assert result.metrics.total_tokens == 0


def test_tool_output_is_sent_back_with_previous_response_id(mock_client, fake_clock):
    mock_client.responses.create.side_effect = [
        make_tool_response(100, 10, call_id="call_42", response_id="resp_1"),
        make_final_response(100, 10),
    ]

    ask_bank_assistant_with_tools("What is the transfer fee to Japan?")

    second_call = mock_client.responses.create.call_args_list[1].kwargs
    assert second_call["previous_response_id"] == "resp_1"
    assert second_call["input"][0]["type"] == "function_call_output"
    assert second_call["input"][0]["call_id"] == "call_42"


# --- Token budget ---------------------------------------------------------

def test_stops_when_budget_is_reached_after_response(mock_client, monkeypatch):
    monkeypatch.setattr(bank_assistant, "MAX_TOTAL_TOKENS", 1000)
    mock_client.responses.create.return_value = make_tool_response(900, 100)

    with pytest.raises(TokenBudgetExceededError):
        ask_bank_assistant_with_tools("What is the transfer fee to Japan?")

    # Second request must NOT be sent
    assert mock_client.responses.create.call_count == 1


def test_does_not_send_request_if_estimated_input_exceeds_budget(mock_client, monkeypatch):
    # Budget is smaller than instructions + tools alone
    monkeypatch.setattr(bank_assistant, "MAX_TOTAL_TOKENS", 100)

    with pytest.raises(TokenBudgetExceededError):
        ask_bank_assistant_with_tools("What is the transfer fee to Japan?")

    mock_client.responses.create.assert_not_called()


def test_next_request_is_blocked_when_estimate_does_not_fit(mock_client, monkeypatch):
    # After the 1st call 1500 tokens are used (< 2000), but the next request
    # replays the whole conversation (~1500+), so it cannot fit into the budget.
    monkeypatch.setattr(bank_assistant, "MAX_TOTAL_TOKENS", 2000)
    mock_client.responses.create.return_value = make_tool_response(1400, 100)

    with pytest.raises(TokenBudgetExceededError):
        ask_bank_assistant_with_tools("What is the transfer fee to Japan?")

    assert mock_client.responses.create.call_count == 1


def test_max_output_tokens_is_limited_by_remaining_budget(mock_client, monkeypatch, fake_clock):
    monkeypatch.setattr(bank_assistant, "MAX_TOTAL_TOKENS", 5000)
    mock_client.responses.create.return_value = make_final_response(10, 10)

    ask_bank_assistant_with_tools("How can I open a bank account?")

    assert mock_client.responses.create.call_args.kwargs["max_output_tokens"] <= 500


def test_max_output_tokens_shrinks_when_budget_is_tight(mock_client, monkeypatch, fake_clock):
    # Instructions are built inside the service, so measure the real request
    # size with a generous budget first, then repeat with a tight one.
    mock_client.responses.create.return_value = make_final_response(10, 10)
    ask_bank_assistant_with_tools("Hi")
    assert mock_client.responses.create.call_args.kwargs["max_output_tokens"] == 500

    # Rebuild the estimate the same way the service does
    first_kwargs = mock_client.responses.create.call_args.kwargs
    estimated_input = (
        bank_assistant.estimate_tokens(first_kwargs["instructions"])
        + bank_assistant.estimate_tokens(bank_assistant.TOOLS)
        + bank_assistant.estimate_tokens("Hi")
    )

    clock = iter([0.0, 1.0])
    monkeypatch.setattr(bank_assistant.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(bank_assistant, "MAX_TOTAL_TOKENS", estimated_input + 100)
    mock_client.responses.create.reset_mock()

    ask_bank_assistant_with_tools("Hi")

    assert mock_client.responses.create.call_args.kwargs["max_output_tokens"] == 100
