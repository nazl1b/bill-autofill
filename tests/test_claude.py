"""Tests for the Claude call and the fallback model. No network: the real SDK talks to a fake server,
so what is checked is the request that would really be sent."""

import asyncio
import base64
import json

import anthropic
import httpx2
import pytest

from app import llm
from app.prompt import SYSTEM_PROMPT, USER_TASK
from test_api import make_pdf
from test_validate import NRG  # a real answer for the nrg sample bill

PDF = llm.BillFile(data=make_pdf(2), mime_type="application/pdf")
PHOTO = llm.BillFile(data=b"\xff\xd8\xff fake page", mime_type="image/jpeg")


def answer(text=None, stop_reason="end_turn"):
    """A Messages API answer: an (empty) thinking block first, then the JSON."""
    return 200, {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "x"},
            {"type": "text", "text": NRG.model_dump_json() if text is None else text},
        ],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 6000, "output_tokens": 450, "output_tokens_details": {"thinking_tokens": 150}},
    }


def failure(status, kind="api_error", message="failed"):
    return status, {"type": "error", "error": {"type": kind, "message": message}}


@pytest.fixture
def server(monkeypatch):
    """server(reply, ...) sets the next replies, (status, body) or an exception; returns the requests sent."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    for name in ("LLM_MODEL", "LLM_FALLBACK_MODEL", "LLM_EFFORT"):
        monkeypatch.delenv(name, raising=False)

    def start(*replies):
        replies, requests = list(replies), []

        def handle(request):
            requests.append(request)
            assert replies, "a request that the test did not plan for"
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return httpx2.Response(reply[0], json=reply[1], headers={"retry-after-ms": "1"})  # no real waiting

        client = anthropic.AsyncAnthropic(
            api_key="test-key-not-real", base_url="https://claude.test",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        )
        monkeypatch.setattr(llm, "_client", lambda: client)
        return requests
    return start


def call(files=(PDF,), **kwargs):
    return asyncio.run(llm.call_claude(list(files), **kwargs))


def test_request_sends_the_pdf_itself_the_same_prompt_and_a_strict_schema(server):
    requests = server(answer())
    call([PDF, PHOTO])
    body = json.loads(requests[0].content)
    assert (body["model"], body["system"]) == ("claude-sonnet-5-5", SYSTEM_PROMPT)
    pdf, photo, task = body["messages"][0]["content"]  # files first, the task last
    assert (pdf["type"], pdf["source"]["media_type"]) == ("document", "application/pdf")
    assert base64.b64decode(pdf["source"]["data"]) == PDF.data
    assert (photo["type"], photo["source"]["media_type"]) == ("image", "image/jpeg")
    assert task == {"type": "text", "text": USER_TASK}
    assert body["output_config"]["effort"] == "low"
    schema = body["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == list(llm.BillExtraction.model_fields)
    assert "tools" not in body


def test_claude_codes_own_effort_setting_is_ignored(server, monkeypatch):
    """Claude Code sets CLAUDE_EFFORT in its terminal; reading it would change time and cost."""
    monkeypatch.setenv("CLAUDE_EFFORT", "high")
    requests = server(answer(), answer())
    call()
    monkeypatch.setenv("LLM_EFFORT", "medium")
    call()
    assert [json.loads(r.content)["output_config"]["effort"] for r in requests] == ["low", "medium"]


def test_answer_gives_fields_and_tokens(server):
    server(answer())
    result = call(model="claude-haiku-5-5")
    assert result.fields == NRG
    assert result.model == "claude-haiku-5-5"
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (6000, 450, 150)
    assert result.attempts == 1


def test_overload_is_retried_once_by_the_sdk(server):
    server(failure(529, "overloaded_error"), answer())
    result = call()
    assert result.attempts == 2


def test_measurement_does_not_retry(server):
    requests = server(failure(529, "overloaded_error"))
    with pytest.raises(llm.ProviderError) as caught:
        call(max_retries=0)
    assert len(requests) == 1
    assert llm.fallback_reason(caught.value) == "529"


def test_bad_request_is_not_retried_and_keeps_the_reason(server):
    requests = server(failure(400, "invalid_request_error", "credit balance is too low"))
    with pytest.raises(llm.ProviderError, match="credit balance") as caught:
        call()
    assert len(requests) == 1
    assert llm.fallback_reason(caught.value) is None  # our problem: another model is not the answer


@pytest.mark.parametrize("error, reason", [
    (httpx2.ReadTimeout("slow"), "timeout"),
    (httpx2.ConnectError("down"), "connection"),
])
def test_timeout_and_lost_connection_may_use_the_fallback(server, error, reason):
    requests = server(error)
    with pytest.raises((TimeoutError, ConnectionError)) as caught:
        call(max_retries=0)  # as when a fallback is waiting: it is the retry
    assert len(requests) == 1
    assert llm.fallback_reason(caught.value) == reason


@pytest.mark.parametrize("reply, message", [
    (answer('{"is_electricity_bill": tr', "max_tokens"), "cut"),
    (answer("", "refusal"), "declined"),
    (answer(""), "no answer"),
    (answer('{"full_name": "ΚΑΡΑΓΙΑΝΝΗ"}'), "does not match"),
])
def test_unusable_answers_are_errors_without_the_bills_content(server, reply, message):
    server(reply)
    with pytest.raises(llm.ExtractionError, match=message) as caught:
        call()
    assert "ΚΑΡΑΓΙΑΝΝΗ" not in str(caught.value)


def test_missing_key_is_an_error_before_any_request(server, monkeypatch):
    requests = server()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(llm.ExtractionError, match="ANTHROPIC_API_KEY"):
        call()
    assert requests == []


# --- Main model and fallback ------------------------------------------------


def extract():
    return asyncio.run(llm.extract([PDF]))


def models_asked(requests):
    return [json.loads(r.content)["model"] for r in requests]


def test_the_main_model_answers_and_the_fallback_is_not_asked(server):
    requests = server(answer())
    result = extract()
    assert models_asked(requests) == ["claude-sonnet-5-5"]
    assert result.fallback_from is None


@pytest.mark.parametrize("trouble, reason", [
    (failure(529, "overloaded_error"), "529"),
    (failure(429, "rate_limit_error"), "429"),
    (httpx2.ReadTimeout("slow"), "timeout"),
    (httpx2.ConnectError("down"), "connection"),
])
def test_the_fallback_answers_when_the_main_model_does_not(server, trouble, reason):
    requests = server(trouble, answer())
    result = extract()
    assert models_asked(requests) == ["claude-sonnet-5-5", "claude-haiku-5-5"]  # one try each
    assert result.fields == NRG
    assert (result.model, result.fallback_from, result.fallback_reason) == (
        "claude-haiku-5-5", "claude-sonnet-5-5", reason)


def test_both_models_failing_is_an_error_after_two_tries(server):
    requests = server(failure(529), failure(529))
    with pytest.raises(llm.ProviderError):
        extract()
    assert len(requests) == 2


@pytest.mark.parametrize("reply, error", [
    (failure(400, "invalid_request_error"), llm.ProviderError),
    (failure(401, "authentication_error"), llm.ProviderError),
    (answer("", "refusal"), llm.ExtractionError),
])
def test_no_fallback_when_the_problem_is_ours_or_the_answer(server, reply, error):
    requests = server(reply)
    with pytest.raises(error):
        extract()
    assert len(requests) == 1


def test_models_can_be_changed_and_the_fallback_switched_off(server, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "claude-haiku-5-5")
    assert llm.main_and_fallback() == ("claude-haiku-5-5", None)  # the same model is no fallback
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "claude-sonnet-5-5")
    assert llm.main_and_fallback() == ("claude-haiku-5-5", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_MODEL", "")  # an empty line in .env: the default
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    assert llm.main_and_fallback() == ("claude-sonnet-5-5", None)
    requests = server(failure(529), answer())  # without a fallback the SDK retries once
    assert extract().attempts == 2
    assert models_asked(requests) == ["claude-sonnet-5-5"] * 2
