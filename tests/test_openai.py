"""Tests for the OpenAI call, and for the Claude -> OpenAI fallback. No network: the real
SDK talks to a fake server, so what is checked is the request that would really be sent."""

import asyncio
import base64
import json

import httpx2
import openai
import pytest

from app import llm
from app.prompt import SYSTEM_PROMPT, USER_TASK
from test_api import make_pdf
from test_validate import NRG  # a real answer for the nrg sample bill

PDF = llm.BillFile(data=make_pdf(2), mime_type="application/pdf")
PHOTO = llm.BillFile(data=b"\xff\xd8\xff fake page", mime_type="image/jpeg")


def answer(text=None, status="completed", reason=None):
    """A Responses API answer: a reasoning item first, then the JSON."""
    return 200, {
        "id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-6.2-sol",
        "status": status, "error": None, "incomplete_details": {"reason": reason} if reason else None,
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "output": [
            {"id": "rs_1", "type": "reasoning", "summary": []},
            {"id": "m_1", "type": "message", "role": "assistant", "status": "completed", "content": [
                {"type": "output_text", "annotations": [], "text": NRG.model_dump_json() if text is None else text},
            ]},
        ],
        "usage": {
            "input_tokens": 5000, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 400, "output_tokens_details": {"reasoning_tokens": 120}, "total_tokens": 5400,
        },
    }


def failure(status, message="failed"):
    return status, {"error": {"message": message, "type": "error", "code": None, "param": None}}


@pytest.fixture
def server(monkeypatch):
    """server(reply, ...) sets the next replies, (status, body) or an exception; returns the requests sent."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    for name in ("OPENAI_MODEL", "OPENAI_REASONING_EFFORT", "LLM_PRIMARY", "LLM_FALLBACK"):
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

        client = openai.AsyncOpenAI(
            api_key="test-key-not-real", base_url="https://openai.test/v1",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        )
        monkeypatch.setattr(llm, "_openai_client", lambda: client)
        return requests
    return start


def call(files=(PDF,), **kwargs):
    return asyncio.run(llm.call_openai(list(files), **kwargs))


def test_request_sends_the_pdf_itself_the_same_prompt_and_a_strict_schema(server):
    requests = server(answer())
    call([PDF, PHOTO])
    body = json.loads(requests[0].content)
    assert (body["model"], body["instructions"]) == ("gpt-6.2-sol", SYSTEM_PROMPT)
    pdf, photo, task = body["input"][0]["content"]  # files first, the task last
    assert (pdf["type"], pdf["filename"]) == ("input_file", "bill.pdf")
    prefix, data = pdf["file_data"].split(",")
    assert prefix == "data:application/pdf;base64" and base64.b64decode(data) == PDF.data
    assert photo["type"] == "input_image" and photo["image_url"].startswith("data:image/jpeg;base64,")
    assert task == {"type": "input_text", "text": USER_TASK}
    assert body["reasoning"] == {"effort": "low"}
    form = body["text"]["format"]
    assert (form["type"], form["strict"]) == ("json_schema", True)
    assert form["schema"] == llm.strict_schema()
    assert "tools" not in body


def test_request_is_not_stored_and_not_cached(server):
    """Stored answers hold personal data; cached tokens would break the cost formula."""
    requests = server(answer())
    call()
    body = json.loads(requests[0].content)
    assert body["store"] is False
    assert body["prompt_cache_options"] == {"mode": "explicit"}


def test_answer_gives_fields_and_tokens(server):
    server(answer())
    result = call(model="gpt-6-luna")
    assert result.fields == NRG
    assert (result.provider, result.model) == ("openai", "gpt-6-luna")
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (5000, 400, 120)
    assert result.total_tokens_reported == 5400


def test_cached_tokens_are_recorded_and_warned_about(server, caplog):
    status, body = answer()
    body["usage"]["input_tokens_details"] = {"cached_tokens": 1024, "cache_write_tokens": 200}
    server(answer(), (status, body))
    assert call().settings["cached_tokens"] == 0
    assert caplog.text == ""
    assert call().settings["cached_tokens"] == 1224
    assert "cost formula is not exact" in caplog.text


def test_server_error_is_retried_once_by_the_sdk(server):
    server(failure(503), answer())
    result = call()
    assert result.attempts == 2


def test_wrong_key_is_not_retried(server):
    requests = server(failure(401, "Incorrect API key"))
    with pytest.raises(llm.ProviderError) as caught:
        call()
    assert (caught.value.code, len(requests)) == (401, 1)
    assert llm.fallback_reason(caught.value) is None


@pytest.mark.parametrize("error, reason", [
    (httpx2.ReadTimeout("slow"), "timeout"),
    (httpx2.ConnectError("down"), "connection"),
])
def test_timeout_and_lost_connection_may_use_the_fallback(server, error, reason):
    requests = server(error)
    with pytest.raises((TimeoutError, ConnectionError)) as caught:
        call(max_attempts=1)  # as when a fallback is waiting: it is the retry
    assert len(requests) == 1
    assert llm.fallback_reason(caught.value) == reason


@pytest.mark.parametrize("reply, message", [
    (answer('{"is_electricity_bill": tr', "incomplete", "max_output_tokens"), "cut"),
    (answer("", "incomplete", "content_filter"), "did not finish"),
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
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(llm.ExtractionError, match="OPENAI_API_KEY"):
        call()
    assert requests == []


@pytest.mark.parametrize("error, reason", [
    (llm.ProviderError("claude", 529), "claude 529"),
    (TimeoutError(), "claude timeout"),
])
def test_when_claude_is_down_openai_answers(server, monkeypatch, error, reason):
    async def claude_is_down(files, **_):
        raise error

    server(answer())
    monkeypatch.setenv("LLM_PRIMARY", "claude")
    monkeypatch.setenv("LLM_FALLBACK", "openai")
    monkeypatch.setattr(llm, "call_claude", claude_is_down)
    result = asyncio.run(llm.extract([PDF]))
    assert (result.provider, result.fallback_from, result.fallback_reason) == ("openai", "claude", reason)
