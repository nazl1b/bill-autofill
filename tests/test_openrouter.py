"""Tests for the OpenRouter call and the Gemini -> OpenRouter fallback. No network:
every OpenRouter request goes to a fake server, and a request nobody planned fails the test."""

import asyncio
import io
import json
from datetime import date

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from PIL import Image

from app import llm, main, pricing
from app.prompt import SYSTEM_PROMPT, USER_TASK
from test_api import make_pdf
from test_validate import NRG  # the real Gemini answer for the nrg sample bill

PDF = llm.BillFile(data=make_pdf(2), mime_type="application/pdf")
PHOTO = llm.BillFile(data=b"\x89PNG fake page", mime_type="image/png")
FAKE_KEY = "test-key-not-real"


def answer(content=None, finish_reason="stop", **extra):
    """An OpenRouter chat-completions answer, as the docs show it."""
    body = {
        "id": "gen-1",
        "model": "meta/muse-ember-1.1:free",
        "provider": "Meta",
        "choices": [{
            "index": 0,
            "finish_reason": finish_reason,
            "message": {"role": "assistant", "content": NRG.model_dump_json() if content is None else content},
        }],
        "usage": {
            "prompt_tokens": 2100, "completion_tokens": 350, "total_tokens": 2450,
            "completion_tokens_details": {"reasoning_tokens": 120},
        },
    }
    body.update(extra)
    return body


class FakeOpenRouter:
    """Answers each request with the next (status, body) in line and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.replies:
            pytest.fail("an OpenRouter request that the test did not plan for")
        status, body = self.replies.pop(0)
        return httpx.Response(status, json=body)

    def body(self, index=0) -> dict:
        return json.loads(self.requests[index].content)


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    """Same start for every test, whatever .env says; no real OpenRouter call can happen."""
    for name in ("LLM_PRIMARY", "LLM_FALLBACK", "OPENROUTER_MODEL", "OPENROUTER_PROVIDER",
                 "OPENROUTER_REASONING_EFFORT", "OPENROUTER_DATA_COLLECTION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    monkeypatch.setattr(llm, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(llm, "_openrouter_client", lambda: pytest.fail("real OpenRouter client used"))


def use(monkeypatch, fake: FakeOpenRouter) -> FakeOpenRouter:
    monkeypatch.setattr(llm, "_openrouter_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)))
    return fake


def run(coroutine):
    return asyncio.run(coroutine)


# --- The request ---------------------------------------------------------------

def test_request_uses_the_same_prompt_and_a_strict_schema():
    body = llm.openrouter_request([PHOTO], "meta/muse-ember-1.1:free", "low", "meta", "deny")
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    content = body["messages"][1]["content"]
    assert content[-1] == {"type": "text", "text": USER_TASK}  # files first, the task last
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"]["additionalProperties"] is False
    assert set(schema["schema"]["required"]) == set(llm.BillExtraction.model_fields)
    assert body["max_tokens"] == llm.MAX_OUTPUT_TOKENS
    assert body["reasoning"] == {"effort": "low"}
    assert "plugins" not in body  # photos need no PDF reader


def test_request_pins_the_provider_and_refuses_data_collection():
    body = llm.openrouter_request([PHOTO], "meta/muse-ember-1.1:free", "low", "meta", "deny")
    assert body["provider"] == {
        "order": ["meta"], "allow_fallbacks": False, "require_parameters": True, "data_collection": "deny",
    }


def test_pdf_goes_as_one_picture_per_page_never_as_a_file(monkeypatch):
    """OpenRouter takes files only from paid accounts (402, 13/12/2026): pictures work for free."""
    fake = use(monkeypatch, FakeOpenRouter((200, answer())))
    result = run(llm.call_openrouter([PDF, PHOTO]))
    content = fake.body()["messages"][1]["content"]
    assert [part["type"] for part in content] == ["image_url", "image_url", "image_url", "text"]  # 2 pages + photo
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[2]["image_url"]["url"].startswith("data:image/png;base64,")  # the photo as it came
    assert "plugins" not in fake.body()
    assert (result.settings["pictures_sent"], result.settings["pdf_sent_as"]) == (3, "pictures at 200 dpi")


def test_pdf_pages_are_pictures_at_200_dpi_in_order():
    pictures = llm.as_images([PDF])
    assert len(pictures) == 2
    with Image.open(io.BytesIO(pictures[0].data)) as page:
        assert page.format == "JPEG"
        assert page.size == (round(595 * 200 / 72), round(842 * 200 / 72))  # A4 at 200 dpi


def test_a_pdf_is_never_put_in_the_request_as_it_is():
    with pytest.raises(ValueError, match="as_images"):
        llm.openrouter_request([PDF], "meta/muse-ember-1.1:free", "low", "meta", "deny")


def test_missing_key_is_an_error_before_any_request(monkeypatch):
    fake = use(monkeypatch, FakeOpenRouter())
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(llm.ExtractionError, match="OPENROUTER_API_KEY"):
        run(llm.call_openrouter([PHOTO]))
    assert fake.requests == []


# --- The answer ----------------------------------------------------------------

def test_answer_gives_fields_tokens_and_who_served_it(monkeypatch):
    fake = use(monkeypatch, FakeOpenRouter((200, answer())))
    result = run(llm.call_openrouter([PDF]))
    assert result.fields == NRG
    assert (result.provider, result.model) == ("openrouter", "meta/muse-ember-1.1:free")
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (2100, 350, 120)
    assert result.total_tokens_reported == 2450
    assert result.settings["served_by"] == "Meta"
    assert result.attempts == 1
    sent = fake.requests[0]
    assert str(sent.url) == llm.OPENROUTER_URL
    assert sent.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert fake.body()["provider"]["order"] == ["meta"]


def test_server_error_is_retried_once(monkeypatch):
    use(monkeypatch, FakeOpenRouter((503, {"error": {"code": 503, "message": "no provider"}}), (200, answer())))
    result = run(llm.call_openrouter([PHOTO]))
    assert result.attempts == 2
    assert result.retried_errors == [503]


def test_rate_limit_is_not_retried(monkeypatch):
    """On the free tier a 429 is our own limit: a retry would fail too and may use the daily quota."""
    fake = use(monkeypatch, FakeOpenRouter((429, {"error": {"code": 429, "message": "rate limited"}})))
    with pytest.raises(llm.ProviderError) as caught:
        run(llm.call_openrouter([PHOTO]))
    assert caught.value.code == 429
    assert len(fake.requests) == 1


def test_error_inside_a_200_answer_is_still_an_error(monkeypatch):
    failed = answer(content="", finish_reason="error")
    failed["choices"][0]["error"] = {"code": 429, "message": "upstream rate limit"}
    use(monkeypatch, FakeOpenRouter((200, failed)))
    with pytest.raises(llm.ProviderError) as caught:
        run(llm.call_openrouter([PHOTO]))
    assert caught.value.code == 429


def test_200_with_only_an_error_object_is_an_error(monkeypatch):
    use(monkeypatch, FakeOpenRouter((200, {"error": {"code": 402, "message": "insufficient credits"}})))
    with pytest.raises(llm.ProviderError) as caught:
        run(llm.call_openrouter([PHOTO]))
    assert caught.value.code == 402


def test_answer_cut_at_the_token_limit_is_an_error(monkeypatch):
    use(monkeypatch, FakeOpenRouter((200, answer(content='{"is_electricity_bill": tr', finish_reason="length"))))
    with pytest.raises(llm.ExtractionError, match="cut"):
        run(llm.call_openrouter([PHOTO]))


def test_answer_that_is_not_the_form_is_an_error(monkeypatch):
    use(monkeypatch, FakeOpenRouter((200, answer(content='{"name": "x"}'))))
    with pytest.raises(llm.ExtractionError, match="does not match"):
        run(llm.call_openrouter([PHOTO]))


# --- Which providers, in which order -------------------------------------------

def test_fallback_is_off_unless_asked_for():
    assert llm.provider_chain() == ["gemini"]


def test_fallback_is_used_when_set_and_its_key_exists(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "openrouter")
    assert llm.provider_chain() == ["gemini", "openrouter"]


def test_fallback_without_its_key_is_skipped_with_a_warning(monkeypatch, caplog):
    monkeypatch.setenv("LLM_FALLBACK", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert llm.provider_chain() == ["gemini"]
    assert "OPENROUTER_API_KEY is not set" in caplog.text


def test_unknown_provider_name_is_an_error(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "claude")  # not added yet
    with pytest.raises(ValueError, match="Unknown provider"):
        llm.provider_chain()


# --- Fallback ------------------------------------------------------------------

def gemini_that(raises=None, calls=None):
    async def fake_call_gemini(files, **kwargs):
        if calls is not None:
            calls.append(kwargs)
        if raises:
            raise raises
        return llm.ExtractionResult(fields=NRG, provider="gemini", model="fake-gemini", latency_seconds=1.0)
    return fake_call_gemini


GEMINI_503 = genai_errors.APIError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})


@pytest.mark.parametrize("error, reason", [
    (GEMINI_503, "503"),
    (genai_errors.APIError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}), "429"),
    (httpx2.ReadTimeout("The read operation timed out"), "timeout"),
])
def test_gemini_failure_goes_to_openrouter_without_a_gemini_retry(monkeypatch, error, reason):
    monkeypatch.setenv("LLM_FALLBACK", "openrouter")
    gemini_calls = []
    monkeypatch.setattr(llm, "call_gemini", gemini_that(raises=error, calls=gemini_calls))
    use(monkeypatch, FakeOpenRouter((200, answer())))

    result = run(llm.extract([PDF]))
    assert result.provider == "openrouter"
    assert result.fallback_from == "gemini"
    assert result.fallback_reason == f"gemini {reason}"
    assert gemini_calls == [{"max_attempts": 1}]  # the fallback is the retry


def test_bad_request_does_not_go_to_the_fallback(monkeypatch):
    """A 400 says something about our request, not about Gemini's load: another provider would not help."""
    monkeypatch.setenv("LLM_FALLBACK", "openrouter")
    bad_request = genai_errors.APIError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})
    monkeypatch.setattr(llm, "call_gemini", gemini_that(raises=bad_request))
    fake = use(monkeypatch, FakeOpenRouter())
    with pytest.raises(genai_errors.APIError):
        run(llm.extract([PDF]))
    assert fake.requests == []


def test_unusable_answer_does_not_go_to_the_fallback(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "openrouter")
    monkeypatch.setattr(llm, "call_gemini", gemini_that(raises=llm.ExtractionError("cut")))
    fake = use(monkeypatch, FakeOpenRouter())
    with pytest.raises(llm.ExtractionError):
        run(llm.extract([PDF]))
    assert fake.requests == []


def test_when_both_fail_the_fallback_error_is_raised(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "openrouter")
    monkeypatch.setattr(llm, "call_gemini", gemini_that(raises=GEMINI_503))
    use(monkeypatch, FakeOpenRouter((429, {"error": {"code": 429, "message": "free limit"}})))
    with pytest.raises(llm.ProviderError) as caught:
        run(llm.extract([PDF]))
    assert caught.value.code == 429


def test_without_fallback_gemini_keeps_its_own_retry(monkeypatch):
    gemini_calls = []
    monkeypatch.setattr(llm, "call_gemini", gemini_that(calls=gemini_calls))
    result = run(llm.extract([PDF]))
    assert result.provider == "gemini"
    assert result.fallback_from is None
    assert gemini_calls == [{}]  # default attempts: first call plus one retry


def test_api_reports_the_fallback_but_the_form_is_the_same(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_FALLBACK", "openrouter")
    monkeypatch.setattr(llm, "call_gemini", gemini_that(raises=GEMINI_503))
    monkeypatch.setattr(main, "SUBMISSIONS_FILE", tmp_path / "submissions.jsonl")
    use(monkeypatch, FakeOpenRouter((200, answer())))

    response = TestClient(main.app).post(
        "/api/extract", files=[("files", ("bill.pdf", PDF.data, "application/octet-stream"))]
    )
    assert response.status_code == 200
    metrics = response.json()["metrics"]
    assert (metrics["provider"], metrics["fallback_from"], metrics["fallback_reason"]) == (
        "openrouter", "gemini", "gemini 503",
    )


# --- Price ---------------------------------------------------------------------

def test_free_model_costs_nothing_and_the_paid_version_of_the_same_model_is_priced():
    fx = pricing.fallback_rate()
    free = pricing.cost_of("meta/muse-ember-1.1:free", 2100, 350, date(2026, 12, 13), fx)
    assert (free.usd, free.eur) == (0, 0)
    paid = pricing.cost_of("nvidia/nemotron-3.5-super-vl", 2100, 350, date(2026, 12, 13), fx)
    assert paid.usd == pytest.approx((2100 * 0.15 + 350 * 0.47) / 1_000_000)
