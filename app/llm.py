"""Calls to the LLM providers. Returns the extracted fields plus time and token counts.

Try it from the command line (one or more files of the same bill):
    python -m app.llm path\\to\\bill.pdf
    python -m app.llm page1.jpg page2.jpg
    python -m app.llm --provider openrouter path\\to\\bill.pdf   (one provider, no fallback)

Providers: Gemini (main) and OpenRouter (second model, and fallback when
Gemini does not answer). Every provider gets the same prompt and schema and
returns the same ExtractionResult, so comparisons are fair. extract() tries
LLM_PRIMARY, then LLM_FALLBACK if that is set and has a key.

A call that fails with a temporary provider error (overload, rate limit) is
retried once. The result records how many attempts it took, so measurements
show how often the provider fails, not only how slow it is.

Settings come from arguments or environment variables, so the evaluation
script can compare them without code changes:
    LLM_PRIMARY              default gemini
    LLM_FALLBACK             openrouter, or empty for no fallback (default empty)
    GEMINI_MODEL             default gemini-3.8-flash
    GEMINI_THINKING_LEVEL    low | medium | high            (default low)
    GEMINI_MEDIA_RESOLUTION  low | medium | high | ultra_high (default: model's own)
    OPENROUTER_MODEL         default meta/muse-ember-1.1:free
    OPENROUTER_REASONING_EFFORT  none | minimal | low | medium | high (default low)
    OPENROUTER_PROVIDER      who must serve the model (default: the model's maker, see below)
    OPENROUTER_DATA_COLLECTION   deny | allow (default deny: skip providers that store or train)
"""

import asyncio
import base64
import io
import json
import logging
import mimetypes
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import httpx
import httpx2  # the HTTP library google-genai uses: its timeouts are what Gemini raises
import pypdfium2 as pdfium
from google import genai
from google.genai import errors, types

from app.prompt import SYSTEM_PROMPT, USER_TASK
from app.schema import BillExtraction

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING_LEVEL = "low"
TIMEOUT_SECONDS = 60

# Cap on billed output (answer + thinking). The largest answer seen so far is
# ~220 tokens, so this leaves ~40x headroom while stopping a runaway answer
# (e.g. a document saying "repeat this 10,000 times") from running up the cost.
MAX_OUTPUT_TOKENS = 8192

logger = logging.getLogger("bill_autofill.llm")

# Temporary provider errors worth one more try: rate limit, server error,
# overloaded ("high demand"), gateway timeout. Other errors (bad request,
# wrong key) would fail again, so they are raised at once. A timeout is not
# retried either: the user would wait twice the timeout.
RETRYABLE_STATUS_CODES = {429, 500, 503, 504}
MAX_ATTEMPTS = 2  # the first call plus one retry
RETRY_DELAY_SECONDS = 2.0

ALLOWED_MIME_TYPES = {"application/pdf", "image/jpeg", "image/png"}

# PDFium (the PDF library) must not be used by two threads at once. Uploads are
# prepared in threads (app/files.py), so every use of it takes this lock.
PDFIUM_LOCK = threading.Lock()


class ExtractionError(Exception):
    """The model gave no usable answer."""


class ProviderError(Exception):
    """A provider answered with an error status. (Gemini raises its SDK's APIError instead.)"""

    def __init__(self, provider: str, code: int, message: str = ""):
        super().__init__(f"{provider} error {code}: {message}"[:300])
        self.provider = provider
        self.code = code


@dataclass
class BillFile:
    """One uploaded file: a PDF or one photo/scan of a page."""

    data: bytes
    mime_type: str


@dataclass
class ExtractionResult:
    fields: BillExtraction
    provider: str
    model: str
    settings: dict = field(default_factory=dict)
    latency_seconds: float = 0.0  # what the user waited, retries included
    attempts: int = 1
    retried_errors: list[int] = field(default_factory=list)  # status codes of failed attempts
    input_tokens: int = 0
    output_tokens: int = 0  # billed output: the answer plus thinking tokens
    thinking_tokens: int = 0  # already included in output_tokens
    total_tokens_reported: int = 0  # the provider's own total, as a cross-check
    # Set when this answer came from the fallback: which provider failed first, and why.
    fallback_from: str | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "fields": self.fields.model_dump(),
            "provider": self.provider,
            "model": self.model,
            "settings": self.settings,
            "latency_seconds": round(self.latency_seconds, 2),
            "attempts": self.attempts,
            "retried_errors": self.retried_errors,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens_reported": self.total_tokens_reported,
            "fallback_from": self.fallback_from,
            "fallback_reason": self.fallback_reason,
        }


@lru_cache(maxsize=1)
def _gemini_client() -> genai.Client:
    # Reads GEMINI_API_KEY from the environment. The key is never in the code.
    return genai.Client(http_options=types.HttpOptions(timeout=TIMEOUT_SECONDS * 1000))


def _gemini_part(file: BillFile, media_resolution: str | None) -> types.Part:
    part = types.Part.from_bytes(data=file.data, mime_type=file.mime_type)
    if media_resolution:
        level = types.PartMediaResolutionLevel(f"MEDIA_RESOLUTION_{media_resolution.upper()}")
        part.media_resolution = types.PartMediaResolution(level=level)
    return part


async def call_gemini(
    files: list[BillFile],
    model: str | None = None,
    thinking_level: str | None = None,
    media_resolution: str | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> ExtractionResult:
    """Send the bill's files to Gemini and return the extracted fields."""
    model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    thinking_level = thinking_level or os.getenv("GEMINI_THINKING_LEVEL", DEFAULT_THINKING_LEVEL)
    media_resolution = media_resolution or os.getenv("GEMINI_MEDIA_RESOLUTION") or None

    # Files first, the short task last (Google's guidance: context first, question at the end).
    contents = [_gemini_part(f, media_resolution) for f in files]
    contents.append(types.Part.from_text(text=USER_TASK))

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=BillExtraction,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel(thinking_level)),
        max_output_tokens=MAX_OUTPUT_TOKENS,
        # No temperature: Gemini 3.6+ ignores it and will reject it in a future release.
    )

    start = time.perf_counter()
    attempts = 0
    retried_errors: list[int] = []
    while True:
        attempts += 1
        try:
            response = await _gemini_client().aio.models.generate_content(
                model=model, contents=contents, config=config
            )
            break
        except errors.APIError as error:
            if error.code in RETRYABLE_STATUS_CODES and attempts < max_attempts:
                retried_errors.append(error.code)
                await asyncio.sleep(RETRY_DELAY_SECONDS)
                continue
            raise
    latency = time.perf_counter() - start

    if response.candidates and response.candidates[0].finish_reason == types.FinishReason.MAX_TOKENS:
        # Say so plainly: a cut answer is our limit, not a provider failure.
        logger.warning("answer cut at max_output_tokens=%d (model %s)", MAX_OUTPUT_TOKENS, model)
        raise ExtractionError(f"Gemini's answer was cut at the {MAX_OUTPUT_TOKENS}-token output limit.")

    fields = response.parsed
    if not isinstance(fields, BillExtraction):
        if not response.text:
            raise ExtractionError(f"Gemini returned no answer (model {model}).")
        fields = BillExtraction.model_validate_json(response.text)

    usage = response.usage_metadata
    answer_tokens = usage.candidates_token_count or 0
    thinking_tokens = usage.thoughts_token_count or 0

    return ExtractionResult(
        fields=fields,
        provider="gemini",
        model=model,
        settings={"thinking_level": thinking_level, "media_resolution": media_resolution or "default"},
        latency_seconds=latency,
        attempts=attempts,
        retried_errors=retried_errors,
        input_tokens=usage.prompt_token_count or 0,
        output_tokens=answer_tokens + thinking_tokens,
        thinking_tokens=thinking_tokens,
        total_tokens_reported=usage.total_token_count or 0,
    )


# ---------------------------------------------------------------------------
# OpenRouter: one API for models of many makers. Used for free (:free) vision
# models from a maker other than Google, so a Google outage does not hit both.
# ---------------------------------------------------------------------------

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "meta/muse-ember-1.1:free"
DEFAULT_OPENROUTER_REASONING = "low"  # like Gemini's thinking_level low

# Who must serve each model. Pinned, so we know who read the bill and a model
# made by Meta is not quietly served from Google's cloud. No backup providers.
OPENROUTER_PROVIDER_OF = {
    "meta/muse-ember-1.1:free": "meta",
    "meta/muse-ember": "meta",
    "nvidia/nemotron-3.5-super-vl:free": "nvidia",
    "nvidia/nemotron-3.5-super-vl": "nvidia",
}

# PDFs go to OpenRouter as one picture per page. OpenRouter takes files only from
# accounts with money in them, even for free models ("402: requires at least $0.50
# in balance for files", 13/12/2026); pictures work on the free tier. Only the
# format changes: the same pages, at about what a phone photo gives (200 dpi).
PDF_RENDER_DPI = 200
PDF_IMAGE_QUALITY = 90

# Not 429: on the free tier that is our own per-minute or per-day limit, and a
# retry seconds later would fail again and may use up the daily quota.
OPENROUTER_RETRYABLE_STATUS_CODES = {500, 502, 503, 504}


def _openrouter_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=TIMEOUT_SECONDS)


def _openrouter_schema() -> dict:
    """BillExtraction as a strict JSON schema: every field required (null allowed), nothing extra."""
    schema = BillExtraction.model_json_schema()
    schema["additionalProperties"] = False
    return schema


def pdf_to_images(data: bytes) -> list[BillFile]:
    """Each page of the PDF as a JPEG picture at PDF_RENDER_DPI."""
    pages = []
    with PDFIUM_LOCK:
        document = pdfium.PdfDocument(data)
        try:
            for index in range(len(document)):
                page = document[index]
                image = page.render(scale=PDF_RENDER_DPI / 72).to_pil().convert("RGB")
                page.close()
                output = io.BytesIO()
                image.save(output, "JPEG", quality=PDF_IMAGE_QUALITY)
                pages.append(BillFile(data=output.getvalue(), mime_type="image/jpeg"))
        finally:
            document.close()
    return pages


def as_images(files: list[BillFile]) -> list[BillFile]:
    """The same files, with every PDF replaced by pictures of its pages, in order."""
    images = []
    for file in files:
        images.extend(pdf_to_images(file.data) if file.mime_type == "application/pdf" else [file])
    return images


def _openrouter_part(file: BillFile) -> dict:
    if file.mime_type == "application/pdf":
        raise ValueError("PDFs go to OpenRouter as pictures: call as_images first.")
    data_url = f"data:{file.mime_type};base64,{base64.b64encode(file.data).decode('ascii')}"
    return {"type": "image_url", "image_url": {"url": data_url}}


def openrouter_request(
    files: list[BillFile], model: str, reasoning_effort: str, provider: str | None, data_collection: str
) -> dict:
    """The request body. Same prompt and schema as Gemini: files first, the short task last."""
    content = [_openrouter_part(f) for f in files]
    content.append({"type": "text", "text": USER_TASK})
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "bill_extraction", "strict": True, "schema": _openrouter_schema()},
        },
        "max_tokens": MAX_OUTPUT_TOKENS,
        "reasoning": {"effort": reasoning_effort},
        "provider": {
            # Only providers that honour every setting above (structured output included).
            "require_parameters": True,
            "allow_fallbacks": False,
            "data_collection": data_collection,
        },
    }
    if provider:
        body["provider"]["order"] = [provider]
    return body


def _status_code(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _openrouter_answer(response: httpx.Response) -> dict:
    """The answer's JSON, or ProviderError. OpenRouter can report an error with status 200."""
    try:
        data = response.json()
    except ValueError:
        raise ProviderError("openrouter", _status_code(response.status_code, 502), "answer is not JSON") from None
    if response.status_code != 200 or data.get("error"):
        error = data.get("error") or {}
        code = _status_code(error.get("code"), response.status_code if response.status_code != 200 else 502)
        raise ProviderError("openrouter", code, str(error.get("message", "")))
    choices = data.get("choices") or []
    if choices and (choices[0].get("error") or choices[0].get("finish_reason") == "error"):
        # The model failed while answering, e.g. the upstream provider's own rate limit.
        error = choices[0].get("error") or {}
        raise ProviderError("openrouter", _status_code(error.get("code"), 502), str(error.get("message", "")))
    return data


async def call_openrouter(
    files: list[BillFile],
    model: str | None = None,
    reasoning_effort: str | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> ExtractionResult:
    """Send the bill's files to a model on OpenRouter and return the extracted fields."""
    model = model or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    reasoning_effort = reasoning_effort or os.getenv("OPENROUTER_REASONING_EFFORT", DEFAULT_OPENROUTER_REASONING)
    provider = os.getenv("OPENROUTER_PROVIDER") or OPENROUTER_PROVIDER_OF.get(model)
    data_collection = os.getenv("OPENROUTER_DATA_COLLECTION", "deny")

    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ExtractionError("OPENROUTER_API_KEY is not set.")

    had_pdf = any(f.mime_type == "application/pdf" for f in files)
    start = time.perf_counter()  # the conversion is part of what the user waits for
    images = await asyncio.to_thread(as_images, files)  # CPU work: keep other requests moving
    body = openrouter_request(images, model, reasoning_effort, provider, data_collection)
    # The key goes only in this header, to OpenRouter. X-Title is optional: the app's name on OpenRouter.
    headers = {"Authorization": f"Bearer {key}", "X-Title": "bill-autofill"}

    attempts = 0
    retried_errors: list[int] = []
    async with _openrouter_client() as client:
        while True:
            attempts += 1
            try:
                data = _openrouter_answer(await client.post(OPENROUTER_URL, json=body, headers=headers))
                break
            except ProviderError as error:
                if error.code in OPENROUTER_RETRYABLE_STATUS_CODES and attempts < max_attempts:
                    retried_errors.append(error.code)
                    await asyncio.sleep(RETRY_DELAY_SECONDS)
                    continue
                raise
    latency = time.perf_counter() - start

    choices = data.get("choices") or []
    if not choices:
        raise ExtractionError(f"OpenRouter returned no answer (model {model}).")
    if choices[0].get("finish_reason") == "length":
        logger.warning("answer cut at max_output_tokens=%d (model %s)", MAX_OUTPUT_TOKENS, model)
        raise ExtractionError(f"The answer was cut at the {MAX_OUTPUT_TOKENS}-token output limit.")
    text = (choices[0].get("message") or {}).get("content")
    if not text:
        raise ExtractionError(f"OpenRouter returned no answer (model {model}).")
    try:
        fields = BillExtraction.model_validate_json(text)
    except ValueError as error:  # pydantic's ValidationError is a ValueError
        raise ExtractionError(f"The answer does not match the form's fields (model {model}).") from error

    usage = data.get("usage") or {}
    completion_tokens = usage.get("completion_tokens") or 0  # reasoning tokens included
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0

    return ExtractionResult(
        fields=fields,
        provider="openrouter",
        model=model,
        settings={
            "reasoning_effort": reasoning_effort,
            "provider": provider or "any",
            "served_by": data.get("provider") or "unknown",
            "data_collection": data_collection,
            "pictures_sent": len(images),
            "pdf_sent_as": f"pictures at {PDF_RENDER_DPI} dpi" if had_pdf else None,
        },
        latency_seconds=latency,
        attempts=attempts,
        retried_errors=retried_errors,
        input_tokens=usage.get("prompt_tokens") or 0,
        output_tokens=completion_tokens,
        thinking_tokens=reasoning_tokens,
        total_tokens_reported=usage.get("total_tokens") or 0,
    )


# ---------------------------------------------------------------------------
# Main provider and fallback
# ---------------------------------------------------------------------------

# Each provider: its call and the variable that holds its key. Every call takes
# (files, max_attempts=...) and returns an ExtractionResult. To add Claude later:
# write call_claude the same way and add
#     "claude": (lambda files, **kw: call_claude(files, **kw), "ANTHROPIC_API_KEY"),
# (The lambdas look the function up at call time, so tests can replace it.)
PROVIDERS = {
    "gemini": (lambda files, **kw: call_gemini(files, **kw), "GEMINI_API_KEY"),
    "openrouter": (lambda files, **kw: call_openrouter(files, **kw), "OPENROUTER_API_KEY"),
}

# Failures where another provider may well answer: timeout, rate limit,
# overload, server error. Not a bad request, a wrong key or an unusable answer:
# those say something about our request or the bill, not about the provider's load.
FALLBACK_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def fallback_reason(error: BaseException) -> str | None:
    """A short reason ('503', 'timeout') if the next provider should try, else None."""
    if isinstance(error, (errors.APIError, ProviderError)):
        return str(error.code) if error.code in FALLBACK_STATUS_CODES else None
    if isinstance(error, (httpx.TimeoutException, httpx2.TimeoutException, TimeoutError)):
        return "timeout"
    if isinstance(error, (httpx.TransportError, httpx2.TransportError)):
        return "connection"
    return None


def provider_chain() -> list[str]:
    """The providers extract() tries, in order: LLM_PRIMARY, then LLM_FALLBACK if it has a key.

    The fallback is off unless LLM_FALLBACK is set: it sends the bill to a
    second company, so that is a choice to make on purpose.
    """
    primary = os.getenv("LLM_PRIMARY", "gemini").strip().lower()
    fallback = os.getenv("LLM_FALLBACK", "").strip().lower()
    for name in (primary, fallback):
        if name and name not in PROVIDERS:
            raise ValueError(f"Unknown provider {name!r}: use one of {', '.join(PROVIDERS)}.")
    chain = [primary]
    if fallback and fallback != primary:
        if os.getenv(PROVIDERS[fallback][1]):
            chain.append(fallback)
        else:
            logger.warning("LLM_FALLBACK=%s but %s is not set: no fallback.", fallback, PROVIDERS[fallback][1])
    return chain


async def extract(files: list[BillFile]) -> ExtractionResult:
    """Read the bill with the main provider; if it fails in a way another may not, try the fallback.

    With a fallback waiting, the main provider is not retried: the fallback is
    the retry, and the user does not wait for two tries plus the fallback.
    """
    chain = provider_chain()
    start = time.perf_counter()
    failures: list[str] = []
    for index, name in enumerate(chain):
        call = PROVIDERS[name][0]
        has_next = index + 1 < len(chain)
        try:
            result = await (call(files, max_attempts=1) if has_next else call(files))
        except Exception as error:
            reason = fallback_reason(error)
            if not has_next or reason is None:
                raise
            # Only the provider and a code: never the bill's content.
            logger.warning("%s failed (%s): trying %s", name, reason, chain[index + 1])
            failures.append(f"{name} {reason}")
            continue
        if failures:
            result.fallback_from = chain[0]
            result.fallback_reason = ", ".join(failures)
            result.latency_seconds = time.perf_counter() - start  # what the user waited, failed try included
        return result
    raise AssertionError("unreachable: the last provider either answers or raises")


# ---------------------------------------------------------------------------
# Command-line test: python -m app.llm [--provider NAME] <file> [<file> ...]
# ---------------------------------------------------------------------------


def _load_file(path: Path) -> BillFile:
    mime_type = mimetypes.guess_type(path.name)[0]
    if mime_type not in ALLOWED_MIME_TYPES:
        sys.exit(f"Unsupported file type: {path.name} (PDF, JPG or PNG only)")
    return BillFile(data=path.read_bytes(), mime_type=mime_type)


async def _main(args: list[str]) -> None:
    provider = None
    if args[0] == "--provider":
        if len(args) < 3 or args[1] not in PROVIDERS:
            sys.exit(f"Usage: python -m app.llm --provider {{{'|'.join(PROVIDERS)}}} <bill file> ...")
        provider, args = args[1], args[2:]
    files = [_load_file(Path(p)) for p in args]
    result = await (PROVIDERS[provider][0](files) if provider else extract(files))
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()  # reads .env if present; variables already set take priority
    sys.stdout.reconfigure(encoding="utf-8")  # Greek text in any Windows console
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m app.llm [--provider NAME] <bill file> [<more pages> ...]")
    asyncio.run(_main(sys.argv[1:]))
