"""Calls to the LLM provider. Returns the extracted fields plus time and token counts.

Try it from the command line (one or more files of the same bill):
    python -m app.llm path\\to\\bill.pdf
    python -m app.llm page1.jpg page2.jpg

A call that fails with a temporary provider error (overload, rate limit) is
retried once. The result records how many attempts it took, so measurements
show how often the provider fails, not only how slow it is.

Settings come from arguments or environment variables, so the evaluation
script can compare them without code changes:
    GEMINI_MODEL             default gemini-3.8-flash
    GEMINI_THINKING_LEVEL    low | medium | high            (default low)
    GEMINI_MEDIA_RESOLUTION  low | medium | high | ultra_high (default: model's own)
"""

import asyncio
import json
import logging
import mimetypes
import os
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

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


class ExtractionError(Exception):
    """The model gave no usable answer."""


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
            if error.code in RETRYABLE_STATUS_CODES and attempts < MAX_ATTEMPTS:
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
# Command-line test: python -m app.llm <file> [<file> ...]
# ---------------------------------------------------------------------------


def _load_file(path: Path) -> BillFile:
    mime_type = mimetypes.guess_type(path.name)[0]
    if mime_type not in ALLOWED_MIME_TYPES:
        sys.exit(f"Unsupported file type: {path.name} (PDF, JPG or PNG only)")
    return BillFile(data=path.read_bytes(), mime_type=mime_type)


async def _main(paths: list[str]) -> None:
    files = [_load_file(Path(p)) for p in paths]
    result = await call_gemini(files)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()  # reads .env if present; variables already set take priority
    sys.stdout.reconfigure(encoding="utf-8")  # Greek text in any Windows console
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m app.llm <bill file> [<more pages> ...]")
    asyncio.run(_main(sys.argv[1:]))
