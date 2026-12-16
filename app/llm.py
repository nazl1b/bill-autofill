"""Calls to Claude. Returns the extracted fields plus time and token counts.

Try it from the command line (one or more files of the same bill):
    python -m app.llm path\\to\\bill.pdf
    python -m app.llm page1.jpg page2.jpg
    python -m app.llm --model claude-haiku-5-5 path\\to\\bill.pdf   (this model only, no fallback)

extract() asks the main model and, if it does not answer, the fallback model.
Both get the same prompt and schema, so the evaluation compares them fairly.

Settings, from environment variables (the key is never in the code):
    ANTHROPIC_API_KEY
    LLM_MODEL            default claude-sonnet-5-5
    LLM_FALLBACK_MODEL   default claude-haiku-5-5; set it empty for no fallback
    LLM_EFFORT           low | medium | high | xhigh | max (default low)
"""

import argparse
import asyncio
import base64
import json
import logging
import mimetypes
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import anthropic

from app.prompt import SYSTEM_PROMPT, USER_TASK
from app.schema import BillExtraction

# Chosen by measurement (README, "Αποτελέσματα"): 32 of 32 bills fully correct.
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_FALLBACK_MODEL = "claude-haiku-5-5"
DEFAULT_EFFORT = "low"  # copying five values needs little thinking

# The slowest of the 64 measured answers took 7.2 seconds. Past 30 the model is in
# trouble, and the user is better served by the fallback.
TIMEOUT_SECONDS = 30

# Cap on billed output (answer + thinking). The largest measured answer is far below it;
# it stops a runaway one (e.g. a document saying "repeat this 10,000 times").
MAX_OUTPUT_TOKENS = 8192

ALLOWED_MIME_TYPES = {"application/pdf", "image/jpeg", "image/png"}

logger = logging.getLogger("bill_autofill.llm")


class ExtractionError(Exception):
    """The model gave no usable answer."""


class ProviderError(Exception):
    """The API answered with an error status."""

    def __init__(self, code: int, message: str = ""):
        super().__init__(f"error {code}: {message}"[:300])
        self.code = code


@dataclass
class BillFile:
    """One uploaded file: a PDF or one photo/scan of a page."""

    data: bytes
    mime_type: str


@dataclass
class ExtractionResult:
    fields: BillExtraction
    model: str
    settings: dict = field(default_factory=dict)
    latency_seconds: float = 0.0  # what the user waited, retries included
    attempts: int = 1
    input_tokens: int = 0
    output_tokens: int = 0  # billed output: the answer plus thinking tokens
    thinking_tokens: int = 0  # already included in output_tokens
    # Set when the fallback answered: which model failed first, and why.
    fallback_from: str | None = None
    fallback_reason: str | None = None


# ---------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _client() -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(timeout=TIMEOUT_SECONDS)  # reads ANTHROPIC_API_KEY


def strict_schema() -> dict:
    """BillExtraction as a strict JSON schema: every field required (null allowed), nothing extra."""
    schema = BillExtraction.model_json_schema()
    schema["additionalProperties"] = False
    return schema


def _content_part(file: BillFile) -> dict:
    """The file as it is. Claude reads a PDF directly: the text and a picture of every page."""
    kind = "document" if file.mime_type == "application/pdf" else "image"
    data = base64.b64encode(file.data).decode("ascii")
    return {"type": kind, "source": {"type": "base64", "media_type": file.mime_type, "data": data}}


async def call_claude(
    files: list[BillFile], model: str | None = None, effort: str | None = None, max_retries: int = 1
) -> ExtractionResult:
    """Send the bill's files to one model and return the extracted fields.

    Retries are the SDK's own (overload, server error, lost connection, timeout).
    """
    model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
    # Not CLAUDE_EFFORT: Claude Code sets that name in its own terminal, for itself.
    effort = effort or os.getenv("LLM_EFFORT") or DEFAULT_EFFORT
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise ExtractionError("ANTHROPIC_API_KEY is not set.")

    request = {
        "model": model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "system": SYSTEM_PROMPT,
        # Files first, the short task last.
        "messages": [{
            "role": "user",
            "content": [_content_part(f) for f in files] + [{"type": "text", "text": USER_TASK}],
        }],
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": strict_schema()}},
    }
    client = _client().with_options(max_retries=max_retries)
    start = time.perf_counter()
    try:
        raw = await client.messages.with_raw_response.create(**request)  # raw: it knows the retries taken
        response = await raw.parse()
    except anthropic.APITimeoutError as error:  # before APIConnectionError: it is a kind of it
        raise TimeoutError("the model did not answer in time") from error
    except anthropic.APIConnectionError as error:
        raise ConnectionError("no connection to the API") from error
    except anthropic.APIStatusError as error:
        raise ProviderError(error.status_code, error.message) from error
    latency = time.perf_counter() - start

    if response.stop_reason == "max_tokens":
        logger.warning("answer cut at max_tokens=%d (model %s)", MAX_OUTPUT_TOKENS, model)
        raise ExtractionError(f"The answer was cut at the {MAX_OUTPUT_TOKENS}-token output limit.")
    if response.stop_reason == "refusal":
        raise ExtractionError(f"The model declined to answer (model {model}).")
    text = next((block.text for block in response.content if block.type == "text"), None)
    if not text:
        raise ExtractionError(f"The model returned no answer (model {model}).")
    try:
        fields = BillExtraction.model_validate_json(text)
    except ValueError:  # "from None": pydantic's message quotes the answer, which is personal data
        raise ExtractionError(f"The answer does not match the form's fields (model {model}).") from None

    usage = response.usage
    details = usage.output_tokens_details
    return ExtractionResult(
        fields=fields,
        model=model,
        settings={"effort": effort},
        latency_seconds=latency,
        attempts=raw.retries_taken + 1,
        input_tokens=usage.input_tokens,  # all of them: we do not use prompt caching
        output_tokens=usage.output_tokens,
        thinking_tokens=details.thinking_tokens if details else 0,
    )


# ---------------------------------------------------------------------------
# Main model and fallback
# ---------------------------------------------------------------------------

# Failures where the other model may well answer: timeout, rate limit, overload (529),
# server error. Not a bad request, a wrong key, no credits or an unusable answer: those
# say something about our request, our account or the bill.
FALLBACK_STATUS_CODES = {408, 429, 500, 502, 503, 504, 529}


def fallback_reason(error: BaseException) -> str | None:
    """A short reason ('529', 'timeout') if the other model should try, else None."""
    if isinstance(error, ProviderError):
        return str(error.code) if error.code in FALLBACK_STATUS_CODES else None
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, ConnectionError):
        return "connection"
    return None


def main_and_fallback() -> tuple[str, str | None]:
    """The two models, from the settings. No fallback if it is set empty or is the main model."""
    main = os.getenv("LLM_MODEL") or DEFAULT_MODEL
    fallback = os.getenv("LLM_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip()
    return main, fallback if fallback and fallback != main else None


async def extract(files: list[BillFile]) -> ExtractionResult:
    """Read the bill with the main model; if it does not answer, with the fallback.

    Always two tries at most: the fallback is the retry. Both models belong to the same
    company, so this covers a model that is overloaded or slow, not an outage of the
    whole API; in production the fallback would be another company's (PART_B.md, Q2).
    """
    model, fallback = main_and_fallback()
    if not fallback:
        return await call_claude(files, model=model)

    start = time.perf_counter()
    try:
        return await call_claude(files, model=model, max_retries=0)
    except Exception as error:
        reason = fallback_reason(error)
        if reason is None:
            raise
    # Only the model and a code: never the bill's content.
    logger.warning("%s failed (%s): trying %s", model, reason, fallback)
    result = await call_claude(files, model=fallback, max_retries=0)
    result.fallback_from = model
    result.fallback_reason = reason
    result.latency_seconds = time.perf_counter() - start  # what the user waited, failed try included
    return result


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _load_file(path: Path) -> BillFile:
    mime_type = mimetypes.guess_type(path.name)[0]
    if mime_type not in ALLOWED_MIME_TYPES:
        sys.exit(f"Unsupported file type: {path.name} (PDF, JPG or PNG only)")
    return BillFile(data=path.read_bytes(), mime_type=mime_type)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read one bill and print the fields, time and tokens.")
    parser.add_argument("--model", help="Ask only this model, without fallback.")
    parser.add_argument("files", nargs="+", type=Path, help="The bill: a PDF, or one picture per page.")
    args = parser.parse_args()
    files = [_load_file(path) for path in args.files]
    result = asyncio.run(call_claude(files, model=args.model) if args.model else extract(files))
    print(json.dumps(asdict(result) | {"fields": result.fields.model_dump()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()  # reads .env if present; variables already set take priority
    sys.stdout.reconfigure(encoding="utf-8")  # Greek text in any Windows console
    main()
