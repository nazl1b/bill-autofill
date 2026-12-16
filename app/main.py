"""Web server: the page and the API.

Run:   uvicorn app.main:app --reload
Page:  http://127.0.0.1:8000
API:   http://127.0.0.1:8000/docs
"""

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()  # before anything reads the settings; variables already set take priority

from app import llm, validate  # noqa: E402
from app.files import MAX_FILE_BYTES, UploadError, prepare_files  # noqa: E402
from app.schema import BillExtraction, BillForm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INDEX_PAGE = ROOT / "static" / "index.html"
# One line per submission. Contains personal data: not in git (.gitignore: data/).
SUBMISSIONS_FILE = ROOT / "data" / "submissions.jsonl"

PROVIDER_FAILED_MESSAGE = (
    "Η ανάγνωση απέτυχε. Δοκιμάστε ξανά ή συμπληρώστε τη φόρμα."
)
MISSING_KEY_MESSAGE = "Λείπει το κλειδί API (ANTHROPIC_API_KEY). Δείτε το README."

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("bill_autofill")
# Logs hold only timings, token counts and error codes, never names or addresses.

if not os.getenv("ANTHROPIC_API_KEY"):
    logger.warning("ANTHROPIC_API_KEY is not set: extraction will fail. See .env.example.")
logger.info("main model: %s, fallback: %s", *llm.main_and_fallback())

app = FastAPI(
    title="Bill autofill",
    description=(
        "Upload a Greek electricity bill (PDF, JPG or PNG); get the contract form "
        "pre-filled, with warnings for fields to check."
    ),
)
# The page's own font and licences: it loads nothing from other sites.
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


# ---------------------------------------------------------------------------
# API shapes
# ---------------------------------------------------------------------------


class Metrics(BaseModel):
    model: str
    latency_seconds: float
    attempts: int
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    # Set when the main model failed and the fallback answered (the page does not show it).
    fallback_from: str | None = None
    fallback_reason: str | None = None


class ExtractResponse(BaseModel):
    extraction_id: str
    form: validate.FormDraft
    supply_number_deddie: str | None
    warnings: list[validate.FieldWarning]
    extraction: BillExtraction  # everything the model read, e.g. the mailing address
    metrics: Metrics


class SubmitRequest(BaseModel):
    form: BillForm
    # Sent back by the page so we can store "model suggestion vs final".
    # Fine for a demo; in production the server would keep the suggestion itself.
    extraction_id: str | None = None
    model: str | None = None
    suggested: validate.FormDraft | None = None


class CheckResponse(BaseModel):
    errors: list[validate.FieldWarning]  # would block the submission
    notes: list[validate.FieldWarning]  # accepted, e.g. an unverified supply number


class SubmitResponse(BaseModel):
    submission_id: str
    form: validate.FormDraft
    supply_number_deddie: str | None
    corrected_fields: list[str]
    notes: list[validate.FieldWarning]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def index_page():
    if not INDEX_PAGE.exists():
        raise HTTPException(404, "static/index.html not found")
    return FileResponse(INDEX_PAGE)


@app.post("/api/extract", response_model=ExtractResponse)
async def extract(files: list[UploadFile] = File(...)) -> ExtractResponse:
    """Read the bill's files (one PDF, or one photo per page) and pre-fill the form."""
    uploads = []
    for upload in files:
        # Read at most one byte over the limit, so a huge upload is not loaded whole.
        uploads.append((upload.filename or "αρχείο", await upload.read(MAX_FILE_BYTES + 1)))

    try:
        # Image work is CPU-heavy: run it in a thread so other requests are not blocked.
        bill_files = await asyncio.to_thread(prepare_files, uploads)
    except UploadError as error:
        raise HTTPException(400, str(error)) from error

    try:
        # The main model, then the fallback (llm.extract).
        result = await llm.extract(bill_files)
    except Exception as error:  # provider error, timeout, connection or unusable answer
        code = getattr(error, "code", None)
        logger.warning("extract failed: %s%s", type(error).__name__, f" {code}" if code else "")
        if not os.getenv("ANTHROPIC_API_KEY"):  # a setup problem: trying again will not help
            raise HTTPException(503, MISSING_KEY_MESSAGE) from error
        raise HTTPException(502, PROVIDER_FAILED_MESSAGE) from error

    suggestion = validate.build_form(result.fields)
    logger.info(
        "extract ok model=%s latency=%.2fs attempts=%d in=%d out=%d warnings=%d fallback=%s",
        result.model, result.latency_seconds, result.attempts,
        result.input_tokens, result.output_tokens, len(suggestion.warnings),
        result.fallback_reason or "-",
    )
    return ExtractResponse(
        extraction_id=str(uuid.uuid4()),
        form=suggestion.form,
        supply_number_deddie=suggestion.supply_number_deddie,
        warnings=suggestion.warnings,
        extraction=result.fields,
        metrics=Metrics(
            model=result.model,
            latency_seconds=round(result.latency_seconds, 2),
            attempts=result.attempts,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            thinking_tokens=result.thinking_tokens,
            fallback_from=result.fallback_from,
            fallback_reason=result.fallback_reason,
        ),
    )


@app.post("/api/check", response_model=CheckResponse)
async def check(form: validate.FormDraft) -> CheckResponse:
    """Check the values typed so far with the submission's rules; store nothing.

    The page calls it when the user leaves a field, so warnings appear before
    submitting. Empty fields are not errors here: the user may not have filled
    them yet. Nothing is logged: the values are personal data.
    """
    result = validate.check_form_values(form.model_dump(), require_all=False)
    return CheckResponse(errors=result.errors, notes=result.notes)


@app.post("/api/submit", response_model=SubmitResponse)
async def submit(request: SubmitRequest) -> SubmitResponse:
    """Store the reviewed form, with the model's suggestion and which fields were corrected."""
    check = validate.check_submitted_form(request.form)
    if check.errors:
        raise HTTPException(
            422,
            {
                "message": "Διορθώστε τα σημειωμένα πεδία.",
                "errors": [error.model_dump() for error in check.errors],
            },
        )

    corrected_fields = []
    if request.suggested:
        for name, final_value in check.form.model_dump().items():
            if validate.comparable(getattr(request.suggested, name)) != validate.comparable(final_value):
                corrected_fields.append(name)

    record = {
        "submission_id": str(uuid.uuid4()),
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extraction_id": request.extraction_id,
        "model": request.model,
        "suggested": request.suggested.model_dump() if request.suggested else None,
        "final": check.form.model_dump(),
        "supply_number_deddie": check.supply_number_deddie,
        "corrected_fields": corrected_fields,
        "notes": [note.model_dump() for note in check.notes],
    }
    SUBMISSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUBMISSIONS_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("submit ok corrected=%s notes=%d", ",".join(corrected_fields) or "-", len(check.notes))
    return SubmitResponse(
        submission_id=record["submission_id"],
        form=check.form,
        supply_number_deddie=check.supply_number_deddie,
        corrected_fields=corrected_fields,
        notes=check.notes,
    )
