"""Tests for app/files.py and app/main.py. No API calls: Gemini is replaced by a fake."""

import io
import json

import httpx2  # the HTTP library google-genai uses: its timeouts are what we get
import pypdfium2 as pdfium
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from PIL import Image

from google.genai import types

from app import files, llm, main
from test_validate import NRG  # the real Gemini answer for the nrg sample bill

def make_pdf(pages: int = 1) -> bytes:
    """A real (blank, A4) PDF: uploads are opened to count their pages."""
    document = pdfium.PdfDocument.new()
    for _ in range(pages):
        document.new_page(595, 842)
    output = io.BytesIO()
    document.save(output)
    document.close()
    return output.getvalue()


FAKE_PDF = make_pdf(1)  # blank: the model is a fake in these tests
REAL_CALL_GEMINI = llm.call_gemini  # kept before the fixture replaces it


def fake_result(fields=NRG):
    return llm.ExtractionResult(
        fields=fields, provider="gemini", model="fake-model", latency_seconds=0.5,
        input_tokens=2021, output_tokens=200, total_tokens_reported=2221,
    )


@pytest.fixture
def client(monkeypatch, tmp_path):
    """A test client whose Gemini returns the nrg answer and whose submissions go to a temp file."""

    async def fake_call_gemini(bill_files, **_):
        return fake_result()

    monkeypatch.setattr(llm, "call_gemini", fake_call_gemini)
    monkeypatch.setattr(main, "SUBMISSIONS_FILE", tmp_path / "submissions.jsonl")
    # Gemini only, whatever .env says: a failure test must never reach a real fallback.
    monkeypatch.delenv("LLM_FALLBACK", raising=False)
    return TestClient(main.app)


def upload(*items):
    """items: (filename, bytes) pairs -> one 'files' form field per file."""
    return [("files", (name, data, "application/octet-stream")) for name, data in items]


def photo_bytes(size, orientation=None, mode="RGB"):
    image = Image.new(mode, size, "white")
    output = io.BytesIO()
    if orientation:
        exif = Image.Exif()
        exif[0x0112] = orientation  # EXIF "Orientation"
        image.save(output, "JPEG", exif=exif.tobytes())
    else:
        image.save(output, "PNG")
    return output.getvalue()


# --- The page ---------------------------------------------------------------


def test_page_and_its_font_are_served_locally(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "/static/fonts/InterVariable.woff2" in page.text
    assert "https://" not in page.text and "http://" not in page.text  # nothing from other sites

    font = client.get("/static/fonts/InterVariable.woff2")
    assert font.status_code == 200
    assert font.content[:4] == b"wOF2"


def test_page_has_no_middle_dot():
    # Style rule: commas or separate lines, never «·» (it is also the Greek ano teleia).
    assert "·" not in (main.ROOT / "static" / "index.html").read_text(encoding="utf-8")


def test_favicon_is_the_drawing_only(client):
    favicon = client.get("/static/favicon.svg")
    assert favicon.status_code == 200
    assert "<path" in favicon.text
    assert "metadata" not in favicon.text and "c2pa" not in favicon.text


# --- Uploads ----------------------------------------------------------------


def test_extract_returns_form_warnings_deddie_number_and_metrics(client):
    response = client.post("/api/extract", files=upload(("bill.pdf", FAKE_PDF)))
    assert response.status_code == 200
    body = response.json()
    assert body["form"]["address"] == "ΣΜΥΡΝΗΣ 22"
    assert body["form"]["supply_number"] == "1 07214837-09"
    assert body["supply_number_deddie"] == "10721483709"
    assert [w["field"] for w in body["warnings"]] == ["address"]
    assert body["extraction"]["mailing_address"] == "ΣΜΥΡΝΗΣ 14"
    assert body["metrics"]["model"] == "fake-model"


def test_file_type_comes_from_content_not_name(client):
    response = client.post("/api/extract", files=upload(("bill.pdf", b"MZ not really a pdf")))
    assert response.status_code == 400
    assert "PDF, JPG ή PNG" in response.json()["detail"]


def test_too_big_file_is_rejected(client):
    too_big = FAKE_PDF + b"0" * files.MAX_FILE_BYTES
    response = client.post("/api/extract", files=upload(("big.pdf", too_big)))
    assert response.status_code == 400
    assert "MB" in response.json()["detail"]


def test_too_many_files_are_rejected(client):
    response = client.post(
        "/api/extract", files=upload(*[(f"p{i}.pdf", FAKE_PDF) for i in range(files.MAX_FILES + 1)])
    )
    assert response.status_code == 400
    assert f"Έως {files.MAX_FILES} αρχεία" in response.json()["detail"]


def test_pdf_with_more_than_5_pages_is_refused_with_a_clear_message(client):
    response = client.post("/api/extract", files=upload(("bill.pdf", make_pdf(files.MAX_PAGES + 1))))
    assert response.status_code == 400
    assert response.json()["detail"] == (
        f"Το PDF «bill.pdf» έχει {files.MAX_PAGES + 1} σελίδες. Έως {files.MAX_PAGES} σελίδες ανά λογαριασμό: "
        "ανεβάστε μόνο τις σελίδες του λογαριασμού."
    )


def test_pdf_with_5_pages_is_accepted(client):
    response = client.post("/api/extract", files=upload(("bill.pdf", make_pdf(files.MAX_PAGES))))
    assert response.status_code == 200


def test_pages_of_all_files_together_count(client):
    """Two PDFs of 3 pages each: 6 pages, over the limit, though each PDF alone is fine."""
    response = client.post("/api/extract", files=upload(("a.pdf", make_pdf(3)), ("b.pdf", make_pdf(3))))
    assert response.status_code == 400
    assert f"πάνω από {files.MAX_PAGES} σελίδες" in response.json()["detail"]


def test_pdf_and_photos_count_one_page_per_photo(client):
    photo = photo_bytes((400, 300))
    response = client.post(
        "/api/extract",
        files=upload(("bill.pdf", make_pdf(4)), ("p5.png", photo), ("p6.png", photo)),
    )
    assert response.status_code == 400
    assert "σελίδες" in response.json()["detail"]


def test_broken_pdf_is_refused_before_the_model(client):
    response = client.post("/api/extract", files=upload(("bill.pdf", b"%PDF-1.4 not really a pdf")))
    assert response.status_code == 400
    assert "δεν ανοίγει" in response.json()["detail"]


def test_photo_is_turned_upright_shrunk_and_stripped_of_exif():
    # A 4000x3000 phone photo whose EXIF says "rotate 90°".
    prepared = files.prepare_image(photo_bytes((4000, 3000), orientation=6), "photo.jpg")
    result = Image.open(io.BytesIO(prepared.data))
    assert prepared.mime_type == "image/jpeg"
    assert result.size == (1800, 2400)  # upright (portrait), long side 2400
    assert len(result.getexif()) == 0  # no metadata (e.g. GPS) left


def test_transparent_png_becomes_white_not_black():
    prepared = files.prepare_image(photo_bytes((100, 100), mode="RGBA"), "scan.png")
    corner = Image.open(io.BytesIO(prepared.data)).getpixel((0, 0))
    assert min(corner) > 200  # white-ish (JPEG is lossy)


# --- Provider failure -------------------------------------------------------


def test_provider_failure_gives_a_clear_message(client, monkeypatch):
    async def failing_call_gemini(bill_files, **_):
        raise genai_errors.APIError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})

    monkeypatch.setattr(llm, "call_gemini", failing_call_gemini)
    response = client.post("/api/extract", files=upload(("bill.pdf", FAKE_PDF)))
    assert response.status_code == 502
    assert response.json()["detail"] == main.PROVIDER_FAILED_MESSAGE


def test_answer_cut_at_the_token_limit_is_an_error_not_a_half_form(client, monkeypatch, caplog):
    """The real call_gemini with a fake Gemini that stops at max_output_tokens."""
    sent_configs = []

    class FakeModels:
        async def generate_content(self, *, model, contents, config):
            sent_configs.append(config)
            return types.GenerateContentResponse(
                candidates=[types.Candidate(finish_reason=types.FinishReason.MAX_TOKENS)],
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=2021, candidates_token_count=llm.MAX_OUTPUT_TOKENS,
                ),
            )

    class FakeClient:
        class aio:
            models = FakeModels()

    monkeypatch.setattr(llm, "call_gemini", REAL_CALL_GEMINI)
    monkeypatch.setattr(llm, "_gemini_client", lambda: FakeClient())

    response = client.post("/api/extract", files=upload(("bill.pdf", FAKE_PDF)))
    assert response.status_code == 502
    assert sent_configs[0].max_output_tokens == llm.MAX_OUTPUT_TOKENS
    assert f"max_output_tokens={llm.MAX_OUTPUT_TOKENS}" in caplog.text


def test_timeout_gives_a_clear_message_and_is_not_retried(client, monkeypatch):
    """The real call_gemini with a fake Gemini that times out like the real one.

    A timeout has already cost TIMEOUT_SECONDS, so a second Gemini try would
    double the wait. Decided on purpose: no retry (Sunday: maybe fall back to Claude).
    """
    calls = []

    class FakeModels:
        async def generate_content(self, **_):
            calls.append(1)
            raise httpx2.ReadTimeout("The read operation timed out")

    class FakeClient:
        class aio:
            models = FakeModels()

    monkeypatch.setattr(llm, "call_gemini", REAL_CALL_GEMINI)
    monkeypatch.setattr(llm, "_gemini_client", lambda: FakeClient())

    response = client.post("/api/extract", files=upload(("bill.pdf", FAKE_PDF)))
    assert response.status_code == 502
    assert response.json()["detail"] == main.PROVIDER_FAILED_MESSAGE
    assert len(calls) == 1


def test_submit_with_html_characters_is_refused(client):
    response = client.post(
        "/api/submit", json={"form": SUGGESTED | {"full_name": "<img src=x onerror=alert(1)>"}}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["errors"][0]["field"] == "full_name"
    assert not main.SUBMISSIONS_FILE.exists()


# --- Submit -----------------------------------------------------------------

SUGGESTED = {
    "full_name": "ΚΑΡΑΓΙΑΝΝΗ ΜΑΡΙΑ", "address": "ΣΜΥΡΝΗΣ 22", "postal_code": "13561",
    "city": "ΑΓ.ΑΝΑΡΓΥΡΟΙ", "supply_number": "1 07214837-09",
}


def test_submit_stores_suggestion_final_and_corrected_fields(client):
    final = SUGGESTED | {"city": "ΑΓΙΟΙ ΑΝΑΡΓΥΡΟΙ"}
    response = client.post(
        "/api/submit",
        json={"form": final, "suggested": SUGGESTED, "extraction_id": "x1", "model": "fake-model"},
    )
    assert response.status_code == 200
    assert response.json()["corrected_fields"] == ["city"]
    assert response.json()["supply_number_deddie"] == "10721483709"

    lines = main.SUBMISSIONS_FILE.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["suggested"]["city"] == "ΑΓ.ΑΝΑΡΓΥΡΟΙ"
    assert record["final"]["city"] == "ΑΓΙΟΙ ΑΝΑΡΓΥΡΟΙ"
    assert record["model"] == "fake-model"


def test_format_only_changes_are_not_counted_as_corrections(client):
    final = SUGGESTED | {"postal_code": "135 61", "city": "ΑΓ. ΑΝΑΡΓΥΡΟΙ"}
    response = client.post("/api/submit", json={"form": final, "suggested": SUGGESTED})
    assert response.json()["corrected_fields"] == []


def test_submit_with_invalid_postal_code_is_refused(client):
    response = client.post("/api/submit", json={"form": SUGGESTED | {"postal_code": "1356"}})
    assert response.status_code == 422
    assert response.json()["detail"]["errors"][0]["field"] == "postal_code"
    assert not main.SUBMISSIONS_FILE.exists()


def test_submit_with_unusual_supply_number_is_accepted_as_unverified(client):
    response = client.post("/api/submit", json={"form": SUGGESTED | {"supply_number": "1 0052741-03 6"}})
    assert response.status_code == 200
    assert response.json()["supply_number_deddie"] is None
    assert [n["field"] for n in response.json()["notes"]] == ["supply_number"]


def test_submit_with_too_few_supply_number_digits_is_refused(client):
    response = client.post("/api/submit", json={"form": SUGGESTED | {"supply_number": "1234567890"}})
    assert response.status_code == 422
    assert response.json()["detail"]["errors"][0]["field"] == "supply_number"
    assert not main.SUBMISSIONS_FILE.exists()


# --- Live check (before submitting) ----------------------------------------


def test_check_reports_errors_and_notes_and_stores_nothing(client):
    response = client.post(
        "/api/check", json={"postal_code": "1356", "supply_number": "1 0052741-03 6"}
    )
    assert response.status_code == 200
    assert [e["field"] for e in response.json()["errors"]] == ["postal_code"]
    assert [n["field"] for n in response.json()["notes"]] == ["supply_number"]
    assert not main.SUBMISSIONS_FILE.exists()


def test_check_does_not_flag_fields_not_filled_yet(client):
    response = client.post("/api/check", json={"full_name": "ΚΑΡΑΓΙΑΝΝΗ ΜΑΡΙΑ"})
    assert response.json() == {"errors": [], "notes": []}
