"""Checks and prepares uploaded files before they go to the model.

- The type is detected from the file's first bytes, not from its name.
- Size limits protect the server and stay under the provider's request limit.
- Photos are rotated upright (EXIF), shrunk, and re-saved as JPEG. Re-saving
  also drops the phone's EXIF metadata, which can include the GPS location.
- PDFs are sent as they are: the model reads PDF pages directly.
- At most MAX_PAGES pages per bill, PDF pages and photos together: a bill has
  2-3 pages, and every page is more tokens, time and cost.
  A PDF that does not open (broken, or locked with a password) is refused here,
  with a clear message, instead of failing at the model.
"""

import io
import threading

import pypdfium2 as pdfium
from PIL import Image, ImageOps

from app.llm import BillFile

# PDFium (the PDF library) must not be used by two threads at once, and uploads are
# prepared in threads (app/main.py).
PDFIUM_LOCK = threading.Lock()

MAX_FILES = 5
MAX_PAGES = 5  # a photo is one page
MAX_FILE_BYTES = 10 * 1024 * 1024
# Files travel base64-encoded, which adds about a third. 14 MB of files stays
# well under the API's request limit, and is plenty for 5 pages.
MAX_TOTAL_BYTES = 14 * 1024 * 1024

IMAGE_MAX_SIDE = 2400  # pixels; about 200 dpi for an A4 page, enough for small print
JPEG_QUALITY = 90
MAX_IMAGE_PIXELS = 50_000_000  # refuse "image bombs": small files that decode into huge images

_SIGNATURES = (
    (b"%PDF-", "application/pdf"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
)


class UploadError(Exception):
    """A problem with the uploaded files. The message is shown to the user, in Greek."""


def detect_type(data: bytes) -> str | None:
    for signature, mime_type in _SIGNATURES:
        if data.startswith(signature):
            return mime_type
    return None


def prepare_image(data: bytes, name: str) -> BillFile:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise UploadError(f"Η εικόνα «{name}» είναι υπερβολικά μεγάλη.")
            image = ImageOps.exif_transpose(image)  # upright, as the phone showed it
            if image.mode != "RGB":
                # Transparent areas become white, not black.
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            image.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))  # only shrinks, keeps proportions
            output = io.BytesIO()
            image.save(output, "JPEG", quality=JPEG_QUALITY)  # saved without EXIF metadata
    except UploadError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise UploadError(f"Το αρχείο «{name}» δεν διαβάζεται ως εικόνα.") from error
    return BillFile(data=output.getvalue(), mime_type="image/jpeg")


def pdf_page_count(data: bytes, name: str) -> int:
    try:
        with PDFIUM_LOCK:
            document = pdfium.PdfDocument(data)
            try:
                return len(document)
            finally:
                document.close()
    except pdfium.PdfiumError as error:
        raise UploadError(f"Το PDF «{name}» δεν ανοίγει (χαλασμένο ή κλειδωμένο με κωδικό).") from error


def prepare_files(uploads: list[tuple[str, bytes]]) -> list[BillFile]:
    """Check (name, bytes) uploads and return files ready for the model.

    Raises UploadError with a message for the user.
    """
    if not uploads:
        raise UploadError("Δεν επιλέχθηκε αρχείο.")
    if len(uploads) > MAX_FILES:
        raise UploadError(f"Έως {MAX_FILES} αρχεία ανά λογαριασμό.")

    prepared = []
    pages = 0
    for name, data in uploads:
        if len(data) > MAX_FILE_BYTES:
            raise UploadError(f"Το «{name}» είναι μεγαλύτερο από {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        mime_type = detect_type(data)
        if mime_type is None:
            raise UploadError(f"Το «{name}» δεν είναι PDF, JPG ή PNG.")
        if mime_type == "application/pdf":
            count = pdf_page_count(data, name)
            if count > MAX_PAGES:
                raise UploadError(
                    f"Το PDF «{name}» έχει {count} σελίδες. Έως {MAX_PAGES} σελίδες ανά λογαριασμό: "
                    "ανεβάστε μόνο τις σελίδες του λογαριασμού."
                )
            pages += count
            prepared.append(BillFile(data=data, mime_type=mime_type))
        else:
            pages += 1
            prepared.append(prepare_image(data, name))
        if pages > MAX_PAGES:
            raise UploadError(f"Τα αρχεία έχουν μαζί πάνω από {MAX_PAGES} σελίδες. Έως {MAX_PAGES} σελίδες ανά λογαριασμό.")

    if sum(len(f.data) for f in prepared) > MAX_TOTAL_BYTES:
        raise UploadError(
            f"Τα αρχεία μαζί ξεπερνούν τα {MAX_TOTAL_BYTES // (1024 * 1024)} MB."
        )
    return prepared
