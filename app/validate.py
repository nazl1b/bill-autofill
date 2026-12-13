"""Checks and normalization after the model.

Rule: the code changes only the FORMAT of a value ("113 62" -> "11362"),
never its content. Warnings are only for possible reading or selection
errors, so the user knows which fields to check against the bill.
"""

import re
import unicodedata

from pydantic import BaseModel

from app.schema import BillExtraction, BillForm

# Latin capitals that look identical to Greek capitals. A model reading a
# Greek word sometimes outputs one of these; the word then looks right but
# breaks comparisons and searches in a CRM.
_LATIN_TO_GREEK = str.maketrans("ABEHIKMNOPTXYZ", "ΑΒΕΗΙΚΜΝΟΡΤΧΥΖ")
_GREEK_LETTER = re.compile(r"[Ͱ-Ͽἀ-῿]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_LETTER_RUN = re.compile(r"[^\W\d_]+")  # a run of letters: "ΑΘΗΝΑ-SHOP" has two

# Characters that never appear in a Greek name or address. In the form they
# give a warning; "<" and ">" (HTML) are refused when the form is submitted.
_SUSPICIOUS_CHARACTERS = set("<>{}")
_REFUSED_CHARACTERS = set("<>")
# No real name or address comes close; this only stops junk or attacks.
MAX_FIELD_LENGTH = 500

# Supply number (αριθμός παροχής). ΔΕΔΔΗΕ asks for "the first 11 digits"
# (apps.deddie.gr). The inner structure is an assumption from unofficial
# sources and the 3 sample bills:
#   1 region digit + 8 meter digits + 2 succession digits (+ 1 extra digit)
# e.g. "1 00527419-03 6". Printed separators may only fall between these
# groups (after digit 1, 9 or 11); groups may also be printed joined.
_SUPPLY_NUMBER_LENGTHS = (11, 12)
_SUPPLY_NUMBER_BOUNDARIES = {1, 9, 11}

# Greek postal codes run from 101 xx (Athens) to 851 xx (Dodecanese).
_POSTAL_CODE_MIN, _POSTAL_CODE_MAX = 10000, 85999


class FieldWarning(BaseModel):
    field: str  # a form field name, or "document" for the whole bill
    message: str  # shown to the user, in Greek


class FormDraft(BaseModel):
    """The form as pre-filled for the user. Empty fields are None."""

    full_name: str | None = None
    address: str | None = None
    postal_code: str | None = None
    city: str | None = None
    supply_number: str | None = None


class FormSuggestion(BaseModel):
    form: FormDraft
    # The first 11 digits, no spaces, as ΔΕΔΔΗΕ asks for them. API only, not shown
    # on the page. Empty when the supply number has a structure warning.
    supply_number_deddie: str | None
    warnings: list[FieldWarning]


class SubmissionCheck(BaseModel):
    """The submitted form after normalization and checks."""

    form: FormDraft
    supply_number_deddie: str | None
    errors: list[FieldWarning]  # block the submission
    notes: list[FieldWarning]  # accepted, but recorded


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def fix_greek_lookalikes(text: str | None) -> str | None:
    """In letter runs that mix Greek and Latin, turn the Latin lookalikes into Greek.

    Each run of letters is checked on its own, so "ΣMYΡNΗΣ" (Latin M, Y, N
    inside a Greek word) is fixed, while "nrg" or the "SHOP" of "ΑΘΗΝΑ-SHOP"
    are left as they are.
    """
    if text is None:
        return None

    def fix_run(match: re.Match) -> str:
        run = match.group(0)
        if _GREEK_LETTER.search(run) and _LATIN_LETTER.search(run):
            return run.translate(_LATIN_TO_GREEK)
        return run

    return _LETTER_RUN.sub(fix_run, text)


def text_problem(value: str | None) -> str | None:
    """A warning for text that cannot be a real name or address, or None."""
    if not value:
        return None
    if len(value) > MAX_FIELD_LENGTH:
        return f"Το κείμενο είναι υπερβολικά μεγάλο (πάνω από {MAX_FIELD_LENGTH} χαρακτήρες). Έλεγξέ το."
    if _SUSPICIOUS_CHARACTERS & set(value):
        return "Περιέχει χαρακτήρες που δεν υπάρχουν σε ονόματα ή διευθύνσεις (<, >, {, }). Έλεγξέ το."
    return None


def comparable(text: str | None) -> str:
    """A version of the text for comparisons only, never shown to the user.

    Uppercase, no accents, letters and digits only:
    "Δ/νση Μετρητή:" and "Δ/ΝΣΗ ΜΕΤΡΗΤΗ" become the same.
    """
    if not text:
        return ""
    text = fix_greek_lookalikes(text).upper()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^0-9A-ZΑ-Ω]", "", text)


def normalize_postal_code(raw: str | None) -> tuple[str | None, str | None]:
    """Return (value for the form, warning or None)."""
    if not raw or not raw.strip():
        return None, None
    compact = re.sub(r"\s", "", raw)
    if re.fullmatch(r"[0-9]{5}", compact) and _POSTAL_CODE_MIN <= int(compact) <= _POSTAL_CODE_MAX:
        return compact, None
    return raw.strip(), f"Ο ΤΚ «{raw.strip()}» δεν μοιάζει με ελληνικό ΤΚ (5 ψηφία). Έλεγξέ τον."


def normalize_supply_number(raw: str | None) -> tuple[str | None, str | None]:
    """Return (value for the form, warning or None).

    A valid number is written in one format: "1 00527419-03 6" (12 digits)
    or "1 07214837-09" (11 digits). Anything else is kept as printed, with a
    warning.
    """
    if not raw or not raw.strip():
        return None, None
    printed = raw.strip()
    digits = re.sub(r"[^0-9]", "", printed)
    has_other_characters = re.search(r"[^0-9\s\-]", printed) is not None

    # Where the printed separators fall, counted in digits: "1 00527419-03 6" -> {1, 9, 11}.
    boundaries, seen = set(), 0
    for ch in printed:
        if ch in "0123456789":
            seen += 1
        elif seen:
            boundaries.add(seen)

    if (
        has_other_characters
        or len(digits) not in _SUPPLY_NUMBER_LENGTHS
        or not boundaries <= _SUPPLY_NUMBER_BOUNDARIES
    ):
        return printed, (
            f"Ο αριθμός παροχής «{printed}» δεν έχει τη συνηθισμένη δομή "
            "(1 + 8 + 2 ψηφία, και ίσως 1 ακόμα). Έλεγξέ τον."
        )

    formatted = f"{digits[0]} {digits[1:9]}-{digits[9:11]}"
    if len(digits) == 12:
        formatted += f" {digits[11]}"
    return formatted, None


def supply_number_error(value: str) -> str | None:
    """A reason to refuse a supply number the user submits, or None.

    Fewer than 11 digits cannot be right: ΔΕΔΔΗΕ asks for "the first 11
    digits". More than 12 is refused too: no supply number we know of is
    longer (1 + 8 + 2 + 1, an unofficial structure: see README), so it is
    almost surely another number (RF code, contract, meter). A letter is
    always a misreading, e.g. the Greek "Ο" instead of a zero.
    """
    if re.search(r"[^0-9\s\-]", value):
        return (
            f"Ο αριθμός παροχής «{value}» έχει χαρακτήρες που δεν είναι ψηφία. "
            "Επιτρέπονται μόνο ψηφία, κενά και παύλες."
        )
    count = len(re.sub(r"[^0-9]", "", value))
    if count < min(_SUPPLY_NUMBER_LENGTHS) or count > max(_SUPPLY_NUMBER_LENGTHS):
        return f"Ο αριθμός παροχής έχει {count} ψηφία· πρέπει να έχει 11 (ή 12)."
    return None


def supply_number_for_deddie(formatted: str | None, warning: str | None) -> str | None:
    """The first 11 digits without spaces ("10052741903"), as ΔΕΔΔΗΕ asks for them.

    None when the number is missing or has a structure warning: a system that
    takes this value automatically must not receive a clean-looking identifier
    from a doubtful reading.
    """
    if not formatted or warning:
        return None
    return re.sub(r"[^0-9]", "", formatted)[:11]


def check_address_split(
    line: str | None, street: str | None, postal_code: str | None, city: str | None
) -> str | None:
    """Check that street, postal code and city together are exactly the printed line.

    Spaces, commas, dots, slashes and line breaks are ignored. Returns a
    warning, or None if the split matches.
    """
    if not line:
        return None
    whole = comparable(line)
    parts = [comparable(p) for p in (street, postal_code, city) if p]
    if all(p in whole for p in parts) and sum(len(p) for p in parts) == len(whole):
        return None
    return "Η διεύθυνση παροχής δεν χωρίστηκε σωστά σε οδό, ΤΚ και πόλη. Έλεγξέ τα."


# ---------------------------------------------------------------------------
# From the model's answer to the form
# ---------------------------------------------------------------------------


def build_form(extraction: BillExtraction) -> FormSuggestion:
    """Turn the model's answer into the pre-filled form plus warnings."""
    warnings: list[FieldWarning] = []

    def warn(field: str, message: str) -> None:
        warnings.append(FieldWarning(field=field, message=message))

    if not extraction.is_electricity_bill:
        warn(
            "document",
            "Αυτό δεν μοιάζει με λογαριασμό ρεύματος. Έλεγξε ότι ανέβασες το σωστό αρχείο.",
        )

    full_name = fix_greek_lookalikes(extraction.full_name)
    supply_line = fix_greek_lookalikes(extraction.supply_address_line)
    address = fix_greek_lookalikes(extraction.supply_address)
    city = fix_greek_lookalikes(extraction.supply_city)
    postal_code, postal_code_warning = normalize_postal_code(extraction.supply_postal_code)
    supply_number, supply_number_warning = normalize_supply_number(extraction.supply_number)

    if not supply_line:
        # Never fall back to the mailing address: it can be another property.
        address = postal_code = city = None
        postal_code_warning = None
        warn(
            "address",
            "Δεν βρέθηκε διεύθυνση με ετικέτα παροχής. "
            "Συμπλήρωσε οδό, ΤΚ και πόλη της παροχής.",
        )
    else:
        split_warning = check_address_split(
            supply_line, address, extraction.supply_postal_code, city
        )
        if split_warning:
            warn("address", split_warning)

        # Compare street, number and postal code only. A different city with the
        # same street and postal code (e.g. ΘΕΣΣΑΛΟΝΙΚΗΣ vs ΚΑΛΑΜΑΡΙΑ) is the same property.
        if extraction.mailing_address and comparable(address) + comparable(postal_code) != (
            comparable(extraction.mailing_address) + comparable(extraction.mailing_postal_code)
        ):
            warn(
                "address",
                f"Η διεύθυνση παροχής ({address}, {postal_code}) διαφέρει από τη "
                f"διεύθυνση αλληλογραφίας ({extraction.mailing_address}, "
                f"{extraction.mailing_postal_code}). Βεβαιώσου ότι η φόρμα έχει της παροχής.",
            )

    if postal_code_warning:
        warn("postal_code", postal_code_warning)
    if supply_number_warning:
        warn("supply_number", supply_number_warning)
    for name, value in (("full_name", full_name), ("address", address), ("city", city)):
        problem = text_problem(value)
        if problem:
            warn(name, problem)

    form = FormDraft(
        full_name=full_name,
        address=address,
        postal_code=postal_code,
        city=city,
        supply_number=supply_number,
    )

    # An empty field gets its own warning, unless a warning already explains it.
    explained = {w.field for w in warnings}
    if not supply_line:
        explained |= {"postal_code", "city"}
    for name, value in form.model_dump().items():
        if not value and name not in explained:
            warn(name, "Δεν βρέθηκε στον λογαριασμό. Συμπλήρωσέ το.")

    return FormSuggestion(
        form=form,
        supply_number_deddie=supply_number_for_deddie(supply_number, supply_number_warning),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# The form the user submits
# ---------------------------------------------------------------------------


def check_form_values(values: dict[str, str | None], *, require_all: bool) -> SubmissionCheck:
    """Normalize the user's values and check them: one set of rules for the
    submission and for the live check while the user types.

    Errors block the submission:
    - an empty field (only when require_all: while typing, empty is not wrong yet);
    - the characters < or >, or text longer than MAX_FIELD_LENGTH;
    - a postal code that is not 5 digits;
    - a supply number with fewer than 11 or more than 12 digits, or with letters.

    A supply number with 11-12 digits but separators in unusual places is
    accepted (the structure is an assumption) as a note, "unverified", and
    gets no ΔΕΔΔΗΕ number.
    """
    errors: list[FieldWarning] = []
    notes: list[FieldWarning] = []

    def error(field: str, message: str) -> None:
        errors.append(FieldWarning(field=field, message=message))

    cleaned = {
        name: fix_greek_lookalikes((values.get(name) or "").strip())
        for name in FormDraft.model_fields
    }
    failed: set[str] = set()
    for name, value in cleaned.items():
        if not value:
            if require_all:
                error(name, "Το πεδίο είναι υποχρεωτικό.")
                failed.add(name)
        elif len(value) > MAX_FIELD_LENGTH:
            error(name, f"Έως {MAX_FIELD_LENGTH} χαρακτήρες.")
            failed.add(name)
        elif _REFUSED_CHARACTERS & set(value):
            error(name, "Οι χαρακτήρες < και > δεν επιτρέπονται.")
            failed.add(name)

    postal_code, postal_code_warning = normalize_postal_code(cleaned["postal_code"])
    if postal_code_warning and "postal_code" not in failed:
        error("postal_code", postal_code_warning)

    supply_number = cleaned["supply_number"] or None
    deddie = None
    if supply_number and "supply_number" not in failed:
        refused = supply_number_error(supply_number)
        if refused:
            error("supply_number", refused)
        else:
            supply_number, structure_warning = normalize_supply_number(supply_number)
            if structure_warning:
                notes.append(
                    FieldWarning(field="supply_number", message="Μη επιβεβαιωμένος: " + structure_warning)
                )
            deddie = supply_number_for_deddie(supply_number, structure_warning)

    form = FormDraft(
        full_name=cleaned["full_name"] or None,
        address=cleaned["address"] or None,
        postal_code=postal_code,
        city=cleaned["city"] or None,
        supply_number=supply_number,
    )
    return SubmissionCheck(form=form, supply_number_deddie=deddie, errors=errors, notes=notes)


def check_submitted_form(submitted: BillForm) -> SubmissionCheck:
    """Check the submitted form: every field is required."""
    return check_form_values(submitted.model_dump(), require_all=True)
