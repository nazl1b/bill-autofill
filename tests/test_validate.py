"""Tests for app/validate.py. No API calls.

The three BillExtraction fixtures are the real answers Gemini gave for the
three (fictitious) sample bills on 12/12/2026.
"""

import json
from pathlib import Path

import pytest

from app.schema import BillExtraction, BillForm
from app.validate import (
    build_form,
    check_address_split,
    check_submitted_form,
    comparable,
    fix_greek_lookalikes,
    normalize_postal_code,
    normalize_supply_number,
)

EXPECTED = json.loads(
    (Path(__file__).parent.parent / "eval" / "expected.json").read_text(encoding="utf-8")
)

DEI = BillExtraction(
    is_electricity_bill=True, provider="ΔΕΗ", full_name="ΠΑΠΑΔΑΚΗΣ ΝΙΚΟΛΑΟΣ",
    mailing_address="ΛΕΥΚΑΔΟΣ 27", mailing_postal_code="113 62", mailing_city="ΑΘΗΝΑ",
    supply_address_label="Διεύθυνση ακινήτου", supply_address_line="ΛΕΥΚΑΔΟΣ 27 113 62 ΑΘΗΝΑ",
    supply_address="ΛΕΥΚΑΔΟΣ 27", supply_postal_code="113 62", supply_city="ΑΘΗΝΑ",
    supply_number_label="Αριθμός παροχής", supply_number="1 00527419-03 6",
)
NRG = BillExtraction(
    is_electricity_bill=True, provider="nrg", full_name="ΚΑΡΑΓΙΑΝΝΗ ΜΑΡΙΑ",
    mailing_address="ΣΜΥΡΝΗΣ 14", mailing_postal_code="13561", mailing_city="ΑΓ.ΑΝΑΡΓΥΡΟΙ",
    supply_address_label="Δ/νση Μετρητή:", supply_address_line="ΣΜΥΡΝΗΣ 22\n13561 ΑΓ.ΑΝΑΡΓΥΡΟΙ",
    supply_address="ΣΜΥΡΝΗΣ 22", supply_postal_code="13561", supply_city="ΑΓ.ΑΝΑΡΓΥΡΟΙ",
    supply_number_label="Αρ. Παροχής:", supply_number="1-07214837-09",
)
PROTERGIA = BillExtraction(
    is_electricity_bill=True, provider="protergia",
    full_name="ΓΕΩΡΓΙΑΔΗΣ ΑΝΔΡΕΑΣ-ΚΩΝΣΤΑΝΤΙΝΟΣ",
    mailing_address="ΜΑΚΕΔΟΝΙΑΣ 41", mailing_postal_code="55134", mailing_city="ΚΑΛΑΜΑΡΙΑ",
    supply_address_label="Διεύθυνση Παροχής",
    supply_address_line="ΜΑΚΕΔΟΝΙΑΣ 41 55134 ΘΕΣΣΑΛΟΝΙΚΗΣ",
    supply_address="ΜΑΚΕΔΟΝΙΑΣ 41", supply_postal_code="55134", supply_city="ΘΕΣΣΑΛΟΝΙΚΗΣ",
    supply_number_label="Αριθμός Παροχής", supply_number="221849307-02 5",
)


def warned_fields(suggestion):
    return [w.field for w in suggestion.warnings]


# --- Postal code ------------------------------------------------------------


def test_postal_code_space_is_removed():
    assert normalize_postal_code("113 62") == ("11362", None)


@pytest.mark.parametrize("raw", ["1136", "99999", "1Α362", "113 621"])
def test_postal_code_invalid_is_kept_with_warning(raw):
    value, warning = normalize_postal_code(raw)
    assert value == raw
    assert warning


def test_postal_code_missing_gives_no_value_and_no_warning():
    assert normalize_postal_code(None) == (None, None)


# --- Supply number ----------------------------------------------------------


@pytest.mark.parametrize(
    "printed, expected",
    [
        ("1 00527419-03 6", "1 00527419-03 6"),  # ΔΕΗ: 12 digits, all groups
        ("1-07214837-09", "1 07214837-09"),  # nrg: 11 digits, dashes
        ("221849307-02 5", "2 21849307-02 5"),  # Protergia: region and meter joined
        ("100527419036", "1 00527419-03 6"),  # no separators at all
    ],
)
def test_supply_number_is_formatted(printed, expected):
    assert normalize_supply_number(printed) == (expected, None)


@pytest.mark.parametrize(
    "printed",
    [
        "1 0052741-03 6",  # a meter digit lost: separators no longer fall between groups
        "1234567890",  # 10 digits
        "1-07214837-Ο9",  # a letter (Greek omicron) read instead of a zero
        "10 0527419-03 6",  # separator inside the meter group
    ],
)
def test_supply_number_with_wrong_structure_is_kept_with_warning(printed):
    value, warning = normalize_supply_number(printed)
    assert value == printed
    assert warning


# --- Greek lookalikes and comparisons --------------------------------------


def test_latin_lookalikes_inside_greek_words_become_greek():
    # "ΣMYΡNΗΣ" here has Latin M, Y, N.
    assert fix_greek_lookalikes("ΣMYΡNΗΣ 22") == "ΣΜΥΡΝΗΣ 22"


@pytest.mark.parametrize("text", ["nrg", "ΑΓ.ΑΝΑΡΓΥΡΟΙ", "ΓΕΩΡΓΙΑΔΗΣ ΑΝΔΡΕΑΣ-ΚΩΝΣΤΑΝΤΙΝΟΣ"])
def test_words_in_one_script_are_unchanged(text):
    assert fix_greek_lookalikes(text) == text


def test_comparable_ignores_case_accents_and_punctuation():
    assert comparable("Δ/νση Μετρητή:") == comparable("Δ/ΝΣΗ ΜΕΤΡΗΤΗ")
    assert comparable("ΑΓ. ΑΝΑΡΓΥΡΟΙ") == comparable("ΑΓ.ΑΝΑΡΓΥΡΟΙ")


# --- Address split ----------------------------------------------------------


def test_split_with_line_break_matches():
    assert check_address_split("ΣΜΥΡΝΗΣ 22\n13561 ΑΓ.ΑΝΑΡΓΥΡΟΙ", "ΣΜΥΡΝΗΣ 22", "13561", "ΑΓ.ΑΝΑΡΓΥΡΟΙ") is None


def test_split_that_changes_the_street_is_flagged():
    assert check_address_split("ΣΜΥΡΝΗΣ 22 13561 ΑΓ.ΑΝΑΡΓΥΡΟΙ", "ΣΜΥΡΝΗΣ 14", "13561", "ΑΓ.ΑΝΑΡΓΥΡΟΙ")


def test_split_that_drops_a_part_is_flagged():
    assert check_address_split("ΜΑΚΕΔΟΝΙΑΣ 41 55134 ΘΕΣΣΑΛΟΝΙΚΗΣ", "ΜΑΚΕΔΟΝΙΑΣ 41", "55134", None)


# --- build_form on the real answers ----------------------------------------


@pytest.mark.parametrize(
    "extraction, case",
    [(DEI, "logariasmos_1.pdf"), (NRG, "logariasmos_2.pdf"), (PROTERGIA, "logariasmos_3.pdf")],
)
def test_form_matches_expected_json(extraction, case):
    assert build_form(extraction).form.model_dump() == EXPECTED["cases"][case]["form"]


def test_dei_has_no_warnings():
    assert build_form(DEI).warnings == []


def test_nrg_warns_only_that_supply_and_mailing_differ():
    suggestion = build_form(NRG)
    assert warned_fields(suggestion) == ["address"]
    assert "ΣΜΥΡΝΗΣ 14" in suggestion.warnings[0].message


def test_protergia_city_differs_from_mailing_but_gives_no_warning():
    suggestion = build_form(PROTERGIA)
    assert suggestion.form.city == "ΘΕΣΣΑΛΟΝΙΚΗΣ"
    assert suggestion.warnings == []


# --- Supply number for ΔΕΔΔΗΕ (first 11 digits, API only) -------------------


@pytest.mark.parametrize(
    "extraction, expected",
    [(DEI, "10052741903"), (NRG, "10721483709"), (PROTERGIA, "22184930702")],
)
def test_deddie_number_is_the_first_11_digits(extraction, expected):
    assert build_form(extraction).supply_number_deddie == expected


def test_doubtful_supply_number_gets_no_deddie_number():
    doubtful = DEI.model_copy(update={"supply_number": "1 0052741-03 6"})
    suggestion = build_form(doubtful)
    assert suggestion.supply_number_deddie is None
    assert "supply_number" in warned_fields(suggestion)


# --- The submitted form -----------------------------------------------------


def submitted(**changes):
    values = {
        "full_name": "ΚΑΡΑΓΙΑΝΝΗ ΜΑΡΙΑ", "address": "ΣΜΥΡΝΗΣ 22", "postal_code": "135 61",
        "city": "ΑΓ.ΑΝΑΡΓΥΡΟΙ", "supply_number": "1-07214837-09",
    }
    return BillForm(**(values | changes))


def test_submitted_form_is_normalized():
    check = check_submitted_form(submitted())
    assert check.errors == [] and check.notes == []
    assert check.form.postal_code == "13561"
    assert check.form.supply_number == "1 07214837-09"
    assert check.supply_number_deddie == "10721483709"


def test_submitted_invalid_postal_code_blocks():
    assert [e.field for e in check_submitted_form(submitted(postal_code="1356")).errors] == ["postal_code"]


def test_submitted_blank_field_blocks():
    assert [e.field for e in check_submitted_form(submitted(city="   ")).errors] == ["city"]


def test_submitted_unusual_supply_number_is_accepted_as_unverified():
    check = check_submitted_form(submitted(supply_number="1234567890"))
    assert check.errors == []
    assert [n.field for n in check.notes] == ["supply_number"]
    assert check.supply_number_deddie is None


# --- Edge cases -------------------------------------------------------------


def test_missing_supply_address_leaves_fields_empty_with_one_warning():
    no_supply = DEI.model_copy(
        update={
            "supply_address_label": None, "supply_address_line": None, "supply_address": None,
            "supply_postal_code": None, "supply_city": None,
        }
    )
    suggestion = build_form(no_supply)
    assert suggestion.form.address is None
    assert suggestion.form.postal_code is None
    assert suggestion.form.city is None
    assert warned_fields(suggestion) == ["address"]


def test_not_an_electricity_bill_is_flagged():
    suggestion = build_form(DEI.model_copy(update={"is_electricity_bill": False}))
    assert "document" in warned_fields(suggestion)


def test_missing_name_is_flagged():
    suggestion = build_form(DEI.model_copy(update={"full_name": None}))
    assert warned_fields(suggestion) == ["full_name"]
