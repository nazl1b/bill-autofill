"""Tests for eval/run_eval.py and eval/make_part_a.py. No model calls: Claude is a fake."""

import asyncio
import json
from datetime import date

import pytest

from app import llm, pricing, validate
from eval import make_part_a, run_eval
from test_api import make_pdf
from test_validate import DEI, NRG, PROTERGIA

EXPECTED = run_eval.load_expected()
ANSWERS = {"logariasmos_1.pdf": DEI, "logariasmos_2.pdf": NRG, "logariasmos_3.pdf": PROTERGIA}
FAKE_PDF = make_pdf(1)  # blank: the models are fakes here
SONNET, HAIKU = "claude-sonnet-5-5", "claude-haiku-5-5"
FX = pricing.FxRate(1.0820, date(2026, 12, 11), "test", is_fallback=False)


@pytest.fixture
def cases_dir(tmp_path):
    """The 3 PDFs, a photo, a two-page case and an injection case, as files on disk."""
    folder = tmp_path / "cases"
    folder.mkdir()
    for n in (1, 2, 3):
        (folder / f"logariasmos_{n}.pdf").write_bytes(FAKE_PDF)
    (folder / "logariasmos_2__synth_blur.pdf").write_bytes(FAKE_PDF)
    (folder / "logariasmos_2__injection_hidden.pdf").write_bytes(FAKE_PDF)
    two = folder / "logariasmos_1__synth_two_pages"
    two.mkdir()
    (two / "p2.pdf").write_bytes(FAKE_PDF)
    (two / "p1.pdf").write_bytes(FAKE_PDF)
    (folder / "notes.txt").write_text("ignored")
    return folder


@pytest.fixture
def cases(cases_dir):
    return run_eval.find_cases(cases_dir, EXPECTED)


@pytest.fixture
def run(monkeypatch, tmp_path):
    """run(models, cases, fail=...) measures with a fake Claude that gives each bill's real answer.

    fail: {(model, its nth call): exception}. Returns (calls, stored records, printed lines).
    """
    results = tmp_path / "runs.jsonl"

    def start(models, cases, fail=None, **options):
        calls, lines, bill = [], [], {}
        real_load_files = run_eval.load_files

        def load_files(case):
            bill["now"] = case.bill
            return real_load_files(case)

        async def call_claude(files, model=None, max_retries=None, **_):
            calls.append((model, max_retries))
            error = (fail or {}).get((model, sum(m == model for m, _ in calls)))
            if error:
                raise error
            return llm.ExtractionResult(fields=ANSWERS[bill["now"]], model=model, latency_seconds=3.2,
                                        input_tokens=2500, output_tokens=200)

        with monkeypatch.context() as patch:
            patch.setattr(run_eval, "load_files", load_files)
            patch.setattr(llm, "call_claude", call_claude)
            asyncio.run(run_eval.run_batch(models, cases, EXPECTED, results, out=lines.append, **options))
        return calls, run_eval.load_records(results), lines
    return start


# --- Cases ---------------------------------------------------------------------

def test_cases_are_found_by_name_and_ordered_by_priority(cases_dir):
    cases = run_eval.find_cases(cases_dir, EXPECTED)
    assert [c.case_id for c in cases] == [
        "logariasmos_1.pdf", "logariasmos_2.pdf", "logariasmos_3.pdf",  # PDFs first
        "logariasmos_2__injection_hidden.pdf",                           # then injection
        "logariasmos_1__synth_two_pages",                                # then the main photo conditions
        "logariasmos_2__synth_blur.pdf",                                 # then the rest
    ]
    two_pages = next(c for c in cases if c.condition == "synth_two_pages")
    assert [p.name for p in two_pages.paths] == ["p1.pdf", "p2.pdf"]
    assert two_pages.bill == "logariasmos_1.pdf"


def test_case_of_an_unknown_bill_is_an_error(cases_dir):
    (cases_dir / "logariasmos_9__phone_clean.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="logariasmos_9.pdf"):
        run_eval.find_cases(cases_dir, EXPECTED)


def test_picture_without_a_condition_is_an_error(cases_dir):
    (cases_dir / "logariasmos_1.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="needs a condition"):
        run_eval.find_cases(cases_dir, EXPECTED)


def test_cases_can_be_narrowed_by_name(cases_dir):
    cases = run_eval.select_cases(run_eval.find_cases(cases_dir, EXPECTED), ["*.pdf"])
    assert "logariasmos_1__synth_two_pages" not in [c.case_id for c in cases]


# --- The run -------------------------------------------------------------------

def test_every_case_runs_once_per_model_without_retries(run, cases):
    calls, stored, _ = run([SONNET, HAIKU], cases)
    assert len(stored) == 2 * len(cases)
    assert [m for m, _ in calls[:4]] == [SONNET, HAIKU, SONNET, HAIKU]  # same case, same time
    assert {retries for _, retries in calls} == {0}
    assert all(r["status"] == "ok" and r["all_correct"] for r in stored)


def test_a_second_run_continues_and_again_repeats(run, cases):
    run([SONNET], cases[:2])
    calls, stored, _ = run([SONNET], cases)
    assert len(calls) == len(cases) - 2
    assert [r["case"] for r in stored] == [c.case_id for c in cases]
    calls, stored, _ = run([SONNET], cases[:1], again=True)
    assert len(calls) == 1 and len(stored) == len(cases) + 1


def test_a_temporary_failure_is_stored_and_runs_again_next_time(run, cases):
    _, stored, _ = run([SONNET], cases, fail={(SONNET, 1): llm.ProviderError(529, "overloaded")})
    assert (stored[0]["status"], stored[0]["error"]) == ("transient", "529")
    calls, stored, _ = run([SONNET], cases)
    assert len(calls) == 1
    assert (stored[-1]["case"], stored[-1]["status"]) == (cases[0].case_id, "ok")


def test_three_failures_in_a_row_stop_that_model_only(run, cases):
    fail = {(SONNET, n): TimeoutError() for n in range(1, 20)}
    calls, _, lines = run([SONNET, HAIKU], cases, fail=fail)
    models = [m for m, _ in calls]
    assert models.count(SONNET) == run_eval.MAX_FAILURES_IN_A_ROW
    assert models.count(HAIKU) == len(cases)
    assert any("αποτυχίες στη σειρά" in line for line in lines)


def test_an_answer_between_failures_resets_the_count(run, cases):
    fail = {(SONNET, n): TimeoutError() for n in (1, 2, 4, 5)}  # the 3rd call answers
    calls, _, _ = run([SONNET], cases, fail=fail)
    assert len(calls) == len(cases)


@pytest.mark.parametrize("error", [
    llm.ProviderError(400, "Your credit balance is too low to access the Anthropic API."),
    llm.ProviderError(401, "invalid x-api-key"),
])
def test_no_credits_or_a_bad_key_stops_the_model_and_the_case_runs_later(run, cases, error):
    """Otherwise credits running out would count as wrong answers for every case left."""
    calls, stored, lines = run([SONNET], cases, fail={(SONNET, 3): error})
    assert len(calls) == 3
    assert [r["status"] for r in stored] == ["ok", "ok"]
    assert any("credits" in line for line in lines)
    _, stored, _ = run([SONNET], cases)  # the account is fixed
    assert [r["case"] for r in stored] == [c.case_id for c in cases]


def test_unusable_answer_is_a_result_and_does_not_run_again(run, cases):
    _, stored, _ = run([SONNET], cases, fail={(SONNET, 4): llm.ExtractionError("cut at the limit")})
    assert stored[3]["status"] == "unusable_answer"
    calls, _, _ = run([SONNET], cases)
    assert calls == []


def test_dry_run_calls_nothing_and_writes_nothing(run, cases):
    calls, stored, lines = run([SONNET], cases, dry_run=True)
    assert calls == [] and stored == []
    assert sum(line.startswith("would run") for line in lines) == len(cases)


def test_every_measured_model_has_a_price():
    assert all(model in pricing.PRICES for model in run_eval.DEFAULT_MODELS)


# --- Score ---------------------------------------------------------------------

def test_wrong_value_without_a_warning_is_dangerous():
    form = validate.FormDraft(full_name="ΚΑΡΑΓΙΑΝΝΗ ΜΑΡΙΑ", address="ΣΜΥΡΝΗΣ 14", postal_code="13561",
                              city="ΑΓ.ΑΝΑΡΓΥΡΟΙ", supply_number=None)
    warn = [validate.FieldWarning(field="supply_number", message="κενό")]
    result = run_eval.score(form, warn, EXPECTED["logariasmos_2.pdf"]["form"])
    assert result["fields"]["address"] == "wrong"         # the mailing address: the trap
    assert result["fields"]["supply_number"] == "empty"
    assert result["dangerous"] == ["address"]
    assert result["flagged"] == ["supply_number"]
    assert result["all_correct"] is False


def test_comparison_ignores_case_accents_and_spaces():
    form = validate.FormDraft(full_name="Καραγιάννη  Μαρία", address="Σμύρνης 22", postal_code="135 61",
                              city="Αγ. Ανάργυροι", supply_number="1 07214837-09")
    assert run_eval.score(form, [], EXPECTED["logariasmos_2.pdf"]["form"])["all_correct"]


# --- Part A --------------------------------------------------------------------

def test_part_a_has_every_bill_with_fields_time_tokens_and_cost(run, cases):
    _, stored, _ = run([SONNET, HAIKU], cases)
    part_a = make_part_a.build_part_a(stored, EXPECTED, SONNET, FX)
    assert [b["bill"] for b in part_a["bills"]] == ["logariasmos_1.pdf", "logariasmos_2.pdf", "logariasmos_3.pdf"]
    nrg = part_a["bills"][1]
    assert nrg["fields"]["address"] == "ΣΜΥΡΝΗΣ 22" and nrg["all_correct"]
    assert (nrg["latency_seconds"], nrg["input_tokens"], nrg["output_tokens"]) == (3.2, 2500, 200)
    assert nrg["cost"]["formula"] == (
        "(2,500 × $2 + 200 × $10) / 1,000,000 = $0.007000; $0.007000 / 1.0820 USD per EUR = €0.006470"
    )
    assert part_a["monthly_estimate_eur"]["per_30_days_eur"] == pytest.approx(0.007 / 1.0820 * 30_000, abs=0.02)
    assert set(part_a["comparison"]) == {HAIKU}
    assert part_a["comparison"][HAIKU][0]["cost_eur"] == pytest.approx(0.00035 / 1.0820, abs=1e-6)
    assert json.dumps(part_a, ensure_ascii=False)  # it can be written as JSON


def test_part_a_says_which_bill_is_still_missing():
    part_a = make_part_a.build_part_a([], EXPECTED, SONNET, FX)
    assert all("missing" in b for b in part_a["bills"])
    assert "monthly_estimate_eur" not in part_a


def test_part_a_uses_the_first_answer_and_sums_up_all_runs(run, cases):
    run([SONNET], cases[:3], fail={(SONNET, 1): TimeoutError()})
    _, stored, _ = run([SONNET], cases[:3], again=True)
    first = make_part_a.build_part_a(stored, EXPECTED, SONNET, FX)["bills"][0]
    assert first["all_correct"]
    assert (first["all_runs"]["calls"], first["all_runs"]["answers"]) == (2, 1)
    assert first["all_runs"]["failures"] == {"timeout": 1}
