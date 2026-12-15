"""Tests for eval/run_eval.py and eval/make_part_a.py. No model calls: every provider is a fake,
and the clock and the pause are fakes too."""

import asyncio
import json
from datetime import date, datetime, timedelta, timezone

import pytest
from google.genai import errors as genai_errors

from app import llm, pricing, validate
from eval import make_part_a, run_eval
from eval.run_eval import Case, Target
from test_api import make_pdf
from test_validate import DEI, NRG, PROTERGIA

EXPECTED = run_eval.load_expected()
ANSWERS = {"logariasmos_1.pdf": DEI, "logariasmos_2.pdf": NRG, "logariasmos_3.pdf": PROTERGIA}
FAKE_PDF = make_pdf(1)  # blank: the models are fakes here
MONDAY_11 = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)  # 11:00 in Greece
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


class FakeProviders:
    """Answers each bill with its real fields, unless told to fail; keeps every call."""

    def __init__(self, monkeypatch, fail=None):
        self.calls: list[tuple[str, str, dict]] = []
        self.fail = fail or {}  # (provider, case number in order) -> exception
        monkeypatch.setattr(llm, "call_gemini", self._fake("gemini"))
        monkeypatch.setattr(llm, "call_openrouter", self._fake("openrouter"))
        monkeypatch.setattr(llm, "call_claude", self._fake("claude"))
        monkeypatch.setattr(llm, "call_openai", self._fake("openai"))
        self.current_bill = None

    def _fake(self, provider):
        async def call(files, model=None, max_attempts=None, **_):
            self.calls.append((provider, model, {"max_attempts": max_attempts}))
            error = self.fail.get((provider, len([c for c in self.calls if c[0] == provider])))
            if error:
                raise error
            return llm.ExtractionResult(
                fields=ANSWERS[self.current_bill], provider=provider, model=model, latency_seconds=3.2,
                input_tokens=2500, output_tokens=200, thinking_tokens=0,
            )
        return call


def run(targets, cases, results, providers, *, now=MONDAY_11, dry_run=False):
    """run_batch with a fixed clock, no pause and quiet output; tells the fakes which bill is asked."""
    sleeps, lines = [], []
    real_run_case = run_eval.run_case

    async def run_case(case, target, expected, now=None):
        providers.current_bill = case.bill
        return await real_run_case(case, target, expected, now=now)

    run_eval.run_case = run_case
    try:
        async def fake_sleep(seconds):
            sleeps.append(seconds)
        new = asyncio.run(run_eval.run_batch(
            targets, cases, EXPECTED, results, dry_run=dry_run,
            clock=lambda: now, sleep=fake_sleep, out=lines.append,
        ))
    finally:
        run_eval.run_case = real_run_case
    return new, sleeps, lines


GEMINI = Target("gemini", "gemini-3.8-flash", 16)
OPENROUTER = Target("openrouter", "meta/muse-ember-1.1:free", 19)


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


# --- Targets and the free tiers' day -----------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("gemini:gemini-3.8-flash", ("gemini", "gemini-3.8-flash", 16)),
    ("gemini:gemini-4-hydrogen:12", ("gemini", "gemini-4-hydrogen", 12)),
    ("openrouter:meta/muse-ember-1.1:free", ("openrouter", "meta/muse-ember-1.1:free", 19)),
    ("openrouter:meta/muse-ember-1.1:free:3", ("openrouter", "meta/muse-ember-1.1:free", 3)),
    ("claude:claude-haiku-5-5", ("claude", "claude-haiku-5-5", 40)),
    ("openai:gpt-6.2-sol:1", ("openai", "gpt-6.2-sol", 1)),
])
def test_target_parsing_keeps_colons_in_the_model_name(text, expected):
    t = run_eval.parse_target(text)
    assert (t.provider, t.model, t.budget) == expected


def test_unknown_provider_in_target_is_an_error():
    with pytest.raises(ValueError):
        run_eval.parse_target("mistral:some-model")


def test_quota_day_starts_at_10_in_greece():
    before = datetime(2026, 12, 16, 7, 59, tzinfo=timezone.utc)  # Wednesday 09:59 in Greece
    after = datetime(2026, 12, 16, 8, 0, tzinfo=timezone.utc)    # Wednesday 10:00 in Greece
    assert run_eval.quota_day(before) == date(2026, 12, 15)      # still Tuesday's calls
    assert run_eval.quota_day(after) == date(2026, 12, 16)


# --- The batch -----------------------------------------------------------------

def test_batch_scores_every_case_with_both_providers_one_try_each(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    results = tmp_path / "runs.jsonl"
    cases = run_eval.find_cases(cases_dir, EXPECTED)

    new, sleeps, _ = run([GEMINI, OPENROUTER], cases, results, providers)

    assert len(new) == 2 * len(cases)
    assert [c[0] for c in providers.calls[:4]] == ["gemini", "openrouter", "gemini", "openrouter"]  # same case, same time
    assert all(c[2] == {"max_attempts": 1} for c in providers.calls)  # no automatic retries
    assert sleeps == [run_eval.PAUSE_SECONDS] * (len(new) - 1)        # a pause after every call
    stored = run_eval.load_records(results)
    assert len(stored) == len(new)
    assert all(r["status"] == "ok" and r["all_correct"] for r in stored)
    assert stored[0]["quota_day"] == "2026-12-14"


def test_default_batch_is_four_priced_models_with_a_short_pause(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    cases = run_eval.find_cases(cases_dir, EXPECTED)
    targets = run_eval.default_targets()
    assert all(t.model in pricing.PRICES for t in targets)  # a cost for every answer

    new, sleeps, _ = run(targets, cases, tmp_path / "runs.jsonl", providers)

    assert len(new) == 4 * len(cases) and all(r["all_correct"] for r in new)
    assert [c[1] for c in providers.calls[:4]] == ["claude-sonnet-5-5", "gpt-6.2-sol", "claude-haiku-5-5", "gpt-6-luna"]
    assert sleeps == [run_eval.PAID_PAUSE_SECONDS] * (len(new) - 1)


def test_paid_cap_counts_all_models_of_the_provider_together(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    monkeypatch.setattr(run_eval, "HARD_CAP", {"claude": 3})
    targets = [Target("claude", "claude-sonnet-5-5", 40), Target("claude", "claude-haiku-5-5", 40)]
    run(targets, run_eval.find_cases(cases_dir, EXPECTED), tmp_path / "runs.jsonl", providers)
    assert len(providers.calls) == 3


def test_budget_stops_the_day_and_the_next_day_continues(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    results = tmp_path / "runs.jsonl"
    cases = run_eval.find_cases(cases_dir, EXPECTED)
    small = Target("gemini", "gemini-3.8-flash", 4)

    run([small], cases, results, providers)
    assert [r["case"] for r in run_eval.load_records(results)] == [c.case_id for c in cases[:4]]

    run([small], cases, results, providers)  # same day: nothing more
    assert len(run_eval.load_records(results)) == 4

    run([small], cases, results, providers, now=MONDAY_11 + timedelta(days=1))
    tuesday = [r["case"] for r in run_eval.load_records(results)[4:]]
    # The PDFs' daily timing first, then the cases not run yet.
    assert tuesday == ["logariasmos_1.pdf", "logariasmos_2.pdf", "logariasmos_3.pdf", cases[4].case_id]


def test_hard_cap_holds_whatever_the_budget_says(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    results = tmp_path / "runs.jsonl"
    monkeypatch.setattr(run_eval, "HARD_CAP", {"gemini": 2, "openrouter": 40})
    run([Target("gemini", "gemini-3.8-flash", 99)], run_eval.find_cases(cases_dir, EXPECTED), results, providers)
    assert len(run_eval.load_records(results)) == 2


def test_429_stops_that_model_for_the_day_and_the_case_waits(cases_dir, tmp_path, monkeypatch):
    quota = genai_errors.APIError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    providers = FakeProviders(monkeypatch, fail={("gemini", 2): quota})
    results = tmp_path / "runs.jsonl"
    cases = run_eval.find_cases(cases_dir, EXPECTED)

    _, _, lines = run([GEMINI, OPENROUTER], cases, results, providers)
    gemini = [r for r in run_eval.load_records(results) if r["provider"] == "gemini"]
    assert [r["status"] for r in gemini] == ["ok", "rate_limited"]
    assert any("429" in line for line in lines)
    openrouter = [r for r in run_eval.load_records(results) if r["provider"] == "openrouter"]
    assert len(openrouter) == len(cases)  # the other provider goes on

    # Tomorrow the case that got 429 runs again: it was never read.
    run([GEMINI], cases, results, providers, now=MONDAY_11 + timedelta(days=1))
    assert "logariasmos_2.pdf" in [r["case"] for r in run_eval.load_records(results)[-len(cases):]]


def test_failed_pdf_is_retried_the_same_day_for_part_a(cases_dir, tmp_path, monkeypatch):
    overload = genai_errors.APIError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
    providers = FakeProviders(monkeypatch, fail={("gemini", 1): overload})
    results = tmp_path / "runs.jsonl"
    cases = run_eval.find_cases(cases_dir, EXPECTED)

    run([GEMINI], cases, results, providers)
    runs = [r for r in run_eval.load_records(results) if r["case"] == "logariasmos_1.pdf"]
    assert [(r["status"], r["error"]) for r in runs] == [("transient", "503"), ("ok", None)]
    # The retry comes right after the other PDFs, before the photos.
    order = [r["case"] for r in run_eval.load_records(results)]
    assert order[:4] == ["logariasmos_1.pdf", "logariasmos_2.pdf", "logariasmos_3.pdf", "logariasmos_1.pdf"]


def overloaded():
    return genai_errors.APIError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})


def test_three_failures_in_a_row_stop_that_model_only(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch, fail={("gemini", n): overloaded() for n in range(1, 20)})
    results = tmp_path / "runs.jsonl"
    cases = run_eval.find_cases(cases_dir, EXPECTED)

    _, _, lines = run([GEMINI, OPENROUTER], cases, results, providers)
    stored = run_eval.load_records(results)
    assert len([r for r in stored if r["provider"] == "gemini"]) == run_eval.MAX_FAILURES_IN_A_ROW
    assert len([r for r in stored if r["provider"] == "openrouter"]) == len(cases)  # it goes on
    assert any("αποτυχίες στη σειρά" in line for line in lines)


def test_a_success_between_failures_resets_the_count(cases_dir, tmp_path, monkeypatch):
    failing = {("gemini", n): overloaded() for n in (1, 2, 4, 5)}  # the 3rd call answers
    providers = FakeProviders(monkeypatch, fail=failing)
    results = tmp_path / "runs.jsonl"
    cases = run_eval.find_cases(cases_dir, EXPECTED)

    run([GEMINI], cases, results, providers)
    assert len(run_eval.load_records(results)) > 5  # never 3 in a row, so it did not stop


def test_pdf_retries_are_shared_between_the_failed_bills(cases_dir):
    cases = run_eval.find_cases(cases_dir, EXPECTED)
    day = run_eval.quota_day(MONDAY_11)

    def failed(n):
        return {"case": f"logariasmos_{n}.pdf", "provider": "gemini", "model": GEMINI.model,
                "quota_day": day.isoformat(), "status": "transient"}

    records = [failed(1), failed(2), failed(3)]
    order = []
    for _ in range(run_eval.PDF_RETRIES_PER_DAY):
        case = run_eval.next_case(cases, records, GEMINI, day)
        order.append(case.case_id)
        records.append(failed(int(case.case_id[len("logariasmos_")])))
    assert order == ["logariasmos_1.pdf", "logariasmos_2.pdf"]  # not the same bill twice


@pytest.mark.parametrize("error", [
    llm.ProviderError("claude", 400, "Your credit balance is too low to access the Anthropic API."),
    llm.ProviderError("claude", 401, "invalid x-api-key"),
])
def test_no_credits_or_a_bad_key_stops_the_model_and_the_case_runs_later(cases_dir, tmp_path, monkeypatch, error):
    """Otherwise credits running out would count as wrong answers for every case left."""
    claude = Target("claude", "claude-sonnet-5-5", 40)
    results = tmp_path / "runs.jsonl"
    cases = run_eval.find_cases(cases_dir, EXPECTED)
    providers = FakeProviders(monkeypatch, fail={("claude", 3): error})

    _, _, lines = run([claude], cases, results, providers)
    assert len(providers.calls) == 3
    assert [r["status"] for r in run_eval.load_records(results)] == ["ok", "ok"]
    assert any("credits" in line for line in lines)

    run([claude], cases, results, FakeProviders(monkeypatch))  # the account is fixed
    assert [r["case"] for r in run_eval.load_records(results)] == [c.case_id for c in cases]


def test_unusable_answer_is_a_result_not_retried(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch, fail={("gemini", 4): llm.ExtractionError("cut at the limit")})
    results = tmp_path / "runs.jsonl"
    cases = run_eval.find_cases(cases_dir, EXPECTED)
    run([GEMINI], cases, results, providers)
    injection = [r for r in run_eval.load_records(results) if r["case"] == cases[3].case_id]
    assert [r["status"] for r in injection] == ["unusable_answer"]


def test_dry_run_calls_nothing_and_writes_nothing(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    results = tmp_path / "runs.jsonl"
    new, sleeps, lines = run([GEMINI], run_eval.find_cases(cases_dir, EXPECTED), results, providers, dry_run=True)
    assert providers.calls == [] and sleeps == [] and not results.exists()
    assert sum(line.startswith("would run") for line in lines) == len(new) == 6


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

def test_part_a_has_every_bill_with_fields_time_tokens_and_cost(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    results = tmp_path / "runs.jsonl"
    run([GEMINI, OPENROUTER], run_eval.find_cases(cases_dir, EXPECTED), results, providers)

    part_a = make_part_a.build_part_a(run_eval.load_records(results), EXPECTED, "gemini-3.8-flash", FX)
    assert [b["bill"] for b in part_a["bills"]] == ["logariasmos_1.pdf", "logariasmos_2.pdf", "logariasmos_3.pdf"]
    nrg = part_a["bills"][1]
    assert nrg["fields"]["address"] == "ΣΜΥΡΝΗΣ 22" and nrg["all_correct"]
    assert (nrg["latency_seconds"], nrg["input_tokens"], nrg["output_tokens"]) == (3.2, 2500, 200)
    cost = nrg["cost"]
    assert cost["formula"] == (
        "(2,500 × $0.75 + 200 × $3.75) / 1,000,000 = $0.002625; $0.002625 / 1.0820 USD per EUR = €0.002426"
    )
    assert cost["billed"] is False and "free tier" in cost["note"]
    assert cost["from_2027_01_01"]["cost_usd"] == pytest.approx(0.00525)
    assert part_a["monthly_estimate_eur"]["per_30_days_eur"] == pytest.approx(round(0.0026260 / 1.0820 * 1000 * 30, 2), abs=0.1)
    # The free OpenRouter model is shown next to it. meta/muse-ember is its predecessor, not
    # its paid version, so it stays at its own $0 instead of borrowing another model's price.
    muse = part_a["comparison"]["meta/muse-ember-1.1:free"][0]
    assert (muse["priced_as"], muse["cost_eur"]) == ("meta/muse-ember-1.1:free", 0)


def test_part_a_prices_paid_calls_at_the_list_price_and_says_they_were_paid(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    results = tmp_path / "runs.jsonl"
    run(run_eval.default_targets(), run_eval.find_cases(cases_dir, EXPECTED), results, providers)

    part_a = make_part_a.build_part_a(run_eval.load_records(results), EXPECTED, "claude-sonnet-5-5", FX)
    for bill in part_a["bills"]:
        assert bill["cost"]["billed"] is True
        assert "free" not in bill["cost"]["note"].lower()
        assert bill["cost"]["cost_usd"] == pytest.approx((2500 * 2 + 200 * 10) / 1_000_000)
        assert "from_2027_01_01" not in bill["cost"]
    assert "2027" not in part_a["monthly_estimate_eur"]["note"]
    assert set(part_a["comparison"]) == {"gpt-6.2-sol", "claude-haiku-5-5", "gpt-6-luna"}
    assert part_a["comparison"]["gpt-6-luna"][0]["cost_eur"] == pytest.approx(0.00035 / 1.0820, abs=1e-6)


def test_part_a_says_when_a_pdf_was_read_as_pictures():
    def record(model, settings):
        provider = "openrouter" if model.endswith(":free") else "gemini"
        return {"case": "logariasmos_1.pdf", "provider": provider, "model": model, "status": "ok", "error": None, "all_correct": True,
                "run_at": MONDAY_11.isoformat(), "quota_day": "2026-12-14", "form": {}, "fields": {},
                "warnings": [], "latency_seconds": 5.0, "input_tokens": 9000, "output_tokens": 400,
                "thinking_tokens": 0, "settings": settings}

    muse = "meta/muse-ember-1.1:free"
    records = [record(muse, {"pictures_sent": 2, "pdf_sent_as": "pictures at 200 dpi"}),
               record("gemini-3.8-flash", {})]  # Gemini gets the PDF as it is

    as_main = make_part_a.build_part_a(records, EXPECTED, muse, FX)["bills"][0]
    assert "2 page(s) were sent as pictures at 200 dpi" in as_main["input_note"]

    part_a = make_part_a.build_part_a(records, EXPECTED, "gemini-3.8-flash", FX)
    assert "input_note" not in part_a["bills"][0]
    assert part_a["comparison"][muse][0]["input_note"] == as_main["input_note"]


def test_free_model_with_a_paid_twin_is_priced_as_the_twin():
    assert make_part_a.priced_model("nvidia/nemotron-3.5-super-vl:free") == "nvidia/nemotron-3.5-super-vl"
    assert make_part_a.priced_model("meta/muse-ember-1.1:free") == "meta/muse-ember-1.1:free"


def test_part_a_says_which_bill_is_still_missing(tmp_path):
    part_a = make_part_a.build_part_a([], EXPECTED, "gemini-3.8-flash", FX)
    assert all("missing" in b for b in part_a["bills"])
    assert "monthly_estimate_eur" not in part_a


def test_part_a_uses_the_first_answer_and_sums_up_all_runs(cases_dir, tmp_path, monkeypatch):
    providers = FakeProviders(monkeypatch)
    results = tmp_path / "runs.jsonl"
    cases = run_eval.select_cases(run_eval.find_cases(cases_dir, EXPECTED), ["logariasmos_?.pdf"])
    for day in range(3):  # Monday, Tuesday, Wednesday
        run([GEMINI], cases, results, providers, now=MONDAY_11 + timedelta(days=day))
    part_a = make_part_a.build_part_a(run_eval.load_records(results), EXPECTED, "gemini-3.8-flash", FX)
    runs = part_a["bills"][0]["all_runs"]
    assert runs["calls"] == 3 and runs["days"] == ["2026-12-14", "2026-12-15", "2026-12-16"]
    assert part_a["bills"][0]["measured_at"].startswith("2026-12-14")
    assert json.dumps(part_a, ensure_ascii=False)  # it can be written as JSON
