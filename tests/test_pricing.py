"""Prices, the euro rate and the cost formula. No network: the ECB answer is a sample."""
from datetime import date

import pytest

from app import pricing

ECB_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<gesmes:Envelope xmlns:gesmes="http://www.gesmes.org/xml/2002-08-01" xmlns="http://www.ecb.int/vocabulary/2002-08-01/eurofxref">
  <gesmes:subject>Reference rates</gesmes:subject>
  <Cube><Cube time='2026-12-11'>
    <Cube currency='JPY' rate='168.40'/>
    <Cube currency='USD' rate='1.0820'/>
  </Cube></Cube>
</gesmes:Envelope>"""

FX = pricing.FxRate(1.0820, date(2026, 12, 11), "test", is_fallback=False)
DEC_2026 = date(2026, 12, 13)
JAN_2027 = date(2027, 1, 1)


# --- Prices ---------------------------------------------------------------------

def test_gemini_flash_price_doubles_on_1_january_2027():
    assert pricing.price_for("gemini-3.8-flash", date(2026, 12, 31)) == pricing.Price(0.75, 3.75)
    january = pricing.price_for("gemini-3.8-flash", JAN_2027)
    assert (january.input_per_mtok, january.output_per_mtok) == (1.50, 7.50)


def test_claude_and_openai_list_prices():
    for model, expected in {
        "claude-opus-5-5": (4.00, 20.00),
        "claude-sonnet-5-5": (2.00, 10.00),
        "claude-haiku-5-5": (0.10, 0.50),
        "gpt-6.2-sol": (2.00, 10.00),
        "gpt-6-luna": (0.10, 0.50),
    }.items():
        price = pricing.price_for(model, DEC_2026)
        assert (price.input_per_mtok, price.output_per_mtok) == expected


def test_haiku_long_prompt_price_starts_above_100000_tokens():
    assert pricing.price_for("claude-haiku-5-5", DEC_2026, prompt_tokens=100_000).input_per_mtok == 0.10
    long = pricing.price_for("claude-haiku-5-5", DEC_2026, prompt_tokens=100_001)
    assert (long.input_per_mtok, long.output_per_mtok) == (0.50, 2.50)


def test_unknown_model_is_an_error_not_a_free_call():
    with pytest.raises(pricing.UnknownModelError):
        pricing.price_for("gemini-9-imaginary", DEC_2026)


def test_every_model_has_a_source_and_a_date():
    for model, entry in pricing.PRICES.items():
        assert entry.source.startswith("https://"), model
        assert entry.checked_on.year == 2026, model
        assert any(p.valid_from is None and p.from_prompt_tokens == 0 for p in entry.prices), model


# --- Cost -----------------------------------------------------------------------

def test_cost_of_a_real_reading_with_the_calculation_shown():
    # nrg bill, gemini-3.8-flash: 2,021 tokens in, 200 out (thinking included).
    cost = pricing.cost_of("gemini-3.8-flash", 2021, 200, DEC_2026, FX)
    assert cost.usd == pytest.approx((2021 * 0.75 + 200 * 3.75) / 1_000_000)  # $0.00226575
    assert cost.eur == pytest.approx(cost.usd / 1.0820)
    assert cost.formula() == (
        "(2,021 × $0.75 + 200 × $3.75) / 1,000,000 = $0.002266; "
        "$0.002266 / 1.0820 USD per EUR = €0.002094"
    )


def test_same_reading_costs_double_in_2027():
    now = pricing.cost_of("gemini-3.8-flash", 2500, 200, DEC_2026, FX)
    later = pricing.cost_of("gemini-3.8-flash", 2500, 200, JAN_2027, FX)
    assert later.usd == pytest.approx(2 * now.usd)


def test_cost_record_keeps_prices_rate_and_sources():
    record = pricing.cost_of("claude-sonnet-5-5", 3000, 250, DEC_2026, FX).to_dict()
    assert record["usd_per_million_input"] == 2.00
    assert record["usd_per_million_output"] == 10.00
    assert record["usd_per_eur"] == 1.0820
    assert record["fx_is_fallback"] is False
    assert record["price_source"] == pricing.CLAUDE_SOURCE
    assert record["cost_usd"] == pytest.approx(0.0085)
    assert "formula" in record


def test_negative_tokens_are_refused():
    with pytest.raises(ValueError):
        pricing.cost_of("gemini-3.8-flash", -1, 10, DEC_2026, FX)


def test_monthly_estimate_for_1000_bills_a_day():
    assert pricing.monthly(0.0026) == pytest.approx(78.0)
    assert pricing.monthly(0.0026, bills_per_day=500, days=31) == pytest.approx(40.3)


# --- Euro rate ------------------------------------------------------------------

def test_ecb_file_gives_usd_rate_and_its_date():
    rate = pricing.parse_ecb_daily(ECB_SAMPLE)
    assert rate.usd_per_eur == 1.0820
    assert rate.rate_date == date(2026, 12, 11)
    assert rate.is_fallback is False


@pytest.mark.parametrize("broken", [
    "",
    "<html>Service unavailable</html>",
    ECB_SAMPLE.replace("currency='USD' rate='1.0820'", "currency='USD' rate='108.20'"),
])
def test_ecb_file_without_a_plausible_usd_rate_is_rejected(broken):
    with pytest.raises(ValueError):
        pricing.parse_ecb_daily(broken)


def test_ecb_unreachable_uses_the_fixed_rate_and_says_so():
    def no_network(timeout):
        raise OSError("network down")

    rate = pricing.fetch_ecb_rate(download=no_network)
    assert rate.is_fallback is True
    assert rate.usd_per_eur == pricing.FALLBACK_USD_PER_EUR
    assert "ECB not reached" in rate.source
    cost = pricing.cost_of("gemini-3.8-flash", 1000, 100, DEC_2026, rate)
    assert cost.to_dict()["fx_is_fallback"] is True


def test_ecb_reachable_uses_its_rate():
    rate = pricing.fetch_ecb_rate(download=lambda timeout: ECB_SAMPLE)
    assert rate.is_fallback is False
    assert rate.source == pricing.ECB_DAILY_URL
