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
TODAY = date(2026, 12, 16)


# --- Prices ---------------------------------------------------------------------

def test_list_prices():
    assert pricing.PRICES == {
        "claude-sonnet-5-5": pricing.Price(2.00, 10.00),
        "claude-haiku-5-5": pricing.Price(0.10, 0.50),
    }


def test_unknown_model_is_an_error_not_a_free_call():
    with pytest.raises(pricing.UnknownModelError):
        pricing.price_for("claude-imaginary")


# --- Cost -----------------------------------------------------------------------

def test_cost_of_a_real_reading_with_the_calculation_shown():
    # The nrg bill read by Sonnet on 16/12: 6,587 tokens in, 322 out (thinking included).
    cost = pricing.cost_of("claude-sonnet-5-5", 6587, 322, TODAY, FX)
    assert cost.usd == pytest.approx((6587 * 2 + 322 * 10) / 1_000_000)  # $0.016394
    assert cost.eur == pytest.approx(cost.usd / 1.0820)
    assert cost.formula() == (
        "(6,587 × $2 + 322 × $10) / 1,000,000 = $0.016394; "
        "$0.016394 / 1.0820 USD per EUR = €0.015152"
    )


def test_cost_record_keeps_prices_rate_and_sources():
    record = pricing.cost_of("claude-sonnet-5-5", 3000, 250, TODAY, FX).to_dict()
    assert (record["usd_per_million_input"], record["usd_per_million_output"]) == (2.00, 10.00)
    assert (record["usd_per_eur"], record["fx_is_fallback"]) == (1.0820, False)
    assert (record["price_source"], record["price_checked_on"]) == (pricing.PRICE_SOURCE, "2026-12-15")
    assert record["cost_usd"] == pytest.approx(0.0085)
    assert "formula" in record


def test_negative_tokens_are_refused():
    with pytest.raises(ValueError):
        pricing.cost_of("claude-haiku-5-5", -1, 10, TODAY, FX)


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
    cost = pricing.cost_of("claude-haiku-5-5", 1000, 100, TODAY, rate)
    assert cost.to_dict()["fx_is_fallback"] is True


def test_ecb_reachable_uses_its_rate():
    rate = pricing.fetch_ecb_rate(download=lambda timeout: ECB_SAMPLE)
    assert rate.is_fallback is False
    assert rate.source == pricing.ECB_DAILY_URL
