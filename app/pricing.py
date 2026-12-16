"""What one reading costs, in dollars and in euros, with the calculation shown.

    cost_usd = (input_tokens × input_price + output_tokens × output_price) / 1,000,000
    cost_eur = cost_usd / usd_per_eur

Prices are USD per million tokens from Anthropic's public price list. Output tokens
include thinking tokens, which are billed as output.

The euro rate is the European Central Bank's reference rate (1 EUR = X USD).
If the ECB cannot be reached, a fixed rate is used and the result says so
(fx_is_fallback), so a fallback is never silent.

No prices are guessed: a model that is not listed here raises UnknownModelError.
"""
from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from datetime import date

PRICE_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
PRICE_CHECKED_ON = date(2026, 12, 15)

ECB_DAILY_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"
# Used only when the ECB cannot be reached; the ECB rate of the day it was read.
FALLBACK_USD_PER_EUR = 1.0704
FALLBACK_FX_DATE = date(2026, 12, 16)
# Anything outside this range is treated as a broken answer, not as a rate.
_SANE_USD_PER_EUR = (0.5, 2.0)


class UnknownModelError(KeyError):
    """The model has no price here. Add it with its source instead of guessing."""


@dataclass(frozen=True)
class Price:
    input_per_mtok: float   # USD per 1M input tokens
    output_per_mtok: float  # USD per 1M output tokens, thinking included


PRICES: dict[str, Price] = {
    "claude-sonnet-5-5": Price(2.00, 10.00),
    # For prompts up to 100,000 tokens (above that: 0.50 / 2.50). A bill is about 8,000.
    "claude-haiku-5-5": Price(0.10, 0.50),
}


def price_for(model: str) -> Price:
    try:
        return PRICES[model]
    except KeyError:
        raise UnknownModelError(f"No price for model {model!r}. Add it to pricing.PRICES with its source.") from None


# --- Euro rate ------------------------------------------------------------------

@dataclass(frozen=True)
class FxRate:
    usd_per_eur: float  # ECB convention: 1 EUR = usd_per_eur USD
    rate_date: date
    source: str
    is_fallback: bool


def parse_ecb_daily(xml_text: str) -> FxRate:
    """The USD rate and its date from the ECB daily reference-rate file.

    Read with two patterns, not an XML parser: we need two attributes, and a
    pattern cannot be made to expand entities or fetch anything.
    """
    rate = re.search(r"""currency=['"]USD['"]\s+rate=['"]([0-9]+(?:\.[0-9]+)?)['"]""", xml_text)
    day = re.search(r"""time=['"](\d{4}-\d{2}-\d{2})['"]""", xml_text)
    if not rate or not day:
        raise ValueError("The ECB file has no USD rate or no date.")
    usd_per_eur = float(rate.group(1))
    if not _SANE_USD_PER_EUR[0] <= usd_per_eur <= _SANE_USD_PER_EUR[1]:
        raise ValueError(f"Implausible USD rate from the ECB: {usd_per_eur}")
    return FxRate(usd_per_eur, date.fromisoformat(day.group(1)), ECB_DAILY_URL, is_fallback=False)


def _download_ecb_daily(timeout: float) -> str:
    request = urllib.request.Request(ECB_DAILY_URL, headers={"User-Agent": "bill-autofill"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # fixed https URL
        return response.read(100_000).decode("utf-8", errors="replace")


def fallback_rate() -> FxRate:
    return FxRate(
        FALLBACK_USD_PER_EUR, FALLBACK_FX_DATE,
        f"{ECB_DAILY_URL} (fixed value from {FALLBACK_FX_DATE.isoformat()}, ECB not reached)",
        is_fallback=True,
    )


def fetch_ecb_rate(timeout: float = 10.0, download=_download_ecb_daily) -> FxRate:
    """Today's ECB rate, or the fixed fallback (marked as such) if it cannot be read."""
    try:
        return parse_ecb_daily(download(timeout))
    except Exception:  # network, HTTP or format problem: the cost is still computed, and flagged
        return fallback_rate()


# --- Cost -----------------------------------------------------------------------

@dataclass(frozen=True)
class Cost:
    model: str
    on: date
    input_tokens: int
    output_tokens: int
    input_per_mtok: float
    output_per_mtok: float
    usd: float
    eur: float
    fx: FxRate

    def formula(self) -> str:
        """The calculation written out, as it goes in the results file."""
        return (
            f"({self.input_tokens:,} × ${self.input_per_mtok:g} + {self.output_tokens:,} × ${self.output_per_mtok:g})"
            f" / 1,000,000 = ${self.usd:.6f}; ${self.usd:.6f} / {self.fx.usd_per_eur:.4f} USD per EUR = €{self.eur:.6f}"
        )

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "priced_on": self.on.isoformat(),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usd_per_million_input": self.input_per_mtok,
            "usd_per_million_output": self.output_per_mtok,
            "cost_usd": round(self.usd, 6),
            "cost_eur": round(self.eur, 6),
            "usd_per_eur": self.fx.usd_per_eur,
            "fx_date": self.fx.rate_date.isoformat(),
            "fx_source": self.fx.source,
            "fx_is_fallback": self.fx.is_fallback,
            "price_source": PRICE_SOURCE,
            "price_checked_on": PRICE_CHECKED_ON.isoformat(),
            "formula": self.formula(),
        }


def cost_of(model: str, input_tokens: int, output_tokens: int, on: date, fx: FxRate) -> Cost:
    """Cost of one call. output_tokens must already include thinking tokens."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    price = price_for(model)
    usd = (input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1_000_000
    return Cost(
        model=model, on=on,
        input_tokens=input_tokens, output_tokens=output_tokens,
        input_per_mtok=price.input_per_mtok, output_per_mtok=price.output_per_mtok,
        usd=usd, eur=usd / fx.usd_per_eur, fx=fx,
    )


def monthly(cost_per_bill: float, bills_per_day: int = 1000, days: int = 30) -> float:
    """A month's cost for a steady number of bills a day (same currency as cost_per_bill)."""
    return cost_per_bill * bills_per_day * days
