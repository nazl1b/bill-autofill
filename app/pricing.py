"""What one reading costs, in dollars and in euros, with the calculation shown.

    cost_usd = (input_tokens × input_price + output_tokens × output_price) / 1,000,000
    cost_eur = cost_usd / usd_per_eur

Prices are USD per million tokens from each provider's public price list, with
the page and the day it was read. Output tokens include thinking tokens: every
provider here bills thinking as output, and llm.ExtractionResult.output_tokens
already counts them. Free OpenRouter models cost $0; where the same model also
has a paid version, it is listed too, for the production comparison.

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

GEMINI_SOURCE = "https://ai.google.dev/gemini-api/docs/pricing"
GEMINI_CHECKED_ON = date(2026, 12, 11)
CLAUDE_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
CLAUDE_CHECKED_ON = date(2026, 12, 15)
OPENAI_SOURCE = "https://developers.openai.com/api/docs/pricing"
OPENAI_CHECKED_ON = date(2026, 12, 16)
OPENAI_NOTE = "Price for prompts up to 272,000 input tokens (a bill is a few thousand). No prompt caching."
# OpenRouter's public model list: pricing.prompt / pricing.completion are USD per token.
OPENROUTER_SOURCE = "https://openrouter.ai/api/v1/models"
OPENROUTER_CHECKED_ON = date(2026, 12, 13)
OPENROUTER_FREE_NOTE = (
    "Free (:free) endpoint: 20 requests/min and 50/day without bought credits; "
    "free providers may store or train on what they get, so demo bills only."
)

ECB_DAILY_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"
# Used only when the ECB cannot be reached; the ECB rate of the day it was read.
FALLBACK_USD_PER_EUR = 1.0820
FALLBACK_FX_DATE = date(2026, 12, 11)
# Anything outside this range is treated as a broken answer, not as a rate.
_SANE_USD_PER_EUR = (0.5, 2.0)


class UnknownModelError(KeyError):
    """The model has no price here. Add it with its source instead of guessing."""


@dataclass(frozen=True)
class Price:
    input_per_mtok: float          # USD per 1M input tokens
    output_per_mtok: float         # USD per 1M output tokens, thinking included
    valid_from: date | None = None  # first day this price applies (None: the earliest known)
    from_prompt_tokens: int = 0    # applies to prompts of at least this many input tokens


@dataclass(frozen=True)
class ModelPricing:
    provider: str
    prices: tuple[Price, ...]
    source: str
    checked_on: date
    note: str = ""


PRICES: dict[str, ModelPricing] = {
    "gemini-3.8-flash": ModelPricing(
        provider="gemini",
        prices=(
            Price(0.75, 3.75),                              # "through December 31, 2026"
            Price(1.50, 7.50, valid_from=date(2027, 1, 1)),  # from January 1, 2027
        ),
        source=GEMINI_SOURCE,
        checked_on=GEMINI_CHECKED_ON,
        note="Price doubles on 1/1/2027. One input price for text, image and PDF.",
    ),
    "gemini-3.5-flash-lite": ModelPricing(
        provider="gemini",
        prices=(Price(0.30, 2.50),),
        source=GEMINI_SOURCE,
        checked_on=GEMINI_CHECKED_ON,
    ),
    "gemini-4-hydrogen": ModelPricing(
        provider="gemini",
        prices=(Price(1.50, 7.50),),
        source=GEMINI_SOURCE,
        checked_on=GEMINI_CHECKED_ON,
    ),
    "claude-opus-5-5": ModelPricing(
        provider="claude",
        prices=(Price(4.00, 20.00),),
        source=CLAUDE_SOURCE,
        checked_on=CLAUDE_CHECKED_ON,
    ),
    "claude-sonnet-5-5": ModelPricing(
        provider="claude",
        prices=(Price(2.00, 10.00),),
        source=CLAUDE_SOURCE,
        checked_on=CLAUDE_CHECKED_ON,
    ),
    "claude-haiku-5-5": ModelPricing(
        provider="claude",
        prices=(
            Price(0.10, 0.50),
            Price(0.50, 2.50, from_prompt_tokens=100_001),  # "for prompts over 100,000 tokens"
        ),
        source=CLAUDE_SOURCE,
        checked_on=CLAUDE_CHECKED_ON,
        note="Prompts over 100,000 input tokens pay the higher price for the whole request.",
    ),
    "gpt-6.2-sol": ModelPricing(
        provider="openai",
        prices=(Price(2.00, 10.00),),
        source=OPENAI_SOURCE,
        checked_on=OPENAI_CHECKED_ON,
        note=OPENAI_NOTE,
    ),
    "gpt-6-luna": ModelPricing(
        provider="openai",
        prices=(Price(0.10, 0.50),),
        source=OPENAI_SOURCE,
        checked_on=OPENAI_CHECKED_ON,
        note=OPENAI_NOTE,
    ),
    "meta/muse-ember-1.1:free": ModelPricing(
        provider="openrouter",
        prices=(Price(0.0, 0.0),),
        source=OPENROUTER_SOURCE,
        checked_on=OPENROUTER_CHECKED_ON,
        note=OPENROUTER_FREE_NOTE + " No paid version of this model on OpenRouter (13/12/2026).",
    ),
    # Not the paid version of muse-ember-1.1: its predecessor (Muse Ember, 9/11/2026),
    # listed only to show the price level of the family. Never used to price 1.1.
    "meta/muse-ember": ModelPricing(
        provider="openrouter",
        prices=(Price(0.10, 0.50),),  # 0.0000001 / 0.0000005 USD per token
        source=OPENROUTER_SOURCE,
        checked_on=OPENROUTER_CHECKED_ON,
        note="Predecessor of meta/muse-ember-1.1, not the same model.",
    ),
    "nvidia/nemotron-3.5-super-vl:free": ModelPricing(
        provider="openrouter",
        prices=(Price(0.0, 0.0),),
        source=OPENROUTER_SOURCE,
        checked_on=OPENROUTER_CHECKED_ON,
        note=OPENROUTER_FREE_NOTE + " Same model as nvidia/nemotron-3.5-super-vl (paid).",
    ),
    # The paid version of the same model (same canonical id nvidia/nemotron-3.5-super-vl-20261015).
    "nvidia/nemotron-3.5-super-vl": ModelPricing(
        provider="openrouter",
        prices=(Price(0.15, 0.47),),  # 0.00000015 / 0.00000047 USD per token
        source=OPENROUTER_SOURCE,
        checked_on=OPENROUTER_CHECKED_ON,
    ),
}


def price_for(model: str, on: date, prompt_tokens: int = 0) -> Price:
    """The price that applies to a call to this model on this day with this prompt size."""
    try:
        pricing = PRICES[model]
    except KeyError:
        raise UnknownModelError(f"No price for model {model!r}. Add it to pricing.PRICES with its source.") from None
    candidates = [
        price for price in pricing.prices
        if (price.valid_from is None or price.valid_from <= on)
        and prompt_tokens >= price.from_prompt_tokens
    ]
    # The latest period, then the highest prompt-size tier that applies.
    return max(candidates, key=lambda p: (p.valid_from or date.min, p.from_prompt_tokens))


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
    price_source: str
    price_checked_on: date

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
            "price_source": self.price_source,
            "price_checked_on": self.price_checked_on.isoformat(),
            "formula": self.formula(),
        }


def cost_of(model: str, input_tokens: int, output_tokens: int, on: date, fx: FxRate) -> Cost:
    """Cost of one call. output_tokens must already include thinking tokens."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    price = price_for(model, on, prompt_tokens=input_tokens)
    usd = (input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1_000_000
    pricing = PRICES[model]
    return Cost(
        model=model, on=on,
        input_tokens=input_tokens, output_tokens=output_tokens,
        input_per_mtok=price.input_per_mtok, output_per_mtok=price.output_per_mtok,
        usd=usd, eur=usd / fx.usd_per_eur, fx=fx,
        price_source=pricing.source, price_checked_on=pricing.checked_on,
    )


def monthly(cost_per_bill: float, bills_per_day: int = 1000, days: int = 30) -> float:
    """A month's cost for a steady number of bills a day (same currency as cost_per_bill)."""
    return cost_per_bill * bills_per_day * days
