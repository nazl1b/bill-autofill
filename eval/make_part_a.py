"""Build results/part_a.json for the 3 sample PDFs from the stored measurements. No model calls.

    python -m eval.make_part_a --model claude-sonnet-5-5     # the model the app uses

For each bill: the fields, response time, input and output tokens, and the cost in euros
with the calculation written out (app/pricing.py, ECB rate of the day). The answer shown
is the first successful run; every run of that PDF is summed up next to it (median and
maximum time, failures). Other models measured on the same PDFs are listed for comparison.

Claude and OpenAI calls were paid, and the cost is the list price of their tokens. Gemini and
OpenRouter ran on free tiers, so nothing was billed: the cost shown is what the paid tier
would charge for the same tokens; for a free OpenRouter model, its paid twin.
Run it again after every batch: it only reads results/eval_runs.jsonl.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import pricing  # noqa: E402
from eval.run_eval import EXPECTED_FILE, PAID_PROVIDERS, RESULTS_FILE, load_expected, load_records  # noqa: E402

PART_A_FILE = ROOT / "results" / "part_a.json"
BILLS_PER_DAY = 1000  # the assignment's assumption for Part B
PRICE_CHANGE = date(2027, 1, 1)  # gemini-3.8-flash doubles (app/pricing.py)


def priced_model(model: str) -> str:
    """The model whose price list applies: a free OpenRouter model is priced as its paid twin,
    the same id without ':free' (same model, same version). If there is none, its own $0."""
    paid = model.removesuffix(":free")
    return paid if paid in pricing.PRICES else model


def _runs_summary(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["status"] == "ok"]
    times = [r["latency_seconds"] for r in ok]
    return {
        "calls": len(runs),
        "answers": len(ok),
        "fully_correct": sum(r["all_correct"] for r in ok),
        "latency_median_seconds": round(statistics.median(times), 2) if times else None,
        "latency_max_seconds": max(times) if times else None,
        "failures": dict(Counter(r["error"] for r in runs if r["status"] not in ("ok", "rate_limited"))),
        "rate_limited": sum(r["status"] == "rate_limited" for r in runs),
        "days": sorted({r["quota_day"] for r in runs}),
    }


def _input_note(record: dict) -> str | None:
    """Says so when the model did not get the PDF itself but pictures of its pages."""
    settings = record.get("settings") or {}
    if not settings.get("pdf_sent_as"):
        return None
    return (f"The model did not read the PDF file itself: its {settings['pictures_sent']} page(s) "
            f"were sent as {settings['pdf_sent_as']}. The input tokens are those of the pictures.")


def _cost(record: dict, fx: pricing.FxRate) -> dict:
    model = priced_model(record["model"])
    measured_on = datetime.fromisoformat(record["run_at"]).date()
    now = pricing.cost_of(model, record["input_tokens"], record["output_tokens"], measured_on, fx)
    later = pricing.cost_of(model, record["input_tokens"], record["output_tokens"], max(measured_on, PRICE_CHANGE), fx)
    cost = now.to_dict()
    cost["billed"] = record["provider"] in PAID_PROVIDERS
    if cost["billed"]:
        cost["note"] = "A paid call, at the provider's public list price."
    elif model != record["model"]:
        cost["note"] = (f"Measured on the free tier: nothing was billed. Priced as {model}, "
                        f"the paid version of {record['model']}.")
    elif record["model"].endswith(":free"):
        cost["note"] = ("Free model with no paid version of the same model on OpenRouter: "
                        "$0 here, and no production price to show.")
    else:
        cost["note"] = "Measured on the free tier: nothing was billed. This is what the paid tier charges for these tokens."
    if later.usd != now.usd:
        cost["from_2027_01_01"] = {"cost_usd": round(later.usd, 6), "cost_eur": round(later.eur, 6),
                                   "formula": later.formula()}
    return cost


def bill_entry(bill: str, expected: dict, records: list[dict], model: str, fx: pricing.FxRate) -> dict:
    runs = [r for r in records if r["case"] == bill and r["model"] == model]
    ok = sorted((r for r in runs if r["status"] == "ok"), key=lambda r: r["run_at"])
    entry: dict = {"bill": bill, "provider_of_bill": expected[bill]["provider"], "model": model}
    if not ok:
        entry["missing"] = "No successful answer yet: run python -m eval.run_eval --cases " + bill
        entry["all_runs"] = _runs_summary(runs)
        return entry
    first = ok[0]
    entry |= {
        "measured_at": first["run_at"],
        "fields": first["form"],
        "matches_expected": first["fields"],
        "all_correct": first["all_correct"],
        "warnings_on": first["warnings"],
        "latency_seconds": first["latency_seconds"],
        "input_tokens": first["input_tokens"],
        "output_tokens": first["output_tokens"],
        "thinking_tokens": first["thinking_tokens"],
        "cost": _cost(first, fx),
        "all_runs": _runs_summary(runs),
    }
    note = _input_note(first)
    if note:
        entry["input_note"] = note
    return entry


def build_part_a(records: list[dict], expected: dict, model: str, fx: pricing.FxRate, now: datetime | None = None) -> dict:
    bills = sorted(b for b in expected)  # the sample PDFs: logariasmos_1.pdf ...
    entries = [bill_entry(b, expected, records, model, fx) for b in bills]
    costs = [e["cost"]["cost_eur"] for e in entries if "cost" in e]
    pdf_records = [r for r in records if r["case"] in expected]
    others = sorted({r["model"] for r in pdf_records} - {model})
    comparison = {}
    for other in others:
        rows = [bill_entry(b, expected, records, other, fx) for b in bills]
        comparison[other] = [
            {k: row.get(k) for k in ("bill", "all_correct", "matches_expected", "latency_seconds",
                                     "input_tokens", "output_tokens", "input_note", "missing")}
            | ({"cost_eur": row["cost"]["cost_eur"], "priced_as": row["cost"]["model"]} if "cost" in row else {})
            | {"all_runs": row["all_runs"]}
            for row in rows
        ]
    result = {
        "generated_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "model": model,
        "how_measured": (
            "One call per bill and run, no retries, no fallback. Claude and OpenAI: paid API. Gemini and "
            "OpenRouter: free tiers, so their times include the free tier's queues. Each PDF ran once a day."
        ),
        "cost_formula": "cost_usd = (input_tokens × input_price + output_tokens × output_price) / 1,000,000; "
                        "cost_eur = cost_usd / ECB rate (1 EUR = X USD)",
        "fx": {"usd_per_eur": fx.usd_per_eur, "date": fx.rate_date.isoformat(), "source": fx.source,
               "is_fallback": fx.is_fallback},
        "bills": entries,
        "comparison": comparison,
    }
    if costs:
        mean = sum(costs) / len(costs)
        result["monthly_estimate_eur"] = {
            "bills_per_day": BILLS_PER_DAY,
            "mean_cost_per_bill_eur": round(mean, 6),
            "per_30_days_eur": round(pricing.monthly(mean, BILLS_PER_DAY), 2),
            "note": "API cost only, at today's price.",
        }
        if any("from_2027_01_01" in e.get("cost", {}) for e in entries):
            result["monthly_estimate_eur"]["note"] += " See each bill's from_2027_01_01 for the new price."
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build results/part_a.json from the stored measurements.")
    parser.add_argument("--model", required=True, help="The model the app uses, e.g. claude-sonnet-5-5.")
    parser.add_argument("--results", type=Path, default=RESULTS_FILE)
    parser.add_argument("--output", type=Path, default=PART_A_FILE)
    args = parser.parse_args(argv)

    records = load_records(args.results)
    expected = load_expected(EXPECTED_FILE)
    fx = pricing.fetch_ecb_rate()  # the ECB's public rate file; nothing of ours is sent
    part_a = build_part_a(records, expected, args.model, fx)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(part_a, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for entry in part_a["bills"]:
        if "missing" in entry:
            print(f"{entry['bill']}: ΛΕΙΠΕΙ ({entry['missing']})")
        else:
            print(f"{entry['bill']}: {'σωστό' if entry['all_correct'] else 'ΛΑΘΗ'}, "
                  f"{entry['latency_seconds']}″, {entry['input_tokens']}+{entry['output_tokens']} tokens, "
                  f"€{entry['cost']['cost_eur']:.6f}")
    print(f"-> {args.output}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
