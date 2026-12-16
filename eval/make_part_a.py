"""Build results/part_a.json for the 3 sample PDFs from the stored measurements. No model calls.

    python -m eval.make_part_a                              # with the app's main model
    python -m eval.make_part_a --model claude-haiku-5-5

For each bill: the fields, response time, input and output tokens, and the cost in euros at
the provider's public list price, with the calculation written out (app/pricing.py, ECB rate
of the day). If a PDF was measured more than once, the first answer is shown and all runs are
summed up next to it. The other measured models are listed for comparison.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import llm, pricing  # noqa: E402
from eval.run_eval import RESULTS_FILE, load_expected, load_records  # noqa: E402

PART_A_FILE = ROOT / "results" / "part_a.json"
BILLS_PER_DAY = 1000  # the assignment's assumption for Part B


def _runs_summary(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["status"] == "ok"]
    times = [r["latency_seconds"] for r in ok]
    return {
        "calls": len(runs),
        "answers": len(ok),
        "fully_correct": sum(r["all_correct"] for r in ok),
        "latency_median_seconds": round(statistics.median(times), 2) if times else None,
        "latency_max_seconds": max(times) if times else None,
        "failures": dict(Counter(r["error"] for r in runs if r["status"] != "ok")),
    }


def bill_entry(bill: str, expected: dict, records: list[dict], model: str, fx: pricing.FxRate) -> dict:
    runs = [r for r in records if r["case"] == bill and r["model"] == model]
    ok = sorted((r for r in runs if r["status"] == "ok"), key=lambda r: r["run_at"])
    entry: dict = {"bill": bill, "provider_of_bill": expected[bill]["provider"], "model": model}
    if not ok:
        entry["missing"] = "No successful answer yet: run python -m eval.run_eval --cases " + bill
        entry["all_runs"] = _runs_summary(runs)
        return entry
    first = ok[0]
    measured_on = datetime.fromisoformat(first["run_at"]).date()
    return entry | {
        "measured_at": first["run_at"],
        "settings": first["settings"],
        "fields": first["form"],
        "matches_expected": first["fields"],
        "all_correct": first["all_correct"],
        "warnings_on": first["warnings"],
        "latency_seconds": first["latency_seconds"],
        "input_tokens": first["input_tokens"],
        "output_tokens": first["output_tokens"],
        "thinking_tokens": first["thinking_tokens"],
        "cost": pricing.cost_of(model, first["input_tokens"], first["output_tokens"], measured_on, fx).to_dict(),
        "all_runs": _runs_summary(runs),
    }


def build_part_a(records: list[dict], expected: dict, model: str, fx: pricing.FxRate) -> dict:
    bills = sorted(expected)  # the sample PDFs: logariasmos_1.pdf ...
    entries = [bill_entry(b, expected, records, model, fx) for b in bills]
    comparison = {}
    for other in sorted({r["model"] for r in records if r["case"] in expected} - {model}):
        rows = [bill_entry(b, expected, records, other, fx) for b in bills]
        comparison[other] = [
            {k: row.get(k) for k in ("bill", "all_correct", "latency_seconds", "input_tokens", "output_tokens", "missing")
             if k in row}
            | ({"cost_eur": row["cost"]["cost_eur"]} if "cost" in row else {})
            for row in rows
        ]
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "how_measured": "Paid API, one call per bill, no retries, no fallback. The model got the PDF file itself.",
        "cost_formula": "cost_usd = (input_tokens × input_price + output_tokens × output_price) / 1,000,000; "
                        "cost_eur = cost_usd / ECB rate (1 EUR = X USD). Output tokens include thinking tokens.",
        "fx": {"usd_per_eur": fx.usd_per_eur, "date": fx.rate_date.isoformat(), "source": fx.source,
               "is_fallback": fx.is_fallback},
        "bills": entries,
        "comparison": comparison,
    }
    costs = [e["cost"]["cost_eur"] for e in entries if "cost" in e]
    if costs:
        mean = sum(costs) / len(costs)
        result["monthly_estimate_eur"] = {
            "bills_per_day": BILLS_PER_DAY,
            "mean_cost_per_bill_eur": round(mean, 6),
            "per_30_days_eur": round(pricing.monthly(mean, BILLS_PER_DAY), 2),
            "note": "API cost only, from these 3 PDFs. PART_B.md uses the mean of all 32 cases.",
        }
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build results/part_a.json from the stored measurements.")
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--results", type=Path, default=RESULTS_FILE)
    parser.add_argument("--output", type=Path, default=PART_A_FILE)
    args = parser.parse_args(argv)

    fx = pricing.fetch_ecb_rate()  # the ECB's public rate file; nothing of ours is sent
    part_a = build_part_a(load_records(args.results), load_expected(), args.model, fx)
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
