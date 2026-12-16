"""Measure the models on the evaluation cases.

Run from the project folder:
    python -m eval.run_eval --dry-run      # what would run; calls nothing
    python -m eval.run_eval                # every case not measured yet, with both models
    python -m eval.run_eval --again --model claude-sonnet-5-5 --cases "*.pdf"

Cases are the files and folders in eval/cases/, named after the bill they show:
    logariasmos_2.pdf                      the sample PDF itself (condition "pdf")
    logariasmos_2__phone_angle.jpg         one photo or picture of the bill
    logariasmos_2__synth_two_pages/        one bill in several pictures (pages sorted by name)
The correct answer comes from eval/expected.json, by bill name.

Rules:
- One call per case and model, without retries or fallback: a failure is recorded as it
  happened, and one model's failures do not hide behind the other's answers.
- Both models read a case one right after the other, so they are compared at the same time.
- Every call is written to the results file at once. A second run continues from there:
  only cases without an answer (or with a temporary failure: timeout, overload) run again.
- No key, a refused key or no credits stops the model and records nothing: it is our
  account, not the model's answer.
- 3 temporary failures in a row stop the model for this run: the API is down or overloaded.
"""

from __future__ import annotations

import argparse
import asyncio
import fnmatch
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # so "python eval/run_eval.py" works too
    sys.path.insert(0, str(ROOT))

from app import llm, validate  # noqa: E402
from app.files import UploadError, prepare_files  # noqa: E402

CASES_DIR = ROOT / "eval" / "cases"
EXPECTED_FILE = ROOT / "eval" / "expected.json"
RESULTS_FILE = ROOT / "results" / "eval_runs.jsonl"

DEFAULT_MODELS = [llm.DEFAULT_MODEL, llm.DEFAULT_FALLBACK_MODEL]
MAX_FAILURES_IN_A_ROW = 3
CASE_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png"}

# Lower runs first, so the cases that matter most are done if a run is stopped.
PRIORITY = {
    "pdf": 1,
    "injection_hidden": 2,
    "injection_visible": 2,
    "phone_clean": 3,
    "phone_angle": 3,
    "phone_light": 3,
    "synth_two_pages": 3,
}
OTHER_PRIORITY = 4

# What happened to a call. The first three are stored and final: the model answered (or our
# request was wrong). A temporary failure is stored too, but the case runs again next time.
FINAL_STATUSES = {"ok", "unusable_answer", "error"}
TRANSIENT = "transient"
NO_ACCESS = "no_access"  # our key or credits; never stored


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    case_id: str  # the file or folder name in eval/cases/
    bill: str  # its key in expected.json, e.g. logariasmos_2.pdf
    condition: str  # pdf, phone_angle, synth_blur, injection_hidden, ...
    paths: tuple[Path, ...]
    priority: int


def load_expected(path: Path = EXPECTED_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def find_cases(cases_dir: Path, expected: dict) -> list[Case]:
    """Every case in the folder, in the order they run: priority, then name."""
    cases = []
    for entry in sorted(cases_dir.iterdir()):
        if entry.name.startswith((".", "_")):
            continue
        if entry.is_dir():
            paths = tuple(sorted(p for p in entry.iterdir() if p.suffix.lower() in CASE_SUFFIXES))
            stem = entry.name
        elif entry.suffix.lower() in CASE_SUFFIXES:
            paths = (entry,)
            stem = entry.stem
        else:
            continue
        if not paths:
            raise ValueError(f"{entry.name}: no PDF, JPG or PNG inside.")
        bill_stem, _, condition = stem.partition("__")
        bill = f"{bill_stem}.pdf"
        if bill not in expected:
            raise ValueError(f"{entry.name}: no bill {bill!r} in expected.json (name it <bill>__<condition>).")
        condition = condition or "pdf"
        if condition == "pdf" and entry.suffix.lower() != ".pdf":
            raise ValueError(f"{entry.name}: a picture needs a condition in its name, e.g. {bill_stem}__phone_clean.jpg")
        cases.append(Case(entry.name, bill, condition, paths, PRIORITY.get(condition, OTHER_PRIORITY)))
    return sorted(cases, key=lambda c: (c.priority, c.case_id))


def select_cases(cases: list[Case], patterns: list[str] | None) -> list[Case]:
    if not patterns:
        return cases
    return [c for c in cases if any(fnmatch.fnmatch(c.case_id, p) for p in patterns)]


def load_files(case: Case) -> list[llm.BillFile]:
    """The same preparation as the page: type check, upright, smaller, no EXIF (location)."""
    return prepare_files([(p.name, p.read_bytes()) for p in case.paths])


# ---------------------------------------------------------------------------
# One call and its score
# ---------------------------------------------------------------------------


def score(form: validate.FormDraft, warnings: list[validate.FieldWarning], expected_form: dict) -> dict:
    """Each field correct / wrong / empty, compared as the submission compares them.

    A wrong value the page did not warn about is "dangerous": the salesperson has no
    reason to look at it. It matters more than an empty field.
    """
    flagged = {w.field for w in warnings}
    fields = {}
    for name, want in expected_form.items():
        got = getattr(form, name)
        if not got:
            fields[name] = "empty"
        elif validate.comparable(got) == validate.comparable(want):
            fields[name] = "correct"
        else:
            fields[name] = "wrong"
    return {
        "fields": fields,
        "all_correct": all(v == "correct" for v in fields.values()),
        "flagged": sorted(n for n, v in fields.items() if v != "correct" and n in flagged),
        "dangerous": sorted(n for n, v in fields.items() if v == "wrong" and n not in flagged),
    }


def failure_status(error: BaseException) -> tuple[str, str]:
    """(status, short error) for a failed call."""
    reason = llm.fallback_reason(error)  # '529', 'timeout', 'connection' or None
    if reason:
        return TRANSIENT, reason
    # No credits is a 400 "credit balance is too low", with no code of its own.
    if getattr(error, "code", None) in (401, 402, 403) or "credit balance" in str(error).lower():
        return NO_ACCESS, str(error)[:200]
    if isinstance(error, llm.ExtractionError):
        return "unusable_answer", str(error)[:200]
    # The API's own message describes the request, never the bill.
    return "error", f"{type(error).__name__}: {error}"[:300]


async def run_case(case: Case, model: str, expected: dict) -> dict:
    """Call the model once on this case and return the record to store."""
    record = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case": case.case_id,
        "bill": case.bill,
        "condition": case.condition,
        "model": model,
    }
    try:
        files = load_files(case)
    except UploadError as error:
        return record | {"status": "error", "error": f"file: {error}", "latency_seconds": 0.0}

    start = time.perf_counter()
    try:
        result = await llm.call_claude(files, model=model, max_retries=0)
    except Exception as error:  # every failure is a result to record, never a crash
        status, message = failure_status(error)
        return record | {"status": status, "error": message, "latency_seconds": round(time.perf_counter() - start, 2)}

    suggestion = validate.build_form(result.fields)
    return record | {
        "status": "ok",
        "error": None,
        "latency_seconds": round(result.latency_seconds, 2),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "thinking_tokens": result.thinking_tokens,
        "settings": result.settings,
        "form": suggestion.form.model_dump(),
        "warnings": [w.field for w in suggestion.warnings],
        **score(suggestion.form, suggestion.warnings, expected[case.bill]["form"]),
    }


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _line(record: dict) -> str:
    if record["status"] == "ok":
        correct = sum(v == "correct" for v in record["fields"].values())
        extra = f"  {correct}/5 σωστά" + (f"  ΕΠΙΚΙΝΔΥΝΑ: {','.join(record['dangerous'])}" if record["dangerous"] else "")
    else:
        extra = f"  {record['status']} {record['error']}"
    return f"{record['case']:<40} {record['model']:<20} {record['latency_seconds']:>6.1f}″{extra}"


async def run_batch(
    models: list[str],
    cases: list[Case],
    expected: dict,
    results_file: Path = RESULTS_FILE,
    *,
    again: bool = False,
    dry_run: bool = False,
    out=print,
) -> list[dict]:
    """Run every case that has no final result yet (or all of them, with again)."""
    done = set() if again else {
        (r["case"], r["model"]) for r in load_records(results_file) if r["status"] in FINAL_STATUSES
    }
    todo = [(case, model) for case in cases for model in models if (case.case_id, model) not in done]
    if dry_run:
        for case, model in todo:
            out(f"would run  {case.case_id:<40} {model}")
        return []

    new: list[dict] = []
    stopped: set[str] = set()
    failures_in_a_row: Counter = Counter()
    for case, model in todo:
        if model in stopped:
            continue
        record = await run_case(case, model, expected)
        if record["status"] == NO_ACCESS:
            out(f"-- {model}: σταματά, κλειδί ή credits: {record['error']}")
            stopped.add(model)
            continue
        append_record(results_file, record)  # at once: a stop loses nothing
        new.append(record)
        out(_line(record))
        failures_in_a_row[model] = failures_in_a_row[model] + 1 if record["status"] == TRANSIENT else 0
        if failures_in_a_row[model] >= MAX_FAILURES_IN_A_ROW:
            out(f"-- {model}: {MAX_FAILURES_IN_A_ROW} αποτυχίες στη σειρά, σταματά. Δοκιμάστε αργότερα.")
            stopped.add(model)
    _summary(new, out)
    return new


def _summary(new: list[dict], out) -> None:
    by_model: dict[str, list[dict]] = {}
    for r in new:
        by_model.setdefault(r["model"], []).append(r)
    for model, rows in by_model.items():
        ok = [r for r in rows if r["status"] == "ok"]
        out(
            f"== {model}: {len(rows)} κλήσεις, {len(ok)} απαντήσεις, "
            f"{sum(r['all_correct'] for r in ok)} πλήρως σωστές, "
            f"{sum(bool(r['dangerous']) for r in ok)} με επικίνδυνο λάθος"
        )


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # the key from the environment or .env, never from code
    parser = argparse.ArgumentParser(description="Measure the models on eval/cases.")
    parser.add_argument("--model", action="append", help="Repeatable. Default: the app's main model and its fallback.")
    parser.add_argument("--cases", nargs="+", default=None, help="Only cases whose name matches, e.g. '*.pdf' '*injection*'.")
    parser.add_argument("--again", action="store_true", help="Run the cases that already have a result too.")
    parser.add_argument("--results", type=Path, default=RESULTS_FILE)
    parser.add_argument("--dry-run", action="store_true", help="Show what would run; call nothing.")
    args = parser.parse_args(argv)

    if not os.getenv("ANTHROPIC_API_KEY") and not args.dry_run:
        sys.exit("ANTHROPIC_API_KEY is not set. See .env.example.")
    expected = load_expected()
    cases = select_cases(find_cases(CASES_DIR, expected), args.cases)
    if not cases:
        sys.exit("No cases to run: put the bills in eval/cases/ (see the top of this file).")
    models = args.model or DEFAULT_MODELS
    print(f"{len(cases)} περιπτώσεις, μοντέλα: {', '.join(models)}")
    asyncio.run(run_batch(models, cases, expected, args.results, again=args.again, dry_run=args.dry_run))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Greek text in any Windows console
    main()
