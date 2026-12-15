"""Measure the models on the evaluation cases, within a daily number of calls.

Run from the project folder:
    python -m eval.run_eval --dry-run      # what would run today; calls nothing
    python -m eval.run_eval                # today's batch: two Claude and two OpenAI models (paid)
    python -m eval.run_eval --target gemini:gemini-4-hydrogen:12 --cases "*.pdf" "*injection*"

Cases are the files and folders in eval/cases/, named after the bill they show:
    logariasmos_2.pdf                      the sample PDF itself (condition "pdf")
    logariasmos_2__phone_angle.jpg         one photo or picture of the bill
    logariasmos_2__synth_two_pages/        one bill in several pictures (pages sorted by name)
The correct answer comes from eval/expected.json, by bill name.

Rules (PLAN.md, section 5, "Μέτρηση στα δωρεάν όρια"):
- A daily budget per model and a hard cap per provider. On the free tiers (Gemini 16,
  OpenRouter 19) they keep calls for tests on the page; on the paid ones (Claude, OpenAI)
  they stop a mistake from spending money. The "day" starts at midnight Pacific time.
- No automatic retries: every attempt uses the daily quota. A failure is recorded as it
  happened; temporary failures (timeout, 5xx) are tried again later, on purpose.
- A 429 stops that model for the day: the quota is used up. The batch continues tomorrow
  from where it stopped, because every call is written to the results file at once.
- No key, a refused key or no credits stops that model and records nothing: it is our
  account, not the model's answer, so the case runs again once the account is fixed.
- 3 temporary failures in a row stop that model for this run (14/12: Gemini flash answered
  503/504 sixteen times out of sixteen, and the whole day's quota went on it).
- A pause before every call: 15 seconds for the free tiers (5 calls per minute is Gemini's
  free limit), 1 second for the paid ones (their limits are thousands per minute).
- Each PDF runs once per day (three timings on three days); a PDF that failed is tried
  again the same day (at most 2 extra calls), so results/part_a.json has all three bills.
- Each provider is measured on its own (no fallback), so one's failures do not hide
  behind the other's answers.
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
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # so "python eval/run_eval.py" works too
    sys.path.insert(0, str(ROOT))

from app import llm, validate  # noqa: E402
from app.files import UploadError, prepare_files  # noqa: E402

CASES_DIR = ROOT / "eval" / "cases"
EXPECTED_FILE = ROOT / "eval" / "expected.json"
RESULTS_FILE = ROOT / "results" / "eval_runs.jsonl"

PAUSE_SECONDS = 15.0  # free tiers
PAID_PAUSE_SECONDS = 1.0
PAID_PROVIDERS = {"claude", "openai"}
PDF_RETRIES_PER_DAY = 2  # extra calls for PDFs that failed today
MAX_ATTEMPTS_PER_CASE = 2  # a case that failed twice (timeout, 5xx) is not tried again
# This many temporary failures in a row and the model is left alone until the next run:
# the provider is down or overloaded, and every further try only uses up the day's quota.
MAX_FAILURES_IN_A_ROW = 3
CASE_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png"}

DEFAULT_BUDGET = {"gemini": 16, "openrouter": 19, "claude": 40, "openai": 40}
# Per quota, whatever --target says. Gemini: 20 a day per model, 4 kept for the page.
# OpenRouter: 50 a day for all free models together, 10 kept for the page.
# Claude, OpenAI: no such quota; the cap (all models of the provider together) limits spending.
HARD_CAP = {"gemini": 16, "openrouter": 40, "claude": 100, "openai": 100}

# Lower runs first; when the day's calls run out, the last ones wait for tomorrow.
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

# Temporary failures: worth another try later. Everything else is the model's answer
# (or our request) and is final.
TRANSIENT = "transient"
FINAL_STATUSES = {"ok", "unusable_answer", "error"}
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

    @property
    def is_pdf(self) -> bool:
        return self.condition == "pdf"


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
# Targets, quota days and budgets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    provider: str
    model: str
    budget: int

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def quota_key(self) -> str:
        # Gemini counts each model separately; the others are counted per provider.
        return f"gemini:{self.model}" if self.provider == "gemini" else self.provider


def parse_target(text: str) -> Target:
    """'provider:model[:budget]'. The model may contain ':' itself (meta/muse-ember-1.1:free)."""
    provider, _, rest = text.partition(":")
    if provider not in DEFAULT_BUDGET or not rest:
        raise ValueError(f"Bad --target {text!r}: use <provider>:<model>[:budget], "
                         f"provider one of {', '.join(DEFAULT_BUDGET)}.")
    model, budget = rest, DEFAULT_BUDGET[provider]
    head, _, tail = rest.rpartition(":")
    if head and tail.isdigit():
        model, budget = head, int(tail)
    return Target(provider, model, budget)


def default_targets() -> list[Target]:
    """A mid-size and a small model from each company, at the same list prices."""
    return [
        Target("claude", "claude-sonnet-5-5", DEFAULT_BUDGET["claude"]),
        Target("openai", "gpt-6.2-sol", DEFAULT_BUDGET["openai"]),
        Target("claude", "claude-haiku-5-5", DEFAULT_BUDGET["claude"]),
        Target("openai", "gpt-6-luna", DEFAULT_BUDGET["openai"]),
    ]


def quota_day(moment: datetime) -> date:
    """The free tiers' day a call counts in: it starts at midnight Pacific time.

    Fixed at UTC-8 (Pacific winter time: 08:00 UTC = 10:00 in Greece), right until
    14/3/2027. A time zone database would need an extra package on Windows.
    """
    return (moment.astimezone(timezone.utc) - timedelta(hours=8)).date()


def load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def calls_today(records: list[dict], today: date, *, target: Target | None = None, quota_key: str | None = None) -> int:
    """Calls already made in this quota day; every attempt counts, a 429 too."""
    day = today.isoformat()
    count = 0
    for r in records:
        if r["quota_day"] != day:
            continue
        if target and (r["provider"], r["model"]) != (target.provider, target.model):
            continue
        if quota_key and _quota_key(r) != quota_key:
            continue
        count += 1
    return count


def _quota_key(record: dict) -> str:
    return Target(record["provider"], record["model"], 0).quota_key


def next_case(cases: list[Case], records: list[dict], target: Target, today: date) -> Case | None:
    """The next case for this model today, or None if there is nothing left to run.

    1. PDFs not yet run today (one timing a day).
    2. PDFs that failed today, up to PDF_RETRIES_PER_DAY extra calls.
    3. Cases never run with this model, by priority.
    4. Cases whose only results are temporary failures, up to MAX_ATTEMPTS_PER_CASE.
    A 429 is not counted as a try: the case was never read.
    """
    mine = [r for r in records if (r["provider"], r["model"]) == (target.provider, target.model)]
    tried = [r for r in mine if r["status"] != "rate_limited"]
    day = today.isoformat()
    today_by_case: dict[str, list[dict]] = {}
    for r in tried:
        if r["quota_day"] == day:
            today_by_case.setdefault(r["case"], []).append(r)

    pdfs = [c for c in cases if c.is_pdf]
    for case in pdfs:
        if case.case_id not in today_by_case:
            return case
    pdf_retries_today = sum(len(today_by_case[c.case_id]) - 1 for c in pdfs if c.case_id in today_by_case)
    failed = [c for c in pdfs if all(r["status"] == TRANSIENT for r in today_by_case.get(c.case_id, []))]
    if failed and pdf_retries_today < PDF_RETRIES_PER_DAY:
        # The one tried the fewest times: the extra calls are shared, not spent on one bill.
        return min(failed, key=lambda c: len(today_by_case[c.case_id]))

    attempts = Counter(r["case"] for r in tried)
    done = {r["case"] for r in tried if r["status"] in FINAL_STATUSES}
    others = [c for c in cases if not c.is_pdf]
    for case in others:
        if attempts[case.case_id] == 0:
            return case
    for case in others:
        if case.case_id not in done and attempts[case.case_id] < MAX_ATTEMPTS_PER_CASE:
            return case
    return None


# ---------------------------------------------------------------------------
# One call and its score
# ---------------------------------------------------------------------------

# Looked up at call time, so tests can replace llm.call_gemini and the others.
CALLS = {
    "claude": lambda files, model: llm.call_claude(files, model=model, max_attempts=1),
    "openai": lambda files, model: llm.call_openai(files, model=model, max_attempts=1),
    "gemini": lambda files, model: llm.call_gemini(files, model=model, max_attempts=1),
    "openrouter": lambda files, model: llm.call_openrouter(files, model=model, max_attempts=1),
}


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
    reason = llm.fallback_reason(error)  # '429', '503', 'timeout', 'connection' or None
    if reason == "429":
        return "rate_limited", "429"
    if reason:
        return TRANSIENT, reason
    # Claude answers 400 "credit balance is too low", with no code of its own for it.
    if getattr(error, "code", None) in (401, 402, 403) or "credit balance" in str(error).lower():
        return NO_ACCESS, str(error)[:200]
    if isinstance(error, llm.ExtractionError):
        return "unusable_answer", str(error)[:200]
    # The provider's own message says why (e.g. OpenRouter's 404: no provider fits our settings).
    # It describes the request, never the bill.
    return "error", f"{type(error).__name__}: {error}"[:300]


async def run_case(case: Case, target: Target, expected: dict, now=None) -> dict:
    """Call the model once on this case and return the record to store."""
    now = now or datetime.now(timezone.utc)
    record = {
        "run_at": now.isoformat(timespec="seconds"),
        "quota_day": quota_day(now).isoformat(),
        "case": case.case_id,
        "bill": case.bill,
        "condition": case.condition,
        "priority": case.priority,
        "provider": target.provider,
        "model": target.model,
    }
    try:
        files = load_files(case)
    except UploadError as error:
        return record | {"status": "error", "error": f"file: {error}", "latency_seconds": 0.0}

    start = time.perf_counter()
    try:
        result = await CALLS[target.provider](files, target.model)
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
# The batch
# ---------------------------------------------------------------------------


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
    return f"{record['case']:<40} {record['model']:<32} {record['latency_seconds']:>6.1f}″{extra}"


async def run_batch(
    targets: list[Target],
    cases: list[Case],
    expected: dict,
    results_file: Path = RESULTS_FILE,
    *,
    pause: float | None = None,  # None: by provider
    dry_run: bool = False,
    clock=lambda: datetime.now(timezone.utc),
    sleep=asyncio.sleep,
    out=print,
) -> list[dict]:
    """Run today's calls, one target after the other, until every target is done or out of calls."""
    records = load_records(results_file)
    new: list[dict] = []
    active = list(targets)
    first_call = True
    failures_in_a_row: Counter = Counter()  # per target, in this run
    while active:
        for target in list(active):
            today = quota_day(clock())
            used = calls_today(records, today, target=target)
            used_key = calls_today(records, today, quota_key=target.quota_key)
            cap = HARD_CAP[target.provider]
            case = next_case(cases, records, target, today)
            if case is None or used >= target.budget or used_key >= cap:
                why = "τίποτα άλλο" if case is None else f"όριο ημέρας ({used}/{target.budget}, σύνολο {used_key}/{cap})"
                out(f"-- {target.label}: σταματά, {why}")
                active.remove(target)
                continue

            if dry_run:
                # Pretend it worked, to show the whole day's order.
                record = {"case": case.case_id, "provider": target.provider, "model": target.model,
                          "quota_day": today.isoformat(), "status": "ok"}
                out(f"would run  {case.case_id:<40} {target.label}")
            else:
                if not first_call:
                    default = PAID_PAUSE_SECONDS if target.provider in PAID_PROVIDERS else PAUSE_SECONDS
                    await sleep(default if pause is None else pause)
                first_call = False
                record = await run_case(case, target, expected, now=clock())
                if record["status"] == NO_ACCESS:
                    out(f"-- {target.label}: σταματά, κλειδί ή credits: {record['error']}")
                    active.remove(target)
                    continue
                append_record(results_file, record)  # at once: a stop loses nothing
                out(_line(record))
                if record["status"] == "rate_limited":
                    out(f"-- {target.label}: 429, σταματά για σήμερα")
                    active.remove(target)
                failures_in_a_row[target] = failures_in_a_row[target] + 1 if record["status"] == TRANSIENT else 0
                if failures_in_a_row[target] >= MAX_FAILURES_IN_A_ROW:
                    out(f"-- {target.label}: {MAX_FAILURES_IN_A_ROW} αποτυχίες στη σειρά, σταματά. Δοκιμάστε αργότερα.")
                    active.remove(target)
            records.append(record)
            new.append(record)
    if not dry_run:
        _summary(new, out)
    return new


def _summary(new: list[dict], out) -> None:
    by_model: dict[str, list[dict]] = {}
    for r in new:
        by_model.setdefault(r["model"], []).append(r)
    for model, rows in by_model.items():
        statuses = Counter(r["status"] for r in rows)
        ok = [r for r in rows if r["status"] == "ok"]
        out(
            f"== {model}: {len(rows)} κλήσεις, {statuses['ok']} απαντήσεις, "
            f"{sum(r['all_correct'] for r in ok)} πλήρως σωστές, "
            f"{sum(bool(r['dangerous']) for r in ok)} με επικίνδυνο λάθος, "
            f"αποτυχίες {statuses[TRANSIENT]}, 429: {statuses['rate_limited']}"
        )


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # keys from the environment or .env, never from code
    parser = argparse.ArgumentParser(description="Measure the models on eval/cases, within a daily number of calls.")
    parser.add_argument("--target", action="append", default=None,
                        help="provider:model[:budget], repeatable. Default: two Claude and two OpenAI models.")
    parser.add_argument("--cases", nargs="+", default=None, help="Only cases whose name matches, e.g. '*.pdf' '*injection*'.")
    parser.add_argument("--cases-dir", type=Path, default=CASES_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_FILE)
    parser.add_argument("--pause", type=float, default=None, help="Seconds before each call. Default: 1 paid, 15 free.")
    parser.add_argument("--dry-run", action="store_true", help="Show today's order; call nothing.")
    args = parser.parse_args(argv)

    targets = [parse_target(t) for t in args.target] if args.target else default_targets()
    missing = sorted({llm.PROVIDERS[t.provider][1] for t in targets if not os.getenv(llm.PROVIDERS[t.provider][1])})
    if missing and not args.dry_run:
        sys.exit(f"Not set: {', '.join(missing)}. See .env.example.")
    expected = load_expected()
    if not args.cases_dir.is_dir():
        sys.exit(f"No folder {args.cases_dir}: put the sample PDFs there (see the top of this file).")
    cases = select_cases(find_cases(args.cases_dir, expected), args.cases)
    if not cases:
        sys.exit("No cases to run: put the bills in eval/cases/ (see the top of this file).")
    print(f"{len(cases)} περιπτώσεις, ημέρα ορίων {quota_day(datetime.now(timezone.utc))}, "
          f"στόχοι: {', '.join(f'{t.label} ({t.budget})' for t in targets)}")
    asyncio.run(run_batch(targets, cases, expected, args.results, pause=args.pause, dry_run=args.dry_run))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Greek text in any Windows console
    main()
