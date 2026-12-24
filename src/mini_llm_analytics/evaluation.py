"""Evaluate one split through the real planner and executor, outside Streamlit."""

import argparse
import csv
import json
import math
import platform
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from mini_llm_analytics.config import Settings, load_settings
from mini_llm_analytics.executor import execute_query
from mini_llm_analytics.planner import SYSTEM_PROMPT, Usage
from mini_llm_analytics.sales import load_sales
from mini_llm_analytics.sample import sample_bytes
from mini_llm_analytics.schemas import Amount, QueryPlan, QueryResult
from mini_llm_analytics.service import ask_sales

DATASET = Path("evals/datasets/sales.csv")
EXTENSION = DATASET.with_name("extension.csv")
EXTENSION_SALES = DATASET.with_name("extension_sales.csv")
SPLITS = ("dev", "check", "extension")
RUNS = Path("evals/runs")
NON_NUMERIC = {
    "clarify": "clarification_required",
    "unsupported": "unsupported",
    "unknown_category": "unknown_category",
}
FAILURES = {"timeout", "provider_error", "invalid_response", "invalid_question"}


@dataclass(frozen=True)
class Case:
    id: int
    question: str
    status: str
    plan: QueryPlan | None
    value: Amount | None
    unit: str | None
    groups: dict[str, Amount] | None = None


def _sales_bytes(split: str) -> bytes:
    return EXTENSION_SALES.read_bytes() if split == "extension" else sample_bytes()


def load_cases(path: Path, split: str, *, sales=None) -> list[Case]:
    """Validate labels before making any calls, keeping check cases out of dev runs."""
    if sales is None:
        sales = load_sales(_sales_bytes(split), "sales.csv")
    cases = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            number = int(row["id"])
            if number in seen or row["split"] not in SPLITS:
                raise ValueError(f"Duplicate ID or invalid split for case {number}")
            seen.add(number)
            if row["split"] != split:
                continue
            question = row["question"].strip()
            if not question:
                raise ValueError(f"Empty question in case {number}")
            op = row["operation"]
            dimension = row.get("group_by") or None
            if op in NON_NUMERIC:
                if dimension or any(
                    row[key] for key in ("status", "category", "expected_value", "unit")
                ):
                    raise ValueError(f"Unexpected calculation fields in case {number}")
                cases.append(Case(number, question, NON_NUMERIC[op], None, None, None))
                continue
            plan = QueryPlan.model_validate(
                {
                    "operation": op,
                    "group_by": dimension,
                    "filters": {
                        "status": row["status"] or None,
                        "category": row["category"] or None,
                    },
                }
            )
            expected, unit = row["expected_value"], row["unit"]
            value = groups = None
            if dimension:
                groups = json.loads(expected)
                if not isinstance(groups, dict) or any(
                    type(v) not in (int, str) for v in groups.values()
                ):
                    raise ValueError(f"Invalid groups for case {number}")
            else:
                value = expected if op == "average" else int(expected)
            reference = execute_query(sales, plan)
            if reference.status != "success" or (
                reference.value,
                reference.groups,
                reference.unit,
            ) != (value, groups, unit):
                raise ValueError(f"Reference does not match the sample for case {number}")
            cases.append(Case(number, question, "success", plan, value, unit, groups))
    if not cases:
        raise ValueError(f"No cases for {split}")
    return cases


def score(case: Case, result: QueryResult) -> dict:
    plan_ok = result.plan == case.plan if case.plan else None
    matches = (result.value, result.groups, result.unit) == (case.value, case.groups, case.unit)
    number_ok = matches if case.plan else None
    correct = result.status == case.status and (
        (plan_ok and number_ok) if case.plan else (result.plan is None and matches)
    )
    return {"plan_ok": plan_ok, "number_ok": number_ok, "correct": correct}


def summarize(rows: list[dict]) -> dict:
    times = sorted(row["latency_ms"] for row in rows)
    numeric = [r for r in rows if r["plan_ok"] is not None]

    def total(key):
        values = [r[key] for r in rows]
        return sum(values) if None not in values else None

    return {
        "questions": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "numeric_questions": len(numeric),
        "correct_plans": sum(r["plan_ok"] for r in numeric),
        "correct_numbers_and_units": sum(r["number_ok"] for r in numeric),
        "non_numeric_correct": sum(r["correct"] for r in rows if r["plan_ok"] is None),
        "errors": sum(r["result"]["status"] in FAILURES for r in rows),
        "statuses": dict(Counter(r["result"]["status"] for r in rows)),
        "latency_p50_ms": median(times),
        "latency_p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        "http_attempts": sum(len(r["attempts"]) for r in rows),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "estimated_usd": total("estimated_usd"),
        "failed_ids": [r["id"] for r in rows if not r["correct"]],
    }


def estimate_usd(usage: Usage, rates: tuple[float, float] | None) -> float | None:
    """Only estimate when both token counts and the entire request are accounted for."""
    if rates is None or len(usage.attempts) != 1:
        return None
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    return (usage.input_tokens * rates[0] + usage.output_tokens * rates[1]) / 1_000_000


def run(split: str, settings: Settings, rates: tuple[float, float] | None = None) -> Path:
    dataset = EXTENSION if split == "extension" else DATASET
    raw_sales = _sales_bytes(split)
    sales = load_sales(raw_sales, "sales.csv")
    cases = load_cases(dataset, split, sales=sales)
    started = datetime.now(UTC)
    folder = RUNS / f"{started:%Y%m%dT%H%M%S%fZ}-{split}"
    folder.mkdir(parents=True)
    metadata = {
        "started_utc": started.isoformat(),
        "split": split,
        "questions": len(cases),
        "model": settings.model,
        "local_endpoint": settings.local,
        "python": platform.python_version(),
        "usd_per_million_input_output": rates,
        "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
        "sample_sha256": sha256(raw_sales).hexdigest(),
        "prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "source_sha256": {
            f.name: sha256(f.read_bytes()).hexdigest()
            for f in sorted(Path(__file__).parent.glob("*.py"))
        },
    }
    (folder / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(folder, flush=True)
    rows = []
    with (folder / "results.jsonl").open("x", encoding="utf-8") as log:
        for case in cases:
            usage = Usage()
            start = perf_counter()
            result = ask_sales(sales, case.question, settings, usage=usage)
            latency = round((perf_counter() - start) * 1000, 2)
            row = {
                "id": case.id,
                "result": result.model_dump(),
                **score(case, result),
                "latency_ms": latency,
                **asdict(usage),
                "estimated_usd": estimate_usd(usage, rates),
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            rows.append(row)
            print(case.id, result.status, row["correct"], latency, "ms", flush=True)
    summary = summarize(rows)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--allow-remote", action="store_true", help="Allow billable model calls")
    parser.add_argument("--usd-per-million", nargs=2, type=float, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()
    try:
        settings = load_settings()
    except ValueError as error:
        parser.error(str(error))
    if not settings.local and not args.allow_remote:
        parser.error("Remote evaluations require --allow-remote.")
    rates = args.usd_per_million
    if rates and any(not math.isfinite(rate) or rate < 0 for rate in rates):
        parser.error("Rates must be finite and non-negative.")
    run(args.split, settings, tuple(rates) if rates else None)


if __name__ == "__main__":
    main()
