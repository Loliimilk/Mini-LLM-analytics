"""Collect one reviewed follow-up per synthetic question on a local chat model."""

import argparse
import json
import math
from pathlib import Path

from mini_llm_analytics.config import Settings, load_settings
from mini_llm_analytics.general_eval import BUSINESS_PROMPTS, Trial, collect_trials, digest
from mini_llm_analytics.intent_checks import request_issue
from mini_llm_analytics.loader import read_table
from mini_llm_analytics.profiler import profile_table
from mini_llm_analytics.table_planner import PlanRequest, model_input

ROOT = Path("evals/followup-v1")
SUITE = "followup-v1"
PROMPTS = {"baseline": BUSINESS_PROMPTS["baseline"], "clarified": ROOT / "clarified.txt"}
TABLES = {
    "vehicles": Path("evals/general/vehicles.csv"),
    "receivables": Path("evals/business-v1/receivables.csv"),
    "orders": Path("evals/reports/intent-review-2026-12-27/orders.csv"),
    "rentals": ROOT / "rentals.csv",
}


def _trial(case, table, settings) -> Trial:
    ids = {c.name: c.id for c in table.columns}
    base = dict(
        revision=table.revision,
        host=settings.host,
        model=settings.model,
        approved=True,
        row_definition=case["row"],
        columns=[{"id": ids[name], "label": name} for name in case["share"]],
    )
    first = PlanRequest(question=case["question"], **base)
    first.check_approval(settings)
    model_input(table, first)
    issue = request_issue(table, first)
    kind, label = case["kind"], case["choice"]
    if not issue or issue.status != "clarify" or issue.code != kind:
        raise ValueError("Expected a local clarification before the first provider call")

    # Mirror the visible sentences in ClarifyQuestion.tsx. The focus stays local.
    focus = {"kind": kind, "column": ids[label]}
    if kind == "cutoff":
        focus["value"] = case["before"]
        detail = f"Only include rows where {label} is before {case['before']}."
    elif kind == "measure":
        detail = f"Use {label} as the measure."
    elif kind == "date_field":
        detail = f"Use {label} for the time period."
    else:
        raise ValueError("Unknown scripted choice")
    request = PlanRequest(question=f"{first.question} {detail}", focus=focus, **base)
    request.check_approval(settings)
    model_input(table, request)
    if request_issue(table, request):
        raise ValueError("Follow-up still requires local clarification")
    return Trial(case, table, request)


def prepare(settings: Settings) -> tuple[list[Trial], dict]:
    """Validate all scripted choices before collection. Only the CSV allowlist is readable."""
    tables = {
        key: profile_table(read_table(path.read_bytes(), path.name)) for key, path in TABLES.items()
    }
    text = (ROOT / "cases.jsonl").read_text(encoding="utf-8")
    inputs = {}
    trials = []
    for line in text.splitlines():
        case = json.loads(line)
        if not case["id"] or case["id"] in inputs or case["table"] not in tables:
            raise ValueError("Unknown table or invalid case ID")
        trial = _trial(case, tables[case["table"]], settings)
        payload = model_input(trial.table, trial.request)
        inputs[case["id"]] = digest(json.dumps(payload, ensure_ascii=False))
        trials.append(trial)
    if not trials:
        raise ValueError("Empty follow-up suite")
    return trials, {
        "suite": SUITE,
        "cases_sha256": digest(text),
        "inputs_sha256": inputs,
        "tables_sha256": {k: digest(p.read_text(encoding="utf-8")) for k, p in TABLES.items()},
    }


def collect(settings: Settings, prompt: str, rates: tuple[float, float] | None = None) -> Path:
    if not settings.local:
        raise ValueError("This comparison requires a local endpoint")
    if prompt not in PROMPTS:
        raise ValueError("Unknown follow-up prompt")
    if rates is not None and any(not math.isfinite(rate) or rate < 0 for rate in rates):
        raise ValueError("Rates must be finite and non-negative")
    trials, fingerprints = prepare(settings)
    return collect_trials(
        settings,
        trials,
        {**fingerprints, "prompt": prompt},
        suite=f"{SUITE}-{prompt}",
        split="dev",
        system=PROMPTS[prompt].read_text(encoding="utf-8").rstrip("\n"),
        rates=rates,
        extra_sources=("followup_eval.py", "intent_checks.py", "category_checks.py"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, choices=PROMPTS)
    parser.add_argument("--usd-per-million", nargs=2, type=float, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()
    try:
        rates = tuple(args.usd_per_million) if args.usd_per_million else None
        collect(load_settings(), args.prompt, rates)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
