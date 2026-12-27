"""Collect one decision after reviewed choices on a local chat model."""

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
SAFETY = "followup-safety-v1"
CHECK = "followup-check-v1"
THRESHOLDS = "followup-threshold-v1"
THRESHOLD_CHECK = "followup-threshold-check-v1"
CHECK_SUITES = (CHECK, THRESHOLD_CHECK)
SUITES = (SUITE, SAFETY, CHECK, THRESHOLDS, THRESHOLD_CHECK)
PROMPTS = {
    "baseline": BUSINESS_PROMPTS["baseline"],
    "clarified": ROOT / "clarified.txt",
    "defined": ROOT.with_name(THRESHOLDS) / "defined.txt",
    "bounded": ROOT.with_name(THRESHOLDS) / "bounded.txt",
}
TABLES = {
    "vehicles": Path("evals/general/vehicles.csv"),
    "receivables": Path("evals/business-v1/receivables.csv"),
    "orders": Path("evals/reports/intent-review-2026-12-27/orders.csv"),
    "rentals": ROOT / "rentals.csv",
}


def prompt_text(suite: str, prompt: str) -> str:
    if prompt not in PROMPTS:
        raise ValueError("Unknown follow-up prompt")
    if prompt in {"defined", "bounded"} and suite not in (THRESHOLDS, THRESHOLD_CHECK):
        raise ValueError("This prompt requires a numeric threshold suite")
    if suite == THRESHOLD_CHECK and prompt not in ("baseline", "bounded"):
        raise ValueError("The threshold check compares baseline with bounded")
    return PROMPTS[prompt].read_text(encoding="utf-8").rstrip("\n")


def _choice(choice, ids):
    """Mirror the review form. The model sees only the approved sentence."""
    kind, label = choice["kind"], choice["choice"]
    focus = {"kind": kind, "column": ids[label]}
    if kind == "cutoff":
        focus["value"] = choice["before"]
        detail = f"Only include rows where {label} is before {choice['before']}."
    elif kind == "measure":
        detail = f"Use {label} as the measure."
    elif kind == "date_field":
        detail = f"Use {label} for the time period."
    elif kind == "threshold":
        phrases = {"gt": "more than", "gte": "at least", "lt": "less than", "lte": "at most"}
        focus.update(operator=choice["operator"], value=choice["value"])
        phrase = phrases[choice["operator"]]
        detail = f"Only include rows where {label} is {phrase} {choice['value']}."
    elif kind == "status":
        focus["value"] = choice["value"]
        detail = (
            f"Only include rows where {label} is {json.dumps(choice['value'], ensure_ascii=False)}."
        )
    else:
        raise ValueError("Unknown scripted choice")
    return focus, detail


def _trial(case, table, settings, *, historical: bool = False) -> Trial:
    ids = {c.name: c.id for c in table.columns}
    base = dict(
        revision=table.revision,
        host=settings.host,
        model=settings.model,
        approved=True,
        row_definition=case["row"],
        columns=[{"id": ids[name], "label": name} for name in case["share"]],
    )
    request = PlanRequest(question=case["question"], **base)
    choices = []
    for step in case.get("choices", [case]):
        request.check_approval(settings)
        model_input(table, request)
        issue = request_issue(table, request)
        if not issue or issue.status != "clarify" or issue.code != step["kind"]:
            raise ValueError("Expected a local clarification before the first provider call")
        focus, detail = _choice(step, ids)
        choices.append(focus)
        request = PlanRequest(
            question=f"{request.question} {detail}",
            focus=choices if len(choices) > 1 else focus,
            **base,
        )
    request.check_approval(settings)
    model_input(table, request)
    # These fixed model benchmarks deliberately include unanswered size questions.
    # The live API now asks for a threshold before sending these historical inputs.
    pending = request_issue(table, request)
    if not choices or (pending and not (historical and pending.code == "threshold")):
        raise ValueError("Follow-up still requires local clarification")
    return Trial(case, table, request)


def prepare(settings: Settings, suite: str = SUITE) -> tuple[list[Trial], dict]:
    """Validate all scripted choices before collection. Only the CSV allowlist is readable."""
    if suite not in SUITES:
        raise ValueError("Unknown follow-up suite")
    root = ROOT if suite == SUITE else ROOT.with_name(suite)
    if suite == CHECK:
        paths = {key: root / f"{key}.csv" for key in ("germination_trays", "museum_exhibitions")}
    elif suite == THRESHOLD_CHECK:
        paths = {key: root / f"{key}.csv" for key in ("shipments", "workshops")}
    elif suite in (SAFETY, THRESHOLDS):
        paths = {key: TABLES[key] for key in ("orders", "rentals")}
    else:
        paths = TABLES
    tables = {
        key: profile_table(read_table(path.read_bytes(), path.name)) for key, path in paths.items()
    }
    text = (root / "cases.jsonl").read_text(encoding="utf-8")
    inputs = {}
    trials = []
    for line in text.splitlines():
        case = json.loads(line)
        if not case["id"] or case["id"] in inputs or case["table"] not in tables:
            raise ValueError("Unknown table or invalid case ID")
        trial = _trial(case, tables[case["table"]], settings, historical=suite in (SAFETY, CHECK))
        if suite in (THRESHOLDS, THRESHOLD_CHECK) and not trial.request.choice("threshold"):
            raise ValueError("A confirmed numeric threshold is required")
        payload = model_input(trial.table, trial.request)
        inputs[case["id"]] = digest(json.dumps(payload, ensure_ascii=False))
        trials.append(trial)
    if not trials:
        raise ValueError("Empty follow-up suite")
    fingerprints = {
        "suite": suite,
        "cases_sha256": digest(text),
        "inputs_sha256": inputs,
        "tables_sha256": {k: digest(p.read_text(encoding="utf-8")) for k, p in paths.items()},
    }
    if suite in CHECK_SUITES:
        fingerprints["protocol_sha256"] = digest((root / "protocol.md").read_text(encoding="utf-8"))
    return trials, fingerprints


def collect(
    settings: Settings, prompt: str, rates: tuple[float, float] | None = None, *, suite: str = SUITE
) -> Path:
    if not settings.local:
        raise ValueError("This comparison requires a local endpoint")
    system = prompt_text(suite, prompt)
    if rates is not None and any(not math.isfinite(rate) or rate < 0 for rate in rates):
        raise ValueError("Rates must be finite and non-negative")
    trials, fingerprints = prepare(settings, suite)
    return collect_trials(
        settings,
        trials,
        {**fingerprints, "prompt": prompt},
        suite=f"{suite}-{prompt}",
        split="check" if suite in CHECK_SUITES else "dev",
        system=system,
        rates=rates,
        extra_sources=("followup_eval.py", "intent_checks.py", "category_checks.py")
        + (
            ("general_score.py", "followup_score.py")
            if suite in (*CHECK_SUITES, THRESHOLDS)
            else ()
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default=SUITE)
    parser.add_argument("--prompt", required=True, choices=PROMPTS)
    parser.add_argument("--usd-per-million", nargs=2, type=float, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()
    try:
        rates = tuple(args.usd_per_million) if args.usd_per_million else None
        collect(load_settings(), args.prompt, rates, suite=args.suite)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
