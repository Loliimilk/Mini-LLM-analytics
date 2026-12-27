"""Simulate accepting unique category suggestions on a scored business-v1 run."""

import argparse
import json
from pathlib import Path

from mini_llm_analytics.category_checks import category_checks
from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_eval import Trial, digest, prepare
from mini_llm_analytics.general_score import Prediction, report, score
from mini_llm_analytics.schemas import TablePlan


def _simulate(trial: Trial, prediction: Prediction) -> dict | None:
    if prediction.plan is None:
        return None
    original = TablePlan.model_validate({**prediction.plan, "revision": trial.table.revision})
    checks = category_checks(trial.table, original)
    if not checks:
        return None

    def outcome(pred: Prediction) -> dict:
        row = score(trial, pred)
        return {
            "plan": pred.plan,
            "outcome": row["outcome"],
            "observed": row["observed"],
            "correct": row["correct"],
        }

    # Make the same local edits for every unique suggestion, regardless of the reference.
    edited = prediction.model_copy(deep=True)
    for check in checks:
        if check.status == "suggestion":
            edited.plan["filters"][check.index]["value"] = check.candidate
    return {
        "id": prediction.id,
        "phrasing": trial.reference["phrasing"],
        "checks": [check.model_dump() for check in checks],
        "first_pass": outcome(prediction),
        "simulated": outcome(edited) if edited.plan != prediction.plan else None,
    }


def _counts(baseline: dict, cases: list[dict]) -> dict:
    changed = [case for case in cases if case["simulated"] is not None]
    delta = sum(case["simulated"]["correct"] - case["first_pass"]["correct"] for case in changed)
    return {
        "questions": baseline["questions"],
        "first_pass_correct": baseline["correct"],
        "with_suggestions": len(changed),
        "simulated_correct": baseline["correct"] + delta,
    }


def assess(folder: Path) -> dict:
    """Verify the original report, then rescore only plans with local category warnings."""
    summary = report(folder)
    if summary.get("suite") != "business-v1":
        raise ValueError("Expected a scored business-v1 run")
    trials, _ = prepare(
        summary["split"], Settings("http://127.0.0.1", "offline", ""), context=summary["context"]
    )
    raw = (folder / "predictions.jsonl").read_text(encoding="utf-8")
    if digest(raw) != summary["predictions_sha256"]:
        raise ValueError("Predictions changed after replay")
    cases = []
    for trial, line in zip(trials, raw.splitlines(), strict=True):
        case = _simulate(trial, Prediction.model_validate_json(line))
        if case is not None:
            cases.append(case)

    natural = [c for c in cases if c["phrasing"] != "technical"]
    technical = [c for c in cases if c["phrasing"] == "technical"]
    controls = summary["by_phrasing"].get("technical", {"questions": 0, "correct": 0})
    return {
        "scenario": "Simulated acceptance of all unique category suggestions. No user approval.",
        "suite": summary["suite"],
        "split": summary["split"],
        "context": summary["context"],
        "predictions_sha256": summary["predictions_sha256"],
        "overall": _counts(summary["overall"], cases),
        "natural": _counts(summary["natural"], natural),
        "technical": _counts(controls, technical),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.folder), indent=2, default=str))


if __name__ == "__main__":
    main()
