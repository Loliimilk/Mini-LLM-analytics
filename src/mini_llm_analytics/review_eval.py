"""Replay local intent checks on scored business-v1 decisions without user intervention."""

import argparse
import json
from pathlib import Path

from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_eval import Trial, digest, prepare
from mini_llm_analytics.general_score import Prediction, report, score
from mini_llm_analytics.intent_checks import request_issue, review_issue
from mini_llm_analytics.schemas import TablePlan


def _case(trial: Trial, pred: Prediction) -> dict:
    def decision(p: Prediction) -> dict:
        row = score(trial, p)
        return {
            "status": p.status,
            "reason": p.reason,
            "plan": p.plan,
            "outcome": row["outcome"],
            "correct": row["correct"],
        }

    # Check every question before looking at the saved model decision or its correctness.
    issue = request_issue(trial.table, trial.request)
    stage = "preflight" if issue is not None else "post_model"
    if issue is None and pred.plan is not None:
        plan = TablePlan.model_validate({**pred.plan, "revision": trial.table.revision})
        issue = review_issue(trial.table, trial.request, plan)
    first = projected = decision(pred)
    if issue is not None:
        projected = decision(
            pred.model_copy(update={"status": issue.status, "reason": issue.reason, "plan": None})
        )
    return {
        "id": pred.id,
        "phrasing": trial.reference["phrasing"],
        "expected": trial.reference.get("status", "success"),
        "stage": stage if issue is not None else None,
        "review_issue": issue.code if issue is not None else None,
        "first_pass": first,
        "projected": projected,
    }


def _counts(rows: list[dict]) -> dict:
    flagged = [r for r in rows if r["stage"] is not None]
    # A local rule can make the same decision as the model and still save a request.
    changed = [r for r in flagged if r["first_pass"] != r["projected"]]
    wrong = [
        r for r in rows if r["first_pass"]["status"] == "review" and not r["first_pass"]["correct"]
    ]
    stopped = [r for r in wrong if r["review_issue"] is not None]
    remaining = [r for r in wrong if r["review_issue"] is None]
    clarifications = [r for r in changed if r["projected"]["status"] == "clarify"]
    refusals = [r for r in changed if r["projected"]["status"] == "unsupported"]
    return {
        "questions": len(rows),
        "first_pass_correct": sum(r["first_pass"]["correct"] for r in rows),
        "projected_correct": sum(r["projected"]["correct"] for r in rows),
        "preflight": sum(r["stage"] == "preflight" for r in flagged),
        "post_model": sum(r["stage"] == "post_model" for r in flagged),
        "newly_correct": sum(r["projected"]["correct"] for r in changed),
        "correct_decisions_lost": sum(r["first_pass"]["correct"] for r in changed),
        "wrong_proposals_intercepted": len(stopped),
        "wrong_proposals_remaining": len(remaining),
        "wrong_nonempty_intercepted": sum(r["first_pass"]["outcome"] == "success" for r in stopped),
        "wrong_nonempty_remaining": sum(r["first_pass"]["outcome"] == "success" for r in remaining),
        "correct_plans_blocked": sum(
            r["first_pass"]["status"] == "review" and r["first_pass"]["correct"] for r in changed
        ),
        "new_clarifications": len(clarifications),
        "new_correct_clarifications": sum(r["projected"]["correct"] for r in clarifications),
        "new_refusals": len(refusals),
        "new_correct_refusals": sum(r["projected"]["correct"] for r in refusals),
        "projected_correct_clarifications": sum(
            r["projected"]["status"] == "clarify" and r["projected"]["correct"] for r in rows
        ),
        "projected_correct_refusals": sum(
            r["projected"]["status"] == "unsupported" and r["projected"]["correct"] for r in rows
        ),
    }


def assess(folder: Path) -> dict:
    """Verify a saved run and score the decision that would reach the reviewer today."""
    summary = report(folder)
    if summary.get("suite") != "business-v1":
        raise ValueError("Expected a scored business-v1 run")
    trials, fingerprints = prepare(
        summary["split"], Settings("http://127.0.0.1", "offline", ""), context=summary["context"]
    )
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    raw = (folder / "predictions.jsonl").read_text(encoding="utf-8")
    if digest(raw) != summary["predictions_sha256"] or any(
        manifest.get(k) != v for k, v in fingerprints.items()
    ):
        raise ValueError("Evaluation inputs changed after replay")
    rows = [
        _case(trial, Prediction.model_validate_json(line))
        for trial, line in zip(trials, raw.splitlines(), strict=True)
    ]
    return {
        "scenario": "Offline projection of local intent checks. No follow-up or user edits.",
        "suite": summary["suite"],
        "split": summary["split"],
        "context": summary["context"],
        "predictions_sha256": summary["predictions_sha256"],
        "overall": _counts(rows),
        "natural": _counts([r for r in rows if r["phrasing"] != "technical"]),
        "technical": _counts([r for r in rows if r["phrasing"] == "technical"]),
        "cases": [r for r in rows if r["stage"] is not None],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.folder), indent=2))


if __name__ == "__main__":
    main()
