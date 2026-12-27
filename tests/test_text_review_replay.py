"""Replay voluntary spelling edits on synthetic follow-ups without a provider."""

import json
from pathlib import Path

import pytest

from mini_llm_analytics.category_checks import text_checks, text_spelling
from mini_llm_analytics.config import Settings
from mini_llm_analytics.followup_eval import CHECK, prepare
from mini_llm_analytics.followup_score import compare
from mini_llm_analytics.general_eval import digest
from mini_llm_analytics.general_score import Prediction, score
from mini_llm_analytics.schemas import TablePlan

ROOT = Path("evals/reports/followup-check-v1-2026-12-27")


def simulate(table, prediction):
    """Accept every available spelling without access to the expected answer."""
    plan = TablePlan(revision=table.revision, **prediction.plan)
    warnings = text_checks(table, plan)
    edited = prediction.model_copy(deep=True)
    for warning in warnings:
        if warning.status == "available":
            condition = plan.filters[warning.index]
            spelling = text_spelling(table, condition.column, condition.value)
            assert spelling is not None
            edited.plan["filters"][warning.index]["value"] = spelling
    return [w.status for w in warnings], edited


@pytest.mark.replay
def test_text_review_on_both_archived_prompts():
    frozen = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))
    replay = compare(ROOT / "baseline", ROOT / "clarified")
    trials, _ = prepare(Settings("http://127.0.0.1", "offline", ""), CHECK)
    assert len(trials) == 8
    for arm, folder in (("first", "baseline"), ("second", "clarified")):
        run = replay[arm]
        for key in ("manifest_sha256", "predictions_sha256", "before_review"):
            assert run[key] == frozen[arm][key]
        raw = (ROOT / folder / "predictions.jsonl").read_text(encoding="utf-8")
        assert digest(raw) == run["predictions_sha256"]
        resolved = {key for key, case in run["cases"].items() if case["resolved"]}
        flagged, changes = {}, {}
        visible = 0
        for trial, line in zip(trials, raw.splitlines(), strict=True):
            prediction = Prediction.model_validate_json(line)
            if prediction.plan is None or run["cases"][prediction.id]["review_issue"]:
                continue
            visible += 1
            warnings, edited = simulate(trial.table, prediction)
            if warnings:
                flagged[prediction.id] = warnings
            if edited.plan != prediction.plan:
                changes[prediction.id] = score(trial, prediction), score(trial, edited)

        assert len(resolved) == run["resolved"] == 1
        simulated = resolved.difference(changes)
        simulated.update(key for key, (_, after) in changes.items() if after["correct"])
        if folder == "baseline":
            assert visible == 0 and not flagged and not changes
            assert simulated == resolved == {"north-greenhouse"}
            continue
        assert visible == 4 and resolved == {"gallery-tally"}
        assert flagged == {
            "full-light-totals": ["unmatched", "unmatched"],
            "rye-average": ["available"],
            "north-greenhouse": ["unmatched", "unmatched"],
        }
        assert set(changes) == {"rye-average"}
        before, after = changes["rye-average"]
        for key in ("plan_ok", "answer_ok", "evidence_ok", "correct"):
            assert not before[key] and after[key]
        assert before["outcome"] == "no_matching_rows"
        assert after["observed"] == {"value": 72, "rows": [3, 6, 7], "excluded": [], "unit": None}
        assert simulated == {"gallery-tally", "rye-average"}
