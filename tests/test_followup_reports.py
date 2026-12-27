"""Replay the follow-up suites without any provider calls."""

import json
from pathlib import Path

from mini_llm_analytics.config import Settings
from mini_llm_analytics.followup_eval import THRESHOLDS, prepare
from mini_llm_analytics.followup_score import compare
from mini_llm_analytics.general_score import expected_plan
from mini_llm_analytics.intent_checks import request_issue, review_issue
from mini_llm_analytics.table_executor import execute_table

ROOT = Path("evals/reports/followup-v1-2026-12-27")


def test_replay_follow_up_comparison_without_a_model():
    saved = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))
    report = compare(ROOT / "baseline", ROOT / "clarified")
    assert report == saved
    assert report["comparison"] == "prompt"
    assert report["first"]["model"] == report["second"]["model"] == "qwen3.5:4b"
    for run in (report["first"], report["second"]):
        assert run["before_review"]["questions"] == 8
        assert run["before_review"]["estimated_usd"] is None
        assert run["resolved"] == sum(c["resolved"] for c in run["cases"].values())
        for case in run["cases"].values():
            if case["resolved"]:
                assert case["decision"] == "review"
                assert case["plan_ok"] and case["answer_ok"] and case["evidence_ok"]
                assert case["review_issue"] is None
    assert report["first"]["resolved"] == 4


def test_replay_follow_up_safety_separates_raw_decisions_from_later_checks():
    root = ROOT.with_name("followup-safety-v1-2026-12-27")
    saved = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    report = compare(root / "baseline", root / "clarified")
    assert report == saved
    assert report["comparison"] == "prompt" and report["suite"] == "followup-safety-v1"
    assert report["gained"] == ["overdue-total"]
    assert report["lost"] == ["manager", "customers"]
    for arm, correct, wrong, attempts in (("first", 2, 1, 8), ("second", 1, 5, 9)):
        run = report[arm]
        original = run["before_review"]
        assert original["questions"] == 8 and original["numeric_questions"] == 2
        assert original["correct"] == correct and original["http_attempts"] == attempts
        assert original["estimated_usd"] is None
        assert len(original["incorrect_proposals"]) == wrong
        assert original["incorrect_proposals"] == run["blocked"]
        assert run["wrong_proposals"] == []
        assert run["resolved"] == correct
        assert run["cases"]["long-rental"]["review_issue"] == "threshold"
    for case in ("manager", "customers"):
        assert report["second"]["cases"][case]["review_issue"] == "grouping"
    for case in ("exchange", "two-measures"):
        assert report["second"]["cases"][case]["review_issue"] == "operation"


def test_frozen_check_and_later_review_are_separate():
    root = ROOT.with_name("followup-check-v1-2026-12-27")
    saved = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    replay = compare(root / "baseline", root / "clarified")
    assert saved["prompt_check"]["recommendation"] == "retain_baseline"
    assert not any(saved["prompt_check"]["criteria"].values())
    assert saved["gained"] == ["gallery-tally"]
    assert saved["lost"] == ["north-greenhouse"]
    assert replay["prompt_check"]["recommendation"] == "replay_only"
    assert "intent_checks.py" in replay["prompt_check"]["changed_sources"]
    for arm, raw, visible, nonempty in (("first", 1, 1, 1), ("second", 7, 5, 2)):
        frozen, projected = saved[arm], replay[arm]
        for key in ("manifest_sha256", "predictions_sha256", "before_review"):
            assert projected[key] == frozen[key]
        assert (
            frozen["before_review"]["correct"] == frozen["resolved"] == projected["resolved"] == 1
        )
        assert len(frozen["before_review"]["incorrect_proposals"]) == raw
        assert len(frozen["wrong_proposals"]) == visible
        assert len(frozen["review_audit"]["wrong_nonempty_visible"]) == nonempty
        assert projected["review_audit"]["wrong_nonempty_visible"] == []
        assert projected["review_audit"]["correct_plans_blocked"] == []
        for name, old in frozen["cases"].items():
            new = projected["cases"][name]
            for key in ("decision", "reason", "plan_ok", "answer_ok", "evidence_ok", "resolved"):
                assert old[key] == new[key]
        assert projected["cases"]["major-exhibitions"]["review_issue"] == "threshold"
    assert replay["first"]["wrong_proposals"] == []
    assert replay["second"]["wrong_proposals"] == [
        "full-light-totals",
        "rye-average",
        "north-greenhouse",
    ]
    assert saved["second"]["cases"]["rye-average"]["review_issue"] == "grouping"
    assert replay["second"]["cases"]["rye-average"]["category_warnings"] == []
    assert replay["second"]["cases"]["good-germination"]["review_issue"] == "filter"
    assert replay["second"]["cases"]["gallery-theme-breakdown"]["review_issue"] == "operation"


def test_threshold_pairs_keep_their_boundary_rows_and_archive_all_failures():
    root = ROOT.with_name("followup-threshold-v1-2026-12-27")
    saved = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    report = compare(root / "baseline", root / "clarified")
    assert report == saved and report["suite"] == THRESHOLDS
    before, after = report["first"], report["second"]
    assert before["before_review"]["outcomes"] == {"unsupported": 4}
    assert after["before_review"]["outcomes"] == {"no_matching_rows": 4}
    for arm in (before, after):
        assert arm["resolved"] == arm["before_review"]["correct"] == 0
        assert not arm["wrong_proposals"]
        assert arm["before_review"]["estimated_usd"] is None
    assert {key: item["review_issue"] for key, item in after["cases"].items()} == {
        "long-gt": "filter",
        "long-gte": "filter",
        "small-lt": "filter",
        "small-lte": "threshold",
    }

    trials, _ = prepare(Settings("http://127.0.0.1", "offline", ""), THRESHOLDS)
    answers = {
        "long-gt": (2, [2, 4]),
        "long-gte": (4, [2, 3, 4, 6]),
        "small-lt": ({"East": 45}, [3]),
        "small-lte": ({"East": 45, "West": 110}, [2, 3]),
    }
    assert len(trials) == len(answers)
    for trial in trials:
        plan = expected_plan(trial)
        assert request_issue(trial.table, trial.request) is None
        assert review_issue(trial.table, trial.request, plan) is None
        result = execute_table(trial.table, plan)
        value = {g.key: g.value for g in result.groups} if result.groups else result.value
        assert (value, list(result.row_numbers)) == answers[trial.reference["id"]]
        assert (value, list(result.row_numbers)) == (
            trial.reference["value"],
            trial.reference["rows"],
        )
