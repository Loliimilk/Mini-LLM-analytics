"""Replay the follow-up suites without any provider calls."""

import json
from pathlib import Path

import pytest

from mini_llm_analytics.config import Settings
from mini_llm_analytics.followup_eval import THRESHOLD_CHECK, THRESHOLDS, prepare
from mini_llm_analytics.followup_score import compare
from mini_llm_analytics.general_score import expected_plan
from mini_llm_analytics.intent_checks import request_issue, review_issue
from mini_llm_analytics.table_executor import execute_table

ROOT = Path("evals/reports/followup-v1-2026-12-27")
SAFETY = ROOT.with_name("followup-safety-v1-2026-12-27")
CHECK = ROOT.with_name("followup-check-v1-2026-12-27")
THRESHOLD_RUN = ROOT.with_name("followup-threshold-v1-2026-12-27")
LIMITS = ROOT.with_name("threshold-planning-2026-12-27")


def replay_predictions(root, *runs):
    return pytest.mark.replay(*(root / run / "predictions.jsonl" for run in runs))


@replay_predictions(ROOT, "baseline", "clarified")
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


@replay_predictions(SAFETY, "baseline", "clarified")
def test_replay_follow_up_safety_separates_raw_decisions_from_later_checks():
    saved = json.loads((SAFETY / "comparison.json").read_text(encoding="utf-8"))
    report = compare(SAFETY / "baseline", SAFETY / "clarified")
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


@replay_predictions(CHECK, "baseline", "clarified")
def test_frozen_check_and_later_review_are_separate():
    saved = json.loads((CHECK / "comparison.json").read_text(encoding="utf-8"))
    replay = compare(CHECK / "baseline", CHECK / "clarified")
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


@replay_predictions(THRESHOLD_RUN, "baseline", "clarified")
def test_threshold_pairs_keep_their_boundary_rows_and_archive_all_failures():
    saved = json.loads((THRESHOLD_RUN / "comparison.json").read_text(encoding="utf-8"))
    report = compare(THRESHOLD_RUN / "baseline", THRESHOLD_RUN / "clarified")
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


@replay_predictions(LIMITS, "development", "revised")
def test_numeric_prompt_development_preserves_the_original_user_inputs():
    old = THRESHOLD_RUN / "baseline"
    original = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    for folder, prompt, correct in (("development", "defined", 2), ("revised", "bounded", 4)):
        run = LIMITS / folder
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        changes = {key for key, value in original.items() if manifest[key] != value}
        assert changes == {"started_utc", "prompt", "prompt_sha256", "source_sha256"}
        result = compare(run)
        assert result == json.loads((LIMITS / f"{folder}.json").read_text(encoding="utf-8"))
        assert result["prompt"] == prompt and result["resolved"] == correct
        assert not result["wrong_proposals"]
        assert result["blocked"] == (["long-gt", "long-gte"] if correct == 2 else [])


@replay_predictions(LIMITS, "baseline", "bounded")
def test_threshold_check_uses_the_revised_instruction_and_an_independent_case_set():
    result = compare(LIMITS / "baseline", LIMITS / "bounded")
    saved = json.loads((LIMITS / "comparison.json").read_text(encoding="utf-8"))
    assert result["suite"] == saved["suite"] == THRESHOLD_CHECK
    assert saved["prompt_check"]["recommendation"] == "retain_baseline"
    assert not saved["prompt_check"]["criteria"]["both_refusals"]
    assert not saved["prompt_check"]["criteria"]["no_increase_in_raw_errors"]
    assert result["prompt_check"]["recommendation"] == "replay_only"
    assert "intent_checks.py" in result["prompt_check"]["changed_sources"]
    dev = json.loads((LIMITS / "revised" / "manifest.json").read_text(encoding="utf-8"))
    check = json.loads((LIMITS / "bounded" / "manifest.json").read_text(encoding="utf-8"))
    for key in ("model", "prompt_sha256", "schema_sha256", "source_sha256"):
        assert dev[key] == check[key]
    assert dev["tables_sha256"].keys().isdisjoint(check["tables_sha256"])
    assert dev["inputs_sha256"].keys().isdisjoint(check["inputs_sha256"])
    assert dev["started_utc"] < check["started_utc"]
    dropped = "large-workshops-with-childcare"
    ungrouped = "small-shipments-minimum-per-region-and-carrier"
    for arm, correct, errors in (("first", 2, [dropped]), ("second", 4, [ungrouped, dropped])):
        original, replay = saved[arm], result[arm]
        for key in ("manifest_sha256", "predictions_sha256", "before_review", "resolved"):
            assert original[key] == replay[key]
        counts = original["before_review"]
        assert counts["questions"] == 6 and counts["numeric_questions"] == 4
        assert counts["refusals"] == {"questions": 2, "correct": 0}
        assert counts["correct"] == counts["correct_plans"] == replay["resolved"] == correct
        assert counts["estimated_usd"] is None
        assert counts["incorrect_proposals"] == original["wrong_proposals"] == errors
        assert replay["review_audit"]["wrong_plans_blocked"] == errors
        assert not replay["review_audit"]["correct_plans_blocked"]
        assert replay["wrong_proposals"] == []
        assert replay["cases"][dropped]["review_issue"] == "filter"
    assert result["second"]["cases"][ungrouped]["review_issue"] == "operation"
