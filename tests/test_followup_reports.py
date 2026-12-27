"""Replay the answerable and safety suites without any provider calls."""

import json
from pathlib import Path

from mini_llm_analytics.followup_score import compare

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
