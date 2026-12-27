"""Replay both recorded prompts against the same approved synthetic inputs."""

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
