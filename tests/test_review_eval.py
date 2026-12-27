"""Separate changes in decision quality from the number of calculations withheld."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mini_llm_analytics import review_eval
from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_eval import prepare

REPORTS = Path("evals/reports")
CANDIDATE = REPORTS / "business-prompts-2026-12-27"
BASELINE = REPORTS / "business-v1-2026-12-27"


def test_intercepted_plans_are_not_automatically_correct(monkeypatch, capsys):
    folder = CANDIDATE / "dev-raw"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    summary = json.loads(before["summary.json"])
    trials, _ = prepare("dev", Settings("http://127.0.0.1", "offline", ""), context="raw")
    questions = {t.reference["id"]: t.request.question for t in trials}
    overrides = {
        questions["d01-plain"]: ("clarify", "scope"),  # Blocks a correct plan.
        questions["d02-plain"]: ("clarify", "scope"),  # Stops a bad plan without solving it.
        questions["d10-plain"]: ("clarify", "scope"),
        questions["d11-plain"]: ("unsupported", "operation"),
        questions["d12-plain"]: ("unsupported", "operation"),  # Wrong reason.
    }

    def simulate(table, request, plan):
        assert request.revision == table.revision == plan.revision
        if request.question in overrides:
            status, reason = overrides[request.question]
            return SimpleNamespace(code="test_issue", status=status, reason=reason)
        return None

    monkeypatch.setattr(review_eval, "request_issue", lambda *_: None)
    monkeypatch.setattr(review_eval, "review_issue", simulate)
    monkeypatch.setattr(sys, "argv", ["review_eval", str(folder)])
    review_eval.main()
    result = json.loads(capsys.readouterr().out)
    assert before == {p.name: p.read_bytes() for p in folder.iterdir()}
    assert result["predictions_sha256"] == summary["predictions_sha256"]
    counts = result["overall"]
    assert counts["first_pass_correct"] == summary["overall"]["correct"]
    assert counts["preflight"] == 0 and counts["post_model"] == len(overrides)
    assert counts["projected_correct"] == counts["first_pass_correct"] + 2 - 1
    assert counts["wrong_proposals_intercepted"] == 4
    assert counts["wrong_proposals_remaining"] == len(summary["incorrect_proposals"]) - 4
    assert counts["wrong_nonempty_intercepted"] == 1
    assert counts["correct_plans_blocked"] == 1
    assert counts["new_clarifications"] == 3 and counts["new_correct_clarifications"] == 1
    assert counts["new_refusals"] == 2 and counts["new_correct_refusals"] == 1
    assert result["technical"]["first_pass_correct"] == result["technical"]["projected_correct"]
    assert all(v == result["natural"][k] + result["technical"][k] for k, v in counts.items())
    changed = {r["id"]: r for r in result["cases"]}
    assert len(changed) == len(overrides)
    case = changed["d10-plain"]
    assert case["stage"] == "post_model"
    assert case["review_issue"] == "test_issue"
    assert case["first_pass"]["plan"]["operation"] == "sum"
    assert case["projected"] == {
        "status": "clarify",
        "reason": "scope",
        "plan": None,
        "outcome": "clarification_required",
        "correct": True,
    }
    assert not changed["d12-plain"]["projected"]["correct"]


def test_local_checks_skip_provider_refusals_and_clarifications(monkeypatch):
    monkeypatch.setattr(review_eval, "request_issue", lambda *_: None)
    monkeypatch.setattr(review_eval, "review_issue", lambda *_: pytest.fail("No plans to check"))
    result = review_eval.assess(BASELINE / "dev-raw")
    assert result["cases"] == []
    assert result["overall"]["first_pass_correct"] == result["overall"]["projected_correct"]


def test_preflight_saves_calls_even_when_it_matches_the_saved_decision(monkeypatch):
    trials, _ = prepare("dev", Settings("http://127.0.0.1", "offline", ""), context="confirmed")
    questions = {t.reference["id"]: t.request.question for t in trials}
    overrides = {
        questions["d01-plain"]: ("clarify", "scope"),
        questions["d10-plain"]: ("clarify", "scope"),
        questions["d12-plain"]: ("unsupported", "missing_data"),
        questions["d12-technical"]: ("unsupported", "operation"),
    }

    def preflight(table, request):
        if request.question in overrides:
            status, reason = overrides[request.question]
            return SimpleNamespace(code="test_issue", status=status, reason=reason)
        return None

    def review(table, request, plan):
        assert request.question not in overrides
        return None

    monkeypatch.setattr(review_eval, "request_issue", preflight)
    monkeypatch.setattr(review_eval, "review_issue", review)
    result = review_eval.assess(BASELINE / "dev-confirmed")
    counts = result["overall"]
    assert counts["preflight"] == 4 and counts["post_model"] == 0
    assert counts["correct_decisions_lost"] == 1 and counts["correct_plans_blocked"] == 0
    assert counts["newly_correct"] == 1 and counts["new_correct_refusals"] == 0
    assert counts["projected_correct"] == counts["first_pass_correct"]
    assert all(c["stage"] == "preflight" for c in result["cases"])

    # The same preflight rule applies before an error or a correct plan from a different prompt.
    result = review_eval.assess(CANDIDATE / "dev-confirmed")
    changed = {r["id"]: r for r in result["cases"]}
    assert result["overall"]["preflight"] == 4
    assert result["overall"]["correct_plans_blocked"] == 1
    assert changed["d10-plain"]["first_pass"]["status"] == "invalid_response"
    assert changed["d10-plain"]["projected"]["correct"]
    assert result["overall"]["new_correct_clarifications"] == 1


@pytest.mark.parametrize("context", ["confirmed", "raw"])
def test_real_review_counts_reconcile_with_archived_run(context):
    folder = CANDIDATE / f"dev-{context}"
    result = review_eval.assess(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    counts = result["overall"]
    assert counts["questions"] == summary["overall"]["questions"]
    assert counts["first_pass_correct"] == summary["overall"]["correct"]
    assert counts["wrong_proposals_intercepted"] + counts["wrong_proposals_remaining"] == len(
        summary["incorrect_proposals"]
    )
    assert counts["projected_correct"] == (
        counts["first_pass_correct"]
        + counts["new_correct_clarifications"]
        + counts["new_correct_refusals"]
        - counts["correct_decisions_lost"]
    )


def test_review_rejects_other_suites_and_input_drift(monkeypatch):
    with pytest.raises(ValueError, match="business-v1"):
        review_eval.assess(REPORTS / "general-2026-12-25" / "dev")

    def changed_inputs(*args, **kwargs):
        trials, hashes = prepare(*args, **kwargs)
        return trials, {**hashes, "cases_sha256": "changed"}

    monkeypatch.setattr(review_eval, "prepare", changed_inputs)
    with pytest.raises(ValueError, match="changed after replay"):
        review_eval.assess(CANDIDATE / "dev-confirmed")
