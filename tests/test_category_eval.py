"""Audit hypothetical local edits separately from first-pass model performance."""

import json
import sys
from pathlib import Path

import pytest

from mini_llm_analytics import category_eval
from mini_llm_analytics.category_checks import CategoryCheck
from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_eval import prepare
from mini_llm_analytics.general_score import Prediction

ARCHIVE = Path("evals/reports/business-v1-2026-12-27")


@pytest.mark.replay
def test_replay_simulated_acceptance_leaves_first_pass_untouched(monkeypatch, capsys):
    folder = ARCHIVE / "dev-confirmed"
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    monkeypatch.setattr(sys, "argv", ["category_eval", str(folder)])
    category_eval.main()
    result = json.loads(capsys.readouterr().out)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert "Simulated" in result["scenario"]
    assert result["overall"] == {
        "questions": 36,
        "first_pass_correct": 9,
        "with_suggestions": 3,
        "simulated_correct": 12,
    }
    assert result["natural"]["first_pass_correct"] == 2
    assert result["natural"]["simulated_correct"] == 5
    assert (
        result["technical"]["first_pass_correct"] == result["technical"]["simulated_correct"] == 7
    )
    first, second, third = result["cases"]
    assert [first["id"], second["id"], third["id"]] == [
        "d06-plain",
        "d06-conversational",
        "d08-plain",
    ]
    assert first["checks"] == [{"index": 2, "status": "suggestion", "candidate": "Unpaid"}]
    original, edited = first["first_pass"], first["simulated"]
    assert original["plan"]["filters"][2]["value"] == "unpaid"
    assert edited["plan"]["filters"][2]["value"] == "Unpaid"
    assert not original["correct"] and original["observed"]["rows"] == []
    assert edited["correct"] and edited["observed"]["rows"] == [1, 4, 5, 7, 8]
    assert edited["observed"]["value"] == 4


@pytest.mark.replay
def test_no_proposals_no_extra_credit():
    result = category_eval.assess(ARCHIVE / "dev-raw")
    assert result["cases"] == []
    assert result["overall"]["first_pass_correct"] == result["overall"]["simulated_correct"] == 2


def test_other_suites_are_rejected():
    with pytest.raises(ValueError, match="business-v1"):
        category_eval.assess(ARCHIVE.parent / "general-2026-12-25" / "dev")


@pytest.mark.parametrize("status", ["ambiguous", "unmatched"])
def test_warnings_do_not_authorize_an_edit(status, monkeypatch):
    folder = ARCHIVE / "dev-confirmed"
    trials, _ = prepare("dev", Settings("http://127.0.0.1", "offline", ""), context="confirmed")
    trial = next(t for t in trials if t.reference["id"] == "d06-plain")
    records = (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    pred = next(p for p in map(Prediction.model_validate_json, records) if p.id == "d06-plain")
    checks = [CategoryCheck(index=2, status=status)]
    monkeypatch.setattr(category_eval, "category_checks", lambda table, plan: checks)
    assert category_eval._simulate(trial, pred)["simulated"] is None

    # A second suggestion may be accepted, but it does not fix a separate incorrect condition.
    pred.plan["filters"].append({"column": "c4", "operator": "eq", "value": "UNPAID"})
    checks.append(CategoryCheck(index=3, status="suggestion", candidate="Unpaid"))
    result = category_eval._simulate(trial, pred)
    assert result["simulated"]["plan"]["filters"][2]["value"] == "unpaid"
    assert result["simulated"]["plan"]["filters"][3]["value"] == "Unpaid"
    assert pred.plan["filters"][3]["value"] == "UNPAID"
    assert not result["simulated"]["correct"]
