"""Independent references and release controls for the fresh follow-up set."""

import csv
import json
from datetime import date
from fractions import Fraction
from pathlib import Path

import pytest

from mini_llm_analytics import followup_eval as live
from mini_llm_analytics import followup_score as offline
from mini_llm_analytics import general_eval, table_planner
from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_score import expected_plan
from mini_llm_analytics.table_executor import execute_table

ROOT = Path("evals/followup-check-v1")
LOCAL = Settings("http://127.0.0.1:1234/v1", "fixture", "never-export-this")


def read_csv(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(enumerate(csv.DictReader(file), 1))


def test_reference_answers_from_raw_csv():
    """Compute each reference without consulting the application's filter code."""
    trays = read_csv("germination_trays")
    shows = read_csv("museum_exhibitions")
    full = [(i, r) for i, r in trays if r["light_level"] == "Full"]
    rye = [(i, r) for i, r in trays if r["crop"] == "Rye"]
    opened = [(i, r) for i, r in shows if date.fromisoformat(r["opening_date"]).year == 2025]
    popular = [
        (i, r)
        for i, r in shows
        if date.fromisoformat(r["closing_date"]).year == 2025 and int(r["visitor_count"]) > 200
    ]
    assert any(int(r["visitor_count"]) == 200 for _, r in shows)
    totals, counts = {}, {}
    for _, row in full:
        key = row["crop"]
        totals[key] = totals.get(key, 0) + int(row["seeds_sprouted"])
    for _, row in opened:
        key = row["gallery"]
        counts[key] = counts.get(key, 0) + 1
    expected = {
        "full-light-totals": (full, totals),
        "rye-average": (rye, Fraction(sum(int(row["seeds_sown"]) for _, row in rye), len(rye))),
        "gallery-tally": (opened, counts),
        "visitor-threshold": (popular, len(popular)),
    }
    trials, fp = live.prepare(LOCAL, live.CHECK)
    assert len(trials) == 8
    assert fp["cases_sha256"] == general_eval.digest((ROOT / "cases.jsonl").read_text("utf-8"))
    assert fp["protocol_sha256"] == general_eval.digest((ROOT / "protocol.md").read_text("utf-8"))
    assert {t.reference["id"] for t in trials if "op" in t.reference} == expected.keys()
    for trial in trials:
        ref = trial.reference
        if ref["id"] not in expected:
            continue
        selected, answer = expected[ref["id"]]
        result = execute_table(trial.table, expected_plan(trial))
        actual = {g.key: g.value for g in result.groups} if result.groups else result.value
        assert actual == answer == ref["value"]
        assert list(result.row_numbers) == [i for i, _ in selected] == ref["rows"]
        assert result.unit == ref.get("unit") and not result.excluded_rows


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    monkeypatch.setattr(general_eval, "RUNS", tmp_path)
    trials = live.prepare(LOCAL, live.CHECK)[0]

    def run(prompt, changes):
        sent = []

        def provider(config, system, content, name, schema, *, usage, max_tokens):
            trial = trials[len(sent)]
            ref = trial.reference
            payload = json.loads(content)
            assert set(payload) == {"question", "columns", "row_definition"}
            assert all(
                set(field) == {"id", "label", "type", "confirmed"} for field in payload["columns"]
            )
            assert payload["question"] == trial.request.question
            assert config == LOCAL and max_tokens == 768 and name == "table_decision"
            sent.append(content)
            usage.attempts.append(200)
            if ref["id"] in changes:
                return {"decision": changes[ref["id"]]}
            if "op" in ref:
                plan = expected_plan(trial).model_dump(mode="json", exclude={"revision"})
                if plan["operation"] == "count_rows":
                    del plan["column"]
                return {"decision": plan}
            op = "clarify" if ref["status"] == "clarification_required" else "unsupported"
            return {"decision": {"operation": op, "reason": ref["reason"]}}

        monkeypatch.setattr(table_planner, "request_decision", provider)
        folder = live.collect(LOCAL, prompt, suite=live.CHECK)
        assert len(sent) == 8
        manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        assert manifest["split"] == "check"
        assert manifest["suite"] == live.CHECK
        assert manifest["inputs_sha256"] == {
            t.reference["id"]: general_eval.digest(msg) for t, msg in zip(trials, sent, strict=True)
        }
        return folder

    return run


def test_recommendation_requires_improvement_without_losing_correct_decisions(simulated):
    decline = {"operation": "unsupported", "reason": "missing_data"}
    first = simulated("baseline", {"gallery-tally": decline})
    second = simulated("clarified", {})
    result = offline.compare(first, second)
    assert result["gained"] == ["gallery-tally"]
    assert result["first"]["review_audit"]["false_refusals"] == ["gallery-tally"]
    assert result["prompt_check"]["recommendation"] == "validate_further"
    assert "prompt_check" not in offline.compare(second, first)
    lost = simulated("clarified", {"full-light-totals": decline})
    diff = offline.compare(first, lost)
    assert diff["lost"] == ["full-light-totals"]
    assert diff["prompt_check"]["recommendation"] == "retain_baseline"


def test_reject_prompt_when_a_gain_hides_an_invented_answer(simulated):
    decline = {"operation": "unsupported", "reason": "missing_data"}
    first = simulated("baseline", {"full-light-totals": decline, "major-exhibitions": decline})
    wrong = {"operation": "count_rows", "filters": [], "group_by": None}
    second = simulated("clarified", {"major-exhibitions": wrong})
    result = offline.compare(first, second)
    assert result["gained"] == ["full-light-totals"] and not result["lost"]
    assert result["second"]["review_audit"]["wrong_plans_blocked"] == ["major-exhibitions"]
    assert not result["prompt_check"]["criteria"]["no_increase_in_raw_errors"]
    assert result["prompt_check"]["recommendation"] == "retain_baseline"


def test_check_refuses_a_mixed_protocol(simulated):
    folder = simulated("baseline", {})
    manifest = folder / "manifest.json"
    initial = json.loads(manifest.read_text("utf-8"))
    for name in ("split", "protocol_sha256", "cases_sha256", "tables_sha256", "inputs_sha256"):
        manifest.write_text(json.dumps({**initial, name: "other"}), encoding="utf-8")
        with pytest.raises(ValueError, match="inputs have changed"):
            offline.compare(folder)


def test_new_prompt_decision_requires_matching_runtimes_and_collection_order(simulated):
    candidate = simulated("clarified", {})
    baseline = simulated("baseline", {})
    with pytest.raises(ValueError, match="baseline before"):
        offline.compare(baseline, candidate)
    candidate = simulated("clarified", {})
    path = candidate / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "python": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Python version"):
        offline.compare(baseline, candidate)


def test_changed_review_code_cannot_reissue_a_release_recommendation(simulated):
    baseline = simulated("baseline", {})
    revised = simulated("clarified", {})
    for folder in (baseline, revised):
        manifest = folder / "manifest.json"
        data = json.loads(manifest.read_text("utf-8"))
        data["source_sha256"]["intent_checks.py"] = "previous"
        manifest.write_text(json.dumps(data), encoding="utf-8")
    report = offline.compare(baseline, revised)
    assert report["prompt_check"] == {
        "recommendation": "replay_only",
        "changed_sources": ["intent_checks.py"],
    }


def test_visible_wrong_result_prevents_a_recommendation_even_when_other_cases_improve(simulated):
    decline = {"operation": "unsupported", "reason": "missing_data"}
    # Neither name supplies the business rule for a good outcome.
    unsafe = {"operation": "max", "column": "c4", "filters": [], "group_by": None}
    blocked = {**unsafe, "column": "c3"}
    baseline = simulated("baseline", {"gallery-tally": decline, "good-germination": blocked})
    candidate = simulated("clarified", {"good-germination": unsafe})
    diff = offline.compare(baseline, candidate)
    assert diff["second"]["review_audit"]["wrong_nonempty_visible"] == ["good-germination"]
    assert diff["prompt_check"]["criteria"] == {
        "more_correct_after_review": True,
        "no_increase_in_raw_errors": True,
        "no_increase_in_visible_errors": False,
        "no_lost_decisions": True,
    }
    assert diff["prompt_check"]["recommendation"] == "retain_baseline"
