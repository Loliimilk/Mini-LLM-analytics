"""Check follow-up controls, scoring and transport isolation without a provider."""

import json
import sys
from dataclasses import replace

import pytest

from mini_llm_analytics import followup_eval as live
from mini_llm_analytics import followup_score as offline
from mini_llm_analytics import general_eval, table_planner
from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_score import expected_plan
from mini_llm_analytics.planner import PlannerError
from mini_llm_analytics.table_planner import Decision, model_input

LOCAL = Settings("http://127.0.0.1:1234/v1", "fixture", "never-export-this")
SECOND = replace(LOCAL, model="qwen3-test")


def reference(trial):
    plan = expected_plan(trial).model_dump(mode="json", exclude={"revision"})
    if plan["operation"] == "count_rows":
        del plan["column"]
    return plan


def test_scripted_choices_reproduce_the_prior_approved_inputs():
    old = live.TABLES["orders"].with_name("clarifications.jsonl")
    records = [json.loads(line) for line in old.read_text(encoding="utf-8").splitlines()]
    trials, fingerprints = live.prepare(LOCAL)
    assert len(trials) == 8
    assert fingerprints == live.prepare(SECOND)[1]
    for trial, prior in zip(trials[:4], records, strict=True):
        assert trial.reference["id"] == prior["id"]
        request = trial.request.model_dump(exclude_none=True)
        for key in ("columns", "focus", "row_definition"):
            assert request[key] == prior[key]
        assert request["question"] == prior["follow_up"]
        assert trial.reference["question"] == prior["question"]
    assert table_planner.SYSTEM == live.PROMPTS["baseline"].read_text(encoding="utf-8").rstrip()


def test_threshold_suite_cannot_send_an_unresolved_limit(tmp_path, monkeypatch):
    root = live.ROOT.with_name(live.THRESHOLDS)
    case = json.loads((root / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    case["choices"].pop()
    monkeypatch.setattr(live, "ROOT", tmp_path / live.SUITE)
    monkeypatch.setattr(live, "collect_trials", lambda *a, **k: pytest.fail())
    target = tmp_path / live.THRESHOLDS
    target.mkdir()
    (target / "cases.jsonl").write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(ValueError, match="still requires local clarification"):
        live.collect(LOCAL, "baseline", suite=live.THRESHOLDS)


@pytest.mark.parametrize(
    ("suite", "prompt"),
    [
        (live.SUITE, "defined"),
        (live.CHECK, "bounded"),
        (live.THRESHOLD_CHECK, "clarified"),
        (live.THRESHOLD_CHECK, "defined"),
    ],
)
def test_threshold_prompt_is_scoped_before_collection(monkeypatch, suite, prompt):
    monkeypatch.setattr(live, "collect_trials", lambda *a, **k: pytest.fail())
    with pytest.raises(ValueError, match="threshold"):
        live.collect(LOCAL, prompt, suite=suite)


def test_invalid_scripts_stop_before_the_first_request(tmp_path, monkeypatch):
    line = (live.ROOT / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0]
    monkeypatch.setattr(live, "ROOT", tmp_path)
    monkeypatch.setattr(live, "collect_trials", lambda *a, **k: pytest.fail())
    for data, message in (
        ("", "Empty"),
        (line + "\n" + line, "case ID"),
        (line.replace('"vehicles"', '"private.csv"'), "Unknown table"),
        (line.replace('"date_field"', '"measure"'), "local clarification"),
    ):
        (tmp_path / "cases.jsonl").write_text(data, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            live.collect(LOCAL, "baseline")


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(general_eval, "RUNS", tmp_path)

    def run(prompt="baseline", settings=LOCAL, changes=None, rates=None, suite=live.SUITE):
        trials = live.prepare(LOCAL, suite)[0]
        calls = []

        def provider(config, system, content, name, schema, *, usage, max_tokens):
            trial = trials[len(calls)]
            payload = json.loads(content)
            assert payload == model_input(trial.table, trial.request)
            assert set(payload) == {"question", "columns", "row_definition"}
            assert schema == Decision.model_json_schema() and max_tokens == 768
            assert name == "table_decision"
            calls.append((system, content))
            key = trial.reference["id"]
            update = (changes or {}).get(key)
            if update == "timeout":
                usage.attempts.extend([None, None])
                raise PlannerError("timeout")
            usage.attempts.append(200)
            usage.input_tokens, usage.output_tokens = 20, 10
            return {"decision": update or reference(trial)}

        monkeypatch.setattr(table_planner, "request_decision", provider)
        folder = live.collect(settings, prompt, rates, suite=suite)
        assert len(calls) == len(trials)
        for path in folder.iterdir():
            data = path.read_text(encoding="utf-8")
            assert settings.api_key not in data and settings.url not in data
            assert '"revision"' not in data and '"focus"' not in data
        return folder, calls

    return run


def test_limit_prompts(runner):
    """Vary the system message while keeping the approved questions fixed."""
    suite = live.THRESHOLD_CHECK
    decline = {"operation": "unsupported", "reason": "missing_data"}
    refusals = {
        "small-shipments-minimum-per-region-and-carrier": {
            "operation": "unsupported",
            "reason": "operation",
        },
        "large-workshops-with-childcare": decline,
    }
    misses = {"large-shipments-by-delivery-year": decline, "short-workshops-average": decline}
    first, a = runner(suite=suite, changes=refusals | misses)
    second, b = runner("bounded", suite=suite, changes=refusals)
    assert len(a) == len(b) == 6
    for (original, question), (candidate, revised) in zip(a, b, strict=True):
        assert original == table_planner.SYSTEM != candidate
        assert candidate == live.prompt_text(live.THRESHOLDS, "bounded")
        assert question == revised
        assert "Only include rows where" in json.loads(question)["question"]
    manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"] == "check"
    assert manifest["protocol_sha256"] == live.prepare(LOCAL, suite)[1]["protocol_sha256"]
    assert manifest["prompt_sha256"] == general_eval.digest(b[0][0])
    assert offline.compare(first, second)["prompt_check"]["recommendation"] == "validate_further"

    # A gain can hide a refusal for the wrong reason, or too few correct calculations.
    for changes, failed in (
        ({"small-shipments-minimum-per-region-and-carrier": decline}, "both_refusals"),
        (misses, "correct_calculations"),
    ):
        worse, _ = runner("bounded", suite=suite, changes=refusals | changes)
        check = offline.compare(first, worse)["prompt_check"]
        assert check["recommendation"] == "retain_baseline"
        assert not check["criteria"][failed]

    # An extra filter that changes the population must fail even if both prompts do it.
    trials = live.prepare(LOCAL, suite)[0]
    average = reference(next(t for t in trials if t.reference.get("op") == "average"))
    average["filters"].append({"column": "c4", "operator": "eq", "value": "Design"})
    error = {"short-workshops-average": average}
    original, _ = runner(suite=suite, changes=refusals | misses | error)
    revised, _ = runner("bounded", suite=suite, changes=refusals | error)
    check = offline.compare(original, revised)["prompt_check"]
    assert check["criteria"]["correct_calculations"]
    assert check["criteria"]["no_increase_in_visible_errors"]
    assert not check["criteria"]["no_visible_errors"]
    assert check["recommendation"] == "retain_baseline"


def test_safety_suite_requires_the_right_reason_and_keeps_model_errors_visible(runner):
    decisions = {
        "large-orders": {"operation": "clarify", "reason": "scope"},
        "long-rental": {"operation": "clarify", "reason": "scope"},
        "manager": {"operation": "unsupported", "reason": "missing_data"},
        "customers": {"operation": "unsupported", "reason": "missing_data"},
        "exchange": {"operation": "unsupported", "reason": "operation"},
        "two-measures": {"operation": "unsupported", "reason": "operation"},
    }
    good, calls = runner(changes=decisions, suite=live.SAFETY)
    assert json.loads(calls[0][1])["question"].endswith(
        "Use start_date for the time period. Use used_days as the measure."
    )
    assert json.loads(calls[1][1])["question"].endswith(
        "Only include rows where due_date is before 2025-01-06. "
        'Only include rows where status is "Open". Use used_days as the measure.'
    )
    decisions["exchange"] = decisions["manager"]
    decisions["long-rental"] = {
        "operation": "count_rows",
        "filters": [
            {"column": "c2", "operator": "gte", "value": "2025-01-01"},
            {"column": "c2", "operator": "lt", "value": "2026-01-01"},
        ],
        "group_by": None,
    }
    bad, _ = runner("clarified", changes=decisions, suite=live.SAFETY)
    report = offline.compare(good, bad)
    assert report["first"]["resolved"] == 8
    assert report["first"]["before_review"]["correct_plans"] == 2
    assert report["second"]["blocked"] == ["long-rental"]
    assert report["second"]["resolved"] == 6
    assert report["lost"] == ["long-rental", "exchange"]
    assert not report["new_wrong_proposals"]
    normal, _ = runner()
    with pytest.raises(ValueError, match="same suite"):
        offline.compare(normal, good)
    with pytest.raises(ValueError, match="Unknown follow-up suite"):
        live.prepare(LOCAL, "../other")


def test_replay_and_compare_controlled_runs(runner, monkeypatch, capsys):
    baseline, a = runner()
    clarified, b = runner("clarified")
    second, c = runner(settings=SECOND)
    assert a == c
    for first, last in zip(a, b, strict=True):
        assert first[0] != last[0] and first[1] == last[1]
    monkeypatch.setattr(table_planner, "request_decision", lambda *a, **k: pytest.fail())
    report = offline.compare(baseline)
    assert report["resolved"] == 8
    assert not report["blocked"] and not report["wrong_proposals"]
    assert report["before_review"]["estimated_usd"] is None
    assert offline.compare(baseline, clarified)["comparison"] == "prompt"
    assert offline.compare(baseline, second)["comparison"] == "model"
    with pytest.raises(ValueError, match="distinct runs"):
        offline.compare(baseline, baseline)
    with pytest.raises(ValueError, match="only the model"):
        offline.compare(clarified, second)
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["followup_score", str(baseline)])
    offline.main()
    assert json.loads(capsys.readouterr().out) == report


def test_same_value_wrong_evidence_and_unresolved_questions(runner):
    trials, _ = live.prepare(LOCAL)
    wrong = reference(trials[2])
    # An unrequested, valid category can still reach review.
    wrong["filters"].append({"column": "c2", "operator": "eq", "value": "Forma"})
    errors = {
        "sale": reference(trials[1]),
        "balance": wrong,
        "due": {"operation": "clarify", "reason": "date_field"},
        "usage": {"operation": "unsupported", "reason": "missing_data"},
        "net": "timeout",
    }
    bad, _ = runner(changes=errors)
    good, _ = runner("clarified")
    result = offline.compare(bad, good)
    first = result["first"]
    sale = first["cases"]["sale"]
    assert sale["answer_ok"] and not sale["plan_ok"] and not sale["evidence_ok"]
    assert first["blocked"] == ["sale"] and not sale["resolved"]
    assert first["wrong_proposals"] == ["balance"]
    assert first["resolved"] == 3
    assert result["gained"] == [k for k in first["cases"] if k in errors]
    assert first["before_review"]["technical_failures"] == 1
    assert first["before_review"]["http_attempts"] == 9
    reverse = offline.compare(good, bad)
    assert reverse["lost"] == result["gained"]
    assert reverse["new_wrong_proposals"] == ["balance"]


def test_refuse_mixed_or_incomplete_runs(runner):
    first, _ = runner()
    second, _ = runner("clarified")
    path = second / "manifest.json"
    initial = json.loads(path.read_text(encoding="utf-8"))
    for field in ("inputs_sha256", "schema_sha256", "prompt_sha256", "source_sha256"):
        path.write_text(json.dumps({**initial, field: "changed"}), encoding="utf-8")
        with pytest.raises(ValueError):
            offline.compare(first, second)
    path.write_text(json.dumps(initial), encoding="utf-8")
    (second / "predictions.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete"):
        offline.compare(first, second)


def test_price_comparisons_require_matched_rates_for_the_same_model(runner):
    priced, _ = runner(rates=(1.0, 3.0))
    other, _ = runner("clarified", rates=(2.0, 3.0))
    assert offline.compare(priced)["before_review"]["estimated_usd"] == pytest.approx(0.0004)
    with pytest.raises(ValueError, match="matching token rates"):
        offline.compare(priced, other)
    path = other / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["usd_per_million_input_output"] = [-1, 0]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid token rates"):
        offline.compare(other)
    manifest["usd_per_million_input_output"] = [1.0, 2.0]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="cost estimate"):
        offline.compare(other)


def test_reject_remote_calls_invalid_rates_and_unrecognized_prompts(monkeypatch):
    monkeypatch.setattr(live, "collect_trials", lambda *a, **kw: pytest.fail())
    remote = replace(LOCAL, url="https://example.com/v1")
    with pytest.raises(ValueError, match="local endpoint"):
        live.collect(remote, "baseline")
    with pytest.raises(ValueError, match="prompt"):
        live.collect(LOCAL, "../other")
    with pytest.raises(ValueError, match="Rates"):
        live.collect(LOCAL, "baseline", (0.0, float("nan")))
    monkeypatch.setattr(live, "load_settings", lambda: remote)
    monkeypatch.setattr(sys, "argv", ["followup_eval", "--prompt", "clarified"])
    with pytest.raises(SystemExit):
        live.main()
