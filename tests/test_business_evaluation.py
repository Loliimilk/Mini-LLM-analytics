"""Check business scoring and context isolation without any model calls."""

import json
import sys
from dataclasses import replace

import pytest

from mini_llm_analytics import general_eval as live
from mini_llm_analytics import general_score as offline
from mini_llm_analytics import table_planner
from mini_llm_analytics.config import Settings
from mini_llm_analytics.table_planner import Proposal, model_input

LOCAL = Settings("http://127.0.0.1:1234/v1", "fixture", "private-key")


def reference_prediction(trial):
    ref = trial.reference
    choices = {"clarification_required": "clarify", "unsupported": "unsupported"}
    plan = None
    if "op" in ref:
        plan = offline.expected_plan(trial).model_dump(mode="json", exclude={"revision"})
    return offline.Prediction(
        id=ref["id"],
        table=ref["table"],
        status=choices.get(ref.get("status"), "review"),
        reason=ref.get("reason"),
        plan=plan,
        attempts=[200],
        latency_ms=1,
        input_tokens=None,
        output_tokens=None,
        estimated_usd=None,
    )


@pytest.mark.parametrize(("split", "count"), [("dev", 36), ("check", 24)])
def test_reference_plans_and_context_isolation(split, count):
    raw, a = live.prepare(split, LOCAL, context="raw")
    confirmed, b = live.prepare(split, LOCAL, context="confirmed")
    assert len(raw) == len(confirmed) == count
    for key in ("profiles_sha256", "cases_sha256", "tables_sha256"):
        assert a[key] == b[key]
    assert a["inputs_sha256"].keys() == b["inputs_sha256"].keys()
    assert all(value != b["inputs_sha256"][k] for k, value in a["inputs_sha256"].items())
    for first, second in zip(raw, confirmed, strict=True):
        x, y = [model_input(t.table, t.request) for t in (first, second)]
        assert x["question"] == y["question"]
        assert set(x) == {"question", "columns"}
        assert set(y) == {"question", "columns", "row_definition"}
        for u, v in zip(x["columns"], y["columns"], strict=True):
            assert set(u) == {"id", "label", "type", "confirmed"}
            assert u["label"] != "invoice_id"
            assert not u["confirmed"] and v["confirmed"]
            assert u["id"] == v["id"] and u["label"] == v["label"]
            assert u["type"] == v["type"]
            assert set(v) - set(u) == ({"unit"} if v["type"] == "number" else set())
        for t in (first, second):
            assert offline.score(t, reference_prediction(t))["correct"], t.reference["id"]


@pytest.fixture(scope="module")
def dev():
    trials, _ = live.prepare("dev", LOCAL, context="confirmed")
    return {t.reference["family"]: t for t in trials if t.reference["phrasing"] == "plain"}


def test_date_range_equivalence_and_redundant_presence(dev):
    trial = dev["d06"]
    pred = reference_prediction(trial)
    filters = pred.plan["filters"]
    filters[-1].update(operator="lte", value="2026-04-12")
    filters.append(dict(column=filters[-1]["column"], operator="is_present"))
    filters.reverse()
    assert offline.score(trial, pred)["correct"]
    filters[0]["column"] = pred.plan["column"]
    # Presence on another column can change future selections, even if all clients exist.
    result = offline.score(trial, pred)
    assert result["answer_ok"] and result["evidence_ok"] and not result["correct"]


@pytest.mark.parametrize(
    "mistake", ["date", "omission", "group", "unit", "boundary", "date_group", "number_group"]
)
def test_business_plan_mutations_fail(dev, mistake):
    trial = dev["d04"]
    pred = reference_prediction(trial)
    filters = pred.plan["filters"]
    if mistake == "date":
        filters[1]["value"] = "2026-01-04"
    elif mistake == "omission":
        filters.pop()
    elif mistake == "unit":
        trial = replace(trial, reference={**trial.reference, "unit": "EUR"})
    elif mistake == "boundary":
        filters[2]["operator"] = "gte"
    else:
        index = {"group": 0, "date_group": 1, "number_group": 2}[mistake]
        pred.plan["group_by"]["column"] = filters[index]["column"]
    result = offline.score(trial, pred)
    assert not result["correct"]
    assert result["plan_ok"] == (mistake == "unit")
    if mistake == "boundary":
        assert result["answer_ok"] and result["evidence_ok"]
    json.dumps(result, default=str)


def test_family_metrics_split_controls_and_wrong_decisions():
    trials, _ = live.prepare("dev", LOCAL, context="confirmed")
    pairs = []
    for trial in trials:
        pred = reference_prediction(trial)
        if pred.id == "d01-plain":
            pred = pred.model_copy(
                update=dict(status="unsupported", reason="missing_data", plan=None)
            )
        elif pred.id == "d02-conversational":
            pred.plan["filters"].pop()
        elif pred.id == "d10-technical":
            pred = pred.model_copy(update=dict(reason="identifier"))
        elif pred.id == "d12-plain":
            pred = pred.model_copy(update=dict(status="timeout", reason=None))
        pairs.append((pred, offline.score(trial, pred)))
    metrics = offline.business_metrics(pairs)
    assert metrics["natural"]["correct"] == 21
    assert metrics["natural"]["technical_failures"] == 1
    assert metrics["by_phrasing"]["technical"]["correct"] == 11
    assert metrics["families"] == {
        "total": 12,
        "both_natural_correct": 9,
        "all_correct": 8,
        "technical_passed_natural_missed": ["d01", "d02", "d12"],
    }
    assert metrics["false_refusals"] == ["d01-plain"]
    assert metrics["incorrect_proposals"] == ["d02-conversational"]


def test_collect_cli_and_reject_mixed_business_runs(tmp_path, monkeypatch):
    def stub(table, request, settings, *, usage):
        assert request.row_definition is None
        usage.attempts.append(200)
        return Proposal(
            status="clarify",
            reason="scope",
            plan=None,
            latency_ms=1,
            attempts=1,
            input_tokens=None,
            output_tokens=None,
        )

    monkeypatch.setattr(live, "RUNS", tmp_path)
    monkeypatch.setattr(live, "load_settings", lambda: LOCAL)
    monkeypatch.setattr(live, "propose", stub)
    monkeypatch.setattr(sys, "argv", ["general_eval", "--split", "check", "--business-v1", "raw"])
    live.main()
    (folder,) = tmp_path.iterdir()
    summary = offline.report(folder, write=True)
    assert summary == offline.report(folder)
    assert summary["suite"] == "business-v1" and summary["context"] == "raw"
    assert summary["natural"] == summary["overall"]
    assert set(summary["by_phrasing"]) == {"plain", "conversational"}
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    for bad in (dict(context="confirmed"), dict(context=None), dict(suite="wrong")):
        path.write_text(json.dumps({**manifest, **bad}))
        with pytest.raises(ValueError):
            offline.replay(folder)


def test_malformed_families_fail_before_collection():
    for questions in ({"plain": "X"}, {"plain": "X", "conversational": " x "}):
        text = json.dumps(dict(id="case", questions=questions))
        with pytest.raises(ValueError):
            list(live.references(text, "check", "raw"))
    with pytest.raises(ValueError):
        live.prepare("dev", LOCAL, context="unknown")
    with pytest.raises(ValueError):
        live.fixture({"file": "../datasets/extension_sales.csv"}, context="raw")


def test_frozen_prompt_is_the_only_model_input_that_changes(tmp_path, monkeypatch):
    calls = []

    def stub(settings, system, content, name, schema, *, usage, max_tokens):
        calls.append((system, content, name, schema, max_tokens))
        return {"decision": {"operation": "clarify", "reason": "scope"}}

    monkeypatch.setattr(live, "RUNS", tmp_path)
    monkeypatch.setattr(table_planner, "request_decision", stub)
    for variant in ("baseline", "candidate"):
        folder = live.collect("dev", LOCAL, context="confirmed", prompt=variant)
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["prompt_sha256"] == live.digest(calls[-1][0])
        assert len({c[0] for c in calls[-36:]}) == 1
        assert offline.replay(folder)[1]["overall"]["questions"] == 36
    assert len(calls) == 72
    for a, b in zip(calls[:36], calls[36:], strict=True):
        assert a[0] != b[0]
        assert a[1:] == b[1:]
    with pytest.raises(ValueError):
        live.collect("dev", LOCAL, prompt="candidate")
    with pytest.raises(ValueError):
        live.collect("dev", LOCAL, context="raw", prompt="../other")
    monkeypatch.setattr(
        sys, "argv", ["general_eval", "--split", "dev", "--business-prompt", "baseline"]
    )
    with pytest.raises(SystemExit, match="2"):
        live.main()
    assert len(calls) == 72
