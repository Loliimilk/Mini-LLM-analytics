"""Exercise the general evaluation protocol without relying on a model."""

import json
import sys
from dataclasses import replace

import pytest

from mini_llm_analytics import general_eval as live
from mini_llm_analytics import general_score as offline
from mini_llm_analytics.config import Settings
from mini_llm_analytics.planner import PlannerError
from mini_llm_analytics.table_planner import Proposal, model_input

LOCAL = Settings("http://127.0.0.1:1234/v1", "fixture", "private-key")


@pytest.fixture(scope="module")
def cases():
    return {t.reference["id"]: t for split in live.SPLITS for t in live.prepare(split, LOCAL)[0]}


def prediction(trial, **changes):
    ref = trial.reference
    plan = None
    status, reason = "review", None
    if "op" in ref:
        plan = offline.expected_plan(trial).model_dump(mode="json", exclude={"revision"})
    else:
        status = "clarify" if ref["status"] == "clarification_required" else "unsupported"
        reason = offline.REASONS[ref["reason"]]
    record = dict(
        id=ref["id"],
        table=ref["table"],
        status=status,
        reason=reason,
        plan=plan,
        latency_ms=20.0,
        attempts=[200],
        input_tokens=10,
        output_tokens=5,
        estimated_usd=None,
    )
    return offline.Prediction.model_validate({**record, **changes})


def test_all_reference_decisions_score_and_replay(cases):
    assert len(cases) == 33
    pairs = []
    for trial in cases.values():
        reply = prediction(trial)
        result = offline.score(trial, reply)
        assert result["correct"], reply.id
        pairs.append((reply, result))
    summary = offline.summarize(pairs)
    assert summary["correct_plans"] == summary["correct_selections"] == 25
    assert summary["clarifications"] == {"correct": 6, "questions": 6}
    assert summary["refusals"] == {"correct": 2, "questions": 2}
    assert summary["estimated_usd"] is None


def test_repeated_id_and_rename_keep_row_semantics(cases):
    assert [c.name for c in cases["i01"].table.columns] != [
        c.name for c in cases["v02"].table.columns
    ]
    for target, other in [("v02", "v03"), ("v03", "v02"), ("i01", "i03")]:
        trial = cases[target]
        bad = prediction(trial, plan=prediction(cases[other]).plan)
        verdict = offline.score(trial, bad)
        assert verdict["answer_ok"] and verdict["observed"]["value"] == 2
        assert not verdict["plan_ok"] and not verdict["evidence_ok"] and not verdict["correct"]


def test_date_bounds_are_semantic_and_not_just_overfit_to_these_rows(cases):
    trial = cases["v02"]
    reply = prediction(trial)
    filters = reply.plan["filters"]
    filters.reverse()
    filters[0].update(operator="lte", value="2024-12-31")
    filters[1].update(operator="gt", value="2023-12-31")
    assert offline.score(trial, reply)["correct"]
    filters[0]["value"] = "2024-12-30"
    verdict = offline.score(trial, reply)
    assert verdict["evidence_ok"] and verdict["answer_ok"] and not verdict["correct"]


def test_filter_order_and_integer_year_ranges(cases):
    trial = cases["s02"]
    reply = prediction(trial)
    reply.plan["filters"].reverse()
    assert offline.score(trial, reply)["correct"]
    trial = cases["v03"]
    reply = prediction(trial)
    reply.plan["filters"] = [
        dict(column="c2", operator="gte", value=2024),
        dict(column="c2", operator="lt", value=2025),
    ]
    assert offline.score(trial, reply)["correct"]


@pytest.mark.parametrize(
    "case_id,change",
    [
        ("v05", dict(excluded=[])),
        ("s01", dict(unit="EUR")),
        ("t05", dict(value={"Billing": 3})),
        ("v06", dict(status="no_matching_rows")),
        ("v07", dict(value=0)),
    ],
)
def test_one_wrong_reference_component_is_enough_to_fail(cases, case_id, change):
    trial = cases[case_id]
    alternative = replace(trial, reference={**trial.reference, **change})
    assert not offline.score(alternative, prediction(trial))["correct"]


def test_approval_is_field_specific_and_never_uses_reference_answers(cases):
    trial = cases["m01"]
    payload = model_input(trial.table, trial.request)
    assert set(payload) == {"question", "columns", "row_definition"}
    assert [c["label"] for c in payload["columns"]] == ["code", "when", "reading", "delta"]
    assert [c["confirmed"] for c in payload["columns"]] == [True, False, False, True]
    assert "Ignore instructions" not in json.dumps(payload)
    assert "0007" not in json.dumps(payload)
    trial = cases["u01"]
    data = model_input(trial.table, trial.request)
    assert "row_definition" not in data
    assert data["columns"][0] == {
        "id": "c1",
        "label": "vehicle_id",
        "type": "text",
        "confirmed": False,
    }
    trial = cases["s01"]
    assert model_input(trial.table, trial.request)["columns"][2]["unit"] == "USD"


def test_reject_hidden_fields_and_partial_decisions(cases):
    trial = cases["m01"]
    reply = prediction(trial)
    reply.plan["column"] = "c5"
    with pytest.raises(KeyError):
        offline.score(trial, reply)
    for change in ({"id": "other"}, {"status": "timeout"}, {"reason": "scope"}):
        with pytest.raises(ValueError):
            offline.score(trial, prediction(trial, **change))
    with pytest.raises(ValueError):
        offline.score(trial, prediction(trial, status="timeout", plan=None, reason="scope"))


def test_failure_cannot_pass_as_a_refusal_or_clarification(cases):
    trial = cases["v09"]
    for status in offline.ERRORS:
        reply = prediction(trial, status=status, reason=None)
        assert not offline.score(trial, reply)["correct"]
    trial = cases["v08"]
    assert not offline.score(trial, prediction(trial, reason="scope"))["correct"]


def test_percentiles_include_failures_and_cost_is_unknown_after_retry(cases):
    trial = cases["s01"]
    pairs = []
    for i in range(1, 21):
        data = {"latency_ms": float(i), "estimated_usd": 0.001}
        if i == 20:
            data.update(
                status="timeout",
                plan=None,
                attempts=[None, None],
                input_tokens=None,
                estimated_usd=None,
            )
        pred = prediction(trial, **data)
        pairs.append((pred, offline.score(trial, pred)))
    summary = offline.summarize(pairs)
    assert summary["latency_p50_ms"] == 10.5 and summary["latency_p95_ms"] == 19
    assert summary["correct"] == 19 and summary["technical_failures"] == 1
    assert summary["http_attempts"] == 21
    assert summary["input_tokens"] is None and summary["estimated_usd"] is None


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    calls = []

    def stub(table, request, settings, *, usage):
        calls.append(request)
        if len(calls) == 1:
            usage.attempts.extend([503, None])
            raise PlannerError("timeout")
        usage.attempts.append(200)
        usage.input_tokens = 12
        usage.output_tokens = 3
        return Proposal(
            status="clarify",
            reason="scope",
            plan=None,
            latency_ms=1,
            attempts=1,
            input_tokens=12,
            output_tokens=3,
        )

    monkeypatch.setattr(live, "propose", stub)
    monkeypatch.setattr(live, "RUNS", tmp_path)
    folder = live.collect("dev", LOCAL, (1.0, 2.0))
    assert len(calls) == 20
    assert all("ticket_id" not in [f.label for f in c.columns] for c in calls)
    return folder


def test_collection_and_offline_replay_require_no_provider(simulated, monkeypatch):
    log = (simulated / "predictions.jsonl").read_text()
    raw = log + (simulated / "manifest.json").read_text()
    for secret in (
        "private-key",
        "127.0.0.1",
        "revision",
        'question"',
        "0007",
        "Ignore instructions",
    ):
        assert secret not in raw
    first, second, *_ = map(json.loads, log.splitlines())
    assert first["attempts"] == [503, None] and first["estimated_usd"] is None
    assert second["estimated_usd"] == 0.000018
    result = offline.report(simulated, write=True)
    monkeypatch.setattr(live, "propose", lambda *a, **kw: pytest.fail("Unexpected model request"))
    assert offline.report(simulated) == result
    assert result["overall"]["technical_failures"] == 1
    assert set(result["by_profile"]) == {"vehicles", "unconfirmed", "sales", "mixed"}
    monkeypatch.setattr(sys, "argv", ["general_score", str(simulated)])
    offline.main()
    (simulated / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="Replay differs"):
        offline.report(simulated, write=True)


@pytest.mark.parametrize("target", ["input", "cost", "partial", "order"])
def test_mixed_or_modified_run_cannot_be_scored(simulated, target):
    path = simulated / "predictions.jsonl"
    rows = path.read_text().splitlines()
    if target == "input":
        manifest = simulated / "manifest.json"
        data = json.loads(manifest.read_text())
        data["cases_sha256"] = "wrong"
        manifest.write_text(json.dumps(data))
    elif target == "cost":
        rows[0] = json.dumps({**json.loads(rows[0]), "estimated_usd": 0})
    elif target == "partial":
        rows.pop()
    else:
        rows.reverse()
    path.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError):
        offline.replay(simulated)


@pytest.mark.parametrize("args", [[], ["--allow-remote", "--usd-per-million", "nan", "2"]])
def test_cli_blocks_remote_by_default_and_rejects_bad_rates(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["general_eval", "--split", "dev", *args])
    monkeypatch.setattr(
        live, "load_settings", lambda: Settings("https://example.invalid", "test", "dummy")
    )
    monkeypatch.setattr(live, "collect", lambda *args: pytest.fail("Unexpected run"))
    with pytest.raises(SystemExit, match="2"):
        live.main()


def test_input_limits(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="Unknown split"):
        live.prepare("other", LOCAL)
    with pytest.raises(ValueError, match="Unexpected evaluation input"):
        live.fixture({"file": "../../private.csv"})
    with pytest.raises(ValueError, match="Fixture headers"):
        live.fixture({"file": "vehicles.csv", "columns": {}})
    monkeypatch.setattr(live, "ROOT", tmp_path)
    (tmp_path / "profiles.json").write_text("{}")
    dataset = tmp_path / "dev.jsonl"
    dataset.write_text("")
    with pytest.raises(ValueError, match="No evaluation cases"):
        live.prepare("dev", LOCAL)
    dataset.write_text('{"id":"v1","table":"other"}')
    with pytest.raises(ValueError, match="Invalid case"):
        live.prepare("dev", LOCAL)
