"""Offline tests of scoring, reporting and the live evaluation boundary."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from mini_llm_analytics import evaluation as ev
from mini_llm_analytics.config import Settings
from mini_llm_analytics.executor import execute_query
from mini_llm_analytics.planner import Usage
from mini_llm_analytics.sales import load_sales
from mini_llm_analytics.sample import load_sample
from mini_llm_analytics.schemas import QueryResult


def test_published_splits_and_no_duplicate_ids():
    dev = ev.load_cases(ev.DATASET, "dev")
    check = ev.load_cases(ev.DATASET, "check")
    assert (len(dev), len(check)) == (12, 8)
    assert len({c.id for c in dev + check}) == 20
    assert sum(c.plan is not None for c in dev + check) == 16
    extension = ev.load_cases(ev.EXTENSION, "extension")
    assert len(extension) == 20
    assert len({c.id for c in dev + check + extension}) == 40
    assert sum(c.groups is not None for c in extension) == 8
    amounts = [c for c in dev + check + extension if c.plan and c.plan.operation != "count"]
    assert amounts and all(c.unit == "USD" for c in amounts)


def test_group_scoring_requires_exact_keys_values_and_plan():
    case = next(c for c in ev.load_cases(ev.EXTENSION, "extension") if c.id == 29)
    result = QueryResult(
        status="success",
        plan=case.plan,
        groups={"Pending": 3, "Paid": 6, "Cancelled": 2},
        unit="deals",
        total_rows=11,
        matched_rows=11,
    )
    assert ev.score(case, result)["correct"]
    for groups in [None, {"Paid": 6}, {"Paid": 6, "Pending": 2, "Cancelled": 3}]:
        scores = ev.score(case, result.model_copy(update={"groups": groups}))
        assert scores == {"plan_ok": True, "number_ok": False, "correct": False}
    wrong = case.plan.model_copy(update={"group_by": "category"})
    assert not ev.score(case, result.model_copy(update={"plan": wrong}))["correct"]


@pytest.mark.parametrize("expected", ['{"Sports":true}', '{"Sports":4}', "[]"])
def test_invalid_group_labels_stop_before_inference(tmp_path, expected):
    dataset = tmp_path / "cases.csv"
    dataset.write_text(
        "id,split,question,operation,status,category,group_by,expected_value,unit\n"
        + f"1,extension,test,count,Paid,,category,{expected},deals\n"
    )
    with pytest.raises(ValueError):
        ev.load_cases(dataset, "extension")


def test_accidental_number_match_is_not_an_end_to_end_pass():
    case = ev.load_cases(ev.DATASET, "dev")[0]
    answer = execute_query(load_sample(), case.plan)
    assert ev.score(case, answer) == {"correct": True, "plan_ok": True, "number_ok": True}
    altered = answer.plan.model_copy(update={"operation": "sum"})
    assert ev.score(case, answer.model_copy(update={"plan": altered})) == {
        "plan_ok": False,
        "number_ok": True,
        "correct": False,
    }
    assert not ev.score(case, answer.model_copy(update={"unit": "RUB"}))["correct"]


def test_failure_never_counts_as_a_correct_refusal():
    case = ev.load_cases(ev.DATASET, "dev")[-1]
    assert case.status == "unsupported"
    assert ev.score(case, QueryResult(status="unsupported", total_rows=100))["correct"]
    for status in ("timeout", "provider_error", "invalid_response", "clarification_required"):
        assert not ev.score(case, QueryResult(status=status, total_rows=100))["correct"]


@pytest.mark.parametrize(
    "row",
    [
        "1,dev,question,count,,,999,deals",
        "1,dev,question,unsupported,,,0,RUB",
        "1,dev,,count,,,100,deals",
        "1,unknown,question,count,,,100,deals",
        "1,dev,question,count,,,100,deals\n1,check,question,count,,,100,deals",
    ],
)
def test_bad_references_stop_before_inference(tmp_path, row):
    dataset = tmp_path / "cases.csv"
    dataset.write_text("id,split,question,operation,status,category,expected_value,unit\n" + row)
    with pytest.raises(ValueError):
        ev.load_cases(dataset, "dev")


def test_bill_estimate_requires_complete_usage_and_rates():
    rates = (2.0, 5.0)
    usage = Usage([200], 1000, 100)
    assert ev.estimate_usd(usage, rates) == pytest.approx(0.0025)
    assert ev.estimate_usd(usage, None) is None
    assert ev.estimate_usd(Usage([200], 10, None), rates) is None
    assert ev.estimate_usd(Usage([503, 200], 1000, 100), rates) is None


def test_runner_keeps_failures_without_logging_prompts_or_secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RUNS", tmp_path)
    settings = Settings("http://localhost:1234/v1", "fixture", "private-key")
    questions = []

    def fake(sales, question, settings, *, usage):
        questions.append(question)
        usage.attempts.append(200)
        if len(questions) == 1:
            usage.input_tokens = 20
            usage.output_tokens = 10
            return execute_query(
                sales,
                {"operation": "count", "filters": {"status": "Paid", "category": "Electronics"}},
            )
        return QueryResult(status="provider_error", total_rows=len(sales))

    monkeypatch.setattr(ev, "ask_sales", fake)
    folder = ev.run("check", settings, (1.0, 2.0))
    assert questions == [c.question for c in ev.load_cases(ev.DATASET, "check")]
    raw = (folder / "results.jsonl").read_text()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 8 and rows[0]["correct"]
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["questions"] == 8 and summary["correct"] == 1
    assert summary["errors"] == 7 and len(summary["failed_ids"]) == 7
    assert summary["input_tokens"] is None and summary["estimated_usd"] is None
    assert "private-key" not in raw + (folder / "manifest.json").read_text()
    assert questions[0] not in raw
    assert rows[0]["estimated_usd"] == pytest.approx(0.00004)
    for i, row in enumerate(rows):
        row["latency_ms"] = i
    assert ev.summarize(rows)["latency_p50_ms"] == 3.5
    assert ev.summarize(rows)["latency_p95_ms"] == 7


def test_remote_run_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setattr(ev, "load_settings", lambda: Settings("https://x.invalid", "m", "fake"))
    monkeypatch.setattr(sys, "argv", ["evaluation", "--split", "dev"])
    with pytest.raises(SystemExit) as exc:
        ev.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("rate", ["-1", "nan", "inf"])
def test_bad_pricing_cannot_trigger_requests(monkeypatch, rate):
    settings = Settings("http://localhost:1234/v1", "fixture", "")
    monkeypatch.setattr(ev, "load_settings", lambda: settings)
    monkeypatch.setattr(
        sys, "argv", ["evaluation", "--split", "dev", "--usd-per-million", rate, "1"]
    )
    monkeypatch.setattr(ev, "run", lambda *args: pytest.fail("unexpected run"))
    with pytest.raises(SystemExit) as exc:
        ev.main()
    assert exc.value.code == 2


def test_interruption_preserves_rows_without_claiming_a_complete_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RUNS", tmp_path)
    cases = ev.load_cases(ev.DATASET, "dev")

    def interrupted(sales, question, settings, *, usage):
        if question == cases[0].question:
            return execute_query(sales, cases[0].plan)
        raise KeyboardInterrupt

    monkeypatch.setattr(ev, "ask_sales", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ev.run("dev", Settings("http://localhost:1234/v1", "fixture", ""))
    (folder,) = tmp_path.iterdir()
    assert (folder / "manifest.json").is_file()
    assert json.loads((folder / "results.jsonl").read_text())["id"] == cases[0].id
    assert not (folder / "summary.json").exists()


def _replay(folder, manifest):
    split = manifest["split"]
    archive = Path("evals/reports/fixtures-rub")
    dataset = archive / ("extension.csv" if split == "extension" else "sales.csv")
    raw = (archive / ("extension_sales.csv" if split == "extension" else "sample.csv")).read_bytes()
    # The published runs used LF. A Windows checkout may use CRLF.
    for data, key in [(raw, "sample_sha256"), (dataset.read_bytes(), "dataset_sha256")]:
        assert sha256(data.replace(b"\r\n", b"\n")).hexdigest() == manifest[key]
    sales = load_sales(raw, "sales.csv")
    cases = {c.id: c for c in ev.load_cases(dataset, split, sales=sales)}
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    assert len(rows) == manifest["questions"] == len(cases)
    assert {row["id"] for row in rows} == set(cases)
    for row in rows:
        answer = QueryResult.model_validate(row["result"])
        assert answer.total_rows == len(sales)
        if answer.plan is not None:
            # Reproduce even the model's mistakes, including plans with no matches.
            actual = execute_query(sales, answer.plan)
            assert actual == answer, (folder.name, row["id"])
        scores = ev.score(cases[row["id"]], answer)
        assert all(row[k] == v for k, v in scores.items())
    assert ev.summarize(rows) == json.loads((folder / "summary.json").read_text())


EXTENSION = Path("evals/reports/extension-2026-12-24")
SALES = Path("evals/reports/2026-12-24")
SALES_RUNS = sorted(SALES.glob("*/manifest.json"))


@pytest.mark.replay(EXTENSION / "results.jsonl")
def test_replay_extension():
    manifest = json.loads((EXTENSION / "manifest.json").read_text())
    assert manifest["split"] == "extension"
    prompt = (EXTENSION / "prompt.txt").read_text(encoding="utf-8")
    assert sha256(prompt.encode()).hexdigest() == manifest["prompt_sha256"]
    _replay(EXTENSION, manifest)


@pytest.mark.replay(*(p.with_name("results.jsonl") for p in SALES_RUNS))
def test_replay_archived_scores_and_verify_frozen_check():
    """Re-score saved responses offline. Never call the model from CI."""
    prompts = {
        sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
        for p in SALES.glob("prompt-*.txt")
    }
    manifests = []
    for path in SALES_RUNS:
        folder = path.parent
        manifest = json.loads(path.read_text())
        manifests.append(manifest)
        assert manifest["prompt_sha256"] in prompts
        _replay(folder, manifest)
    assert [m["split"] for m in manifests] == ["dev"] * 4 + ["check"]
    keys = ("model", "dataset_sha256", "sample_sha256", "source_sha256", "prompt_sha256")
    assert all(manifests[-2][k] == manifests[-1][k] for k in keys)
