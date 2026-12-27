"""Verify the development replay and the four local clarification trials offline."""

import json
from pathlib import Path

import pytest

from mini_llm_analytics.general_eval import digest
from mini_llm_analytics.intent_checks import request_issue, review_issue
from mini_llm_analytics.loader import read_table
from mini_llm_analytics.profiler import profile_table
from mini_llm_analytics.review_eval import assess
from mini_llm_analytics.schemas import TablePlan
from mini_llm_analytics.table_executor import execute_table
from mini_llm_analytics.table_planner import PlanRequest, model_input

REPORTS = Path("evals/reports")
ROOT = REPORTS / "intent-review-2026-12-27"


@pytest.mark.replay
@pytest.mark.parametrize("context", ["confirmed", "raw"])
@pytest.mark.parametrize(
    "variant,source", [("candidate", "business-prompts"), ("baseline", "business-v1")]
)
def test_replay_review_projections(context, variant, source):
    recorded = ROOT / f"{variant}-{context}.json"
    folder = REPORTS / f"{source}-2026-12-27" / f"dev-{context}"
    assert assess(folder) == json.loads(recorded.read_text(encoding="utf-8"))


@pytest.mark.replay(ROOT / "clarifications.jsonl")
def test_replay_clarifications_against_manual_plans():
    vehicles = Path("evals/general/vehicles.csv")
    samples = {
        "sale": (vehicles, "count_distinct", "c1", None, [("c2", "eq", 2024)], [3, 4], 2),
        "accident": (
            vehicles,
            "count_distinct",
            "c1",
            None,
            [("c3", "gte", "2024-01-01"), ("c3", "lte", "2024-12-31")],
            [1, 2, 3],
            2,
        ),
        "balance": (
            Path("evals/business-v1/receivables.csv"),
            "sum",
            "c5",
            "c2",
            [("c4", "eq", "Unpaid"), ("c3", "lt", "2026-04-01")],
            [2, 4, 5, 7],
            {"Alto": 1800, "Forma": 4800, "North": 1400},
        ),
        "net": (ROOT / "orders.csv", "sum", "c3", "c1", [], [1, 2, 3], {"East": 185, "West": 110}),
    }
    prompt = (REPORTS / "general-2026-12-25/prompt.txt").read_text(encoding="utf-8")
    lines = (ROOT / "clarifications.jsonl").read_text(encoding="utf-8").splitlines()
    for (key, case), line in zip(samples.items(), lines, strict=True):
        path, op, column, group, conditions, rows, expected = case
        record = json.loads(line)
        assert record["id"] == key and record["prompt_sha256"] == digest(prompt)
        table = profile_table(read_table(path.read_bytes(), path.name))
        shared = dict(
            host="127.0.0.1",
            model=record["model"],
            revision=table.revision,
            approved=True,
            columns=record["columns"],
            row_definition=record["row_definition"],
        )
        initial = PlanRequest(question=record["question"], **shared)
        issue = request_issue(table, initial)
        assert issue.status == "clarify" and issue.code == record["issue"]
        clarified = PlanRequest(question=record["follow_up"], focus=record["focus"], **shared)
        assert "focus" not in model_input(table, clarified)
        assert request_issue(table, clarified) is None
        manual = TablePlan(
            revision=table.revision,
            operation=op,
            column=column,
            group_by={"column": group} if group else None,
            filters=[dict(column=k, operator=operator, value=v) for k, operator, v in conditions],
        )
        assert review_issue(table, clarified, manual) is None
        result = execute_table(table, manual)
        answer = {g.key: g.value for g in result.groups} if group else result.value
        assert answer == expected and list(result.row_numbers) == rows
        response = record["response"]
        if key == "accident":
            assert response["status"] == "review"
            assert TablePlan(**response["plan"], revision=table.revision) == manual
            assert record["observed"] == {"rows": rows, "value": expected, "groups": []}
        elif key == "sale":
            assert response["code"] == "invalid_response"
        else:
            assert response["status"] == "unsupported" and response["reason"] == "missing_data"
