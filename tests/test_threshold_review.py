"""Replay hand-written boundary pairs on public fixtures, without a model."""

import csv
from decimal import Decimal
from operator import gt, lt
from pathlib import Path

import pytest

from mini_llm_analytics.intent_checks import request_issue, review_issue
from mini_llm_analytics.loader import read_table
from mini_llm_analytics.profiler import profile_table
from mini_llm_analytics.schemas import Condition, TablePlan
from mini_llm_analytics.table_executor import execute_table
from mini_llm_analytics.table_planner import PlanRequest, model_input

ORDERS = "reports/intent-review-2026-12-27/orders.csv"
RENTALS = "followup-v1/rentals.csv"
SHOWS = "followup-check-v1/museum_exhibitions.csv"
PHRASES = {"gt": "more than", "gte": "at least", "lt": "less than", "lte": "at most"}


@pytest.mark.parametrize(
    "source,subject,measure,period,field,op,limit",
    [
        (ORDERS, "large orders", "net_usd", None, "gross_usd", "gt", 140),
        (ORDERS, "small orders", "net_usd", None, "gross_usd", "lt", 140),
        (RENTALS, "long rentals", "booked_days", "start_date", "used_days", "gt", 1),
        (SHOWS, "major exhibitions", None, "closing_date", "visitor_count", "gt", 200),
    ],
)
def test_confirmed_boundary_pairs(source, subject, measure, period, field, op, limit):
    path = Path("evals") / source
    table = profile_table(read_table(path.read_bytes(), path.name))
    ids = {c.name: c.id for c in table.columns}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(enumerate(csv.DictReader(stream), 1))

    question = f"What is the total for {subject}" if measure else f"How many {subject}"
    question += " in 2025?" if period else "?"
    choices, filters = [], []
    if measure:
        question += f" Use {measure} as the measure."
        choices.append({"kind": "measure", "column": ids[measure]})
    if period:
        question += f" Use {period} for the time period."
        choices.append({"kind": "date_field", "column": ids[period]})
        filters.extend(
            [
                Condition(column=ids[period], operator="gte", value="2025-01-01"),
                Condition(column=ids[period], operator="lt", value="2026-01-01"),
            ]
        )
        rows = [(i, r) for i, r in rows if r[period].startswith("2025-")]
    if source == RENTALS:
        question += ' Only include rows where status is "Open".'
        choices.append({"kind": "status", "column": ids["status"], "value": "Open"})
        filters.append(Condition(column=ids["status"], operator="eq", value="Open"))
        rows = [(i, r) for i, r in rows if r["status"] == "Open"]

    base = dict(
        revision=table.revision,
        host="127.0.0.1",
        model="offline",
        approved=True,
        columns=[{"id": key, "label": name} for name, key in ids.items()],
    )
    initial = PlanRequest(
        **base, question=question, focus=choices[0] if len(choices) == 1 else choices
    )
    assert request_issue(table, initial).code == "threshold"

    # Compute membership directly from CSV, with the boundary rows isolated.
    boundary = {i for i, r in rows if int(r[field]) == limit}
    compare = gt if op == "gt" else lt
    strict = {i for i, r in rows if compare(int(r[field]), limit)}
    assert strict and boundary
    inclusive = {"gt": "gte", "lt": "lte"}[op]
    for operator, selected in ((op, strict), (inclusive, strict | boundary)):
        rule = {"column": ids[field], "operator": operator, "value": f"{limit}.00"}
        detail = f"Only include rows where {field} is {PHRASES[operator]} {limit}.00."
        request = PlanRequest(
            **base,
            focus=[*choices, {"kind": "threshold", **rule}],
            question=f"{question} {detail}",
        )
        model_input(table, request)
        assert request_issue(table, request) is None
        bound = Condition(column=ids[field], operator=operator, value=str(limit))
        plan = TablePlan(
            revision=table.revision,
            operation="sum" if measure else "count_rows",
            column=ids.get(measure),
            filters=[*filters, bound],
        )
        assert review_issue(table, request, plan) is None
        result = execute_table(table, plan)
        assert result.row_numbers == tuple(sorted(selected)) and not result.excluded_rows
        assert result.value == (
            sum(Decimal(r[measure]) for i, r in rows if i in selected) if measure else len(selected)
        )
        for change in (
            {"operator": inclusive if operator == op else op},
            {"value": f"{limit}.000000000000000001"},
        ):
            wrong = plan.model_copy(update={"filters": (*filters, bound.model_copy(update=change))})
            assert review_issue(table, request, wrong).code == "threshold"
