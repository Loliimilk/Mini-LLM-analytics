"""Exercise local intent checks on new schemas and explicit owner choices."""

from dataclasses import replace

import pytest

from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_eval import prepare
from mini_llm_analytics.general_score import expected_plan
from mini_llm_analytics.intent_checks import request_issue, review_issue
from mini_llm_analytics.loader import read_table
from mini_llm_analytics.profiler import profile_table
from mini_llm_analytics.schemas import TablePlan
from mini_llm_analytics.sessions import StaleRevision
from mini_llm_analytics.table_planner import PlanRequest, model_input

LOCAL = Settings("http://127.0.0.1", "fixture", "")


@pytest.fixture(scope="module")
def table():
    data = (
        b"account,opened_on,closed_on,duration,charge,project\n"
        b"Blue,2025-01-02,2025-02-01,30,15,A\n"
        b"Red,2024-12-29,2025-01-15,17,13,B"
    )
    return profile_table(read_table(data, "cases.csv"))


def request_for(table, question, *, share=None, focus=None):
    req = PlanRequest(
        question=question,
        revision=table.revision,
        approved=True,
        host=LOCAL.host,
        model=LOCAL.model,
        focus=focus,
        columns=[
            {"id": c.id, "label": share[c.id] if share else c.name}
            for c in table.columns
            if not share or c.id in share
        ],
    )
    model_input(table, req)
    return req


def plan_for(table, operation="sum", column="c5", *filters, group=None):
    return TablePlan(
        revision=table.revision,
        operation=operation,
        column=column,
        filters=[dict(column=k, operator=op, value=v) for k, op, v in filters],
        group_by={"column": group} if group else None,
    )


@pytest.mark.parametrize(
    "question,issue",
    [
        ("How much revenue did we earn?", "missing_measure"),
        ("Average profit by account?", "missing_measure"),
        ("What is the total per account?", "measure"),
        ("Sum duration per account", None),
        ("Average charge per project", None),
        ("How many rows in 2025?", "date_field"),
        ("How many rows were opened in 2025?", None),
        ("How many rows were closed in 2025?", None),
        ("Count rows by year", "date_field"),
        ("How many orders are overdue?", "cutoff"),
        ("Count overdue orders over $3000", "cutoff"),
        ("Count orders where status is Overdue", None),
        ("List projects whose total exceeds 100", "group_threshold"),
        ("Sum duration for individual records above 100", None),
        ("Count all projects with a charge over 100", None),
        ("How many rows have the label 'profit'?", None),
    ],
)
def test_preflight_distinguishes_unsupported_and_ambiguous(table, question, issue):
    decision = request_issue(table, request_for(table, question))
    assert (decision.code if decision else None) == issue


def test_tax_rate_is_not_a_tax_amount_and_only_shared_aliases_count(table):
    for label in ("Tax rate", "taxPercent", "TAX_PCT", "gross"):
        request = request_for(table, "How much tax was charged?", share={"c5": label})
        assert request_issue(table, request).code == "missing_measure"
    request = request_for(table, "Average tax rate?", share={"c5": "tax_rate"})
    assert request_issue(table, request) is None
    taxable = request_for(
        table, "Total revenue by project?", share={"c4": "cost_usd", "c5": "revenue_usd"}
    )
    assert request_issue(table, taxable) is None
    assert review_issue(table, taxable, plan_for(table, "sum", "c4")).code == "measure"
    assert review_issue(table, taxable, plan_for(table)) is None


def test_dates_hidden_available_or_ambiguous(table):
    q = "How many rows in 2025?"
    hidden = request_for(table, q, share={"c1": "key"})
    assert request_issue(table, hidden).code == "date_field"
    ambiguous = request_for(table, q)
    assert request_issue(table, ambiguous).code == "date_field"
    approved = request_for(table, q, share={"c1": "key", "c2": "event_date"})
    assert request_issue(table, approved) is None
    chosen = request_for(table, q, focus={"kind": "date_field", "column": "c2"})
    assert request_issue(table, chosen) is None
    for bad in (("c3", "gte", "2025-01-01"), ("c2", "is_present", None)):
        bad_plan = plan_for(table, "count_rows", None, bad)
        assert review_issue(table, chosen, bad_plan).code == "date_field"
    correct = plan_for(
        table, "count_rows", None, ("c2", "gte", "2025-01-01"), ("c2", "lt", "2026-01-01")
    )
    assert review_issue(table, chosen, correct) is None
    for wrong in (
        (("c2", "gte", "2024-01-01"), ("c2", "lte", "2024-12-31")),
        (("c2", "gt", "2025-01-01"), ("c2", "lte", "2025-12-31")),
        (("c2", "gte", "2025-01-01"),),
    ):
        plan = plan_for(table, "count_rows", None, *wrong)
        assert review_issue(table, chosen, plan).code == "date_field"


def test_review_does_not_confuse_a_total_column_with_a_group_threshold(table):
    req = request_for(
        table, "Sum duration where total > 10", share={"c4": "duration", "c5": "total"}
    )
    assert request_issue(table, req) is None
    assert review_issue(table, req, plan_for(table, "sum", "c4", ("c5", "gt", "10"))) is None


def test_cutoff_accepts_equivalent_bounds_and_rejects_an_extra_day(table):
    req = request_for(
        table,
        "Count rows past due.",
        focus={"kind": "cutoff", "column": "c2", "value": "2024-03-01"},
    )
    assert request_issue(table, req) is None
    for op, value in (("lt", "2024-03-01"), ("lte", "2024-02-29")):
        assert (
            review_issue(table, req, plan_for(table, "count_rows", None, ("c2", op, value))) is None
        )
    for bad in (("c2", "lte", "2024-03-01"), ("c3", "lt", "2024-03-01")):
        assert review_issue(table, req, plan_for(table, "count_rows", None, bad)).code == "cutoff"


def test_reversed_exclusions_and_unrequested_group_literals(table):
    req = request_for(table, "Skip orders for $1,020.50 or less. Sum charge per project.")
    for op in ("lt", "lte", "gte"):
        assert (
            review_issue(table, req, plan_for(table, "sum", "c5", ("c5", op, "1020.50"))).code
            == "filter"
        )
    assert review_issue(table, req, plan_for(table, "sum", "c5", ("c5", "gt", "1020.5"))) is None
    plan = plan_for(table, "sum", "c5", ("c6", "eq", "project"), group="c6")
    assert review_issue(table, request_for(table, "Sum charge per project"), plan).code == "filter"
    assert (
        review_issue(
            table, request_for(table, 'Sum charge per project where project is "project"'), plan
        )
        is None
    )


@pytest.mark.parametrize(
    "kind,column,value,correct,incorrect",
    [
        ("measure", "c4", None, ("sum", "c4"), ("sum", "c5")),
        ("measure", "c4", None, ("sum", "c4"), ("count_distinct", "c4")),
        ("identifier", "c1", None, ("count_distinct", "c1"), ("count_distinct", "c6")),
        ("rows", None, None, ("count_rows", None), ("count_distinct", "c1")),
        (
            "status",
            "c6",
            "A",
            ("count_rows", None, ("c6", "eq", "A")),
            ("count_rows", None, ("c6", "eq", "a")),
        ),
    ],
)
def test_model_cannot_override_a_reviewed_choice(table, kind, column, value, correct, incorrect):
    req = request_for(
        table, "Calculate by account.", focus=dict(kind=kind, column=column, value=value)
    )
    assert "focus" not in model_input(table, req)
    assert review_issue(table, req, plan_for(table, *correct)) is None
    assert review_issue(table, req, plan_for(table, *incorrect)).status == "clarify"


def test_operation_and_row_semantics(table):
    for q, op, col in (
        ("Average charge?", "sum", "c5"),
        ("What is the total charge?", "average", "c5"),
        ("How many different projects?", "count_rows", None),
        ("How many rows?", "count_distinct", "c1"),
    ):
        assert (
            review_issue(table, request_for(table, q), plan_for(table, op, col)).status == "clarify"
        )


def test_revision_binding(table):
    req = request_for(table, "Sum charge")
    other = replace(table)
    with pytest.raises(StaleRevision):
        request_issue(other, req)
    with pytest.raises(StaleRevision):
        review_issue(table, req, plan_for(other))


@pytest.mark.parametrize("context", [None, "raw", "confirmed"])
def test_correct_development_plans_still_reach_review(context):
    trials, _ = prepare("dev", LOCAL, context=context)
    for t in trials:
        if "op" in t.reference:
            assert request_issue(t.table, t.request) is None, t.reference["id"]
            assert review_issue(t.table, t.request, expected_plan(t)) is None, t.reference["id"]
