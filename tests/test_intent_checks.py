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


def plan_for(table, operation="sum", column="c5", *filters, group=None, interval="value"):
    return TablePlan(
        revision=table.revision,
        operation=operation,
        column=column,
        filters=[dict(column=k, operator=op, value=v) for k, op, v in filters],
        group_by={"column": group, "interval": interval} if group else None,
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
    assert request_issue(table, hidden).code == "no_shared_date"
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


def test_date_and_measure_are_both_required_even_when_their_order_changes(table):
    question = "What is the total per account in 2025?"
    date = {"kind": "date_field", "column": "c2"}
    measure = {"kind": "measure", "column": "c5"}
    assert request_issue(table, request_for(table, question)).code == "date_field"
    assert request_issue(table, request_for(table, question, focus=date)).code == "measure"
    assert request_issue(table, request_for(table, question, focus=measure)).code == "date_field"
    for pair in ([date, measure], [measure, date]):
        req = request_for(table, question, focus=pair)
        assert request_issue(table, req) is None
        bounds = [("c2", "gte", "2025-01-01"), ("c2", "lt", "2026-01-01")]
        good = plan_for(table, "sum", "c5", *bounds, group="c1")
        assert review_issue(table, req, good) is None
        wrong_dates = [("c3", op, value) for _, op, value in bounds]
        for code, plan in (
            ("date_field", plan_for(table, "sum", "c5", *wrong_dates, group="c1")),
            ("measure", plan_for(table, "sum", "c4", *bounds, group="c1")),
            ("grouping", plan_for(table, "sum", "c5", *bounds, group="c6")),
            ("grouping", plan_for(table, "sum", "c5", *bounds)),
        ):
            assert review_issue(table, req, plan).code == code


@pytest.mark.parametrize("cue", ["by year", "grouped by year", "per year", "for each year"])
def test_year_breakdown_must_use_the_chosen_field_even_if_it_is_also_filtered(table, cue):
    question = f"Count rows {cue}"
    assert request_issue(table, request_for(table, question)).code == "date_field"
    chosen = request_for(
        table,
        question + " Use opened_on for the time period.",
        focus={"kind": "date_field", "column": "c2"},
    )
    assert request_issue(table, chosen) is None
    for group, interval, issue in (
        (None, "value", "grouping"),
        ("c2", "value", "grouping"),
        ("c3", "year", "date_field"),
    ):
        proposal = plan_for(
            table, "count_rows", None, ("c2", "gte", "2024-01-01"), group=group, interval=interval
        )
        assert review_issue(table, chosen, proposal).code == issue
    # Even without a follow-up, grouping a date by day is not an annual breakdown.
    single = request_for(table, question, share={"c2": "event"})
    assert review_issue(table, single, plan_for(table, "count_rows", None, group="c2"))
    annual = plan_for(table, "count_rows", None, group="c2", interval="year")
    assert review_issue(table, single, annual) is None
    assert review_issue(table, chosen, annual) is None


def test_annual_breakdown_cannot_hide_a_second_dimension(table):
    request = request_for(
        table,
        "Count rows by year for each account? Use opened_on for the time period.",
        focus={"kind": "date_field", "column": "c2"},
    )
    annual = plan_for(table, "count_rows", None, group="c2", interval="year")
    assert review_issue(table, request, annual).code == "grouping"


@pytest.mark.parametrize("values", ["13/04/2024", "03/03/2024", "00/02/2024", "not a date"])
def test_only_ambiguous_shared_text_suggests_checking_date_order(values):
    table = profile_table(read_table(f"field\n{values}\n".encode(), "events.csv"))
    assert request_issue(table, request_for(table, "Count rows in 2024")).code == "no_shared_date"


def test_a_choice_cannot_turn_a_hidden_measure_into_a_different_fact(table):
    hidden = request_for(
        table,
        "What is the average per account in 2025?",
        share={"c1": "account", "c2": "start_date"},
        focus={"kind": "date_field", "column": "c2"},
    )
    assert request_issue(table, hidden).code == "missing_measure"
    tax = request_for(table, "Total tax?", focus={"kind": "measure", "column": "c4"})
    assert request_issue(table, tax).code == "missing_measure"


@pytest.mark.parametrize(
    "question,issue",
    [
        ("Total per manager?", "grouping"),
        ("Total per account?", None),
        ("Total grouped by account.", None),
        ("Total for each customer?", "grouping"),
        ("Show the sum and maximum per account.", "operation"),
        ("Convert the total to CAD per account.", "operation"),
        ("Total per account for converted leads?", None),
    ],
)
def test_review_does_not_replace_missing_dimensions_or_operations(table, question, issue):
    req = request_for(table, question, focus={"kind": "measure", "column": "c5"})
    result = review_issue(table, req, plan_for(table, "sum", "c5", group="c1"))
    assert (result.code if result else None) == issue


def test_status_is_not_a_cutoff_and_a_cutoff_does_not_define_status(table):
    share = {"c2": "deadline", "c6": "payment_status"}
    question = "Count overdue rows."
    date = {"kind": "cutoff", "column": "c2", "value": "2025-03-01"}
    status = {"kind": "status", "column": "c6", "value": "Open"}
    req = request_for(table, question, share=share, focus=status)
    assert request_issue(table, req).code == "cutoff"
    req = request_for(table, question, share=share, focus=date)
    assert request_issue(table, req).code == "status"
    unrelated = request_for(
        table,
        question,
        share={**share, "c1": "branch"},
        focus=[date, {"kind": "status", "column": "c1", "value": "Blue"}],
    )
    assert request_issue(table, unrelated).code == "status"
    req = request_for(table, question, share=share, focus=[date, status])
    assert request_issue(table, req) is None
    bounds = ("c2", "lte", "2025-02-28")
    exact = ("c6", "eq", "Open")
    plan = plan_for(table, "count_rows", None, bounds, exact)
    assert review_issue(table, req, plan) is None
    conflict = plan_for(table, "count_rows", None, bounds, exact, ("c2", "lt", "2025-02-10"))
    assert review_issue(table, req, conflict).code == "cutoff"
    named = request_for(table, "Count overdue rows with status Open.", share=share, focus=date)
    assert request_issue(table, named) is None
    assert review_issue(table, named, plan) is None
    for filters in ([bounds], [bounds, ("c6", "eq", "Closed")]):
        wrong = plan_for(table, "count_rows", None, *filters)
        assert review_issue(table, named, wrong).code == "filter"


def test_review_does_not_confuse_a_total_column_with_a_group_threshold(table):
    req = request_for(
        table, "Sum duration where total > 10", share={"c4": "duration", "c5": "total"}
    )
    assert request_issue(table, req) is None
    assert review_issue(table, req, plan_for(table, "sum", "c4", ("c5", "gt", "10"))) is None


@pytest.mark.parametrize("phrase", ["large orders", "small deals", "long rentals", "short jobs"])
def test_undefined_size_cannot_turn_into_all_rows_or_a_guessed_limit(table, phrase):
    question = f"What is the total for {phrase}?"
    focus = {"kind": "measure", "column": "c5"}
    request = request_for(table, question, focus=focus)
    guessed = plan_for(table, "sum", "c5", ("c4", "gt", "10"))
    assert review_issue(table, request, plan_for(table)).code == "threshold"
    assert review_issue(table, request, guessed).code == "threshold"
    explicit = request_for(table, question + " Include duration over 10.", focus=focus)
    assert review_issue(table, explicit, guessed) is None
    defined = request_for(
        table, question, share={"c5": "charge", "c6": phrase.replace(" ", "_")}, focus=focus
    )
    assert review_issue(table, defined, plan_for(table, "sum", "c5", ("c6", "eq", "A"))) is None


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
