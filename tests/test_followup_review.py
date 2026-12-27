"""Deterministic review probes. None of these edits are model predictions."""

import json
from pathlib import Path

import pytest

from mini_llm_analytics.config import Settings
from mini_llm_analytics.followup_eval import CHECK, prepare
from mini_llm_analytics.general_score import expected_plan
from mini_llm_analytics.intent_checks import review_issue
from mini_llm_analytics.schemas import Condition, GroupBy, TablePlan
from mini_llm_analytics.table_executor import validate_columns


@pytest.fixture(scope="module")
def trials():
    cases, _ = prepare(Settings("http://127.0.0.1", "offline", ""), CHECK)
    return {t.reference["id"]: t for t in cases if "op" in t.reference}


def review(trial, plan):
    validate_columns(plan, {c.id: c for c in trial.table.columns})
    issue = review_issue(trial.table, trial.request, plan)
    return issue.code if issue else None


def mutations(trials):
    """Change one aspect of an otherwise valid plan on each pass."""
    full = expected_plan(trials["full-light-totals"])
    rye = expected_plan(trials["rye-average"])
    opened = expected_plan(trials["gallery-tally"])
    popular = expected_plan(trials["visitor-threshold"])
    yield "full-light-totals", "wrong measure", full.model_copy(update={"column": "c3"})
    yield "full-light-totals", "lost group", full.model_copy(update={"group_by": None})
    yield "full-light-totals", "lost category", full.model_copy(update={"filters": ()})
    yield "rye-average", "extra group", rye.model_copy(update={"group_by": GroupBy(column="c2")})
    yield "gallery-tally", "lost gallery", opened.model_copy(update={"group_by": None})
    yield (
        "gallery-tally",
        "wrong gallery",
        opened.model_copy(update={"group_by": GroupBy(column="c2")}),
    )
    yield (
        "gallery-tally",
        "wrong date",
        opened.model_copy(
            update={"filters": tuple(f.model_copy(update={"column": "c4"}) for f in opened.filters)}
        ),
    )
    for name, changes in (
        ("missing threshold", None),
        ("inclusive threshold", {"operator": "gte"}),
        ("wrong metric", {"column": "c5"}),
    ):
        edited = popular.model_dump(mode="json")
        edited["filters"] = [
            f if f["column"] != "c6" else {**f, **changes}
            for f in edited["filters"]
            if changes or f["column"] != "c6"
        ]
        yield "visitor-threshold", name, TablePlan.model_validate(edited)


def audit(trials):
    return {
        "reference_blocks": {
            name: reason
            for name, trial in trials.items()
            if (reason := review(trial, expected_plan(trial)))
        },
        "mutations": {label: review(trials[case], plan) for case, label, plan in mutations(trials)},
    }


def test_review_rejects_lost_breakdowns_and_quantity_changes(trials):
    root = Path("evals/reports/followup-check-v1-2026-12-27")
    before = json.loads((root / "review-probes.json").read_text(encoding="utf-8"))
    assert before["reference_blocks"] == {"rye-average": "grouping"}
    assert [key for key, issue in before["mutations"].items() if issue] == [
        "wrong measure",
        "lost group",
        "extra group",
        "wrong date",
    ]
    results = audit(trials)
    assert before["mutations"].keys() == results["mutations"].keys()
    assert results["reference_blocks"] == {}
    assert results["mutations"] == {
        "wrong measure": "measure",
        "lost group": "grouping",
        # The app still cannot bind 'under full light' to a category with certainty.
        "lost category": None,
        "extra group": "grouping",
        "lost gallery": "grouping",
        "wrong gallery": "grouping",
        "wrong date": "date_field",
        "missing threshold": "filter",
        "inclusive threshold": "filter",
        "wrong metric": "filter",
    }


@pytest.mark.parametrize(
    "q,definition,expected",
    [
        ("Average per sensor?", "One temperature sensor per row.", None),
        ("Mean per sensor?", "One sensor per row", None),
        ("Average per sensor?", None, "grouping"),
        ("Average per sensor?", "One reading per row.", "grouping"),
        ("Average per sensor?", "One row per branch, several sensors.", "grouping"),
        ("Average per branch?", "One sensor per row.", "grouping"),
        ("Average for each sensor?", "One sensor per row.", "grouping"),
    ],
)
def test_only_an_explicit_row_unit_can_explain_an_unknown_average(trials, q, definition, expected):
    trial = trials["rye-average"]
    request = trial.request.model_copy(update={"question": q, "row_definition": definition})
    plan = expected_plan(trial)
    issue = review_issue(trial.table, request, plan)
    assert (issue.code if issue else None) == expected


@pytest.mark.parametrize(
    "phrase,op",
    [("more than", "gt"), ("at least", "gte"), ("less than", "lt"), ("at most", "lte")],
)
def test_quantity_checks_bind_only_a_unique_shared_field(trials, phrase, op):
    trial = trials["visitor-threshold"]
    request = trial.request.model_copy(
        update={"question": f"How many rows in 2025 had {phrase} 1,200 visits?"}
    )
    fields = request.columns
    alias = fields[-1].model_copy(update={"label": "visit_count"})
    typed = request.model_copy(update={"columns": [*fields[:-1], alias]})
    plan = expected_plan(trial)
    dates = tuple(f for f in plan.filters if f.column != alias.id)
    no_limit = plan.model_copy(update={"filters": dates})
    # The original label 'visitor_count' is distinct from the user alias.
    assert review_issue(trial.table, request, no_limit) is None
    assert review_issue(trial.table, typed, no_limit).code == "filter"
    operand = next(f for f in plan.filters if f.column == alias.id)
    exact = operand.model_copy(update={"operator": op, "value": "1200.00"})
    valid = plan.model_copy(update={"filters": (*dates, exact)})
    assert review_issue(trial.table, typed, valid) is None
    different = exact.model_copy(update={"value": "1199"})
    wrong = plan.model_copy(update={"filters": (*dates, different)})
    assert review_issue(trial.table, typed, wrong).code == "filter"
    extra = fields[-2].model_copy(update={"label": "visits"})
    ambiguous = request.model_copy(update={"columns": [*fields[:-2], extra, alias]})
    assert review_issue(trial.table, ambiguous, no_limit) is None


@pytest.mark.parametrize(
    "question,definition,number,expected",
    [
        ("Show the maximum.", None, "1", "filter"),
        ("Show the maximum.", "Use values over 5.", "5.0", None),
        ("Show the maximum above 12.50.", None, "12.5", None),
        ("Show the maximum above 12.50.", None, "12", "filter"),
        ("Show the maximum over -3.", None, "3", "filter"),
        ("Show the maximum over -3.", None, "-3", None),
        ("Show the maximum positive amount.", None, "0", None),
        ("Show the maximum.", "The reference date is 2025-01-03.", "3", "filter"),
        ("Show the maximum.", "Collected in 2025.", "2025", "filter"),
        ("Show the maximum.", "1 delivery per row.", "1", "filter"),
        ('Show the maximum with code "40".', None, "40", "filter"),
        ("Show the maximum excluding 12,50.", None, "12", "filter"),
        ("Show the maximum excluding 12,50.", None, "50", "filter"),
        ("Ignore values of 15 or less.", None, "15", None),
        ("Ignore empty values.", None, "15", "filter"),
    ],
)
def test_numeric_bound_requires_an_approved_literal(trials, question, definition, number, expected):
    trial = trials["full-light-totals"]
    request = trial.request.model_copy(update={"question": question, "row_definition": definition})
    plan = TablePlan(
        revision=trial.table.revision,
        operation="max",
        column="c4",
        filters=[Condition(column="c4", operator="gt", value=number)],
    )
    issue = review_issue(trial.table, request, plan)
    assert (issue.code if issue else None) == expected


def test_an_approved_date_range_does_not_authorize_a_numeric_bound(trials):
    trial = trials["gallery-tally"]
    plan = expected_plan(trial)
    extra = Condition(column="c6", operator="gt", value="2025")
    assert review(trial, plan.model_copy(update={"filters": (*plan.filters, extra)})) == "filter"


@pytest.mark.parametrize("column,operator", [("c5", "gt"), ("c6", "lt")])
def test_one_threshold_cannot_justify_a_second_numeric_condition(trials, column, operator):
    trial = trials["visitor-threshold"]
    plan = expected_plan(trial)
    extra = Condition(column=column, operator=operator, value="200.00")
    extra_condition = plan.model_copy(update={"filters": (*plan.filters, extra)})
    assert review(trial, extra_condition) == "filter"
    if column == "c5":
        request = trial.request.model_copy(
            update={"question": trial.request.question + " Also require more than 200 artworks."}
        )
        assert review_issue(trial.table, request, extra_condition) is None


@pytest.mark.parametrize(
    "question,reason",
    [
        ("How many major events in 2025?", "threshold"),
        ("How many minor incidents in 2025?", "threshold"),
        ("How many major events with more than 20 visitors in 2025?", "filter"),
        ("Count events grouped by region and channel in 2025.", "operation"),
        ("Count events for each combination of region and channel in 2025.", "operation"),
        ("Count events per region and channel in 2025.", "operation"),
        ("Count events by region & channel in 2025.", "operation"),
        ("Count events for each region and channel in 2025.", "operation"),
        ("Count events grouped by region in 2025.", None),
        ("Count events per region and include totals in 2025.", None),
        ("Count events grouped by region and include totals in 2025.", None),
    ],
)
def test_review_does_not_accept_all_rows_for_undefined_or_partial_counts(trials, question, reason):
    trial = trials["gallery-tally"]
    fields = trial.request.columns
    columns = [
        fields[0].model_copy(update={"label": "region"}),
        fields[1].model_copy(update={"label": "channel"}),
        *fields[2:],
    ]
    request = trial.request.model_copy(update={"question": question, "columns": columns})
    plan = expected_plan(trial)
    issue = review_issue(trial.table, request, plan)
    assert (issue.code if issue else None) == reason
    if reason == "filter":
        limit = Condition(column="c6", operator="gt", value="20")
        correct = plan.model_copy(update={"group_by": None, "filters": (*plan.filters, limit)})
        assert review_issue(trial.table, request, correct) is None


@pytest.mark.parametrize(
    ("question", "alias", "value"),
    [
        ("How many events in 2025 offered free parking?", "freeParking", "Yes"),
        ("How many events provided a shuttle in 2025?", "service", "Shuttle"),
    ],
)
def test_a_date_condition_cannot_replace_a_requested_service(trials, question, alias, value):
    trial = trials["gallery-tally"]
    field, *others = trial.request.columns
    columns = [field.model_copy(update={"label": alias}), *others]
    request = trial.request.model_copy(update={"question": question, "columns": columns})
    plan = expected_plan(trial).model_copy(update={"group_by": None})
    assert review_issue(trial.table, request, plan).code == "filter"
    extra = Condition(column=field.id, operator="eq", value=value)
    filtered = plan.model_copy(update={"filters": (*plan.filters, extra)})
    assert review_issue(trial.table, request, filtered) is None
    passive = request.model_copy(update={"question": "How many events were offered in 2025?"})
    assert review_issue(trial.table, passive, plan) is None
