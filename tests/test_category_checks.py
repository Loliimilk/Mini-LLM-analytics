"""Verify that local spelling suggestions preserve exact, revision-bound filters."""

import pytest

from mini_llm_analytics.category_checks import category_checks, text_checks, text_spelling
from mini_llm_analytics.loader import read_table
from mini_llm_analytics.profiler import Reading, profile_table
from mini_llm_analytics.schemas import Condition, TablePlan
from mini_llm_analytics.sessions import StaleRevision


def plan_for(table, *conditions):
    return TablePlan(revision=table.revision, operation="count_rows", filters=conditions)


def equals(value, column="c1"):
    return Condition(column=column, operator="eq", value=value)


@pytest.mark.parametrize(
    "values,query,status,candidate",
    [
        (["Paid", "Paid", "Late"], "paid", "suggestion", "Paid"),
        (["Straße"], "STRASSE", "suggestion", "Straße"),
        (["Paid", "PAID"], "paid", "ambiguous", None),
        (["Paid", "PAID"], "Paid", None, None),
        (["Late"], "overdue", "unmatched", None),
        (["Paid "], "paid", "unmatched", None),
        (["   "], "missing", "unmatched", None),
        (["SS" * 256], "ß" * 256, "suggestion", "SS" * 256),
        (["SS" * 257], "ß" * 257, "unmatched", None),
        (["A\u202e"], "a\u202e", "unmatched", None),
    ],
)
def test_distinct_spellings_and_literal_limits(values, query, status, candidate):
    data = "status\n" + "\n".join(values)
    table = profile_table(read_table(data.encode(), "sample.csv")).with_reading(
        "c1", Reading.CATEGORY
    )
    plan = plan_for(table, equals(query))
    checks = category_checks(table, plan)
    expected = [] if status is None else [{"index": 0, "status": status, "candidate": candidate}]
    assert [c.model_dump() for c in checks] == expected
    assert plan.filters[0].value == query


def test_filter_indices_refer_to_original_plan_and_only_categories_are_checked():
    data = b"status,client,client_id,category\nPaid,Rose,ABC,Hardware\nUnpaid,Lee,XYZ,Tools"
    table = profile_table(read_table(data, "sample.csv"))
    plan = plan_for(
        table,
        equals("rose", "c2"),
        equals("abc", "c3"),
        Condition(column="c1", operator="is_present"),
        equals("unpaid"),
        equals("hardware", "c4"),
    )
    assert [c.model_dump() for c in category_checks(table, plan)] == [
        {"index": 3, "status": "suggestion", "candidate": "Unpaid"},
        {"index": 4, "status": "suggestion", "candidate": "Hardware"},
    ]
    changed = table.with_reading("c1", Reading.TEXT)
    with pytest.raises(StaleRevision):
        category_checks(changed, plan)
    assert not category_checks(changed, plan_for(changed, equals("unpaid")))


@pytest.mark.parametrize(
    "values,query,status,candidate",
    [
        (["Rye", "Rye"], "rye", "available", "Rye"),
        (["Straße"], "STRASSE", "available", "Straße"),
        (["Rye", "RYE"], "rye", "ambiguous", None),
        (["Rye", "RYE"], "Rye", None, None),
        (["Full"], "full light", "unmatched", None),
        (["Rye "], "rye", "unmatched", None),
        (["A\u202e"], "a\u202e", "unmatched", None),
        (["SS" * 257], "ß" * 257, "unmatched", None),
    ],
)
def test_text_checks_never_include_cell_values(values, query, status, candidate):
    data = "crop\n" + "\n".join(values)
    table = profile_table(read_table(data.encode(), "trays.csv")).with_reading("c1", Reading.TEXT)
    plan = plan_for(table, equals(query))
    expected = [{"index": 0, "status": status}] if status else []
    assert [c.model_dump() for c in text_checks(table, plan)] == expected
    assert text_spelling(table, "c1", query) == candidate
    assert plan.filters[0].value == query


def test_text_review_respects_readings_revisions_and_original_filter_positions():
    data = b"client,client_id,status\nAcme,A01,Paid\nBeta,A02,Open"
    table = profile_table(read_table(data, "example.csv"))
    plan = plan_for(
        table,
        Condition(column="c1", operator="is_present"),
        equals("a01", "c2"),
        equals("paid", "c3"),
        equals("acme"),
    )
    assert [c.model_dump() for c in text_checks(table, plan)] == [
        {"index": 3, "status": "available"}
    ]
    assert [c.index for c in category_checks(table, plan)] == [2]
    changed = table.with_reading("c1", Reading.IDENTIFIER)
    with pytest.raises(StaleRevision):
        text_checks(changed, plan)
    assert text_checks(changed, plan_for(changed, equals("acme"))) == []
    with pytest.raises(ValueError):
        text_spelling(changed, "c1", "acme")
