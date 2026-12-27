"""Verify the table contract without a model, network or generated expressions."""

from decimal import Decimal

import pytest

from mini_llm_analytics.loader import DataError, read_table
from mini_llm_analytics.profiler import Reading, profile_table
from mini_llm_analytics.schemas import MAX_FILTERS, TablePlan
from mini_llm_analytics.table_executor import DISPLAY_GROUPS, execute_table

DATA = """order_id,year,placed,price,paid,region
001,2023,2023-12-31,-2.50,false,North
001,2024,2024-01-01,0,true,South
002,2024,2024-02-29,3.75,true,South
003,2025,2025-01-01,,false,West
004,2025,,12.50,,
"""


def profile(text=DATA):
    return profile_table(read_table(text.encode(), "data.csv"))


def run(table, **changes):
    plan = {"revision": table.revision, "operation": "count_rows", "filters": [], **changes}
    return execute_table(table, plan)


def condition(column, operator, value=None):
    return {"column": column, "operator": operator, "value": value}


@pytest.mark.parametrize(
    "change",
    [
        {"operation": "eval"},
        {"operation": "sum"},
        {"operation": "average", "column": "c1"},
        {"operation": "min", "column": "c2"},
        {"operation": "sum", "column": "c3"},
        {"operation": "max", "column": "c5"},
        {"operation": "sum", "column": "c6"},
        {"operation": "count_distinct"},
        {"operation": "count_distinct", "column": "c99"},
        {"column": "c1"},
        {"group_by": {"column": "c99"}},
        {"group_by": {"column": "c2", "interval": "year"}},
        {"group_by": {"column": "c3", "interval": "week"}},
        {"group_by": [{"column": "c2"}, {"column": "c3"}]},
        {"group_by": {"column": "c3", "code": "private"}},
        {"filters": None},
        {"filters": [condition("c1", "eq", "001")] * (MAX_FILTERS + 1)},
        {"unit": "USD"},
        {"limit": 1},
        {"revision": "other"},
    ],
)
def test_invalid_shape_and_incompatible_targets_are_rejected(change):
    answer = run(profile(), **change)
    assert answer.status == "invalid_plan"
    assert answer.plan is answer.matched_rows is answer.contributing_rows is None
    assert answer.value is None and not answer.groups and not answer.row_numbers
    assert "private" not in repr(answer)


@pytest.mark.parametrize(
    "bad",
    [
        condition("c0", "eq", "x"),
        condition("c7", "eq", "x"),
        condition("price", "eq", "1"),
        condition("c1", "eq", 1),
        condition("c1", "lt", "002"),
        condition("c2", "eq", "2024"),
        condition("c2", "gt", True),
        condition("c3", "lt", "2023-02-29"),
        condition("c3", "gte", "20240101"),
        condition("c4", "eq", True),
        condition("c4", "eq", 1.5),
        condition("c4", "eq", "3,75"),
        condition("c4", "eq", "NaN"),
        condition("c4", "eq", 10**512),
        condition("c5", "eq", 1),
        condition("c6", "eq", " "),
        condition("c6", "eq", "x" * 513),
        condition("c6", "contains", "o"),
        condition("c6", "eq"),
        condition("c6", "is_missing", "North"),
        {**condition("c6", "eq", "North"), "extra": "private"},
    ],
)
def test_validate_all_filters_before_empty_selection(bad):
    answer = run(profile(), filters=[condition("c1", "eq", "absent"), bad])
    assert answer.status == "invalid_plan" and answer.plan is None
    assert answer.value is None and answer.matched_rows is None


def test_revalidate_forged_and_missing_filters():
    table = profile()
    incomplete = {"revision": table.revision, "operation": "count_rows"}
    assert execute_table(table, incomplete).status == "invalid_plan"
    valid = TablePlan(**incomplete, filters=[])
    assert TablePlan.model_validate_json(valid.model_dump_json()) == valid
    forged = valid.model_copy(update={"operation": "unknown"})
    assert execute_table(table, forged).status == "invalid_plan"


def test_replacement_and_type_or_unit_changes_expire_previous_plans():
    table = profile()
    plan = run(table, operation="sum", column="c4").plan
    assert execute_table(table, plan).value == Decimal("13.75")
    for changed in (
        profile(),
        table.with_reading("c1", Reading.IDENTIFIER),
        table.with_reading("c4", Reading.TEXT),
        table.with_unit("c4", "EUR"),
    ):
        result = execute_table(changed, plan)
        assert result.status == "stale_plan" and result.plan is None
        assert result.value is None and not result.row_numbers


def test_literals_stay_literals_and_filters_survive_serialization():
    table = profile()
    filters = [
        condition("c1", "eq", "001"),
        condition("c2", "gte", 2024),
        condition("c4", "gt", "-2.50"),
        condition("c4", "lte", 0),
        condition("c5", "eq", True),
        condition("c3", "is_present"),
    ]
    answer = run(table, filters=filters)
    assert answer.row_numbers == (2,) and answer.value == 1
    filters.clear()
    assert len(answer.plan.filters) == 6
    assert (
        execute_table(table, TablePlan.model_validate_json(answer.plan.model_dump_json())) == answer
    )
    assert run(table, filters=[condition("c6", "eq", "North or true")]).status == "no_matching_rows"


def test_group_by_calendar_year_preserves_null_keys_and_empty_measures():
    answer = run(
        profile(), operation="sum", column="c4", group_by={"column": "c3", "interval": "year"}
    )
    assert answer.status == "success" and answer.value == Decimal("13.75")
    assert answer.contributing_rows == 4 and answer.excluded_rows == (4,)
    assert [(g.key, g.value, g.matched_rows, g.contributing_rows) for g in answer.groups] == [
        (2023, Decimal("-2.50"), 1, 1),
        (2024, Decimal("3.75"), 2, 2),
        (2025, None, 1, 0),
        (None, Decimal("12.50"), 1, 1),
    ]


def test_distinct_and_mean_are_computed_from_rows_instead_of_group_results():
    table = profile()
    groups = {"column": "c6"}
    distinct = run(table, operation="count_distinct", column="c1", group_by=groups)
    assert distinct.value == 4 and sum(g.value for g in distinct.groups) == 5
    average = run(table, operation="average", column="c4", group_by=groups)
    assert average.value == Decimal("3.4375")
    assert average.groups[1].value == Decimal("1.875")


def test_display_limit_does_not_change_the_overall_result():
    count = DISPLAY_GROUPS + 3
    table = profile("code\n" + "\n".join(f"a{i}" for i in range(count)))
    result = run(table, group_by={"column": "c1"})
    assert result.value == len(result.groups) == count
    assert len(result.visible_groups) == DISPLAY_GROUPS and result.hidden_groups == 3
    assert result.visible_groups[0].key == "a0"


def test_decimal_sum_preserves_small_values_after_cancellation():
    table = profile(
        "x\n123456789012345678901234567890\n0.00000000000001\n-123456789012345678901234567890"
    )
    assert run(table, operation="sum", column="c1").value == Decimal("0.00000000000001")


def test_unit_metadata_survives_separator_changes_but_not_role_changes():
    table = profile("price\n10\n20").with_unit("c1", "USD")
    assert table.with_reading("c1", Reading.COMMA).columns[0].unit == "USD"
    assert table.with_reading("c1", Reading.IDENTIFIER).columns[0].unit is None
    with pytest.raises(DataError):
        table.with_unit("c1", "  ")
    with pytest.raises(DataError):
        profile().with_unit("c2", "USD")


def test_link_a_nonstandard_currency_column_without_guessing_other_measures():
    table = profile("price,quantity,denomination\n10,2,USD\n30,7,EUR")
    linked = table.with_unit("c1", source="c3")
    assert run(linked, operation="sum", column="c1").status == "incompatible_units"
    assert run(linked, operation="sum", column="c2").value == 9
    filtered = run(linked, operation="sum", column="c1", filters=[condition("c3", "eq", "USD")])
    assert (filtered.value, filtered.unit) == (10, "USD")
    multiple = profile("price,quantity,currency\n10,2,USD")
    assert run(multiple, operation="sum", column="c2").unit is None
    with pytest.raises(DataError):
        table.with_unit("c1", source="c2")
    with pytest.raises(DataError):
        table.with_unit("c1")


@pytest.mark.parametrize("header", ["currency", "Currency Code", "unit", "units", "валюта"])
def test_mixed_units_block_arithmetic_until_filtered(header):
    table = profile(f"amount,{header}\n100,USD\n200,EUR\n75,\n,EUR")
    for op in ("sum", "average", "min", "max"):
        assert run(table, operation=op, column="c1").status == "incompatible_units"
    assert run(table).value == 4
    dollars = {"operation": "sum", "column": "c1", "filters": [condition("c2", "eq", "USD")]}
    result = run(table, **dollars)
    assert result.value == 100 and result.unit == "USD"
    assert run(table.with_unit("c1", "EUR"), **dollars).status == "incompatible_units"
    missing = run(table, operation="sum", column="c1", filters=[condition("c2", "is_missing")])
    assert missing.status == "incompatible_units" and missing.value is None


@pytest.mark.parametrize("measure", ["quantity", "attendees", "duration_minutes"])
def test_a_currency_column_does_not_make_an_unrelated_measure_monetary(measure):
    table = profile(f"{measure},price,currency\n2,10,USD\n3,20,USD")
    for version in (table, table.with_reading("c2", Reading.TEXT)):
        result = run(version, operation="sum", column="c1")
        assert (result.status, result.value, result.unit) == ("success", 5, None)


@pytest.mark.parametrize("header", ["units", "Units", "unit"])
def test_numeric_unit_headers_are_measures_not_per_row_labels(header):
    table = profile(f"product,{header},price\nA,2,10\nB,3,20")
    for column, total in (("c2", 5), ("c3", 30)):
        answer = run(table, operation="sum", column=column, group_by={"column": "c1"})
        assert (answer.status, answer.value, answer.unit) == ("success", total, None)
        assert answer.row_numbers == (1, 2)
    mixed = profile(f"product,{header},price,currency\nA,2,10,USD\nB,3,20,EUR")
    assert run(mixed, operation="sum", column="c3").status == "incompatible_units"


def test_numeric_currency_codes_and_invalid_explicit_sources_are_not_silently_ignored():
    codes = profile("amount,currency\n100,840\n200,978")
    assert run(codes, operation="sum", column="c1").status == "incompatible_units"
    linked = profile("amount,units\n100,01\n200,02").with_unit("c1", source="c2")
    edited = linked.with_reading("c2", Reading.DOT)
    assert run(edited, operation="sum", column="c1").status == "incompatible_units"


@pytest.mark.parametrize("header", ["unit", "units"])
def test_text_units_can_label_one_measure_but_not_multiple_measures(header):
    weight = profile(f"weight,{header}\n2,kg\n3,kg")
    total = run(weight, operation="sum", column="c1")
    assert (total.value, total.unit) == (5, "kg")
    mixed = profile(f"price,weight,{header}\n2,10,kg\n3,20,kg")
    for column in ("c1", "c2"):
        assert run(mixed, operation="sum", column=column).unit is None
    linked = mixed.with_unit("c2", source="c3")
    assert run(linked, operation="sum", column="c2").unit == "kg"


def test_explicit_units_keep_priority_over_auto_labels():
    table = profile("balance,currency\n2,USD\n3,USD")
    explicit = table.with_unit("c1", source="c2")
    result = run(explicit, operation="sum", column="c1")
    assert (result.value, result.unit) == (5, "USD")
    price = profile("price,currency\n0,USD\n,EUR")
    result = run(price, operation="sum", column="c1")
    assert (result.value, result.unit, result.excluded_rows) == (0, "USD", (2,))


def test_a_second_measure_prevents_automatic_price_labels_but_not_currency_checks():
    table = profile("quantity,price,currency\n2,10,USD\n3,20,EUR")
    assert run(table, operation="sum", column="c2").status == "incompatible_units"
    usd = dict(operation="sum", column="c2", filters=[condition("c3", "eq", "USD")])
    assert run(table, **usd).unit is None
    assert run(table.with_unit("c2", "USD"), **usd).unit == "USD"
