# Calculate results on a local table

The Python API runs a structured plan without a model. React uses this
engine via FastAPI for sales and general uploads.
Run the following example from the repository root in the
[locked environment](guide.md#run-locally).

## Two correct counts, two different selections

The [synthetic log](../evals/general/vehicles.csv) records one accident per
row. The fixture owner confirms that `vehicle_id` identifies the vehicle.
Repeated IDs can represent different accidents. The log does not include
vehicles with no recorded accidents.

```python
from pathlib import Path

from mini_llm_analytics.loader import read_table
from mini_llm_analytics.profiler import Reading, profile_table
from mini_llm_analytics.table_executor import execute_table

path = Path("evals/general/vehicles.csv")
table = profile_table(read_table(path.read_bytes(), path.name))
ids = {c.name: c.id for c in table.columns}
table = table.with_reading(ids["vehicle_id"], Reading.IDENTIFIER)

base = {
    "revision": table.revision,
    "operation": "count_distinct",
    "column": ids["vehicle_id"],
}
accidents = [
    {"column": ids["accident_date"], "operator": "gte", "value": "2024-01-01"},
    {"column": ids["accident_date"], "operator": "lt", "value": "2025-01-01"},
]
sales = [{"column": ids["sale_year"], "operator": "eq", "value": 2024}]
first = execute_table(table, {**base, "filters": accidents})
second = execute_table(table, {**base, "filters": sales})
assert first.status == second.status == "success"
assert first.value == second.value == 2
assert first.row_numbers == (1, 2, 3)
assert second.row_numbers == (3, 4)

costs = execute_table(
    table,
    {
        "revision": table.revision,
        "operation": "average",
        "column": ids["repair_cost"],
        "filters": [],
        "group_by": {"column": ids["accident_date"], "interval": "year"},
    },
)
assert costs.value == 400 and costs.unit is None
assert costs.matched_rows == 4 and costs.contributing_rows == 3
assert costs.excluded_rows == (4,)
assert {g.key: g.value for g in costs.groups} == {2024: 400, 2025: None}
```

The cost column contains 500, 300, 400 and a blank. The 2025 group retains
its one matching row with no known cost. No currency is supplied. The average
uses the three recorded costs.

## Build a plan

- Use the current profile's revision and column IDs. A reload, confirmation,
  type change or unit change creates a new revision. Rebuild the plan against
  the new profile. IDs such as `c1` describe positions within that snapshot.
- Choose `count_rows` without a target, `count_distinct` for nonblank values,
  or `sum`, `average`, `min`, `max` for numeric columns. Years and identifiers
  cannot be used as measures. Check suggested types before relying on them.
- Supply `filters` explicitly. Use an empty list for all rows. Up to eight
  conditions combine with AND. Use `eq` for equality and `gt`, `gte`, `lt`,
  `lte` for numeric, year or date bounds. Use `is_missing` or `is_present`
  without an operand. Other comparisons skip missing cells.
- Use ISO dates, integer years, booleans and exact case-sensitive text.
  Send decimal fractions as strings such as `"-1.25"`. Binary floats,
  expressions, arbitrary operators and unknown plan fields are rejected.
- Optionally group on one column. The default interval is `value`. A date
  also accepts `year`. A missing key forms its own group with key `None`.

## Check units and results

Use `table.with_unit(measure_id, "USD")` for a known fixed unit or
`table.with_unit(measure_id, source=currency_id)` to link a field with per-row
labels. Both return a new profile. Keep this metadata under local control.

Without an explicit source, the executor checks contributing rows for
consistent labels in `currency`, `currency_code`, `валюта`, `unit` and
`units`. A numeric `unit` or `units` column is a measure. A table with
`product,units,price` can sum either numeric column independently.

The app shows an automatic label only for a single numeric measure.
A text `unit` or `units` column can label a measurement such as weight in
kg. A currency column can label `amount`, `price`, `unit_price` or `cost`.
Header matching ignores case and treats spaces as underscores. For
example, two quantities of 2 and 3 alongside USD give a total of 5.
Use an explicit [unit mapping](local-api.md#http-contract) for other
names or multiple measures.

Mixed or missing labels can still block a calculation even when no
automatic label would be displayed. This conservative check can affect
unrelated measures. Filter to a single unit or select the correct
source column explicitly. The executor performs no currency conversion.

| Status | Meaning |
| --- | --- |
| `success` | Read the value, unit, contributing count and optional groups. Zero is a valid result. |
| `invalid_plan` | A field, operation or operand failed validation. No fallback query ran. |
| `stale_plan` | The table revision changed. Review the current columns. |
| `no_matching_rows` | No rows survived the filters. |
| `no_values` | Rows matched but the target was blank in all of them. |
| `incompatible_units` | A unit was missing, inconsistent or in conflict with the declared unit. Check the mapping or filter to one unit. |

The result includes the applied plan for valid requests. Row numbers start
at one after the header. Exclusions refer to blank target cells. Repeated
nonblank keys contribute to the distinct calculation even though a key only
counts once. Grouped results include the overall value computed directly from
the filtered rows. The first 20 groups in source order are available through
`visible_groups`. Inspect `hidden_groups` and `groups` for the remaining count
and complete breakdown.

Amounts use decimal arithmetic with enough precision for the sum and at least
28 significant digits for division. The sales adapter still rounds average
amounts half up to two decimals. Plans, group labels and row positions can
reveal private information. Keep user results out of shared reports.

Run `uv run --locked pytest tests/test_table_executor.py tests/test_general_references.py`
to check manual calculations and validation. These tests make no model calls.
