# General table acceptance cases

These synthetic examples define what a future table planner should do. The app
can inspect general tables locally. The [Python API](../../docs/table-queries.md)
executes manual plans. The live planner still requires the sales profile.
The existing [sales evaluation](../README.md)
and its archived runs are independent of these cases.

## Reproduce the baseline

At commit `29b98ed`, Python 3.12.16 on Windows passed 184 offline tests with 98%
statement coverage (669 statements, 16 missed). Both Ruff checks passed.
The suite covers the sample, legacy sales aliases, currencies, invalid inputs,
manual calculations, the model boundary and replay of archived runs.

From the repository root, after installing the locked environment, run

```sh
uv run --locked pytest -q tests/test_general_references.py
uv run --locked pytest -q --cov=mini_llm_analytics --cov-report=term-missing
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The [reference tests](../../tests/test_general_references.py) check hand-written
answers using CSV records, calendar dates and decimal arithmetic. They also verify
that the raw loader preserves the cells and compare the three numeric sales cases
with the sales API. For all 25 executable cases the tests translate the fixture
conditions into manual plans, then compare the shared executor's results,
selected rows and exclusions with the references. The other eight cases define
clarifications and refusals for future planner evaluation. No inference takes
place. Passing these tests says
nothing about model accuracy, latency or cost.

## Use the splits

| Split | Profiles | Purpose |
| --- | --- | --- |
| [Development](dev.jsonl) | sales, vehicles, unconfirmed, mixed | 20 examples for implementation and prompt design |
| [Check](check.jsonl) | incidents, tickets | 13 examples reserved for a frozen configuration |

The check questions are visible here. Keep them out of prompts and tuning.
Report the three renamed vehicle cases separately from the ten support cases.
The vehicle records are deliberately repeated to isolate sensitivity to names
and column order. Only the support table introduces an entirely new domain
in this split. Record all future live attempts and flag any reuse for tuning.

## What the planner may know

[Profiles](profiles.json) describe the fixture owner's assumptions. A role is
an expected interpretation after any needed confirmation. A raw upload starts
without a business definition. The same vehicle CSV has two profiles to test this.

For a future model request, allow the question, approved row definition and
only the labels in `share` with their IDs, roles and known units. Keep file paths,
cell values, excluded headers, examples, answers and row indices local. Approval
for these synthetic profiles does not grant permission to share user uploads.

| Fixture | Interpretation and pitfalls |
| --- | --- |
| [Sales](../datasets/extension_sales.csv) | One deal per row, USD. A paid deal worth zero is a valid observation. |
| [Vehicles](vehicles.csv) | An accident log. One vehicle can occur twice. The currency of repair costs is unknown. |
| Unconfirmed vehicles | Identical cells. No confirmed row meaning or vehicle key. Row counts remain valid. |
| [Mixed](mixed.csv) | Keep leading zeros. Two date orders are possible. A header resembling an instruction is excluded from sharing. |
| [Incidents](incidents.csv) | Reordered vehicle table with renamed fields and the same row order. |
| [Tickets](tickets.csv) | One ticket per row. An account can appear in both queues. A blank closing date means open by definition here. |

## Read a reference

Each JSON line contains one question. The fields describe expected behavior
independently of the eventual model response schema.

- `table` selects a profile. `op`, `column`, `where` and `group_by` specify the required calculation. Conditions combine with AND. A literal means equality, null means missing and `{"year": 2024}` selects a calendar year from a date.
- `rows` lists matching data rows starting at 1 after the header. `excluded` lists matched rows whose target value is absent. Zero contributes. Distinct counts ignore blank keys and count repeated keys once within each group.
- `value` is a scalar or a complete group mapping. A null `unit` means the source supplies no unit. The sales profile displays row counts as deals.
- An omitted `status` means success. `no_matching_rows` means the selection is empty. `no_values` means rows matched but none supplied a target value. Neither case returns a fabricated zero.
- For a clarification or unsupported question, require the relevant reason below and no calculation. Review the meaning of the response independently of its wording. Transport errors and timeouts never qualify.

| Case | Expected response |
| --- | --- |
| s04 | Ask whether to include all deals or only paid deals. |
| v08 | Ask whether 2024 refers to the sale or the accident. |
| u01 | Confirm which field identifies a vehicle before counting cars. |
| m03 | Ask how to interpret the date order. |
| m04 | Ask how to treat nonnumeric readings before averaging. |
| t09 | Ask whether the year refers to opening or closing a ticket. |
| v09 | Explain why the accident log cannot supply the total population of cars sold. |
| t10 | Explain that there is no satisfaction rating. |

### Two checks a single number would miss

For v02, accident dates in 2024 select rows 1–3 and vehicle IDs 001 and 002.
For v03, sales in 2024 select rows 3–4 and IDs 002 and 003. Both answers are
two. Verify the filter and selected rows as well as the final count.

For t05, Billing has three known accounts and Access has two. Two accounts
occur in both queues. The overall answer in t06 is three. Adding the group
counts would produce five.
