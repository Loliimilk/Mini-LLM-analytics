# General table acceptance cases

These synthetic examples define expected behavior for the
[general planner](../../docs/local-api.md#optional-question-planning).
The [Python API](../../docs/table-queries.md) executes manual and reviewed plans.
The existing [sales evaluation](../README.md)
and its archived runs are independent of these cases.

The [business question suite](../business-v1/README.md) compares ordinary
language with technical controls on the same task. It has separate runs
for inferred and owner-confirmed profiles and its own scoring rules.

## Verify the [recorded runs](../reports/general-2026-12-25/README.md) offline

Run these commands from the repository root with [uv](../../docs/guide.md#run-locally).
The first two replay recorded decisions without calling a model.

```sh
uv run --locked python -m mini_llm_analytics.general_score evals/reports/general-2026-12-25/dev
uv run --locked python -m mini_llm_analytics.general_score evals/reports/general-2026-12-25/check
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
clarifications and refusals with fixed reasons. Passing the reference tests
establishes the expected results. Model accuracy comes from scoring actual decisions.

## Collect new decisions

Configure the OpenAI-compatible endpoint using `API_URL`, `MODEL` and, if
required, `API_KEY` in the [local configuration](../../docs/guide.md#ask-a-question-with-ai).
The CLI calls the provider directly. The browser's `TABLE_AI` switch has no
effect here. Review the synthetic data and sharing rules before running it.

```sh
uv run --locked python -m mini_llm_analytics.general_eval --split dev
```

Copy the run directory printed on startup. When collection finishes, replace
`RUN_DIRECTORY` below with that directory. The first command creates missing
reports. The second verifies them. Neither overwrites an existing report.

```sh
uv run --locked python -m mini_llm_analytics.general_score RUN_DIRECTORY --write
uv run --locked python -m mini_llm_analytics.general_score RUN_DIRECTORY
```

After freezing the configuration, collect the other split with
`uv run --locked python -m mini_llm_analytics.general_eval --split check`.
Score its own directory in the same way. The archived check results are now
public. For further tuning, reserve fresh questions before the next experiment.

Remote collection requires `--allow-remote` and may incur charges. Supply
`--usd-per-million INPUT OUTPUT` only with verified rates for this model.
Runs under `evals/runs/` are ignored by Git. Inspect decisions before sharing
them because filter literals can repeat information in questions.

## How scoring works

- The collector logs validated decisions and usage. Replay binds each plan to its table again. It checks case order and fingerprints of fixtures, approved inputs and predictions against the saved report. Use the matching repository revision if the inputs have changed.
- A calculation must match the operation, target, grouping and predicates. Reordering or repeating a predicate is harmless. Date and integer-year bounds use the same half-open representation. Other algebraic rewrites may still score differently.
- The result must also match the status, exact value or full group mapping, unit, selected rows and exclusions. Scores expose plan, answer and row checks separately. A failed request scores zero and stays in the denominator.
- A clarification or refusal needs both the expected decision and its [reason code](../../src/mini_llm_analytics/general_score.py). This measures the decision only. No human rating of explanatory prose is involved.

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

[Profiles](profiles.json) describe the fixture owner's assumptions. Listed roles
are confirmed except fields in `unconfirmed`, which retain their tentative status.
A raw upload starts
without a business definition. The same vehicle CSV has two profiles to test this.

For a model request, allow the question, approved row definition and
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
