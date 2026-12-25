# Can you verify the model's answer?

[Run the app](guide.md#run-locally) · [Inspect a real model failure](#inspect-a-real-model-failure)

## Count vehicles and accidents

1. Choose **Upload file**, leave **Use sales profile** unchecked and select
   the [vehicle log](../evals/general/vehicles.csv). Check the preview and
   select **Use this file**. Each row records one accident.
2. Select **Group by**, choose `accident_date`, set **Interval** to **Year**
   and apply. The 2024 group has three rows.
3. Select **Measure** → **Count distinct**, choose `vehicle_id` and apply.
   The 2024 group now shows two vehicles. ID `001` appeared twice.
4. Switch to **Average** on `repair_cost`. The 2024 average is 400.
   The 2025 amount is missing. Check **Excluded** in the source rows.
5. Use **History** to reopen the distinct count.

![Distinct vehicle IDs grouped by accident year in the React workspace](media/react-vehicles.png)

## Review a real model proposal

With [model planning enabled](guide.md#ask-a-question-with-ai), try two
questions on the synthetic log. Review the provider before each request.

1. Ask **How many cars in 2024?** Share the four field descriptions.
   The question could refer to the sale year or the accident date. If
   the model guesses, inspect the proposed filters before accepting them.
2. Ask **How many distinct vehicle IDs had an accident in 2024?** Share
   just `vehicle_id` and `accident_date`. Enter **One accident for one vehicle.**
   in the optional row description. Check **Preview data sent to model**.

![Local Qwen proposal with a distinct count and both date boundaries](media/react-plan.png)

In an early development run, Qwen proposed a row count with a target column
for the first question. Validation rejected it. The revised schema separates
clarifications, refusals, row counts and calculations on a column.

The final browser run with local Qwen3.5 4B produced these two responses.

| Question | Decision | Model time | Attempts | Input / output tokens |
| --- | --- | ---: | ---: | ---: |
| Ambiguous | Clarify the date field | 7.318 s | 1 | 586 / 31 |
| Specific | Count distinct vehicle IDs by accident date range | 24.466 s | 1 | 552 / 129 |

These are individual development requests after tuning. They do not measure
generalization or typical latency. The automated browser suite simulates
model responses. No provider fee or hardware cost was measured.

Look for a distinct count and an inclusive range from January 1 through
December 31 on `accident_date`. Correct any mistakes with **Measure**,
**Filters** or **Group by**. Confirm the interpretation, then select
**Run calculation** and check the IDs.
The three rows are `001`, `001` and `002`. Filtering by `sale_year` instead
would also give two unique vehicles, but they would be `002` and `003`.
Checking only the final count would miss that mistake.

Select the filename and **Return to sales sample** to continue.

## Check a sales question offline

Open **Examples** → **How much did we sell?** Choose **Paid only** for
$69,519 across 86 deals. Try **All deals** for $84,099 across 100 deals.
The difference is the value of pending and cancelled deals. The question
alone leaves the business definition open.

Select **Examples** → **What is the average paid amount by category?**
The Electronics group shows **$1,002.93**. Expand **How it’s calculated**
to inspect the plan. Check the payment status filter and the grouping.
Select Electronics and **Filter to this group** to inspect the 27 deals.

## Check one bar independently

Change **Measure** to **Total amount**. The paid electronics total is
$27,079. Divide that total by 27 to check the chart.

To repeat this check outside the app, run the following Python from the
repository root. It reads the sample directly with the standard library.

```python
import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sample = Path("src/mini_llm_analytics/sales.csv")
with sample.open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
paid = [row for row in rows if row["status"] == "Paid"]
amounts = [int(row["amount_usd"]) for row in paid if row["category"] == "Electronics"]
assert len(rows) == 100 and len(paid) == 86
assert sum(int(row["amount_usd"]) for row in paid) == 69_519
assert len(amounts) == 27 and sum(amounts) == 27_079
mean = Decimal(sum(amounts)) / len(amounts)
assert mean.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal("1002.93")
```

For a second input, check **Use sales profile** before uploading the
[11-deal file](../evals/datasets/extension_sales.csv). Under **Examples**,
select **What is the total amount of paid deals?** The same plan now matches
six deals worth $2,045. Use the filename menu to return to the sample.

## Inspect a real model failure

In a separate [archived evaluation](../evals/reports/extension-2026-12-24/summary.json),
Qwen3.5 4B passed 18 of 20 questions. All eight grouped results matched. Two
questions that called for a non-numeric answer failed.

Open [case 39](../evals/reports/extension-2026-12-24/README.md#what-went-wrong).
The question asked about Books. The model selected Clothing. You can replay
the saved decision on the original sample to see why a valid plan can produce
a misleading count.

To try a fresh question, [enable model planning](guide.md#ask-a-question-with-ai).
Ask **How much was paid for electronics?** Compare the category, status, row
count and total against the independent calculation above. A new model response
can differ from the saved results.
