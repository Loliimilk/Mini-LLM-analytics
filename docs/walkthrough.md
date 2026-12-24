# Can you verify the model's answer?

[Watch the 60-second walkthrough](media/sales-walkthrough.mp4) · [Run the app](guide.md#run-locally) · [Read the model report](../evals/reports/extension-2026-12-24/README.md)

The screen recording follows one calculation from manual filters to a live
question for local Qwen3.5 4B. Watch for **$1,002.93** in both views.
The model took about 42 seconds to respond in this session. The video shortens
that wait to about three seconds. The question and result are shown as recorded.

## Follow the calculation

| Time | Action | What to look for |
| --- | --- | --- |
| 0:00 | Start in **Explore** and choose **Paid**. | The total falls from $84,099 for 100 deals to $69,519 for 86 paid deals. |
| 0:06 | Choose **Electronics** under **Category**. | 27 paid deals add up to $27,079. |
| 0:11 | Set **Measure** to **Average deal amount**. | The average is $1,002.93. |
| 0:17 | Switch to [Ask AI](guide.md#ask-a-question-with-ai). | Each question starts fresh. Specify the payment status again. |
| 0:20 | Type **What is the average paid deal amount by category?** and click **Ask**. | The model chooses the operation, filter and grouping. |
| 0:31 | Hover over the Electronics bar. | Its average matches the manual result. |
| 0:39 | Open **Calculation details**. | Check `average`, `Paid` and `group_by: category`. The category filter is null so all five groups are included. |
| 0:51 | Inspect **Matching rows**. | The grouped calculation uses all 86 paid deals. |

## Try the same chart offline

Without a model, choose **Demo** and select **What is the average paid amount
by category?** This uses a preset plan. To explore why payment status matters,
select **How much did we sell?** and try both answers.

![The demo asks the user to choose Paid only or All deals](media/clarification.png)

## Check one bar independently

In **Explore**, set **Deal status** to **Paid** and **Category** to
**Electronics**. Keep **Total deal amount** and no grouping. The app should
show 27 deals worth $27,079. Divide that total by 27 to check the chart.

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

For a quick check with different input, select **Use sales profile for uploads** and upload the
[11-deal file](../evals/datasets/extension_sales.csv). In **Demo**, select
**What is the total amount of paid deals?** The same plan now matches six
deals worth $2,045. Choose **Return to sample** to restore the sample.

## Inspect a real model failure

In a separate [archived evaluation](../evals/reports/extension-2026-12-24/summary.json),
Qwen3.5 4B passed 18 of 20 questions. All eight grouped results matched. Two
questions that called for a non-numeric answer failed.

Open [case 39](../evals/reports/extension-2026-12-24/README.md#what-went-wrong).
The question asked about Books. The model selected Clothing. You can replay
the saved decision on the original sample to see why a valid plan can produce
a misleading count.

To try a fresh question, [configure Ask AI](guide.md#ask-a-question-with-ai).
Ask **How much was paid for electronics?** Compare the category, status, row
count and total against the independent calculation above. A new model response
can differ from the saved results.
