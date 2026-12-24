# Which deals should count?

[Watch the 60-second walkthrough](media/sales-walkthrough.mp4) · [Run the app](guide.md#run-locally) · [Read the model report](../evals/reports/extension-2026-12-24/README.md)

The video uses screenshots from the app and English captions. The first six
scenes use the bundled sample and make no model calls. The last two show results
from a separate live evaluation. You can follow the same steps below.

## Follow the calculation

| Time | Action | What to look for |
| --- | --- | --- |
| 0:00 | Open **Explore** with the sample. | All 100 deals add up to 9,538,000 RUB. Some are still pending or cancelled. |
| 0:06 | Choose **Demo** and select **How much did we sell?** | The preset asks which deals to include. |
| 0:13 | Select **Paid only**. | The 86 matching rows add up to 8,129,000 RUB. |
| 0:20 | Open **Calculation details**. | The operation is `sum`, status is `Paid` and category is unrestricted. |
| 0:28 | Close the details and select **What is the average paid amount by category?** | Electronics shows 115,222.22 RUB per deal. |
| 0:35 | Select **What was our net profit after taxes?** | The app explains that costs and taxes are missing. |

![The demo asks the user to choose Paid only or All deals](media/clarification.png)

## Check one bar independently

In **Explore**, set **Deal status** to **Paid** and **Category** to
**Electronics**. Keep **Total deal amount** and no grouping. The app should
show 27 deals worth 3,111,000 RUB. Divide that total by 27 to check the chart.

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
amounts = [int(row["amount_rub"]) for row in paid if row["category"] == "Electronics"]
assert len(rows) == 100 and len(paid) == 86
assert sum(int(row["amount_rub"]) for row in paid) == 8_129_000
assert len(amounts) == 27 and sum(amounts) == 3_111_000
mean = Decimal(sum(amounts)) / len(amounts)
assert mean.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal("115222.22")
```

For a quick check with different input, upload the
[11-deal file](../evals/datasets/extension_sales.csv). In **Demo**, select
**What is the total amount of paid deals?** The same plan now matches six
deals worth 1,704 RUB. Remove the upload to restore the sample.

## Inspect a real model failure

**0:41** · In the [recorded run](../evals/reports/extension-2026-12-24/summary.json),
Qwen3.5 4B passed 18 of 20 questions. All eight grouped results matched. Two
questions that called for a non-numeric answer failed.

**0:49** · Open [case 39](../evals/reports/extension-2026-12-24/README.md#what-went-wrong).
The question asked about Books. The model selected Clothing. You can replay
the saved decision on the original sample to see why a valid plan can produce
a misleading count.

To try a fresh question, [configure Ask AI](guide.md#ask-a-question-with-ai).
Ask **How much was paid for electronics?** Compare the category, status, row
count and total against the independent calculation above. A new model response
can differ from the saved results.
