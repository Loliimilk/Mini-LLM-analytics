# Sales planner evaluation, 24 December 2026

A correct sum can answer the wrong question. When asked **How much did we sell?**,
the initial model counted pending and cancelled deals toward sales. It returned
9,538,000 RUB instead of asking which payment statuses to include. That is
1,409,000 RUB above the total for paid deals. The query passed schema validation.

## Method

The app sent one fresh question at a time through the same planner as **Ask AI**.
The executor calculated the answer from the [original 100-deal table](../fixtures-rub/sample.csv).
The scorer checked the decisions and results against the [original reference set](../fixtures-rub/sales.csv).
This report predates the USD demo. The saved scores apply to the archived inputs.
No example plan from Demo was used. The four development runs reused the same
12 questions, so they are paired comparisons on familiar inputs. The separate
8-question check split is public and was run once after prompt selection.

- Windows, Python 3.12.16, Ollama 0.40.24, local `qwen3.5:4b`, Q4_K_M.
- Model digest `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
- Temperature 0, maximum 256 generated tokens, reasoning disabled, 2,048-token
  context, one request at a time. Each run started a new local server. The first
  request and all SDK retries are included in latency.
- Latency is measured at the service boundary. With 8 or 12 observations,
  nearest-rank p95 is simply the slowest question. These timings describe one
  machine and include variation from local workloads.
- No paid API was used. Local electricity and hardware costs were not measured.
  Token counts are provider-reported for the final response. They cannot price
  a failed attempt. No token rates were supplied, so dollar estimates are null.

## Development findings

1. [Initial prompt](prompt-1.txt) missed the ambiguity in case 17. The returned
   plan used `sum` with both filters null. The executor followed it correctly.
2. [Explicit payment scope](prompt-2.txt) fixed case 17 but asked for a payment
   status on a net-profit question (case 18). The table has no costs or taxes.
   No payment filter could make that calculation possible.
3. [Ordered rules](prompt-3.txt) checked unsupported metrics first. Both
   non-numeric cases passed. Case 2 then produced 1,137,000 RUB because the
   planner restricted "all deals including unpaid ones" to Pending. The request
   for case 4 received HTTP 500 and then 200. Its 23.18 s latency includes both
   attempts. The cause of the first failure is unknown.
4. [Scope rule](prompt-4.txt) distinguishes an inclusive total from a restriction
   to one subgroup. The planner now used all 100 rows in case 2 and
   passed all 12 development cases. Its code, prompt and data fingerprints
   match the subsequent check run.

## Results

| Run and evidence | Correct | Plans | Values + units | Non-numeric | Median | p95 | Input / output tokens | HTTP attempts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Dev 1](20261224T123554226962Z-dev/results.jsonl) | 11/12 | 10/10 | 10/10 | 1/2 | 8.33 s | 16.22 s | 2933 / 422 | 12 |
| [Dev 2](20261224T123816458873Z-dev/results.jsonl) | 11/12 | 10/10 | 10/10 | 1/2 | 7.36 s | 15.61 s | 3749 / 196 | 12 |
| [Dev 3](20261224T124018596752Z-dev/results.jsonl) | 11/12 | 9/10 | 9/10 | 2/2 | 7.60 s | 23.18 s | 3665 / 195 | 13 |
| [Dev 4](20261224T124235251987Z-dev/results.jsonl) | 12/12 | 10/10 | 10/10 | 2/2 | 8.82 s | 15.86 s | 4085 / 195 | 12 |
| [Check](20261224T124442478975Z-check/results.jsonl) | 7/8 | 6/6 | 6/6 | 1/2 | 7.86 s | 25.01 s | 2720 / 138 | 9 |

**Check result: 7/8 (87.5%).** All six numeric cases had the exact plan, number
and unit. The salary question produced the correct unsupported status. The only
failure was [case 19](20261224T124442478975Z-check/results.jsonl), which asked
for the total for Toys, a category outside the catalog. An HTTP 500 was followed
by HTTP 200 on retry. The planner rejected the response as `invalid_response`
after 25.01 s. It withheld the total but failed to return `unknown_category`.
The raw response is not logged, so the precise validation failure is unknown.
The check split was not rerun or used to revise the prompt.

The two final splits account for 20 questions and 21 HTTP attempts. Their
combined result is 19/20 including development questions. Use 7/8 for the
check split when discussing performance on questions outside development.

## What the comparison can show

The first three prompts all passed 11 of 12 cases, but failed in different ways.
The final prompt passed 12 of 12 development cases. Its median rose from 8.33 s
to 8.82 s, and the reported input tokens rose from 2,933 to 4,085. The measurements
do not establish that the longer prompt caused the latency change.

The check questions were already visible in the repository. Some use the same
concepts and combinations as development cases. In particular, the check split
has no ambiguous payment-scope question. Only development case 17 tested the
new clarification rule. Testing fresh paraphrases and different sales tables
would give stronger evidence of generalization.

## Verify the evidence

Each run directory includes the manifest, the full structured result for every
question and a summary. The [evaluation guide](../../README.md) defines the
metrics. From the repository root, run the following command offline.

```sh
uv run --locked pytest tests/test_evaluation.py -k replay
```

The test re-scores the saved results, checks the summaries, verifies the prompt
fingerprints and compares the frozen run configuration against the development
archive. It does not send questions or claim that a fresh generation will match.
