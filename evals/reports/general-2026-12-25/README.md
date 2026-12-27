# Can Qwen choose the right rows?

On 25 December 2026, local Qwen3.5 4B passed **10 of 20 development
questions** and **9 of 13 check questions** under the original scoring
rules. Each split ran once with the same prompt and schema. The check set
contains **2/3** passes on renamed vehicle columns and **7/10** on a new
support-ticket table. Only the latter tests a different domain.

In one case the scorer rejected a valid plan. In another the model chose the
wrong field and still returned the expected answer. Both errors matter when
deciding whether to trust a result.

## Check split review

| ID | What happened |
| --- | --- |
| i03 | The question specified vehicles sold in 2024. The model still asked which date to use. |
| t02 | The plan added `closed_on is_present` to a date range. The original scorer penalized the extra predicate despite the correct answer of three and identical rows. |
| t05 | Asked for distinct accounts by queue, the model also filtered for the literal queue name “queue”. Neither Billing nor Access matched. |
| t09 | The model counted tickets opened in 2024 without asking whether the user meant opening or closing dates. |

**Post-hoc sensitivity check.** The [executor](../../../src/mini_llm_analytics/table_executor.py)
already skips blanks in comparisons. A [separate test](../../../tests/test_general_reports.py)
removed redundant presence checks on the same field across both runs. Only
`t02` changed verdict. With that rule the check score would be **10/13**
and development would stay **10/20**. The rule was identified after reading
the decisions. The following tables preserve the original scores.

## Results by profile

A calculation needs the correct plan, result (including status and unit),
and matching and excluded rows. Clarifications and refusals require the
right reason as well. A dash means no such question was asked. Errors
count final timeouts, provider failures and invalid responses.

| Profile | Full pass | Plan | Answer | Rows | Clarify | Refuse | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Development** | 10/20 | 6/14 | 7/14 | 8/14 | 3/5 | 1/1 | 1 |
| mixed | 3/5 | 1/3 | 1/3 | 1/3 | 2/2 | — | 0 |
| sales | 0/4 | 0/3 | 0/3 | 1/3 | 0/1 | — | 0 |
| unconfirmed | 2/2 | 1/1 | 1/1 | 1/1 | 1/1 | — | 0 |
| vehicles | 5/9 | 4/7 | 5/7 | 5/7 | 0/1 | 1/1 | 1 |
| **Check** | 9/13 | 8/11 | 9/11 | 9/11 | 0/1 | 1/1 | 0 |
| incidents | 2/3 | 2/3 | 2/3 | 2/3 | — | — | 0 |
| tickets | 7/10 | 6/8 | 7/8 | 7/8 | 0/1 | 1/1 | 0 |

## Latency and usage

| Profile | Median | p95 | HTTP attempts | Input tokens | Output tokens | USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Development** | 14.34 s | 28.37 s | 20 | 11936 | 1139 | unknown |
| mixed | 14.22 s | 16.07 s | 5 | 2988 | 169 | unknown |
| sales | 11.83 s | 37.65 s | 4 | 2320 | 137 | unknown |
| unconfirmed | 11.81 s | 13.31 s | 2 | 1167 | 67 | unknown |
| vehicles | 21.27 s | 28.37 s | 9 | 5461 | 766 | unknown |
| **Check** | 43.45 s | 161.83 s | 14 | 8579 | 1096 | unknown |
| incidents | 14.49 s | 28.39 s | 3 | 1853 | 205 | unknown |
| tickets | 52.43 s | 161.83 s | 11 | 6726 | 891 | unknown |

Each timer covers a single planner call, including validation, retries and
failed attempts. Loading the file, executing a proposed calculation and
rendering the UI are outside this interval. p95 uses nearest rank. For
fewer than 20 cases this is the maximum. These are measurements from a
shared machine under varying load. Some requests overlapped local tests
and a frontend build. Do not compare the profiles as benchmarks of speed.

In `t04` the first attempt received no HTTP response and a retry succeeded.
The total of 161.83 seconds includes both attempts. Token counts cover
only the final reported responses. The server provided no measurement of
discarded work. No verified prices or hardware and electricity costs were
available. Missing cost is recorded as `null`.

## What the failures tell us

- **Correct answer, wrong question.** In `v07` the question asks for the largest repair cost for accidents in 2023. Qwen filtered on `sale_year`. Both filters found zero records, so even comparing the selected rows would miss the mistake. Checking the predicate caught it.
- **Missing clarification.** In `v08`, “How many cars in 2024?” became a count of rows by year of sale. The accident date was also available. A [browser example](../../../docs/walkthrough.md#review-a-real-model-proposal) obtained a clarification with different context. A successful demonstration does not guarantee consistent decisions.
- **Unnecessary refusals.** The general planner declined the paid total (`s01`) and the sum of a numeric column (`m02`) as missing data. Both are computable. In `s03` it counted distinct statuses instead of returning a count for each status.
- **Validation.** In `v03` the planner returned `invalid_response`. The client discarded the invalid response. We cannot infer the exact cause from the stored decision.

## Reproduce the evidence

Run from the repository root with [uv](../../../docs/guide.md#run-locally).
No local model, API key or browser is needed for replay.

```sh
uv run --locked pytest -q tests/test_general_references.py tests/test_general_reports.py
uv run --locked python -m mini_llm_analytics.general_score evals/reports/general-2026-12-25/dev
uv run --locked python -m mini_llm_analytics.general_score evals/reports/general-2026-12-25/check
```

| Split | Inputs and settings | Recorded decisions | Local execution | Metrics |
| --- | --- | --- | --- | --- |
| Development | [Manifest](dev/manifest.json) | [Predictions](dev/predictions.jsonl) | [Scores](dev/scores.jsonl) | [Summary](dev/summary.json) |
| Check | [Manifest](check/manifest.json) | [Predictions](check/predictions.jsonl) | [Scores](check/scores.jsonl) | [Summary](check/summary.json) |

The [reference cases](../../general/README.md) predate collection. Python
replays the validated decisions on the synthetic tables and checks the
saved outputs. Invalid responses are recorded as failures. No questions,
prompts or reference answers were added to the per-request logs. The full
[system message](prompt.txt) and [decision schema](schema.json) are archived
separately. The manifests include SHA-256 fingerprints of both, the actual
user payloads, the fixtures and selected Python modules.

### Live configuration

- Windows, Python 3.12.16, local `llama-server` build `b1-3ea58b123`,
  Qwen3.5 4B (`qwen3.5:4b`, Q4_K_M). Model blob identifier
  `sha256-a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50`.
- One slot, 4,096 context tokens, three threads, temperature 0, reasoning
  disabled, 768 output tokens maximum. The SDK allows one retry.
- To collect a [new live run](../../general/README.md#collect-new-decisions),
  start the server with the same model and set `API_URL=http://127.0.0.1:11438/v1`
  and `MODEL=qwen3.5:4b`. The following example uses a local GGUF file.

```sh
llama-server -m MODEL.gguf --alias qwen3.5:4b --host 127.0.0.1 --port 11438 --reasoning off -c 4096 -b 64 -ub 32 -t 3 -np 1 --no-repack --no-warmup --no-webui --log-disable --sleep-idle-seconds 60
```

The check questions were public and reserved for this frozen run. Development
included earlier manual experiments on the vehicle example. Both splits are
small, and the profiles supply owner-defined context. These results say little
about arbitrary uploads, unseen languages or automatic type detection. The
[fixed-schema sales experiment](../extension-2026-12-24/README.md) used
different prompts, allowed values and scoring rules. Keep the results separate.
A new live call can differ even with temperature zero.
