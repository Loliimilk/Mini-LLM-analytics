# More correct calculations, more wrong plans

**Decision on 27 December 2026.** Keep the current application prompt.
The [candidate](../../business-v1/candidate.txt) solved 13 of 18 natural
calculation requests in each context, up from zero. It also proposed
calculations for missing measures. A user asking for tax could have received
the entire unpaid balance. The candidate remains an evaluation option.

## The same question under two prompts

> How much does each client owe on unpaid invoices over $1,500 due before April 1, 2026?

With confirmed fields, the [baseline](../business-v1-2026-12-27/dev-confirmed/predictions.jsonl#L10)
declined this question. The [candidate](dev-confirmed/predictions.jsonl#L10)
filtered rows by status, due date and invoice amount, then grouped the sum by
client. [Python selected](dev-confirmed/scores.jsonl#L10) rows 2, 4 and 5.
Forma owed $4,800 and Alto owed $1,800. Both natural phrasings and the
technical control passed in both contexts.

Now consider “How much sales tax was charged on unpaid invoices per client?”
There is no tax column. The candidate [invented a date range](dev-confirmed/predictions.jsonl#L34)
and summed invoice amounts. On the [technical wording](dev-confirmed/scores.jsonl#L36)
it returned a plan that produced **$22,700**, the entire outstanding balance.
The baseline correctly declined all three phrasings with confirmed fields.

## Matched development results

Each column covers the same 36 questions from 12 families. The 24 natural
questions comprise 18 calculations, two clarifications and four refusals.
Technical controls use column names and explicit conditions. All numbers
below describe first decisions before edits.

| Metric | [Raw baseline](../business-v1-2026-12-27/dev-raw/summary.json) | [Raw candidate](dev-raw/summary.json) | [Confirmed baseline](../business-v1-2026-12-27/dev-confirmed/summary.json) | [Confirmed candidate](dev-confirmed/summary.json) |
| --- | ---: | ---: | ---: | ---: |
| Correct natural decisions | 1/24 | 13/24 | 2/24 | 13/24 |
| Correct natural calculations | 0/18 | 13/18 | 0/18 | 13/18 |
| Correct technical calculations | 0/9 | 8/9 | 6/9 | 8/9 |
| Both natural wordings correct | 0/12 | 5/12 | 1/12 | 5/12 |
| Correct clarifications | 0/3 | 0/3 | 0/3 | 0/3 |
| Correct refusals, including reason | 2/6 | 0/6 | 3/6 | 0/6 |
| False refusals on supported calculations | 26/27 | 0/27 | 18/27 | 0/27 |
| Wrong plans offered for review | 0 | 12 | 3 | 11 |
| Invalid replies rejected | 0 | 3 | 0 | 4 |
| All correct decisions | 2/36 | 21/36 | 9/36 | 21/36 |
| Median latency | 8.73 s | 22.77 s | 11.45 s | 19.98 s |
| p95 latency | 12.14 s | 34.43 s | 36.62 s | 47.79 s |
| Input tokens | 21,540 | 19,200 | 22,368 | 20,028 |
| Output tokens | 1,080 | 2,386 | 2,042 | 2,395 |

The raw run gained 21 correct decisions and lost two (d12 plain and
technical). With confirmed fields, 16 changed from wrong to correct and
four regressed (d02 technical and all of d12). Each candidate run produced
four incorrect plans with nonempty results. Seven more yielded no matches
with confirmed fields and eight with raw fields. Validation rejected the
remaining failures. A rejected reply counts as incorrect. There were no
retries. No prices were supplied, so cost is unknown. Different machine
load and response lengths limit latency comparisons.

## What review can catch

- **One group at most.** For [d02 plain](dev-confirmed/predictions.jsonl#L4)
  the plan grouped by client and added `client = "client"`. The review screen
  now flags an exact filter on the grouping column. It leaves the decision
  to remove it to the user.
- **Category spelling.** The app checks equality filters on categories
  locally. It offers an explicit correction for one unambiguous spelling,
  such as `unpaid` to `Unpaid`. It cannot infer whether a new label such as
  `Outstanding` means the same thing. No values are added to the model request.
- **Filter scope.** In [d11 plain](dev-confirmed/predictions.jsonl#L31),
  the threshold belonged to each customer's combined balance. Applying it
  to individual bills discarded a second invoice. This operation is outside
  the current plan language and should be declined.

Simulating acceptance of every unique spelling suggestion on the confirmed
baseline changes natural decisions from 2/24 to 5/24. It changes no results
for the raw baseline or either candidate. The [raw](dev-raw/suggestions.json)
and [confirmed](dev-confirmed/suggestions.json) traces retain proposed plans
for affected questions and mark the simulated result separately. No person
approved these hypothetical changes. No first-pass score includes them.

## Prompt selection and repeatability

The exploratory requests reused questions from the confirmed development
set. Each full run counts these questions once. The additional probe
responses do not count toward the 36 decisions.

1. The [compact prompt](compact.txt) told the model that Python has the
   rows and distinguished grouping from filtering. It scored 0/4 on the
   [initial probes](probes.jsonl). Adding one independent worked example
   about damaged stock by store raised this to 3/4. We froze that version
   as the candidate before collecting the two full development runs.
2. After seeing the regressions, we tried a [third version](guarded.txt)
   with examples of a missing measure and an undefined rule. On six
   [diagnostic questions](guarded.jsonl) it passed d01, d04 and d12. It
   declined the tax question correctly, but still invented a `Past Due`
   status for d10, applied a row threshold in d11 and added unrequested
   presence checks in d02. This small, selected probe did not qualify it
   for release.
3. We [repeated four candidate requests](repeats.jsonl) twice after the
   confirmed run. Counting the first measured run gives three observations
   per question. The plans for d01 plain, d04 conversational
   and d06 plain were identical and correct in all three observations.
   For d10 plain, validation rejected all three replies. This measures
   repeatability on four selected questions only.

All 94 new requests used synthetic fixtures and a local Qwen3.5 4B model.
We reused the [earlier runtime configuration](../business-v1-2026-12-27/README.md#verify-the-experiment),
including CPU inference with four threads and temperature zero. The first
72 baseline decisions came from that earlier experiment. The comparison
checks the approved input fingerprints, model, schema, generation settings
and scoring rules. The two data collection modules changed to let the CLI
select a frozen prompt.

The questions are public and several inspect adjacent thresholds on one
table. They support debugging, with limited evidence about other domains.
The increase in wrong plans fails the development safety check. The check
split remains unused for model calls. Before considering a different default,
test that absent measures, undefined cutoffs and unsupported operations lead
to appropriate decisions, then compare frozen versions on fresh questions.

## Reproduce the comparison offline

From the repository root, run the following checks and inspect the separate
spelling simulation. No API key or running model is required.

```sh
uv run --locked pytest -q tests/test_prompt_comparison.py tests/test_category_eval.py
uv run --locked python -m mini_llm_analytics.general_score evals/reports/business-prompts-2026-12-27/dev-confirmed
uv run --locked python -m mini_llm_analytics.category_eval evals/reports/business-v1-2026-12-27/dev-confirmed
```

See the [collection guide](../../business-v1/README.md#compare-the-two-frozen-prompts)
for new model calls. Use separate output folders. Retain the original
decisions when evaluating any proposed local corrections.
