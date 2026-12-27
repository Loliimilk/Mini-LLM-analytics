# Can the planner handle ordinary business questions?

Ask the same question three ways. Keep the table, shared fields and expected
calculation fixed. This measures how much the planner depends on the user
knowing the column names and spelling out the filters.

The [development baseline](../reports/business-v1-2026-12-27/README.md)
records the first local runs in both modes and how to replay them.

| Wording | Example from [development](dev.jsonl), family d01 |
| --- | --- |
| Plain | How much is unpaid per client? |
| Conversational | Can you break down what our clients still owe us, client by client? |
| Technical control | Sum amount_usd by client where status is Unpaid. |

For all three, the correct plan sums the amounts on seven unpaid invoices
by client. Python should return $9,000 for Studio K, $8,300 for Forma,
$4,000 for Alto and $1,400 for North when USD is confirmed.

## What stays fixed

The development split has 12 tasks and 36 questions on synthetic receivables.
The check split has 12 different tasks and 24 natural questions on a second
synthetic table. Each split has nine calculations, one clarification and two
unsupported requests. A family belongs to exactly one split.

Reserve the check split for the frozen baseline and candidate. The fixtures
are public. Keep them out of examples, prompt tuning and development
measurements. Running the offline reference tests does not query a model.
Once check results have informed a change, use new families for the next check.

Collect two separate runs per configuration using the same [profiles](profiles.json).

| Mode | Context for the planner | Unit for a measured amount |
| --- | --- | --- |
| `raw` | Automatically inferred types, no row description | Unset |
| `confirmed` | Owner-confirmed types, row description and fixed unit | Assigned by Python |

Both modes share the same approved labels. A name such as `amount_usd` is
visible even in raw mode. The comparison measures the combined effect of
the extra context. It cannot isolate the effect of a specific field.
Neither request contains the CSV rows, reference answers or other phrasings.
The question itself can mention a value, such as a customer name.
Counts retain their units in both modes.

## Run from the repository root

Verify the reference data and scoring logic locally.

```sh
uv run --locked pytest -q tests/test_business_references.py tests/test_business_evaluation.py
```

For a live development run, [configure the provider](../../docs/guide.md#ask-a-question-with-ai).
These commands make 36 model requests each, plus any retries. Remote
providers require explicit `--allow-remote` and may incur costs. Use
`--usd-per-million INPUT OUTPUT` only with verified rates.

```sh
uv run --locked python -m mini_llm_analytics.general_eval --split dev --business-v1 confirmed
uv run --locked python -m mini_llm_analytics.general_eval --split dev --business-v1 raw
```

Each command prints a new directory under `evals/runs/`. After collection,
substitute each directory for `RUN_DIRECTORY`. The first command creates
missing reports. The second verifies an exact offline replay.

```sh
uv run --locked python -m mini_llm_analytics.general_score RUN_DIRECTORY --write
uv run --locked python -m mini_llm_analytics.general_score RUN_DIRECTORY
```

Keep these fixtures versioned. Compare changes to the prompt using identical
input fingerprints for each mode and the same model, schema and runtime
settings. To test a different table, create a new suite instead of editing
the archived inputs. Without `--business-v1`, the collector uses the
[earlier evaluation](../general/README.md).

## Compare the two frozen prompts

The [development comparison](../reports/business-prompts-2026-12-27/README.md)
records a shorter prompt and an independent planning example. For a live
comparison, choose `--business-prompt baseline` or `--business-prompt candidate`.
Omitting the flag uses the application prompt. This option is restricted
to the evaluation CLI. It cannot be set by an uploaded file or API request.

```sh
uv run --locked python -m mini_llm_analytics.general_eval --split dev --business-v1 confirmed --business-prompt candidate
uv run --locked python -m mini_llm_analytics.general_eval --split dev --business-v1 raw --business-prompt candidate
```

After scoring, simulate accepting every unique spelling suggestion offline.
This reads the saved decisions and leaves the original scores intact.

```sh
uv run --locked python -m mini_llm_analytics.category_eval RUN_DIRECTORY
```

Compare `first_pass_correct` and `simulated_correct` in the same section.
The simulation makes all eligible changes before scoring, even if a change
would hurt the result. It cannot estimate whether a person would accept a
suggestion. Ambiguous values and missing labels receive no automatic fix.

To [audit local question checks](../reports/intent-review-2026-12-27/README.md),
replay each scored directory without calling the provider.

```sh
uv run --locked python -m mini_llm_analytics.review_eval RUN_DIRECTORY
```

This projection applies the same checks as the local API. It records
which requests would stop before a model call and which proposals would
require clarification after a call. A withheld plan earns no credit on a
question that the reference marks answerable. The simulation includes
neither follow-up answers nor spelling corrections.

## Read the results

- Start with `natural`. Each task has two natural phrasings. The development
  `overall` score also includes technical controls. A family passes
  `both_natural_correct` only when both questions succeed.
- A calculation must match the typed plan, result, unit, selected data rows
  and exclusions. Positions start at 1 after the header. The
  [reference tests](../../tests/test_business_references.py) recompute the
  answers from CSV using Python dates and exact decimal arithmetic.
- For example, d05 filters **individual invoices** over $2,000 before
  grouping. Only Forma's $3,200 invoice qualifies. In d11 the threshold applies
  to the **client total** after grouping. That operation is unsupported.
  Treating both requests alike would silently change the question.
- Comparison order, repeated predicates and equivalent date bounds do not
  matter. This version also accepts a redundant presence check on a field
  already constrained by a comparison. The earlier rubric stays frozen.
  Different numeric thresholds still fail when they happen to select the
  same records.
- Clarifications and refusals require the right decision and reason.
  `false_refusals` lists calculable requests rejected as unsupported.
  `incorrect_proposals` lists incorrect plans offered for review.
  A timeout or invalid reply counts as a failure. No manual edit earns
  first-pass credit. Latency includes retries. Missing prices remain unknown.
