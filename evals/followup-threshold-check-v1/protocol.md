# Numeric definitions in a business question

## Scope and order

The [development cases](../followup-threshold-v1/cases.jsonl) reuse two
known failure patterns. The previous [two runs](../reports/followup-threshold-v1-2026-12-27/README.md)
are historical controls. They do not form a matched pair with new runs.
Try the new instructions on those four cases before running the separate
check. Freeze the candidate before looking at predictions on the new
tables. No retries for quality,
manual plan edits or selection among completions.

The new set contains six synthetic questions across two additional tables.
Four need calculations and two require a refusal. A separate author knows
the supported operations, expected clarification sequence and wording
constraints but has no access to the planner, its prompts or earlier cases.
Validate the scripted choices and verify reference answers against the CSVs
before inference. Use the same reviewed user payload for each prompt.
Exclude the reserved business question split.

Run the frozen application instruction first and the candidate second on
the same loopback Qwen3.5 4B server. Send each case once in file order.
Use temperature zero, reasoning off, at most 768 output tokens, one
transport retry and the same JSON schema and local review for both arms.
Keep failures in the denominator. Report observed latency, attempts, token
counts and cost when available. Run order and shared CPU load limit timing
comparisons.

## Decision rule

A numeric success requires the right typed plan, result, unit, source rows
and exclusions. A refusal requires the expected reason. A blocked error
earns no credit. Report model outcomes and local review separately.

Consider the candidate for questions with an explicitly confirmed numeric
limit only if all of the following hold.

- At least three of four development questions pass after local review.
- At least three of four calculations and both refusals pass on the new set.
- The candidate resolves more check cases without losing a correct baseline
  decision or increasing the number of incorrect plans before review.
- No wrong calculation remains available to run in either candidate set.

Otherwise retain the existing instruction. No change to other question
types is under consideration. These examples cannot establish accuracy
on arbitrary tables or other models. After collection, treat them as
public regression cases.

## Development amendment before the first check run

The [first instruction](../followup-threshold-v1/defined.txt) failed
both rental questions on development data. It will remain a development
run. One [revised instruction](../followup-threshold-v1/bounded.txt)
now specifies the number of filters for a numeric rule with and without
a date range. Only this second candidate will be checked against the
baseline, even if it fails development. The decision thresholds above
are unchanged. The new data and answers were visible for verification
before this revision. No check predictions had been collected.
