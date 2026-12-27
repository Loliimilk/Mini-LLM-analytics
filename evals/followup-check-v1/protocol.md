# Follow-up check v1

Freeze the question set, the two prompts and the application rules before
collecting any responses. The planner and local checks come from
[9bbb072](https://github.com/Loliimilk/Mini-LLM-analytics/commit/9bbb0723667aa393a3b9b951093e51edddb22a81).
The development suites and the separate business check split are excluded.

## Design

Use two new synthetic CSVs. On each, ask two answerable questions, one
underspecified question and one unsupported question. The scripted user
makes one visible choice. Each initial question must trigger the expected
local clarification. If the script cannot reach an approved follow-up,
stop before collection and document the cause. Never substitute questions
after observing predictions. Validate the reference plans against the
CSV data before the first request.

Run the frozen application prompt first, then the frozen clarification
prompt on the same local Qwen3.5 4B server. Send each follow-up once per
prompt in file order using the existing structured-output transport.
Keep temperature at zero and the output limit at 768 tokens. Allow the
existing single transport retry. No adaptive prompt changes, row samples,
extra context, manual corrections or response selection.

## Decision rule

- A correct calculation needs matching typed predicates, measure,
  grouping, value, unit, source rows and exclusions. A correct clarification
  or refusal needs the expected reason. Timeouts and invalid replies
  remain in the denominator.
- Record raw decisions and the effect of local review separately. Withholding
  an incorrect plan earns no model credit. Report correct plans withheld
  and wrong plans still available, including those with category warnings.
- Recommend the revised prompt for **further validation** only if it improves
  the number of correct decisions after review, increases neither wrong
  proposals before review nor wrong proposals still available, and causes
  no loss of a previously correct decision. Otherwise retain the baseline.
  No automatic change to the application follows from this small test.
- Report paired changes, refusals on answerable questions, latency,
  transport attempts and token counts. Costs without prices are unknown.
  One ordered run on a shared machine cannot establish speed differences.

After the first measurement this is a public regression suite. Use new
examples to assess changes inspired by its failures.
