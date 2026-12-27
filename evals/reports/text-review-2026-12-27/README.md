# What can local spelling review recover?

One of the 16 archived decisions can be repaired by accepting a unique
spelling. This offline simulation uses the same [eight synthetic questions](../../followup-check-v1/README.md)
for each prompt. The [original comparison](../followup-check-v1-2026-12-27/comparison.json)
and both sets of predictions remain unchanged.

| With current review checks | Original prompt | Revised prompt |
| --- | ---: | ---: |
| Plans reaching review | 0 | 4 |
| Plans with a text warning | 0 | 3 |
| Conditions with a unique spelling | 0 | 1 |
| Conditions without a match | 0 | 4 |
| Correct decisions before edits | 1/8 | 1/8 |
| Correct decisions after simulated acceptance | 1/8 | 2/8 |

The original prompt correctly declined a request about a greenhouse
location missing from the table. The revised prompt correctly counted
exhibitions by gallery. Only the revised prompt proposed a filter for
`rye`. Accepting `Rye` selects rows 3, 6 and 7 in the
[tray data](../../followup-check-v1/germination_trays.csv), giving a mean
of 72 seeds per tray. The remaining two flagged plans still select no
rows. A spelling check cannot map “full light” to “Full” or supply a
missing greenhouse location.

## Reproduce offline

With the project's locked dependencies installed, run from the repository root.

```sh
uv run --locked pytest -q tests/test_text_review_replay.py
```

The [test](../../../tests/test_text_review_replay.py) checks the archived
hashes and raw scores, then skips withheld plans. It accepts every
available spelling on a copy without consulting the reference answer.
Ambiguous and unmatched filters stay unchanged. Scoring checks the
typed plan, answer, unit, contributing rows and exclusions. All eight
questions per prompt remain in the denominator, including refusals.

No model was called and no user acceptance was observed. This exercise
reuses known failures and cannot estimate acceptance rates or accuracy
on new questions. The original prompt decision stands.
