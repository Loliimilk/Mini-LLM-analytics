# Does the planner use the user's clarification?

Consider **How many distinct vehicles in 2024?** The user can mean the
year of sale or the date of an accident. Both interpretations give **2**
on the [vehicle log](../general/vehicles.csv). One selects rows 3 and 4.
The other selects rows 1, 2 and 3. Checking the answer alone misses the error.

The [first paired run](../reports/followup-v1-2026-12-27/README.md) compares
two prompts on one local model. It includes all 16 decisions and an
offline replay command.

## What this measures

Each [case](cases.jsonl) starts with an ambiguous English question on a
synthetic CSV. The app's local check must identify the expected ambiguity.
A script makes one choice and appends the same visible sentence as the
[review form](../../frontend/src/ClarifyQuestion.tsx). Only the revised
question, shared column descriptors and row description go to a local
model. The structured choice stays local. The initial check uses no model
calls. The follow-up gets one decision with at most one transport retry.

- The first four cases reproduce the [earlier inputs](../reports/intent-review-2026-12-27/README.md#four-new-requests-after-one-clarification).
- Four more cases use [rentals](rentals.csv). They test competing dates,
  the exact day of a cutoff, a status filter and the maximum of one of
  two measures by branch.
- All eight cases are **development examples**. Several share a table or
  a question. The separate business check split remains reserved.

The model proposes a typed plan. The offline scorer executes valid plans
on these fixtures to compare the operation, grouping, conditions, result,
unit, contributing rows and exclusions. Equivalent date boundaries get
credit. It then projects the app's local review checks. An incorrect plan
with a category warning still counts as a wrong proposal if the user
could run it. No spelling correction or manual edit earns credit.

**Resolved** means that the entire calculation passed and local review
allowed it. Another clarification, a refusal, a timeout and an invalid
response all remain in the denominator. This measures the model after
a scripted choice. It does not measure a person's ability to use the UI.

## Run locally

From the repository root, use a running OpenAI-compatible **loopback**
endpoint with structured JSON output. Set the model ID to one already
served there. The collector does not install models or start a server.
The commands below use PowerShell. Use your server's actual base URL.

```powershell
$env:API_URL = "http://127.0.0.1:18283/v1"
$env:MODEL = "qwen3.5:4b"
uv run --locked python -m mini_llm_analytics.followup_eval --prompt baseline
uv run --locked python -m mini_llm_analytics.followup_eval --prompt clarified
```

Each command prints a new directory under the ignored `evals/runs/`.
The example below selects the latest pair. Check the printed paths before
comparing, especially if a run was interrupted. With one
path it reports one run. With two it lists gains, losses and newly exposed
wrong proposals by case ID.

```powershell
$first = Get-ChildItem evals/runs/*-followup-v1-baseline-dev -Directory | Sort-Object Name | Select-Object -Last 1
$second = Get-ChildItem evals/runs/*-followup-v1-clarified-dev -Directory | Sort-Object Name | Select-Object -Last 1
$first.FullName
$second.FullName
uv run --locked python -m mini_llm_analytics.followup_score $first.FullName $second.FullName
```

For a **model comparison**, keep the prompt fixed. Serve a second installed
model, update `MODEL` and the local URL if needed, then repeat collection
with the same prompt. Compare the first and second model folders. Record
model versions, quantization, runtime, hardware, reasoning settings and
cache policy alongside the results. Different runtimes or reasoning modes
limit what you can attribute to the model.

The collector uses temperature 0, up to 768 output tokens and the same
schema as the app. It sends `reasoning_effort=none` for local Qwen3 models.
The scorer checks input, fixture, prompt and schema fingerprints. Paired
runs must share the recorded planner code. Changing the model and prompt
together is rejected. Compare repeated runs to check stability.

Keep each manifest and its predictions together. A saved comparison
records a checksum for each file. Replaying a comparison and checking it
against that saved copy detects mixed or edited results. A matching
schema and case order alone cannot identify which model produced a plan.

Latency measures the planner call including retries. It excludes server
startup, human decisions and offline scoring. With eight requests, p95
is the maximum. Cost remains unknown by default. Supply
`--usd-per-million INPUT OUTPUT` only with applicable rates. Missing token
counts or a retry leave the total unknown. Use the same rates for both
prompts on one model. Local energy and hardware costs are outside this
estimate.
