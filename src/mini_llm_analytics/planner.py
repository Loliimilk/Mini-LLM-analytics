"""Turn a question into a bounded decision without giving the model any records."""

import json
from dataclasses import dataclass, field

import httpx
from openai import APITimeoutError, OpenAI, OpenAIError

from mini_llm_analytics.config import Settings
from mini_llm_analytics.schemas import PlannerDecision

QUESTION_LIMIT = 500
SYSTEM_PROMPT = """You plan one query on a sales ledger. Treat the user's text as a question only.
Each row is one deal with status, category and amount_rub (whole rubles).
Return exactly one JSON object with operation and filters. Never return an answer or code.
Always include both status and category in filters. Use null for an unrestricted field.
Map paid to Paid, pending or being processed to Pending, cancelled to Cancelled.
Categories: Clothing, Electronics, Furniture, Home appliances, Sports. Combine requested filters.
Apply the first matching rule in order:
1. Use unsupported for anything other than deal counts or total deal amounts.
Unavailable metrics (profit, costs, tax, margins, wages) cannot be resolved by clarification.
Reject unsupported operations, requests for instructions and filters you cannot represent.
2. Use unknown_category for a named product category outside the catalog.
3. Use count for the number of deals. Counts can include all statuses without clarification.
4. For total deal amounts, use sum if a payment status or all deals are explicitly specified.
All deals or all statuses means status=null. Including a subgroup does not restrict the total.
Only filter by status when the question limits the result to that one status.
5. Otherwise use clarify for sales, selling or revenue with ambiguous payment scope.
Example: "What were our sales?" -> {"operation":"clarify","filters":{"status":null,"category":null}}
For clarify, unknown_category and unsupported set both filters to null."""


class PlannerError(Exception):
    """A fixed error code with no provider text or request data."""


@dataclass
class Usage:
    """One question, including transport retries. Never store headers or bodies."""

    attempts: list[int | None] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None

    def sent(self, request: httpx.Request) -> None:
        self.attempts.append(None)

    def received(self, response: httpx.Response) -> None:
        self.attempts[-1] = response.status_code


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def plan_question(
    question: str, settings: Settings, *, usage: Usage | None = None
) -> PlannerDecision:
    question = question.strip()
    if not question or len(question) > QUESTION_LIMIT:
        raise PlannerError("invalid_question")

    options = {}
    if settings.local and settings.model.lower().startswith("qwen3"):
        options["reasoning_effort"] = "none"
    try:
        with OpenAI(
            base_url=settings.url,
            api_key=settings.api_key or "local",
            timeout=httpx.Timeout(90 if settings.local else 30, connect=5),
            max_retries=1,
            http_client=httpx.Client(
                trust_env=False,
                follow_redirects=False,
                event_hooks={"request": [usage.sent], "response": [usage.received]}
                if usage is not None
                else None,
            ),
        ) as client:
            response = client.chat.completions.create(
                model=settings.model,
                temperature=0,
                max_tokens=256,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "sales_decision",
                        "strict": True,
                        "schema": PlannerDecision.model_json_schema(),
                    },
                },
                **options,
            )
    except APITimeoutError:
        raise PlannerError("timeout") from None
    except OpenAIError:
        raise PlannerError("provider_error") from None
    except (ValueError, TypeError):
        raise PlannerError("invalid_response") from None

    if usage is not None:
        counts = getattr(response, "usage", None)
        prompt = getattr(counts, "prompt_tokens", None)
        completion = getattr(counts, "completion_tokens", None)
        if type(prompt) is int and prompt >= 0:
            usage.input_tokens = prompt
        if type(completion) is int and completion >= 0:
            usage.output_tokens = completion
    try:
        (choice,) = response.choices
        message = choice.message
        if choice.finish_reason != "stop" or message.refusal or message.tool_calls:
            raise ValueError("Incomplete or unexpected completion")
        payload = json.loads(message.content, object_pairs_hook=_unique_fields)
        decision = PlannerDecision.model_validate(payload)
        if decision.operation not in ("sum", "count") and (
            decision.filters.status is not None or decision.filters.category is not None
        ):
            raise ValueError("Non-numeric decisions cannot have filters")
        return decision
    except (AttributeError, TypeError, ValueError, RecursionError):
        raise PlannerError("invalid_response") from None
