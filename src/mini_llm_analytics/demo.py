"""Handwritten decisions for the offline walkthrough. No answers are stored."""

from mini_llm_analytics.schemas import Filters, PlannerDecision

ALL = Filters(status=None, category=None)
PAID_TOTAL = "What is the total amount of paid deals?"
ALL_TOTAL = "What is the total amount of all deals?"

EXAMPLES = {
    PAID_TOTAL: PlannerDecision(operation="sum", filters=Filters(status="Paid", category=None)),
    "How much did we sell?": PlannerDecision(operation="clarify", filters=ALL),
    "How many electronics deals were paid?": PlannerDecision(
        operation="count", filters=Filters(status="Paid", category="Electronics")
    ),
    ALL_TOTAL: PlannerDecision(operation="sum", filters=ALL),
    "What was our net profit after taxes?": PlannerDecision(operation="unsupported", filters=ALL),
    "How many toy deals were paid?": PlannerDecision(operation="unknown_category", filters=ALL),
}
