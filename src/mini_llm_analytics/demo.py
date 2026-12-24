"""Handwritten decisions for the offline walkthrough. No answers are stored."""

from mini_llm_analytics.schemas import Filters, PlannerDecision

ALL = Filters(status=None, category=None)
PAID_TOTAL = "What is the total amount of paid deals?"
ALL_TOTAL = "What is the total amount of all deals?"

EXAMPLES = {
    PAID_TOTAL: PlannerDecision(
        operation="sum", filters=Filters(status="Paid", category=None), group_by=None
    ),
    "How much did we sell?": PlannerDecision(operation="clarify", filters=ALL, group_by=None),
    "How many electronics deals were paid?": PlannerDecision(
        operation="count", filters=Filters(status="Paid", category="Electronics"), group_by=None
    ),
    ALL_TOTAL: PlannerDecision(operation="sum", filters=ALL, group_by=None),
    "What was our net profit after taxes?": PlannerDecision(
        operation="unsupported", filters=ALL, group_by=None
    ),
    "How many toy deals were paid?": PlannerDecision(
        operation="unknown_category", filters=ALL, group_by=None
    ),
    "What is the average paid amount by category?": PlannerDecision(
        operation="average", filters=Filters(status="Paid", category=None), group_by="category"
    ),
    "What is the smallest deal amount by status?": PlannerDecision(
        operation="min", filters=ALL, group_by="status"
    ),
    "What is the largest deal amount across all deals?": PlannerDecision(
        operation="max", filters=ALL, group_by=None
    ),
}
