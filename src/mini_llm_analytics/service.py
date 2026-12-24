"""Connect the planner to the same executor used by the manual preview."""

import pandas as pd

from mini_llm_analytics.config import Settings
from mini_llm_analytics.executor import execute_query
from mini_llm_analytics.planner import PlannerError, Usage, plan_question
from mini_llm_analytics.schemas import PlannerDecision, QueryPlan, QueryResult


def ask_sales(
    sales: pd.DataFrame, question: str, settings: Settings, *, usage: Usage | None = None
) -> QueryResult:
    try:
        decision = plan_question(question, settings, usage=usage)
    except PlannerError as error:
        return QueryResult(status=str(error), total_rows=len(sales))
    return resolve_decision(sales, decision)


def resolve_decision(sales: pd.DataFrame, decision: PlannerDecision) -> QueryResult:
    """Apply the same rules to a model response and a preset demo decision."""
    if decision.operation not in ("clarify", "unsupported", "unknown_category"):
        plan = QueryPlan.model_validate(decision.model_dump())
        return execute_query(sales, plan)
    status = "clarification_required" if decision.operation == "clarify" else decision.operation
    return QueryResult(status=status, total_rows=len(sales))
