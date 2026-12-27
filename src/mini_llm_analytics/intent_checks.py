"""Conservative local checks for English questions and reviewed, typed plans.

Only user-selected labels and types participate. A check can withhold a plan,
never invent a replacement, select a hidden column or execute a calculation.
"""

import re
from datetime import date
from decimal import Decimal
from typing import Literal, NamedTuple

from mini_llm_analytics.profiler import TableProfile
from mini_llm_analytics.schemas import TablePlan
from mini_llm_analytics.sessions import StaleRevision
from mini_llm_analytics.table_planner import PlanRequest, Reason

IssueCode = Literal[
    "missing_measure", "measure", "date_field", "cutoff", "group_threshold", "filter", "identifier"
]


class ReviewIssue(NamedTuple):
    code: IssueCode
    status: Literal["clarify", "unsupported"]
    reason: Reason


_MEASURE = ReviewIssue("measure", "clarify", "scope")
_DATE = ReviewIssue("date_field", "clarify", "date_field")
_CUTOFF = ReviewIssue("cutoff", "clarify", "scope")
_FILTER = ReviewIssue("filter", "clarify", "scope")
_IDENTIFIER = ReviewIssue("identifier", "clarify", "identifier")
_NUMERIC = {"sum", "average", "min", "max"}

# These patterns cover explicit requests, not a glossary for arbitrary businesses.
_GROUP_LIMIT = re.compile(
    r"\b(?:that total|their totals?|combined (?:balance|amount|total|sales)|"
    r"(?:whose|if the) (?:total|sum|average)|groups? with (?:a )?(?:sum|total))"
    r"\s*(?:is |are )?(?:[<>]|(?:exceeds?|above|below|over|under|at least|at most|"
    r"more than|less than|greater than)\b)"
)
_PERIOD = re.compile(
    r"\b(?:in|during|from|through|before|after|since|between|until|year|on)\s+"
    r"(?:(?:the )?start of )?(?:\d{4}\b|january|february|march|april|may\b|june|july|"
    r"august|september|october|november|december)|\b\d{4}-\d{2}-\d{2}\b|\bby (?:date|year)\b"
)
_YEAR = re.compile(r"\b(?:in|during|year)\s+([1-9]\d{3})\b(?![-/])")
_FACT = re.compile(
    r"\b(?:how much|total|sum|average|mean|minimum|maximum|what is|show|break down)"
    r"\s+(?:of )?(?:the )?(?:(?:sales|income|net|gross|value added) )?"
    r"(tax(?:es)?|vat|profit|margin|discounts?|revenue|fees?|costs?|wages?)\b"
)
# A negated comparison reverses both direction and inclusivity.
_EXCLUDE = re.compile(
    r"\b(?:skip|exclude|drop|ignore)\b[^.,;!?]{0,60}?"
    r"(?<![\d.,])(?:[$€£]\s*)?(\d+(?:,\d{3})*(?:\.\d+)?)\s+or (less|more)\b"
)


def _words(text: str) -> set[str]:
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return set(re.findall(r"[^\W_]+", spaced.casefold()))


def _fields(table: TableProfile, request: PlanRequest, *kinds: str) -> dict[str, set[str]]:
    ids = {c.id for c in table.columns if c.reading.kind in kinds}
    return {f.id: _words(f.label) for f in request.columns if f.id in ids}


def _dates(table: TableProfile, request: PlanRequest) -> set[str] | None:
    """Return possible time fields for a named period, or None without a period."""
    if request.focus and request.focus.kind in {"cutoff", "date_field"}:
        return {request.focus.column}
    if not _PERIOD.search(request.question.casefold()):
        return None
    dates = _fields(table, request, "year", "date")
    words = _words(request.question)
    words.update(w.removesuffix("s") for w in tuple(words))
    if "sold" in words:
        words.add("sale")
    named = {key for key, label in dates.items() if words & (label - {"date", "year", "on", "at"})}
    return named or set(dates)


def _measure(table: TableProfile, request: PlanRequest) -> set[str] | None:
    """Match named numeric fields using reviewed aliases, without inspecting the cells."""
    question = request.question.casefold()
    if request.focus and request.focus.kind in {"identifier", "rows"}:
        return None
    if re.search(r"\b(?:how many|count|number of)\b", question) and not (
        request.focus and request.focus.kind == "measure"
    ):
        return None
    numbers = _fields(table, request, "number")
    fact = _FACT.search(question)
    if fact:
        term = fact[1]
        forms = (
            {"tax", "taxes", "vat"}
            if term in {"tax", "taxes", "vat"}
            else {term, term.removesuffix("s"), term + "s"}
        )
        rates = {"rate", "percent", "percentage", "pct"}
        wants_rate = bool(_words(question) & rates)
        numbers = {
            key: words
            for key, words in numbers.items()
            if words & forms and bool(words & rates) == wants_rate
        }
        if not numbers:
            return set()
    if request.focus and request.focus.kind == "measure":
        return {request.focus.column} & numbers.keys()
    if not _NUMERIC_CUE.search(question) and not fact:
        return None
    # A field named in a condition is not necessarily the requested measure.
    head = re.split(r"\b(?:where|per|by|with|for each|grouped)\b", request.question, flags=re.I)[0]
    words = _words(head)
    named = {k for k, label in numbers.items() if label and label <= words}
    # Prefer "net weight" over "weight" if both labels occur in the same phrase.
    named = {k for k in named if not any(numbers[k] < numbers[other] for other in named)}
    return named or set(numbers) or None


_NUMERIC_CUE = re.compile(
    r"\b(?:sum|total|average|mean|minimum|maximum|smallest|largest|lowest|highest|how much)\b"
)


def request_issue(table: TableProfile, request: PlanRequest) -> ReviewIssue | None:
    """Clarify predictable ambiguity before a provider call on an approved request."""
    if table.revision != request.revision:
        raise StaleRevision
    q = request.question.casefold()
    if _GROUP_LIMIT.search(q):
        return ReviewIssue("group_threshold", "unsupported", "operation")
    measures = _measure(table, request)
    if measures == set():
        return ReviewIssue("missing_measure", "unsupported", "missing_data")
    if re.search(r"\b(?:past due|overdue|already late|already passed)\b", q):
        context = q + " " + (request.row_definition or "").casefold()
        if not (
            (request.focus and request.focus.kind in {"cutoff", "status"})
            or _PERIOD.search(context)
            or re.search(r"\bstatus (?:is|equals) (?:['\"])?(?:past due|overdue|late)\b", context)
        ):
            return _CUTOFF
    dates = _dates(table, request)
    if dates is not None and len(dates) != 1:
        return _DATE
    if measures and len(measures) > 1:
        return _MEASURE
    return None


def _focus_issue(request: PlanRequest, plan: TablePlan) -> ReviewIssue | None:
    focus = request.focus
    if not focus:
        return None
    if focus.kind == "measure" and (plan.operation not in _NUMERIC or plan.column != focus.column):
        return _MEASURE
    if focus.kind == "rows" and plan.operation != "count_rows":
        return _IDENTIFIER
    if focus.kind == "identifier" and (
        plan.operation != "count_distinct" or plan.column != focus.column
    ):
        return _IDENTIFIER
    if focus.kind == "status":
        matches = [f for f in plan.filters if f.column == focus.column]
        if not matches or any(f.operator != "eq" or f.value != focus.value for f in matches):
            return _FILTER
    if focus.kind == "cutoff":
        end = date.fromisoformat(focus.value).toordinal()
        for f in plan.filters:
            if f.column == focus.column and f.operator in {"lt", "lte"}:
                if date.fromisoformat(f.value).toordinal() + (f.operator == "lte") == end:
                    return None
        return _CUTOFF
    return None


def _time_issue(table: TableProfile, request: PlanRequest, plan: TablePlan) -> ReviewIssue | None:
    q = request.question.casefold()
    dates = _dates(table, request)
    if dates is None:
        return None
    predicates = [f for f in plan.filters if f.column in dates and f.value is not None]
    year = _YEAR.search(q)
    if year and len(re.findall(r"\b\d{4}\b", q)) == 1:
        # A filter on the right field can still select the wrong calendar year.
        n = int(year[1])
        bounds = set()
        for f in predicates:
            if isinstance(f.value, int):
                start, end, value = n, n, f.value
            else:
                start = date(n, 1, 1).toordinal()
                end = date(n, 12, 31).toordinal()
                value = date.fromisoformat(f.value).toordinal()
            if f.operator in ("eq", "gt", "gte"):
                bounds.add(("start", value + (f.operator == "gt") - start))
            if f.operator in ("eq", "lt", "lte"):
                bounds.add(("end", value - (f.operator == "lt") - end))
        return None if bounds == {("start", 0), ("end", 0)} else _DATE
    if predicates:
        return None
    if (
        plan.group_by
        and plan.group_by.column in dates
        and (not _PERIOD.search(q) or re.search(r"\bby (?:date|year)\b", q))
    ):
        return None
    return _DATE


def review_issue(table: TableProfile, request: PlanRequest, plan: TablePlan) -> ReviewIssue | None:
    """Check a validated proposal. Exact user choices take priority over word cues."""
    if table.revision != request.revision or table.revision != plan.revision:
        raise StaleRevision
    issue = _focus_issue(request, plan) or _time_issue(table, request, plan)
    if issue:
        return issue
    q = request.question.casefold()

    if not request.focus or request.focus.kind not in {"rows", "identifier"}:
        if re.search(r"\b(?:distinct|unique|how many different)\b", q):
            if plan.operation != "count_distinct":
                return _IDENTIFIER
        elif re.search(r"\b(?:count|how many|number of) (?:all )?rows\b", q):
            if plan.operation != "count_rows":
                return _IDENTIFIER
        else:
            measures = _measure(table, request)
            if measures is not None and (
                plan.operation not in _NUMERIC or len(measures) != 1 or plan.column not in measures
            ):
                return _MEASURE
            for operation, cue in (
                ("average", r"\b(?:average|mean)\b"),
                ("min", r"\b(?:minimum|smallest|lowest)\b"),
                ("max", r"\b(?:maximum|largest|highest)\b"),
                ("sum", r"\b(?:sum|total|how much)\b"),
            ):
                if measures and re.search(cue, q):
                    if plan.operation != operation:
                        return _MEASURE
                    break

    if plan.group_by:
        key = plan.group_by.column
        label = next(f.label for f in request.columns if f.id == key).casefold()
        if any(
            f.column == key and f.operator == "eq" and str(f.value).casefold() == label
            for f in plan.filters
        ) and not (request.focus and request.focus.kind == "status"):
            if f'"{label}"' not in q and f"'{label}'" not in q:
                return _FILTER

    excluded = _EXCLUDE.search(q)
    if excluded and plan.operation in _NUMERIC:
        threshold = Decimal(excluded[1].replace(",", ""))
        required = "gt" if excluded[2] == "less" else "lt"
        if not any(
            f.column == plan.column and f.operator == required and Decimal(f.value) == threshold
            for f in plan.filters
        ):
            return _FILTER
    return None
