"""Conservative local checks for English questions and reviewed, typed plans.

Only user-selected fields participate. A local date-format hint can inspect
their text without sharing it. A check can withhold a plan, never invent a
replacement, select a hidden column or execute a calculation.
"""

import re
from collections import Counter
from datetime import date
from decimal import Decimal
from typing import Literal, NamedTuple

from mini_llm_analytics.profiler import TableProfile
from mini_llm_analytics.schemas import TablePlan
from mini_llm_analytics.sessions import StaleRevision
from mini_llm_analytics.table_planner import PlanRequest, Reason, ReviewFocus

IssueCode = Literal[
    "missing_measure",
    "measure",
    "date_field",
    "date_order",
    "no_shared_date",
    "cutoff",
    "group_threshold",
    "filter",
    "identifier",
    "status",
    "grouping",
    "threshold",
    "operation",
]


class ReviewIssue(NamedTuple):
    code: IssueCode
    status: Literal["clarify", "unsupported"]
    reason: Reason


_MEASURE = ReviewIssue("measure", "clarify", "scope")
_DATE = ReviewIssue("date_field", "clarify", "date_field")
_DATE_ORDER = ReviewIssue("date_order", "clarify", "date_order")
_NO_SHARED_DATE = ReviewIssue("no_shared_date", "clarify", "date_field")
_CUTOFF = ReviewIssue("cutoff", "clarify", "scope")
_STATUS = ReviewIssue("status", "clarify", "scope")
_GROUPING = ReviewIssue("grouping", "clarify", "scope")
_THRESHOLD = ReviewIssue("threshold", "clarify", "scope")
_OPERATION = ReviewIssue("operation", "unsupported", "operation")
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
_GROUP_CUE = r"\b(?:per|(?:for|did|does|has|had) each|grouped by)\s+"
# The review form can append a clarification to an unpunctuated question.
_GROUP_END = (
    r"(?=$|[?.,!]| +(?:in|for|with|where|during|before|after|converted|have|record|"
    r"use|count|only include)\b)"
)
_BY_YEAR = re.compile(rf"(?:{_GROUP_CUE}|\bby\s+)year(?:{_GROUP_END}|(?= +of\b))", re.I)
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
    if selected := request.choice("cutoff", "date_field"):
        return {selected.column}
    question = request.question.casefold()
    if not (_PERIOD.search(question) or _BY_YEAR.search(question)):
        return None
    dates = _fields(table, request, "year", "date")
    words = _words(request.question)
    words.update(w.removesuffix("s") for w in tuple(words))
    if "sold" in words:
        words.add("sale")
    named = {key for key, label in dates.items() if words & (label - {"date", "year", "on", "at"})}
    return named or set(dates)


def _ambiguous_date_order(values: tuple) -> bool:
    """Both slash formats must fit the column and give different dates for at least one row."""
    differs = False
    for value in values:
        if value is None:
            continue
        match = re.fullmatch(r"([0-9]{1,2})/([0-9]{1,2})/([0-9]{4})", value.strip())
        if not match:
            return False
        first, second, year = map(int, match.groups())
        if not (1 <= first <= 12 and 1 <= second <= 12 and year):
            return False
        differs |= first != second
    return differs


def _measure(table: TableProfile, request: PlanRequest) -> set[str] | None:
    """Match named numeric fields using reviewed aliases, without inspecting the cells."""
    question = request.question.casefold()
    if request.choice("identifier", "rows"):
        return None
    if re.search(r"\b(?:how many|count|number of)\b", question) and not request.choice("measure"):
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
    if selected := request.choice("measure"):
        return {selected.column} & numbers.keys()
    if not numbers and re.search(r"\b(?:sum|average|mean|minimum|maximum)\b", question):
        return set()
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
_PAIRED_METRICS = re.compile(
    r"\b(sum|total|average|mean|minimum|maximum|count)\s+(?:and|&)\s+(?:the )?"
    r"(sum|total|average|mean|minimum|maximum|count)\b"
)
_PAIRED_GROUPS = re.compile(
    r"\b(?:for each(?: (?:combination|pair) of)?|per|by) "
    r"([\w-]+) (?:and|&) ([\w-]+)(?=$|[?.,!]| (?:in|for|with|where|during)\b)"
)
_FEATURE = re.compile(
    r"\b(?:offered|provided) (?!by |in |for |to |with |at |on )(?:(?:a|an|the) )?"
    r"([a-z][\w-]*(?: [a-z][\w-]*){0,2})(?=$|[?!.]| (?:in|during) \d{4}\b)"
)
_CONVERSION = re.compile(r"\b(?:convert(?:ed|ing)?|exchange)\b[^.?!]{0,80}\b(?:into|to|from)\b")
_NAMED_STATUS = re.compile(
    r"""\b(?:status (?:is|equals)|with status)\s+["']?([\w-]+)["']?(?=[.?!,]|$)""",
    re.IGNORECASE,
)


def _status_fields(table: TableProfile, request: PlanRequest) -> set[str]:
    """Only recognize an explicit status label among the approved descriptors."""
    return {
        key
        for key, words in _fields(table, request, "category", "text").items()
        if "status" in words
    }


def _missing_feature(request: PlanRequest, plan: TablePlan) -> bool:
    """A count of sites that offered parking needs a condition for parking."""
    feature = _FEATURE.search(request.question.casefold())
    if not feature:
        return False
    words = _words(feature[1])
    labels = {c.id: _words(c.label) for c in request.columns}
    for condition in plan.filters:
        if words <= labels[condition.column]:
            return False
        if condition.operator == "eq" and isinstance(condition.value, str):
            if words == _words(condition.value):
                return False
    return True


def _breakdown_mismatch(request: PlanRequest, plan: TablePlan) -> bool:
    """Do not silently substitute another dimension for a named breakdown."""
    # _time_issue checks the annual breakdown. Other dimensions still need review.
    question = _BY_YEAR.sub(" ", request.question)
    for field in request.columns:
        pattern = _GROUP_CUE + re.escape(field.label.strip()) + _GROUP_END
        if re.search(pattern, question, re.IGNORECASE):
            return not plan.group_by or plan.group_by.column != field.id
    # "Average per item" can describe a row unit instead of a grouping column.
    # Only use a definition the owner explicitly shared. Never inspect hidden headers.
    unknown = re.search(_GROUP_CUE + r"([\w-]+)" + _GROUP_END, question, re.IGNORECASE)
    if not unknown:
        return False
    unit = re.escape(unknown[1])
    per_row = re.fullmatch(
        rf"(?:one|1) (?:[\w-]+ ){{0,3}}{unit} per row[.]?",
        request.row_definition or "",
        re.IGNORECASE,
    )
    ordinary_mean = re.search(rf"\b(?:average|mean) per {unit}\b", request.question, re.IGNORECASE)
    return not (per_row and ordinary_mean and plan.operation == "average" and not plan.group_by)


_COMPARISONS = {"more than": "gt", "at least": "gte", "less than": "lt", "at most": "lte"}
_QUANTITY = re.compile(
    r"\b(more than|at least|less than|at most) (\d+(?:,\d{3})*(?:\.\d+)?) ([a-z]+)\b"
)


def _quantity_mismatch(table: TableProfile, request: PlanRequest, plan: TablePlan) -> bool:
    """Check explicit quantities such as 'at least 30 visits' against an approved count."""
    text = request.question.casefold()
    fields = _fields(table, request, "number")
    numeric = [f for f in plan.filters if f.column in fields and f.value is not None]
    if numeric:
        # A date or a row definition such as "1 entry per row" is not a numeric limit.
        approved = text + " " + (request.row_definition or "").casefold()
        approved = re.sub(
            r'\b\d{4}-\d\d-\d\d\b|\b1 (?:[\w-]+ ){1,4}per row\b|"[^"]*"', " ", approved
        )
        approved = _YEAR.sub(" ", approved)
        amounts = Counter(
            Decimal(n.replace(",", ""))
            for n in re.findall(r"(?<![\w.,-])-?\d+(?:,\d{3})*(?:\.\d+)?(?!\w|[.,]\d)", approved)
        )
        amounts[Decimal(0)] += len(re.findall(r"\b(?:zero|positive|negative)\b", approved))
        # A second condition using the same number also needs support in the request.
        if Counter(Decimal(f.value) for f in numeric) - amounts:
            return True
    # Negation can reverse both the direction and the inclusivity of a comparison.
    if re.search(r"\b(?:not|no|skip|exclude|drop|ignore)\b", text):
        return False
    for match in _QUANTITY.finditer(text):
        phrase, literal, noun = match.groups()
        names = {noun, noun.removesuffix("s")}
        candidates = [
            key for key, words in fields.items() if words & names and words <= names | {"count"}
        ]
        if len(candidates) != 1:
            continue
        bound = Decimal(literal.replace(",", ""))
        if not any(
            f.column == candidates[0]
            and f.operator == _COMPARISONS[phrase]
            and Decimal(f.value) == bound
            for f in plan.filters
        ):
            return True
    return False


_RELATIVE_SIZE = re.compile(
    r"\b(?:for|are|were|only|of|count|include|how many) "
    r"(large|small|long|short|major|minor) \w+"
)


def _undefined_threshold(request: PlanRequest) -> bool:
    """Require an owner definition for relative sizes in simple English questions."""
    text = request.question.casefold()
    cue = _RELATIVE_SIZE.search(text)
    if not cue or request.choice("threshold"):
        return False
    status = request.choice("status")
    if status and status.value.casefold() == cue[1]:
        return False
    # A shared field such as long_rental may already encode the owner's definition.
    if any(cue[1] in _words(field.label) for field in request.columns):
        return False
    context = text + " " + (request.row_definition or "").casefold()
    return not re.search(
        r"(?:[<>]=?|\b(?:over|under|above|below|at least|at most|more than|less than|"
        r"longer than|shorter than))\s*[$€£]?\s*-?\d",
        context,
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
            request.choice("cutoff")
            or _PERIOD.search(context)
            or re.search(r"\bstatus (?:is|equals) (?:['\"])?(?:past due|overdue|late)\b", context)
        ):
            return _CUTOFF
        fields = _status_fields(table, request)
        if request.choice("cutoff") and fields:
            status = request.choice("status")
            if status and status.column not in fields:
                return _STATUS
            if (
                not status
                and not _NAMED_STATUS.search(request.question)
                and not re.search(
                    r"\b(?:all statuses|any status|paid|unpaid|open|closed)\b", context
                )
            ):
                return _STATUS
    dates = _dates(table, request)
    if dates == set():
        shared_text = _fields(table, request, "text")
        if any(
            c.id in shared_text and not c.confirmed and _ambiguous_date_order(c.values)
            for c in table.columns
        ):
            return _DATE_ORDER
        return _NO_SHARED_DATE
    if dates and len(dates) > 1:
        return _DATE
    if measures and len(measures) > 1:
        return _MEASURE
    if _undefined_threshold(request):
        return _THRESHOLD
    return None


def _focus_issue(focus: ReviewFocus, plan: TablePlan) -> ReviewIssue | None:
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
    if focus.kind == "threshold":
        # A stricter or second condition can silently change which rows contribute.
        matches = [f for f in plan.filters if f.column == focus.column]
        if (
            len(matches) != 1
            or matches[0].operator != focus.operator
            or Decimal(matches[0].value) != Decimal(focus.value)
        ):
            return _THRESHOLD
    if focus.kind == "cutoff":
        end = date.fromisoformat(focus.value).toordinal()
        bounds = {
            date.fromisoformat(f.value).toordinal() + (f.operator == "lte")
            for f in plan.filters
            if f.column == focus.column and f.operator in {"lt", "lte"}
        }
        if bounds != {end}:
            return _CUTOFF
    return None


def _time_issue(table: TableProfile, request: PlanRequest, plan: TablePlan) -> ReviewIssue | None:
    q = request.question.casefold()
    dates = _dates(table, request)
    if dates is None:
        return None
    if _BY_YEAR.search(q):
        group = plan.group_by
        if not group:
            return _GROUPING
        if group.column not in dates:
            return _DATE
        # A year is already the group key. Only a full date requires extraction.
        interval = "value" if group.column in _fields(table, request, "year") else "year"
        if group.interval != interval:
            return _GROUPING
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
    for choice in request.choices:
        if issue := _focus_issue(choice, plan):
            return issue
    issue = _time_issue(table, request, plan)
    if issue:
        return issue
    q = request.question.casefold()

    if request.focus:
        # A single aggregate cannot represent a conversion or two separate measures.
        pair = _PAIRED_METRICS.search(q)
        if _CONVERSION.search(q) or (pair and pair[1] != pair[2]):
            return _OPERATION
        # A plan supports only one grouping key. Do not silently drop a second one.
        dimensions = _PAIRED_GROUPS.search(q)
        if dimensions:
            keys = set(dimensions.groups())
            if len(keys) == 2 and keys <= {f.label.strip().casefold() for f in request.columns}:
                return _OPERATION
        if _undefined_threshold(request):
            return _THRESHOLD
        # Do not let a relative size become an extra category such as status = "long".
        if request.choice("threshold") and (cue := _RELATIVE_SIZE.search(q)):
            status = request.choice("status")
            if any(
                f.operator == "eq"
                and isinstance(f.value, str)
                and f.value.casefold() == cue[1]
                and not (status and status.column == f.column and status.value == f.value)
                for f in plan.filters
            ):
                return _FILTER
        if _breakdown_mismatch(request, plan):
            return _GROUPING
        if _quantity_mismatch(table, request, plan) or _missing_feature(request, plan):
            return _FILTER
        # A date alone must not silently drop a status explicitly named in the question.
        if request.choice("cutoff") and not request.choice("status"):
            named = _NAMED_STATUS.search(request.question)
            fields = _status_fields(table, request)
            if (
                named
                and fields
                and not any(
                    f.column in fields and f.operator == "eq" and f.value == named[1]
                    for f in plan.filters
                )
            ):
                return _FILTER

    if not request.choice("rows", "identifier"):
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
        status = request.choice("status")
        label = next(f.label for f in request.columns if f.id == key).casefold()
        if any(
            f.column == key and f.operator == "eq" and str(f.value).casefold() == label
            for f in plan.filters
        ) and not (status and status.column == key):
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
