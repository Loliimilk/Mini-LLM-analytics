"""Local HTTP interface to the existing deterministic table engine."""

import os
from datetime import date
from decimal import Decimal
from time import perf_counter
from typing import Annotated, Literal

from fastapi import APIRouter, Body, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from mini_llm_analytics.category_checks import (
    CategoryCheck,
    TextCheck,
    category_checks,
    text_checks,
    text_spelling,
)
from mini_llm_analytics.config import Settings, load_settings
from mini_llm_analytics.demo import EXAMPLES
from mini_llm_analytics.intent_checks import IssueCode, request_issue, review_issue
from mini_llm_analytics.loader import MAX_FILE_MIB, DataError, read_table
from mini_llm_analytics.planner import PlannerError, Usage, plan_question
from mini_llm_analytics.profiler import Reading, TableProfile, profile_table
from mini_llm_analytics.sales import AMOUNT_UNITS, amount_column, validate_sales
from mini_llm_analytics.sample import sample_bytes
from mini_llm_analytics.schemas import ColumnId, FilterText, PlannerDecision, TablePlan
from mini_llm_analytics.sessions import (
    SessionCapacity,
    SessionUnavailable,
    StaleRevision,
    TableSessions,
)
from mini_llm_analytics.table_executor import GroupResult, TableResult, execute_table
from mini_llm_analytics.table_planner import (
    PlanRequest,
    Proposal,
    QuestionRequest,
    model_input,
    propose,
)

PREFIX = "/api/v1"
UPLOAD_LIMIT = MAX_FILE_MIB * 1024**2
PLAN_LIMIT = 64 * 1024


class ColumnInfo(BaseModel):
    id: str
    name: str
    inferred: Reading
    reading: Reading
    kind: str
    confirmed: bool
    missing: int
    distinct: int
    unit: str | None
    unit_source: str | None


class Profile(BaseModel):
    revision: str
    total_rows: int
    columns: list[ColumnInfo]
    readings: list[Reading] = Field(default_factory=lambda: list(Reading))


class OpenedTable(BaseModel):
    token: str = Field(repr=False)
    profile: Profile
    sales_examples: dict[str, PlannerDecision] | None = None


class ReviewProposal(Proposal):
    category_checks: list[CategoryCheck]
    text_checks: list[TextCheck] = Field(default_factory=list)
    review_issue: IssueCode | None = None


class SalesProposal(BaseModel):
    decision: PlannerDecision
    latency_ms: int
    attempts: int
    input_tokens: int | None
    output_tokens: int | None


class ColumnEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    revision: str = Field(pattern=r"^[a-f0-9]{32}$")
    column: ColumnId


class ReadingEdit(ColumnEdit):
    reading: Reading


class SpellingRequest(ColumnEdit):
    value: FilterText = Field(repr=False)


class SpellingResult(BaseModel):
    candidate: FilterText | None = Field(repr=False)


class ConversionExample(BaseModel):
    number: int
    original: str
    interpreted: str


class ReadingPreview(BaseModel):
    revision: str
    distinct: int
    missing: int
    examples: list[ConversionExample]


class UnitEdit(ColumnEdit):
    unit: str | None = Field(default=None, max_length=64)
    source: ColumnId | None = None


class Calculation(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    status: Literal["success", "no_matching_rows", "no_values", "incompatible_units"]
    plan: TablePlan
    total_rows: int
    matched_rows: int
    contributing_rows: int
    value: int | Decimal | None
    unit: str | None
    groups: tuple[GroupResult, ...]


class SourceRow(BaseModel):
    number: int
    cells: tuple[str | int | date | Decimal | bool | None, ...]
    contributes: bool


class RowPage(BaseModel):
    revision: str
    matched_rows: int
    offset: int
    rows: list[SourceRow]


class Problem(BaseModel):
    code: str
    message: str


def _problem(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"code": code, "message": message},
        headers={"Cache-Control": "no-store"},
    )


def _profile(table: TableProfile) -> Profile:
    # Never serialize the raw DataFrame or the column values into a profile.
    return Profile(
        revision=table.revision,
        total_rows=len(table.raw),
        columns=[
            ColumnInfo(
                id=c.id,
                name=c.name,
                inferred=c.inferred,
                reading=c.reading,
                kind=c.reading.kind,
                confirmed=c.confirmed,
                missing=c.missing,
                distinct=c.distinct,
                unit=c.unit,
                unit_source=c.unit_source,
            )
            for c in table.columns
        ],
    )


class InvalidPlan(Exception):
    """The proposed operation is incompatible with this profile."""


def _calculate(table: TableProfile, plan: TablePlan) -> TableResult:
    result = execute_table(table, plan)
    if result.status == "invalid_plan":
        raise InvalidPlan
    if result.status == "stale_plan":
        raise StaleRevision
    return result


Bearer = Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]


def _token(bearer: Bearer) -> str:
    if bearer is None:
        raise SessionUnavailable
    return bearer.credentials


Token = Annotated[str, Depends(_token)]


def configured_planner() -> Settings | None:
    if os.environ.get("TABLE_AI") == "1":
        try:
            return load_settings()
        except ValueError:
            pass  # Keep manual calculations available with incomplete configuration.
    return None


def create_app(settings: Settings | None = None) -> FastAPI:
    sessions = TableSessions()
    app = FastAPI(
        title="Mini-LLM Analytics",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        max_body_size=PLAN_LIMIT,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    router = APIRouter(prefix=PREFIX, responses={403: {"model": Problem}})
    table_errors = {
        401: {"model": Problem},
        409: {"model": Problem},
        413: {"model": Problem},
        422: {"model": Problem},
    }

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        if request.headers.get("sec-fetch-site") == "cross-site" and not (
            request.url.path == "/" and request.method == "GET"
        ):
            return _problem(403, "cross_site", "Use the local app to access this API.")
        if request.url.path == PREFIX + "/tables" and request.method == "POST":
            media = request.headers.get("content-type", "").split(";")[0].strip().lower()
            if media != "application/octet-stream":
                return _problem(415, "invalid_media_type", "Send the file as raw bytes.")
        response = await call_next(request)
        if response.status_code == 413:
            return _problem(413, "body_too_large", "Reduce the request size and try again.")
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # FastAPI's default detail can contain the original body or filter values.
        return _problem(422, "invalid_request", "Check the request fields and types.")

    @app.exception_handler(DataError)
    async def invalid_data(request, exc):
        return _problem(422, "invalid_data", str(exc))

    @app.exception_handler(InvalidPlan)
    async def invalid_plan(request, exc):
        return _problem(422, "invalid_plan", "Check the operation, columns and filter values.")

    @app.exception_handler(StaleRevision)
    async def stale(request, exc):
        return _problem(409, "stale_revision", "Refresh the profile and rebuild the plan.")

    @app.exception_handler(SessionUnavailable)
    async def unavailable(request, exc):
        response = _problem(401, "session_unavailable", "Open a table to start a new session.")
        response.headers["WWW-Authenticate"] = "Bearer"
        return response

    @app.exception_handler(SessionCapacity)
    async def capacity(request, exc):
        return _problem(503, "session_capacity", "Close an open table and try again.")

    @app.exception_handler(PlannerError)
    async def planner_error(request, exc):
        code = str(exc)
        if code == "invalid_request":
            return _problem(422, code, "Check the question, selected columns and provider.")
        if code == "timeout":
            return _problem(504, code, "The model timed out. Try again or use the controls.")
        if code == "invalid_response":
            return _problem(
                502, code, "The proposed calculation failed validation. Try rephrasing."
            )
        return _problem(502, "provider_error", "The model is unavailable. Check the provider.")

    @router.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    def open_sales(data: bytes, filename: str) -> OpenedTable:
        sales = validate_sales(read_table(data, filename))
        # The validator orders category, status and the one recognized amount column.
        table = profile_table(sales).with_unit("c3", AMOUNT_UNITS[amount_column(sales)])
        return OpenedTable(
            token=sessions.open(table, sales=True), profile=_profile(table), sales_examples=EXAMPLES
        )

    @router.post(
        "/tables",
        status_code=201,
        max_body_size=UPLOAD_LIMIT,
        responses={s: {"model": Problem} for s in (413, 415, 422, 503)},
    )
    def upload(
        format: Literal["csv", "xlsx", "xls"],
        data: Annotated[bytes, Body(media_type="application/octet-stream")],
        profile: Literal["general", "sales"] = "general",
    ) -> OpenedTable:
        """Open one file without putting its name or local path in the URL."""
        if profile == "sales":
            return open_sales(data, f"upload.{format}")
        table = profile_table(read_table(data, f"upload.{format}"))
        return OpenedTable(token=sessions.open(table), profile=_profile(table))

    @router.post("/samples/sales", status_code=201, responses={503: {"model": Problem}})
    def sales() -> OpenedTable:
        """Open a fresh copy of the bundled synthetic USD table."""
        return open_sales(sample_bytes(), "sales.csv")

    @router.get("/samples/sales.csv", response_class=Response)
    def download_sample() -> Response:
        return Response(
            sample_bytes(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="sales.csv"'},
        )

    @router.get("/table", responses={401: {"model": Problem}})
    def profile(token: Token) -> Profile:
        return _profile(sessions.get(token))

    @router.delete("/table", status_code=204, responses={401: {"model": Problem}})
    def close(token: Token) -> Response:
        sessions.close(token)
        return Response(status_code=204)

    def current_table(token: str, change: ColumnEdit | QuestionRequest) -> TableProfile:
        table = sessions.get(token)
        if table.revision != change.revision:
            raise StaleRevision
        return table

    @router.post("/table/spelling", responses=table_errors)
    def spelling(token: Token, change: SpellingRequest) -> SpellingResult:
        """Return at most one matching text spelling without asking the model."""
        table = current_table(token, change)
        try:
            candidate = text_spelling(table, change.column, change.value)
        except ValueError as exc:
            raise InvalidPlan from exc
        return SpellingResult(candidate=candidate)

    @router.post("/table/preview", responses=table_errors)
    def preview(token: Token, change: ReadingEdit) -> ReadingPreview:
        """Check all cells against a reading without committing the proposed change."""
        table = current_table(token, change)
        candidate = table.with_reading(change.column, change.reading)
        column = next(c for c in candidate.columns if c.id == change.column)
        examples = []
        for number, value in enumerate(column.values, start=1):
            if value is not None:
                examples.append(
                    ConversionExample(
                        number=number,
                        original=str(table.raw[column.name].iat[number - 1]),
                        interpreted=str(value),
                    )
                )
                if len(examples) == 5:
                    break
        return ReadingPreview(
            revision=table.revision,
            distinct=column.distinct,
            missing=column.missing,
            examples=examples,
        )

    @router.patch("/table", responses=table_errors)
    def edit(token: Token, change: ReadingEdit | UnitEdit) -> Profile:
        """Confirm a reading or assign a unit to a numeric column."""
        table = current_table(token, change)
        if isinstance(change, ReadingEdit):
            updated = table.with_reading(change.column, change.reading)
        else:
            updated = table.with_unit(change.column, change.unit, source=change.source)
        sessions.replace(token, change.revision, updated)
        return _profile(updated)

    @router.get("/planner", responses={401: {"model": Problem}})
    def planner(token: Token) -> dict[str, str | bool]:
        sessions.get(token)
        if settings is None:
            return {"enabled": False}
        return {
            "enabled": True,
            "host": settings.host,
            "model": settings.model,
            "local": settings.local,
        }

    @router.post(
        "/plan",
        response_model=ReviewProposal,
        responses={**table_errors, **{s: {"model": Problem} for s in (502, 503, 504)}},
    )
    def plan_upload(token: Token, request: PlanRequest) -> ReviewProposal | JSONResponse:
        """Suggest one plan. The user must review it before calling /query."""
        table = current_table(token, request)
        if settings is None:
            return _problem(503, "planner_disabled", "AI is disabled. Use the manual controls.")
        # A local response must pass the same approval and visibility checks as a live call.
        request.check_approval(settings)
        model_input(table, request)
        issue = request_issue(table, request)
        if issue:
            return ReviewProposal(
                status=issue.status,
                reason=issue.reason,
                review_issue=issue.code,
                plan=None,
                category_checks=[],
                attempts=0,
                latency_ms=0,
                input_tokens=None,
                output_tokens=None,
            )
        proposal = propose(table, request, settings)
        issue = review_issue(table, request, proposal.plan) if proposal.plan else None
        if issue:
            proposal = proposal.model_copy(
                update={"plan": None, "status": issue.status, "reason": issue.reason}
            )
        checks = category_checks(table, proposal.plan) if proposal.plan else []
        text = text_checks(table, proposal.plan) if proposal.plan else []
        current_table(token, request)  # The table may have changed during the model call.
        return ReviewProposal(
            **proposal.model_dump(),
            category_checks=checks,
            text_checks=text,
            review_issue=issue.code if issue else None,
        )

    @router.post(
        "/sales/plan",
        response_model=SalesProposal,
        responses={**table_errors, **{s: {"model": Problem} for s in (502, 503, 504)}},
    )
    def plan_sales(token: Token, request: QuestionRequest) -> SalesProposal | JSONResponse:
        """Only the fixed sales contract and the approved question go to the model."""
        current_table(token, request)
        if settings is None:
            return _problem(503, "planner_disabled", "AI is disabled. Choose a preset.")
        request.check_approval(settings)
        if not sessions.is_sales(token):
            raise PlannerError("invalid_request")
        usage = Usage()
        start = perf_counter()
        decision = plan_question(request.question, settings, usage=usage)
        current_table(token, request)
        return SalesProposal(
            decision=decision,
            latency_ms=round((perf_counter() - start) * 1000),
            attempts=len(usage.attempts),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )

    @router.post("/query", responses=table_errors)
    def query(token: Token, plan: TablePlan) -> Calculation:
        """Calculate a validated plan without returning any source rows."""
        return Calculation.model_validate(_calculate(sessions.get(token), plan))

    @router.post("/rows", responses=table_errors)
    def rows(
        token: Token,
        plan: TablePlan,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
    ) -> RowPage:
        """Read typed cells for one page in source order using the same plan."""
        table = sessions.get(token)
        result = _calculate(table, plan)
        excluded = set(result.excluded_rows)
        return RowPage(
            revision=table.revision,
            matched_rows=len(result.row_numbers),
            offset=offset,
            rows=[
                SourceRow(
                    number=n,
                    cells=tuple(c.values[n - 1] for c in table.columns),
                    contributes=n not in excluded,
                )
                for n in result.row_numbers[offset : offset + limit]
            ],
        )

    app.include_router(router)
    return app


app = create_app(configured_planner())
