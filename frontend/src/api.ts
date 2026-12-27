// The browser uses a same-origin proxy. Only this module handles bearer headers.
export interface Column {
  id: string;
  name: string;
  kind: string;
  missing: number;
  distinct: number;
  inferred: string;
  reading: string;
  confirmed: boolean;
  unit?: string | null;
  unit_source?: string | null;
}

export interface Profile {
  revision: string;
  total_rows: number;
  columns: Column[];
  readings: string[];
}

export interface SalesDecision {
  operation:
    | "sum"
    | "count"
    | "min"
    | "max"
    | "average"
    | "clarify"
    | "unknown_category"
    | "unsupported";
  filters: { status: string | null; category: string | null };
  group_by: "category" | "status" | null;
}

export interface Session {
  sales_examples?: Record<string, SalesDecision> | null;
  token: string;
  profile: Profile;
  onExpired?: () => void;
}

export type Operation =
  "count_rows" | "count_distinct" | "sum" | "average" | "min" | "max";
export type Operator =
  "eq" | "gt" | "gte" | "lt" | "lte" | "is_missing" | "is_present";
export type Cell = string | number | boolean | null;
export interface Condition {
  column: string;
  operator: Operator;
  value?: Exclude<Cell, null>;
}

export interface Plan {
  revision: string;
  operation: Operation;
  column?: string;
  group_by?: { column: string; interval?: "value" | "year" };
  filters: Condition[];
}

export interface Group {
  key: Cell;
  value: string | number | null;
  matched_rows: number;
  contributing_rows: number;
}

export interface Calculation {
  status: "success" | "no_matching_rows" | "no_values" | "incompatible_units";
  value: string | number | null;
  matched_rows: number;
  contributing_rows: number;
  unit: string | null;
  groups: Group[];
}

export interface Row {
  number: number;
  cells: Cell[];
  contributes: boolean;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(
  path: string,
  init: RequestInit,
  session?: Session,
): Promise<T> {
  const response = await fetch("/api/v1/" + path, {
    signal: AbortSignal.timeout(30000),
    ...init,
    cache: "no-store",
  });
  if (!response.ok) {
    if (response.status === 401) session?.onExpired?.();
    const problem = await response.json().catch(() => null);
    throw new ApiError(
      response.status,
      problem?.message ?? "The local API is unavailable.",
    );
  }
  return response.json();
}

export function openSample() {
  return request<Session>("samples/sales", { method: "POST" });
}

export async function openFile(file: File, sales = false) {
  const format = file.name.match(/\.(csv|xlsx|xls)$/i)?.[1]?.toLowerCase();
  if (!format) {
    throw new ApiError(415, "Choose a CSV, XLSX or XLS file.");
  }
  if (file.size > 5 * 1024 ** 2)
    throw new ApiError(413, "Choose a file up to 5 MiB.");
  return request<Session>(
    "tables?format=" + format + (sales ? "&profile=sales" : ""),
    {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    },
  );
}

function authorization(session: Session) {
  return { Authorization: "Bearer " + session.token };
}

export function closeTable(session: Session) {
  return fetch("/api/v1/table", {
    method: "DELETE",
    headers: authorization(session),
    keepalive: true,
  }).catch(() => undefined); // If the server is unreachable, the idle timeout still applies.
}

function post<T>(path: string, session: Session, plan: Plan) {
  return request<T>(
    path,
    {
      method: "POST",
      headers: {
        ...authorization(session),
        "Content-Type": "application/json",
      },
      body: JSON.stringify(plan),
    },
    session,
  );
}

export function calculate(session: Session, plan: Plan) {
  return post<Calculation>("query", session, plan);
}

export function getRows(session: Session, plan: Plan, limit = 100, offset = 0) {
  return post<{ rows: Row[]; revision: string }>(
    `rows?limit=${limit}&offset=${offset}`,
    session,
    plan,
  );
}

export function readPage(session: Session, limit: number, offset = 0) {
  return getRows(
    session,
    {
      revision: session.profile.revision,
      operation: "count_rows",
      filters: [],
    },
    limit,
    offset,
  );
}

export interface ReadingPreview {
  revision: string;
  missing: number;
  distinct: number;
  examples: { number: number; original: string; interpreted: string }[];
}

export function getProfile(session: Session) {
  return request<Profile>(
    "table",
    { headers: authorization(session) },
    session,
  );
}

function readingRequest(session: Session, column: string, reading: string) {
  return {
    headers: { ...authorization(session), "Content-Type": "application/json" },
    body: JSON.stringify({
      revision: session.profile.revision,
      column,
      reading,
    }),
  };
}

export function previewReading(
  session: Session,
  column: string,
  reading: string,
) {
  return request<ReadingPreview>(
    "table/preview",
    {
      method: "POST",
      ...readingRequest(session, column, reading),
    },
    session,
  );
}

export function saveReading(session: Session, column: string, reading: string) {
  return request<Profile>(
    "table",
    {
      method: "PATCH",
      ...readingRequest(session, column, reading),
    },
    session,
  );
}

export function messageFor(error: unknown) {
  return error instanceof ApiError
    ? error.message
    : "Could not reach the local analytics API.";
}

export type PlannerInfo =
  | { enabled: false }
  | { enabled: true; host: string; model: string; local: boolean };
export interface ReviewedInput {
  question: string;
  columns: {
    id: string;
    label: string;
    type: string;
    confirmed: boolean;
    unit?: string;
  }[];
  row_definition?: string;
}

export type Reason =
  | "date_field"
  | "date_order"
  | "identifier"
  | "scope"
  | "column_type"
  | "missing_data"
  | "operation";
export type ReviewIssue =
  | "missing_measure"
  | "measure"
  | "date_field"
  | "date_order"
  | "no_shared_date"
  | "cutoff"
  | "status"
  | "grouping"
  | "threshold"
  | "operation"
  | "group_threshold"
  | "filter"
  | "identifier";
export type LimitOperator = "gt" | "gte" | "lt" | "lte";
export type QuestionFocus =
  | { kind: "rows" }
  | { kind: "measure" | "identifier" | "date_field"; column: string }
  | {
      kind: "threshold";
      column: string;
      operator: LimitOperator;
      value: string;
    }
  | { kind: "cutoff" | "status"; column: string; value: string };
export type CategoryCheck = { index: number } & (
  | { status: "suggestion"; candidate: string }
  | { status: "ambiguous" | "unmatched"; candidate: null }
);
export interface TextCheck {
  index: number;
  status: "available" | "ambiguous" | "unmatched";
}

export function getTextSpelling(
  session: Session,
  column: string,
  value: string,
  signal: AbortSignal,
) {
  return request<{ candidate: string | null }>(
    "table/spelling",
    {
      method: "POST",
      headers: {
        ...authorization(session),
        "Content-Type": "application/json",
      },
      signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]),
      body: JSON.stringify({
        revision: session.profile.revision,
        column,
        value,
      }),
    },
    session,
  );
}

export interface Proposal {
  reason: Reason | null;
  review_issue?: ReviewIssue | null;
  status: "review" | "clarify" | "unsupported";
  plan: Plan | null;
  category_checks?: CategoryCheck[];
  text_checks?: TextCheck[];
  latency_ms: number;
  attempts: number;
  input_tokens: number | null;
  output_tokens: number | null;
}
export function plannerInfo(session: Session) {
  return request<PlannerInfo>(
    "planner",
    { headers: authorization(session) },
    session,
  );
}
export function proposePlan(
  session: Session,
  provider: Extract<PlannerInfo, { enabled: true }>,
  input: ReviewedInput,
  signal: AbortSignal,
  choices: QuestionFocus[],
) {
  return request<Proposal>(
    "plan",
    {
      method: "POST",
      headers: {
        ...authorization(session),
        "Content-Type": "application/json",
      },
      signal: AbortSignal.any([signal, AbortSignal.timeout(210000)]),
      body: JSON.stringify({
        question: input.question,
        // Keep the original single-choice API. Bindings stay in the local service.
        focus: choices.length > 1 ? choices : choices[0],
        row_definition: input.row_definition,
        // The server binds types and confirmation flags to the current revision.
        columns: input.columns.map(({ id, label, unit }) => ({
          id,
          label,
          unit,
        })),
        revision: session.profile.revision,
        host: provider.host,
        model: provider.model,
        approved: true,
      }),
    },
    session,
  );
}
export function proposeSales(
  session: Session,
  provider: Extract<PlannerInfo, { enabled: true }>,
  question: string,
  signal: AbortSignal,
) {
  return request<
    Omit<
      Proposal,
      | "plan"
      | "status"
      | "reason"
      | "category_checks"
      | "text_checks"
      | "review_issue"
    > & {
      decision: SalesDecision;
    }
  >(
    "sales/plan",
    {
      method: "POST",
      headers: {
        ...authorization(session),
        "Content-Type": "application/json",
      },
      signal: AbortSignal.any([signal, AbortSignal.timeout(210000)]),
      body: JSON.stringify({
        question,
        revision: session.profile.revision,
        host: provider.host,
        model: provider.model,
        approved: true,
      }),
    },
    session,
  );
}
