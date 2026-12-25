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
}

export interface Profile {
  revision: string;
  total_rows: number;
  columns: Column[];
  readings: string[];
}

export interface Session {
  token: string;
  profile: Profile;
}

export interface Plan {
  revision: string;
  operation: "sum" | "average" | "count_rows";
  column?: string;
  group_by?: { column: string };
  filters: { column: string; operator: "eq"; value: string }[];
}

export interface Group {
  key: string;
  value: string | number;
  matched_rows: number;
}

export interface Calculation {
  status: "success" | "no_matching_rows" | "no_values" | "incompatible_units";
  value: string | number | null;
  matched_rows: number;
  groups: Group[];
}

export interface Row {
  number: number;
  cells: (string | number | boolean | null)[];
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit): Promise<T> {
  const response = await fetch("/api/v1/" + path, {
    signal: AbortSignal.timeout(30000),
    ...init,
    cache: "no-store",
  });
  if (!response.ok) {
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

export async function openFile(file: File) {
  const format = file.name.match(/\.(csv|xlsx|xls)$/i)?.[1]?.toLowerCase();
  if (!format) {
    throw new ApiError(415, "Choose a CSV, XLSX or XLS file.");
  }
  if (file.size > 5 * 1024 ** 2)
    throw new ApiError(413, "Choose a file up to 5 MiB.");
  return request<Session>("tables?format=" + format, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  });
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
  return request<T>(path, {
    method: "POST",
    headers: { ...authorization(session), "Content-Type": "application/json" },
    body: JSON.stringify(plan),
  });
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
  return request<Profile>("table", { headers: authorization(session) });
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
  return request<ReadingPreview>("table/preview", {
    method: "POST",
    ...readingRequest(session, column, reading),
  });
}

export function saveReading(session: Session, column: string, reading: string) {
  return request<Profile>("table", {
    method: "PATCH",
    ...readingRequest(session, column, reading),
  });
}

export function messageFor(error: unknown) {
  return error instanceof ApiError
    ? error.message
    : "Could not reach the local analytics API.";
}
