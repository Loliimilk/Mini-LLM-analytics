import { useEffect, useState } from "react";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Pencil,
  Settings2,
} from "lucide-react";
import {
  ApiError,
  closeTable,
  getProfile,
  messageFor,
  calculate,
  getRows,
  type Plan,
  type Calculation,
  type Column,
  type Session,
  type Row,
} from "./api";
import { ColumnEditor } from "./ColumnEditor";
import { Dialog } from "./Dialog";
import { Header, type OpenTable, type UploadedTable } from "./Files";
import f from "./files.module.css";
import s from "./workspace.module.css";

import { TableQuestion } from "./TableQuestion";
import { HistoryButton } from "./HistoryDrawer";
import { planKey, tableEntry, useHistory } from "./history";
import { AnalysisControls } from "./AnalysisControls";
import { AnalysisResult } from "./AnalysisResult";
import { basePlan, cellLabel, titleFor } from "./analysis";
import a from "./analysis.module.css";

const pageSize = 10;
const count = (n: number) => n.toLocaleString("en-US");

type CalculationFailure = { message: string } & (
  { action: "retry"; plan: Plan } | { action: "refresh" | "dismiss" }
);

function calculationFailure(err: unknown, plan: Plan): CalculationFailure {
  const message = messageFor(err);
  if (err instanceof ApiError) {
    if (err.status === 409) return { message, action: "refresh" };
    if (err.status < 500 && err.status !== 408 && err.status !== 429)
      return { message, action: "dismiss" };
  }
  return { message, action: "retry", plan };
}

function TableRows({
  session,
  edit,
  plan,
  total,
  refresh,
}: {
  session: Session;
  plan: Plan;
  total: number;
  edit: (column: Column) => void;
  refresh: () => Promise<void>;
}) {
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<{ rows: Row[]; offset: number }>();
  const rows = page?.rows ?? [];
  const [error, setError] = useState("");
  const profile = session.profile;

  useEffect(() => {
    let current = true;
    setError("");
    getRows(session, plan, pageSize, offset)
      .then((data) => {
        if (current) setPage({ rows: data.rows, offset });
      })
      .catch((err) => {
        if (current) setError(messageFor(err));
      });
    return () => {
      current = false;
    };
  }, [session, plan, offset]);

  if (error)
    return (
      <div className={s.failure} role="alert">
        {error}
        <button
          onClick={() => refresh().catch((err) => setError(messageFor(err)))}
        >
          Refresh table
        </button>
      </div>
    );
  const busy = page?.offset !== offset;
  return (
    <>
      <div
        className={f.grid}
        tabIndex={0}
        role="region"
        aria-label="Source rows"
        aria-busy={busy}
      >
        <table>
          <thead>
            <tr>
              <th>Row</th>
              {profile.columns.map((c) => (
                <th key={c.id}>
                  <button
                    onClick={() => edit(c)}
                    aria-label={"Edit " + c.name}
                    title={c.name}
                  >
                    <span>
                      <bdi>{c.name}</bdi>
                      <Pencil size={14} />
                    </span>
                    <small>
                      {c.reading}
                      {c.confirmed && (
                        <Check size={14} aria-label="Confirmed" />
                      )}
                    </small>
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {!page && (
              <tr>
                <td colSpan={profile.columns.length + 1} role="status">
                  Loading rows…
                </td>
              </tr>
            )}
            {rows.map((row) => (
              <tr key={row.number}>
                <td>
                  {count(row.number)}
                  {!row.contributes && (
                    <small className={a.excluded}>Excluded</small>
                  )}
                </td>
                {row.cells.map((value, i) => (
                  <td key={i} data-kind={profile.columns[i]?.kind}>
                    {value === null ? (
                      <em>{cellLabel(value)}</em>
                    ) : (
                      <bdi>{cellLabel(value)}</bdi>
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {total > pageSize && (
        <div className={f.pager}>
          <span aria-live="polite">
            {busy
              ? "Loading rows…"
              : `${count(offset + 1)}–${count(Math.min(offset + pageSize, total))} of ${count(total)} rows`}
          </span>
          <button
            disabled={busy || !offset}
            aria-label="Previous rows"
            onClick={() => setOffset(offset - pageSize)}
          >
            <ChevronLeft />
          </button>
          <button
            disabled={busy || offset + pageSize >= total}
            aria-label="Next rows"
            onClick={() => setOffset(offset + pageSize)}
          >
            <ChevronRight />
          </button>
        </div>
      )}
    </>
  );
}

function Analysis({
  fileName,
  session,
  edit,
  refresh,
  review,
}: {
  session: Session;
  edit: (column: Column) => void;
  refresh: () => Promise<void>;
  review: () => void;
  fileName: string;
}) {
  const { profile } = session;
  const history = useHistory<Plan>();
  const [initial] = useState(() => basePlan(profile));
  const [report, setReport] = useState<{ plan: Plan; result: Calculation }>();
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<CalculationFailure>();
  const missing = profile.columns.reduce((sum, c) => sum + c.missing, 0);
  const reviewed = profile.columns.filter((c) => c.confirmed).length;
  const plan = report?.plan ?? initial;
  const key = JSON.stringify(plan);
  const total = report?.result.matched_rows ?? profile.total_rows;
  function reset() {
    setReport(undefined);
    setFailure(undefined);
  }
  async function refreshStalePlan() {
    setBusy(true);
    try {
      await refresh();
      // Even if the revision is unchanged, a rejected plan must be rebuilt.
      reset();
    } catch (err) {
      setFailure({ action: "refresh", message: messageFor(err) });
    } finally {
      setBusy(false);
    }
  }
  async function run(next: Plan) {
    setBusy(true);
    setFailure(undefined);
    try {
      const result = await calculate(session, next);
      setReport({ plan: next, result });
      history.record(tableEntry(profile, next, result));
    } catch (err) {
      setFailure(calculationFailure(err, next));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      {busy && (
        <div className={s.progress} role="status" aria-label="Calculating" />
      )}
      {failure && (
        <div className={s.failure} role="alert">
          <span>
            Could not apply changes. {failure.message}
            {report && " The previous result is still shown."}
          </span>
          {failure.action === "dismiss" ? (
            <button onClick={() => setFailure(undefined)}>Dismiss</button>
          ) : failure.action === "retry" &&
            failure.plan.revision === profile.revision ? (
            <button onClick={() => run(failure.plan)}>Retry calculation</button>
          ) : (
            <button disabled={busy} onClick={refreshStalePlan}>
              Refresh table
            </button>
          )}
        </div>
      )}
      <section inert={busy || failure?.action === "refresh"} aria-busy={busy}>
        <TableQuestion
          session={session}
          apply={run}
          reviewColumns={review}
          history={
            <HistoryButton
              file={fileName}
              history={history}
              current={report ? planKey(plan) : undefined}
              restore={run}
            />
          }
        />
        <div className={a.heading}>
          <div>
            <h1>{report ? titleFor(profile, plan) : "Table overview"}</h1>
            <div className={s.conditions}>
              {report ? (
                <>
                  {count(total)} of {count(profile.total_rows)}{" "}
                  {profile.total_rows === 1 ? "row" : "rows"}
                  <button onClick={reset}>Reset</button>
                </>
              ) : (
                <>
                  {missing
                    ? count(missing) +
                      (missing === 1 ? " missing cell" : " missing cells")
                    : "No missing cells"}
                  {reviewed > 0 && (
                    <small>
                      {reviewed} of {profile.columns.length} types confirmed
                    </small>
                  )}
                </>
              )}
            </div>
          </div>
          <AnalysisControls session={session} plan={plan} apply={run} />
        </div>
        {report && (
          <AnalysisResult
            key={"result:" + key}
            plan={plan}
            profile={profile}
            result={report.result}
            apply={run}
          />
        )}
        {total > 0 && (
          <div className={s.split + " " + a.source}>
            <h2>Source rows</h2>
            <button onClick={review}>
              <Settings2 />
              Review columns
            </button>
          </div>
        )}
        {total > 0 && (
          <TableRows
            key={"rows:" + key}
            session={session}
            plan={plan}
            total={total}
            refresh={refresh}
            edit={edit}
          />
        )}
      </section>
    </>
  );
}

export function TableWorkspace({
  file,
  onOpen,
  returnToSample,
}: {
  file: UploadedTable;
  onOpen: OpenTable;
  returnToSample: () => void;
}) {
  const [panel, setPanel] = useState<"details" | "columns" | Column>();
  const [expired, setExpired] = useState(false);
  const [session, setSession] = useState<Session>(() => ({
    ...file.session,
    onExpired: () => {
      setPanel(undefined);
      setExpired(true);
    },
  }));
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const { profile } = session;
  useEffect(() => {
    const release = () => void closeTable(file.session);
    function onHide(event: PageTransitionEvent) {
      if (!event.persisted) release();
    }
    window.addEventListener("pagehide", onHide);
    return () => {
      window.removeEventListener("pagehide", onHide);
      release();
    };
  }, [file]);

  async function refresh() {
    const current = await getProfile(session);
    setError("");
    setSession({ ...session, profile: current });
    setNotice("");
  }
  function refreshAfterEdit() {
    close();
    void refresh().catch((err) => setError(messageFor(err)));
  }
  function close() {
    setPanel(undefined);
  }
  return (
    <>
      <Header
        name={file.name}
        profile={expired ? undefined : profile}
        onDetails={() => setPanel("details")}
        onOpen={onOpen}
      />
      <main className={s.wrap} id="workspace">
        {!expired && notice && (
          <p className={f.notice} role="status">
            {notice}
          </p>
        )}
        {!expired && error && (
          <div className={s.failure} role="alert">
            {error}
            <button onClick={refreshAfterEdit}>Try again</button>
          </div>
        )}
        {expired ? (
          <div className={s.failure} role="alert">
            Session expired. Upload the file again to start a new analysis.
            <button onClick={returnToSample}>Return to sample</button>
          </div>
        ) : (
          <Analysis
            fileName={file.name}
            key={profile.revision}
            review={() => setPanel("columns")}
            session={session}
            edit={setPanel}
            refresh={refresh}
          />
        )}
      </main>
      {panel === "details" && (
        <Dialog title={file.name} close={close}>
          <p>
            {count(profile.total_rows)} rows, {profile.columns.length} columns
          </p>
          <button className={s.option} onClick={() => setPanel("columns")}>
            Review columns
            <ChevronRight />
          </button>
          <button className={s.option} onClick={returnToSample}>
            Return to sales sample
            <ChevronRight />
          </button>
        </Dialog>
      )}
      {panel === "columns" && (
        <Dialog title="Review columns" close={close}>
          <p>
            Select a column to check how its values are interpreted. Distinct
            counts exclude blanks.
          </p>
          <div className={f.columnList}>
            <span>Column and type</span>
            <span>Distinct</span>
            <span>Missing</span>
          </div>
          {profile.columns.map((c) => (
            <button
              key={c.id}
              className={f.columnList}
              onClick={() => setPanel(c)}
            >
              <span>
                <bdi>{c.name}</bdi>
                <small>
                  {c.reading}
                  {c.confirmed ? " (confirmed)" : ""}
                </small>
              </span>
              <span>{count(c.distinct)}</span>
              <span>{count(c.missing)}</span>
              <ChevronRight />
            </button>
          ))}
        </Dialog>
      )}
      {typeof panel === "object" && (
        <ColumnEditor
          column={panel}
          session={session}
          close={close}
          refresh={refreshAfterEdit}
          saved={(updated) => {
            setSession({ ...session, profile: updated });
            setNotice(
              panel.name +
                " is now read as " +
                updated.columns.find((c) => c.id === panel.id)?.reading +
                ".",
            );
            setError("");
            close();
          }}
        />
      )}
    </>
  );
}
