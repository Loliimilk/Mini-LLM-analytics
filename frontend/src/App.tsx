import { useEffect, useRef, useState } from "react";
import {
  ChartPie,
  ChevronDown,
  FileSpreadsheet,
  Table2,
  Upload as UploadIcon,
} from "lucide-react";
import { ApiError, closeTable, openSample, type Session } from "./api";
import { Chart } from "./Chart";
import { Question, ReportHeading, type Entry } from "./Controls";
import { Dialog } from "./Dialog";
import { Columns, Source, Upload } from "./Source";
import {
  format,
  initial,
  loadReport,
  measures,
  type Report,
  type Selection,
} from "./sales";
import s from "./workspace.module.css";

function useSample() {
  const [report, setReport] = useState<Report>();
  const [recent, setRecent] = useState<Entry[]>([]);
  const [error, setError] = useState("");
  const [pending, setPending] = useState<Selection>(initial);
  const [busy, setBusy] = useState(true);
  const session = useRef<Session | undefined>(undefined);

  useEffect(() => {
    let disposed = false;
    function release() {
      if (session.current) void closeTable(session.current);
      session.current = undefined;
    }
    function onHide(event: PageTransitionEvent) {
      if (!event.persisted) release();
    }
    window.addEventListener("pagehide", onHide);
    async function refresh() {
      try {
        if (!session.current) {
          const opened = await openSample();
          if (disposed) return void closeTable(opened);
          session.current = opened;
        }
        const data = await loadReport(session.current, pending);
        if (disposed) return;
        setReport(data);
        setError("");
        const entry = {
          selection: pending,
          value:
            data.result.value === null
              ? "No matches"
              : format(data.result.value, pending.operation),
        };
        setRecent((previous) =>
          [
            entry,
            ...previous.filter(
              (item) =>
                JSON.stringify(item.selection) !== JSON.stringify(pending),
            ),
          ].slice(0, 20),
        );
      } catch (err) {
        if (disposed) return;
        if (err instanceof ApiError && err.status === 401) release();
        setError(
          err instanceof ApiError
            ? err.message
            : "Could not reach the local analytics API.",
        );
      } finally {
        if (!disposed) setBusy(false);
      }
    }
    void refresh();
    return () => {
      disposed = true;
      window.removeEventListener("pagehide", onHide);
    };
  }, [pending]);

  useEffect(
    () => () => {
      if (session.current) void closeTable(session.current);
      session.current = undefined;
    },
    [],
  );

  function run(selection: Selection) {
    setBusy(true);
    setError("");
    setPending({ ...selection });
  }
  return {
    report,
    recent,
    error,
    busy,
    run,
    pending,
    profile: report?.profile,
  };
}

export function App() {
  const { report, recent, error, busy, run, pending, profile } = useSample();
  const [panel, setPanel] = useState<"Upload file" | "Columns" | "sales.csv">();
  const [group, setGroup] = useState<Report["groups"][number]>();
  const [tableOnly, setTableOnly] = useState(false);
  const selection = report?.selection;
  const hasDonut =
    report && report.groups.length > 1 && selection?.operation !== "average";

  return (
    <>
      <a className={s.skip} href="#workspace">
        Skip to analysis
      </a>
      <header className={s.header}>
        <div className={s.wrap}>
          <div className={s.brand}>
            <img src="/mark.svg" width="27" height="22" alt="" />
            Mini-LLM Analytics
          </div>
          {profile && (
            <div className={s.file}>
              <button onClick={() => setPanel("sales.csv")}>
                <FileSpreadsheet size={18} />
                sales.csv
                <ChevronDown size={14} />
              </button>
              <div>
                <b>Sample</b>
                {profile.total_rows} rows
                <span>{profile.columns.length} columns</span>
              </div>
            </div>
          )}
          <button className={s.upload} onClick={() => setPanel("Upload file")}>
            <UploadIcon size={18} />
            Upload file
          </button>
        </div>
      </header>
      <main className={s.wrap} id="workspace">
        {error && (
          <div role="alert" className={s.failure}>
            {error} {report && "The previous result is still shown."}
            <button onClick={() => run(pending)}>Try again</button>
          </div>
        )}
        {busy && (
          <div className={report ? s.progress : s.loading} role="status">
            Loading sales data…
          </div>
        )}
        {report && selection && profile && (
          <div aria-busy={busy} inert={busy}>
            <Question run={run} recent={recent} />
            <ReportHeading
              selection={selection}
              total={profile.total_rows}
              matched={report.result.matched_rows}
              run={run}
            />
            <Chart
              key={JSON.stringify(selection)}
              report={report}
              tableOnly={tableOnly}
              onSelect={setGroup}
            />
            <div className={s.details}>
              <details>
                <summary>
                  How it’s calculated <ChevronDown />
                </summary>
                <p>
                  {measures[selection.operation]} across{" "}
                  {report.result.matched_rows} matching deals.
                  {selection.operation !== "count_rows" &&
                    " Amounts are in USD."}{" "}
                  Each deal is counted once. All active filters must match.
                </p>
              </details>
              {hasDonut && (
                <button
                  aria-label="Switch between donut and table"
                  onClick={() => setTableOnly(!tableOnly)}
                >
                  {tableOnly ? (
                    <>
                      <Table2 />
                      Table
                    </>
                  ) : (
                    <>
                      <ChartPie />
                      Donut
                    </>
                  )}
                  <ChevronDown />
                </button>
              )}
            </div>
            <Source
              key={JSON.stringify(selection)}
              rows={report.rows}
              showColumns={() => setPanel("Columns")}
            />
          </div>
        )}
      </main>
      {panel && (
        <Dialog title={panel} close={() => setPanel(undefined)}>
          {panel === "Upload file" ? (
            <Upload />
          ) : (
            profile && (
              <>
                {panel === "sales.csv" && (
                  <p>
                    Synthetic sample with {profile.total_rows} deals in USD.
                  </p>
                )}
                <Columns profile={profile} />
              </>
            )
          )}
        </Dialog>
      )}
      {group && selection && (
        <Dialog title={group.key} close={() => setGroup(undefined)}>
          <p>{group.matched_rows} matching deals</p>
          <h3>
            {measures[selection.operation]} ·{" "}
            {format(group.value, selection.operation)}
          </h3>
          <button
            className={s.primary}
            onClick={() => {
              run({ ...selection, [selection.group]: group.key });
              setGroup(undefined);
            }}
          >
            Filter to this group
          </button>
        </Dialog>
      )}
    </>
  );
}
