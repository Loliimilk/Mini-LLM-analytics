import { useEffect, useRef, useState } from "react";
import { ChartPie, ChevronDown, Table2 } from "lucide-react";
import { ApiError, closeTable, openSample, type Session } from "./api";
import { Chart } from "./Chart";
import { salesEntry, salesKey, useHistory } from "./history";
import { Question, ReportHeading } from "./Controls";
import { Dialog } from "./Dialog";
import { Header, type OpenTable, type UploadedTable } from "./Files";
import { TableWorkspace } from "./TableWorkspace";
import { Columns, Source } from "./Source";
import {
  canUseDonut,
  format,
  initial,
  loadReport,
  measures,
  type Report,
  type Selection,
} from "./sales";
import s from "./workspace.module.css";

function useSales(file?: UploadedTable) {
  const [expired, setExpired] = useState(false);
  const [active, setActive] = useState<Session>();
  const [report, setReport] = useState<Report>();
  const history = useHistory<Selection>();
  const { record } = history;
  const [error, setError] = useState("");
  const [pending, setPending] = useState<Selection>(
    file ? { ...initial, status: "", group: "" } : initial,
  );
  const [busy, setBusy] = useState(true);
  const session = useRef<Session | undefined>(
    file ? { ...file.session, onExpired: () => setExpired(true) } : undefined,
  );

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
          if (file) return setExpired(true);
          const opened = await openSample();
          if (disposed) return void closeTable(opened);
          session.current = opened;
        }
        const data = await loadReport(session.current, pending, !!file);
        if (disposed) return;
        setActive(session.current);
        setReport(data);
        setError("");
        record(salesEntry(data));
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
  }, [pending, record, file]);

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
    active,
    expired,
    history,
    error,
    busy,
    run,
    pending,
    profile: report?.profile,
  };
}

export function App() {
  const [file, setFile] = useState<UploadedTable>();
  function switchTo(next?: UploadedTable) {
    setFile(next);
    window.scrollTo(0, 0);
  }
  return file && !file.session.sales_examples ? (
    <TableWorkspace
      key={file.session.profile.revision}
      file={file}
      onOpen={switchTo}
      returnToSample={() => switchTo()}
    />
  ) : (
    <SalesWorkspace
      key={file?.session.profile.revision ?? "sample"}
      file={file}
      onOpen={switchTo}
      returnToSample={() => switchTo()}
    />
  );
}

function SalesWorkspace({
  onOpen,
  file,
  returnToSample,
}: {
  onOpen: OpenTable;
  file?: UploadedTable;
  returnToSample: () => void;
}) {
  const {
    report,
    active,
    expired,
    history,
    error,
    busy,
    run,
    pending,
    profile,
  } = useSales(file);
  const [panel, setPanel] = useState<"Columns" | "sales.csv">();
  const [group, setGroup] = useState<Report["groups"][number]>();
  const [tableOnly, setTableOnly] = useState(false);
  const selection = report?.selection;
  const hasChart =
    report &&
    report.groups.length > 1 &&
    report.groups.some((g) => Number(g.value) > 0);
  const hasDonut = report && canUseDonut(report);
  if (expired)
    return (
      <>
        <Header onOpen={onOpen} onDetails={returnToSample} />
        <main className={s.wrap} id="workspace">
          <div className={s.failure} role="alert">
            Session expired. Upload the file again.
            <button onClick={returnToSample}>Return to sample</button>
          </div>
        </main>
      </>
    );

  return (
    <>
      <Header
        name={file?.name}
        profile={profile}
        onOpen={onOpen}
        onDetails={() => setPanel("sales.csv")}
      />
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
        {report && selection && profile && active && (
          <div aria-busy={busy} inert={busy}>
            <Question
              session={active}
              fileName={file?.name ?? "sales.csv"}
              run={run}
              history={history}
              current={salesKey(selection)}
            />
            <ReportHeading
              selection={selection}
              total={profile.total_rows}
              matched={report.result.matched_rows}
              run={run}
            />
            <Chart
              key={"chart:" + salesKey(selection)}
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
                    " Amounts are in " + report.currency + "."}{" "}
                  Each deal is counted once. All active filters must match.
                </p>
                <pre className={s.plan}>
                  {JSON.stringify(report.plan, null, 2)}
                </pre>
              </details>
              {hasChart && (
                <button
                  aria-label={
                    hasDonut
                      ? "Switch between donut and table"
                      : "Switch between bars and table"
                  }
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
                      {hasDonut ? "Donut" : "Bars"}
                    </>
                  )}
                  <ChevronDown />
                </button>
              )}
            </div>
            <Source
              key={"source:" + salesKey(selection)}
              report={report}
              upload={file ? active : undefined}
              showColumns={() => setPanel("Columns")}
            />
          </div>
        )}
      </main>
      {panel && (
        <Dialog
          title={panel === "sales.csv" ? (file?.name ?? panel) : panel}
          close={() => setPanel(undefined)}
        >
          {profile && (
            <>
              {panel === "sales.csv" &&
                (file ? (
                  <>
                    <p>
                      Sales profile · {profile.total_rows} deals in{" "}
                      {report?.currency}
                    </p>
                    <button className={s.option} onClick={returnToSample}>
                      Return to sales sample
                    </button>
                  </>
                ) : (
                  <>
                    <p>
                      Synthetic sample with {profile.total_rows} deals in USD.
                    </p>
                    <a
                      className={s.option}
                      href="/api/v1/samples/sales.csv"
                      download="sales.csv"
                    >
                      Download sample CSV
                    </a>
                  </>
                ))}
              <Columns profile={profile} />
            </>
          )}
        </Dialog>
      )}
      {group && selection && (
        <Dialog title={group.key} close={() => setGroup(undefined)}>
          <p>{group.matched_rows} matching deals</p>
          <h3>
            {measures[selection.operation]} ·{" "}
            {format(group.value, selection.operation, report?.currency)}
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
