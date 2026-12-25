import { useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Download,
  FileUp,
  Table2,
} from "lucide-react";
import {
  ApiError,
  closeTable,
  getRows,
  openFile,
  type Row,
  type Session,
} from "./api";
import { format } from "./sales";
import s from "./workspace.module.css";

export function Columns({ profile }: { profile: Session["profile"] }) {
  return (
    <table className={s.columns}>
      <thead>
        <tr>
          <th>Column</th>
          <th>Type</th>
          <th>Missing</th>
        </tr>
      </thead>
      <tbody>
        {profile.columns.map((c) => (
          <tr key={c.id}>
            <td>{c.name}</td>
            <td>{c.kind}</td>
            <td>{c.missing}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function Upload() {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [preview, setPreview] = useState<{
    name: string;
    profile: Session["profile"];
    rows: Row[];
  }>();

  async function inspect(file?: File) {
    if (!file || busy) return;
    setBusy(true);
    setError("");
    setPreview(undefined);
    try {
      const session = await openFile(file);
      try {
        const { profile } = session;
        const { rows } = await getRows(
          session,
          {
            revision: profile.revision,
            operation: "count_rows",
            filters: [],
          },
          5,
        );
        setPreview({ name: file.name, profile, rows });
      } finally {
        await closeTable(session);
      }
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "Could not read the file. Check the local API.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <p>Preview a local file without replacing the sales sample.</p>
      <div
        className={s.drop}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          void inspect(e.dataTransfer.files[0]);
        }}
      >
        <FileUp size={26} />
        <strong>Drop a CSV, XLSX or XLS file here</strong>
        <span>Up to 5 MiB. Processed by the local API.</span>
        <input
          ref={input}
          hidden
          type="file"
          accept=".csv,.xlsx,.xls"
          onChange={(e) => {
            void inspect(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        <button
          className={s.primary}
          disabled={busy}
          onClick={() => input.current?.click()}
        >
          {busy ? "Reading…" : "Choose file"}
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {preview && (
        <>
          <h3>{preview.name}</h3>
          <p>
            {preview.profile.total_rows} rows, {preview.profile.columns.length}{" "}
            columns
          </p>
          <div className={s.scroll} tabIndex={0}>
            <table>
              <thead>
                <tr>
                  {preview.profile.columns.map((c) => (
                    <th key={c.id}>{c.name}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.rows.map((row) => (
                  <tr key={row.number}>
                    {row.cells.map((cell, i) => (
                      <td key={i}>{cell == null ? "—" : String(cell)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Columns profile={preview.profile} />
        </>
      )}
    </>
  );
}

// Only the bundled sample can be exported in this view.
function download(rows: Row[]) {
  const csv = [
    "category,status,amount_usd",
    ...rows.map((row) => row.cells.join(",")),
  ].join("\r\n");
  const link = document.createElement("a");
  link.download = "matching-sales.csv";
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export function Source({
  rows,
  showColumns,
}: {
  rows: Row[];
  showColumns: () => void;
}) {
  const [page, setPage] = useState(0);
  const start = page * 8;
  const visible = rows.slice(start, start + 8);
  return (
    <section className={s.source} aria-label="Source rows">
      <div className={s.split}>
        <h2>
          Source rows <small>{rows.length}</small>
        </h2>
        <div className={s.links}>
          <button onClick={showColumns}>
            <Table2 />
            Columns
          </button>
          <button disabled={!rows.length} onClick={() => download(rows)}>
            <Download />
            Export CSV
          </button>
        </div>
      </div>
      <div className={s.scroll}>
        <table>
          <thead>
            <tr>
              <th>Row</th>
              <th>Category</th>
              <th>Payment status</th>
              <th>Amount</th>
            </tr>
          </thead>
          <tbody>
            {visible.map(({ number, cells }) => (
              <tr key={number}>
                <td>{number}</td>
                <td>{cells[0]}</td>
                <td>
                  <i
                    style={{
                      backgroundColor:
                        cells[1] === "Paid"
                          ? "#6051e4"
                          : cells[1] === "Pending"
                            ? "#f5b545"
                            : "#ef7973",
                    }}
                  />
                  {cells[1]}
                </td>
                <td>{format(String(cells[2]), "sum")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length > 8 && (
        <div className={s.split}>
          <span aria-live="polite">
            {start + 1}–{start + visible.length} of {rows.length} rows
          </span>
          <div className={s.links}>
            <button
              aria-label="Previous rows"
              disabled={!page}
              onClick={() => setPage(page - 1)}
            >
              <ChevronLeft />
            </button>
            <button
              aria-label="Next rows"
              disabled={start + 8 >= rows.length}
              onClick={() => setPage(page + 1)}
            >
              <ChevronRight />
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
