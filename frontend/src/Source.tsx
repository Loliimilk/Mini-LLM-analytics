import { useState } from "react";
import { ChevronLeft, ChevronRight, Download, Table2 } from "lucide-react";
import { getRows, messageFor, type Row, type Session } from "./api";
import { format, type Report } from "./sales";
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
  report,
  upload,
  showColumns,
}: {
  report: Report;
  upload?: Session;
  showColumns: () => void;
}) {
  const { rows, plan, currency } = report;
  const total = report.result.matched_rows;
  const [page, setPage] = useState(0);
  const [slice, setSlice] = useState(rows);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const start = page * 8;
  const visible = upload ? slice : rows.slice(start, start + 8);
  async function change(index: number) {
    if (!upload) return setPage(index);
    setBusy(true);
    setError("");
    try {
      const data = await getRows(upload, plan, 8, index * 8);
      setSlice(data.rows);
      setPage(index);
    } catch (err) {
      setError(messageFor(err));
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className={s.source} aria-label="Source rows">
      <div className={s.split}>
        <h2>
          Source rows <small>{total}</small>
        </h2>
        <div className={s.links}>
          <button onClick={showColumns}>
            <Table2 />
            Columns
          </button>
          {!upload && (
            <button disabled={!rows.length} onClick={() => download(rows)}>
              <Download />
              Export CSV
            </button>
          )}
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
                <td>{format(String(cells[2]), "sum", currency)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {error && <p role="alert">{error}</p>}
      {total > 8 && (
        <div className={s.split}>
          <span aria-live="polite">
            {start + 1}–{start + visible.length} of {total} rows
          </span>
          <div className={s.links}>
            <button
              aria-label="Previous rows"
              disabled={busy || !page}
              onClick={() => change(page - 1)}
            >
              <ChevronLeft />
            </button>
            <button
              aria-label="Next rows"
              disabled={busy || start + 8 >= total}
              onClick={() => change(page + 1)}
            >
              <ChevronRight />
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
