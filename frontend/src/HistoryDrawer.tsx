import { useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  ArrowRight,
  Check,
  History,
  Search,
  Trash2,
  Undo2,
} from "lucide-react";
import { Dialog } from "./Dialog";
import { matches, type Entry, type HistoryState } from "./history";
import h from "./history.module.css";

interface Props<T> {
  file: string;
  history: HistoryState<T>;
  current?: string;
  restore: (selection: T) => void;
}

export function HistoryButton<T>(props: Props<T>) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        type="button"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen(true)}
      >
        <History />
        History
      </button>
      {open &&
        createPortal(
          <HistoryDrawer {...props} close={() => setOpen(false)} />,
          document.body,
        )}
    </>
  );
}

const clock = new Intl.DateTimeFormat("en-GB", {
  hour: "2-digit",
  minute: "2-digit",
});

function HistoryDrawer<T>({
  file,
  history,
  current,
  restore,
  close,
}: Props<T> & { close: () => void }) {
  const { entries, replace } = history;
  const [search, setSearch] = useState("");
  const [removed, setRemoved] = useState<Entry<T>[]>();
  const action = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const visible = entries.filter((item) => matches(item, search));
  const count = entries.length;
  function remove(entry?: Entry<T>) {
    setRemoved(entries);
    replace(entry ? entries.filter((item) => item !== entry) : []);
    if (!entry) setSearch("");
    action.current?.focus({ preventScroll: true });
  }
  return (
    <Dialog title="History" drawer close={close}>
      <div className={h.top}>
        <div title={file} dir="auto">
          {file}
        </div>
        {(count >= 6 || search) && (
          <label>
            <Search />
            <input
              type="search"
              aria-label="Search history"
              placeholder="Search history"
              value={search}
              autoComplete="off"
              onChange={(event) => {
                setSearch(event.target.value);
                list.current?.scrollTo(0, 0);
              }}
            />
          </label>
        )}
      </div>
      <div className={h.list} ref={list}>
        {visible.map((item) => {
          const active = current === item.key;
          return (
            <div key={item.key} className={h.row}>
              <button
                className={h.reopen}
                aria-current={active || undefined}
                title={active ? "Current result" : "Restore calculation"}
                onClick={() => {
                  close();
                  if (!active) restore(item.selection);
                }}
              >
                <span className={h.meta}>
                  <time dateTime={item.time.toISOString()}>
                    {clock.format(item.time)}
                  </time>
                  {active && (
                    <span>
                      <Check />
                      Current
                    </span>
                  )}
                </span>
                <strong dir="auto">{item.title}</strong>
                <span dir="auto">{item.filters}</span>
                <span className={h.total}>
                  <b dir="auto">{item.value}</b>
                  <span>{item.context}</span>
                  {!active && <ArrowRight />}
                </span>
              </button>
              <button
                className={h.remove}
                aria-label="Remove from history"
                aria-description={item.title + ", " + item.filters}
                title="Remove from history"
                onClick={() => remove(item)}
              >
                <Trash2 />
              </button>
            </div>
          );
        })}
        {!visible.length && (
          <div className={h.empty} role="status">
            {search ? <Search /> : <History />}
            <h3>
              {search ? "No matching calculations" : "No calculations yet"}
            </h3>
            <p>
              {search
                ? "Try another search."
                : "Run a calculation to see it here."}
            </p>
          </div>
        )}
      </div>
      <footer className={h.footer}>
        <span role="status">
          {removed
            ? count
              ? "Calculation removed"
              : "History cleared"
            : count + (count === 1 ? " calculation" : " calculations")}
        </span>
        {(removed || count > 0) && (
          <button
            ref={action}
            onClick={() => {
              if (removed) {
                replace(removed);
                setRemoved(undefined);
              } else remove();
            }}
          >
            {removed ? (
              <>
                <Undo2 />
                Undo
              </>
            ) : (
              "Clear history"
            )}
          </button>
        )}
      </footer>
    </Dialog>
  );
}
