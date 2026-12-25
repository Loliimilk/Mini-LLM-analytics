import { useState } from "react";
import { ArrowDown, ArrowUp, ChevronRight } from "lucide-react";
import {
  additive as supportsShares,
  canUseDonut,
  compareSales,
  colors,
  format,
  groupNames,
  measures,
  type Report,
} from "./sales";
import s from "./workspace.module.css";

type Category = Report["groups"][number];
type Sort = "key" | "value" | "matched_rows" | "average";

export function Donut<T extends { value: string | number | null }>({
  groups,
  total,
  active,
  onHover,
  onSelect,
  color,
}: {
  groups: T[];
  total: number;
  active?: T;
  onHover: (group?: T) => void;
  onSelect: (group: T) => void;
  color: (group: T, index: number) => string;
}) {
  return (
    <svg
      viewBox="0 0 256 256"
      aria-hidden="true"
      onMouseLeave={() => onHover()}
    >
      {groups.map((g, index) => {
        const start = groups
          .slice(0, index)
          .reduce((sum, item) => sum + Number(item.value), 0);
        const length = (100 * Number(g.value)) / total;
        const gap = Math.min(0.42, length / 4);
        return (
          <circle
            key={index}
            cx="128"
            cy="128"
            r="109"
            fill="none"
            strokeWidth="29"
            transform="rotate(-90 128 128)"
            pathLength="100"
            stroke={color(g, index)}
            strokeDasharray={`${length - gap} ${100 - length + gap}`}
            strokeDashoffset={(-100 * start) / total - gap / 2}
            opacity={active && active !== g ? 0.32 : 1}
            onMouseMove={() => {
              if (active !== g) onHover(g);
            }}
            onClick={() => onSelect(g)}
          />
        );
      })}
    </svg>
  );
}

function Ring({
  groups,
  active,
  onHover,
  onSelect,
  report,
}: {
  groups: Category[];
  active?: Category;
  onHover: (group?: Category) => void;
  onSelect: (group: Category) => void;
  report: Report;
}) {
  const { selection, result } = report;
  const total = Number(result.value);
  const label =
    selection.operation === "sum" && selection.status === "Paid"
      ? "Total paid"
      : measures[selection.operation];
  const count = active?.matched_rows ?? result.matched_rows;

  return (
    <div className={s.ring}>
      <Donut
        groups={groups}
        total={total}
        active={active}
        onHover={onHover}
        onSelect={onSelect}
        color={(g) => colors[g.key]!}
      />
      <div>
        <span>{active?.key ?? label}</span>
        <strong>
          {format(
            active?.value ?? result.value!,
            selection.operation,
            report.currency,
          )}
        </strong>
        <span>
          {count} {count === 1 ? "deal" : "deals"}
        </span>
      </div>
    </div>
  );
}

export function Chart({
  report,
  tableOnly,
  onSelect,
}: {
  report: Report;
  tableOnly: boolean;
  onSelect: (group: Category) => void;
}) {
  const { result, selection, groups } = report;
  const [active, setActive] = useState<Category>();
  const [sort, setSort] = useState<{ by: Sort; desc: boolean }>({
    by: "value",
    desc: true,
  });
  const ordered = [...groups].sort((a, b) => {
    const diff =
      sort.by === "key"
        ? a.key.localeCompare(b.key, "en")
        : compareSales(a[sort.by], b[sort.by]);
    return sort.desc ? -diff : diff;
  });

  function heading(by: Sort, name: string, style?: string) {
    const current = by === sort.by;
    return (
      <th
        className={style}
        aria-sort={
          current ? (sort.desc ? "descending" : "ascending") : undefined
        }
      >
        <button
          onClick={() =>
            setSort({ by, desc: current ? !sort.desc : by !== "key" })
          }
        >
          {name}
          {current && (sort.desc ? <ArrowDown /> : <ArrowUp />)}
        </button>
      </th>
    );
  }

  if (result.value === null)
    return <p role="status">No deals match the selected filters.</p>;
  const additive =
    supportsShares(selection.operation) && Number(result.value) > 0;
  const ring = !tableOnly && canUseDonut(report);
  const max = Math.max(...groups.map((g) => Number(g.value)));
  return (
    <div className={s.visual}>
      {ring ? (
        <Ring
          groups={groups}
          report={report}
          active={active}
          onHover={setActive}
          onSelect={onSelect}
        />
      ) : (
        <div className={s.metric}>
          <span>{measures[selection.operation]}</span>
          <strong>
            {format(result.value, selection.operation, report.currency)}
          </strong>
        </div>
      )}
      {groups.length > 0 && (
        <table className={s.summary} aria-label="Group results">
          <thead>
            <tr>
              {heading("key", groupNames[selection.group])}
              {selection.operation !== "count_rows" &&
                heading("matched_rows", "Deals")}
              {heading("value", measures[selection.operation])}
              {selection.operation === "sum" &&
                heading("average", "Avg. deal", s.average)}
              {additive && <th className={s.share}>Share</th>}
              <th className={s.go} aria-label="Details" />
            </tr>
          </thead>
          <tbody>
            {ordered.map((g) => (
              <tr
                key={g.key}
                data-active={active?.key === g.key}
                onMouseMove={() => {
                  if (active !== g) setActive(g);
                }}
                onMouseLeave={() => setActive(undefined)}
                onClick={() => onSelect(g)}
              >
                <td>
                  <button
                    onFocus={() => setActive(g)}
                    onBlur={() => setActive(undefined)}
                  >
                    {ring && <i style={{ backgroundColor: colors[g.key] }} />}
                    {g.key}
                  </button>
                </td>
                {selection.operation !== "count_rows" && (
                  <td>{g.matched_rows}</td>
                )}
                <td>
                  <strong>
                    {format(g.value, selection.operation, report.currency)}
                  </strong>
                  {!ring && !tableOnly && max > 0 && (
                    <div
                      className={s.bar}
                      style={{ width: (100 * Number(g.value)) / max + "%" }}
                    />
                  )}
                </td>
                {selection.operation === "sum" && (
                  <td className={s.average}>
                    {g.average == null
                      ? "—"
                      : format(g.average, "average", report.currency)}
                  </td>
                )}
                {additive && (
                  <td className={s.share}>
                    {((Number(g.value) / Number(result.value)) * 100).toFixed(
                      1,
                    )}
                    %
                  </td>
                )}
                <td className={s.go}>
                  <ChevronRight />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
