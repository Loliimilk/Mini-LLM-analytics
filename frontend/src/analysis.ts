import type {
  Calculation,
  Cell,
  Column,
  Condition,
  Operation,
  Operator,
  Plan,
  Profile,
} from "./api";

export const measures: Record<Operation, string> = {
  count_rows: "Count rows",
  count_distinct: "Count distinct",
  sum: "Sum",
  average: "Average",
  min: "Minimum",
  max: "Maximum",
};
export const comparisons: Record<Operator, string> = {
  eq: "is",
  gt: ">",
  gte: "≥",
  lt: "<",
  lte: "≤",
  is_missing: "is missing",
  is_present: "is present",
};
export const maxFilters = 8;
export function basePlan(profile: Profile): Plan {
  return { revision: profile.revision, operation: "count_rows", filters: [] };
}
export function eligible(columns: Column[], operation: Operation) {
  if (operation === "count_rows") return [];
  return columns.filter(
    (c) => operation === "count_distinct" || c.kind === "number",
  );
}
export function operators(column: Column): Operator[] {
  return ["number", "year", "date"].includes(column.kind)
    ? ["eq", "gt", "gte", "lt", "lte", "is_missing", "is_present"]
    : ["eq", "is_missing", "is_present"];
}
export function columnName(profile: Profile, id: string) {
  return profile.columns.find((c) => c.id === id)!.name;
}

export function isTextColumn(column: Column) {
  return ["text", "category", "identifier"].includes(column.kind);
}

export function hasMarkedSpaces(value: Cell) {
  return typeof value === "string" && /(^ | $| {2,})/.test(value);
}

// Keep display escapes out of plans. Escape the space marker itself before inserting it.
export function textLiteral(value: string) {
  return JSON.stringify(value)
    .replace(
      /[^\S ]|␠/gu,
      (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"),
    )
    .replace(/ {2,}|(?<=^") | (?="$)/g, (spaces) => "␠".repeat(spaces.length));
}

export function cellLabel(value: Cell) {
  if (value === null) return "Missing value";
  if (typeof value !== "string") return String(value);
  // Keep ordinary group names compact. Quote placeholders and escaped values.
  const literal = textLiteral(value);
  return /^(missing( value)?|\(missing\)|present)$/i.test(value) ||
    literal !== '"' + value + '"'
    ? literal
    : value;
}

export function filterLabel(profile: Profile, filter: Condition) {
  const column = profile.columns.find((c) => c.id === filter.column)!;
  const label = column.name + " " + comparisons[filter.operator];
  if (filter.value == null) return label;
  // Dates and exact decimals also travel as strings.
  const value =
    typeof filter.value === "string" && isTextColumn(column)
      ? textLiteral(filter.value)
      : filter.value;
  return label + " " + value;
}

export function groupName(profile: Profile, by: NonNullable<Plan["group_by"]>) {
  const name = columnName(profile, by.column);
  return by.interval === "year" ? "year of " + name : name;
}
export function fixedGroupColumn(plan: Plan) {
  const by = plan.group_by;
  if (!by || (by.interval ?? "value") !== "value") return;
  if (plan.filters.some((f) => f.column === by.column && f.operator === "eq"))
    return by.column;
}
export function titleFor(profile: Profile, plan: Plan) {
  const measure =
    plan.operation === "count_rows"
      ? "Row count"
      : (plan.operation === "count_distinct"
          ? "Distinct values in "
          : measures[plan.operation] + " of ") +
        columnName(profile, plan.column!);
  return (
    measure + (plan.group_by ? " by " + groupName(profile, plan.group_by) : "")
  );
}
export function isDecimal(value: string) {
  return /^-?\d+(\.\d+)?$/.test(value);
}

export function conditionFor(
  c: Column,
  op: Operator,
  input: string,
): Condition {
  const base = { column: c.id, operator: op };
  if (op === "is_missing" || op === "is_present") return base;
  if (!input.trim()) throw new Error("Enter a value for " + c.name + ".");
  if (input.length > 512)
    throw new Error("Use at most 512 characters per value.");
  if (c.kind === "boolean") {
    if (!["true", "false"].includes(input))
      throw new Error("Choose true or false.");
    return { ...base, value: input === "true" };
  }
  if (c.kind === "year") {
    if (!/^[1-9]\d{3}$/.test(input))
      throw new Error("Enter a four-digit year.");
    return { ...base, value: Number(input) };
  }
  if (c.kind === "number" && !isDecimal(input))
    throw new Error("Use a decimal point and no thousands separators.");
  // Preserve exact decimal strings, ISO dates and identifiers such as 001.
  return { ...base, value: input };
}
export function groupFilters(
  by: NonNullable<Plan["group_by"]>,
  key: Cell,
  kind?: string,
): Condition[] {
  const { column } = by;
  if (key === null) return [{ column, operator: "is_missing" }];
  if (by.interval === "year") {
    const year = String(key).padStart(4, "0");
    return [
      { column, operator: "gte", value: year + "-01-01" },
      { column, operator: "lte", value: year + "-12-31" },
    ];
  }
  // Python can serialize small decimals in scientific notation, while
  // numeric filters accept fixed-point strings only.
  if (kind === "number" && typeof key === "string") {
    const match = /^(-?)(\d)(?:\.(\d+))?[eE]-(\d+)$/.exec(key);
    if (match) {
      const zeros = Math.min(512, Number(match[4]) - 1);
      return [
        {
          column,
          operator: "eq",
          value:
            match[1] + "0." + "0".repeat(zeros) + match[2] + (match[3] ?? ""),
        },
      ];
    }
  }
  return [{ column, operator: "eq", value: key }];
}

export function displayValue(value: Calculation["value"], unit: string | null) {
  if (value === null) return "—";
  if (typeof value === "number") return value.toLocaleString("en-US");
  // Decimal amounts arrive as strings. Group only their integer part without a float round-trip.
  const text =
    value.length < 80 && !/[eE]/.test(value)
      ? value.replace(/^-?\d+/, (part) =>
          part.replace(/\B(?=(\d{3})+(?!\d))/g, ","),
        )
      : value;
  return unit ? text + " " + unit : text;
}
export function modes(plan: Plan, result: Calculation) {
  const { groups } = result;
  const values = groups.map((g) => Number(g.value));
  const nonnegative = groups.every(
    (g, i) =>
      Number.isFinite(values[i]) &&
      values[i]! >= 0 &&
      (values[i] !== 0 ||
        g.value === null ||
        /^-?0+(\.0+)?([Ee][+-]?\d+)?$/.test(String(g.value))),
  );
  const canShowBars = nonnegative && values.some((v) => v > 0);
  const additive = plan.operation === "sum" || plan.operation === "count_rows";
  const donut =
    canShowBars &&
    additive &&
    groups.length >= 2 &&
    groups.length <= 6 &&
    groups.every(
      (g) =>
        g.value !== null && displayValue(g.value, result.unit).length <= 12,
    ) &&
    Number(result.value) > 0 &&
    Number.isFinite(Number(result.value)) &&
    displayValue(result.value, result.unit).length <= 12;
  return { donut, bars: canShowBars };
}
