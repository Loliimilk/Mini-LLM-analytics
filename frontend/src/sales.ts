import {
  calculate,
  getRows,
  type Plan,
  type Session,
  type SalesDecision,
} from "./api";

export type Selection = {
  operation: "sum" | "average" | "count_rows" | "min" | "max";
  group: "category" | "status" | "";
  status: string;
  category: string;
};

export const initial: Selection = {
  operation: "sum",
  group: "category",
  status: "Paid",
  category: "",
};

export const examples: { question: string; selection: Selection }[] = [
  { question: "What are paid sales by category?", selection: initial },
  {
    question: "What is the average paid deal amount by category?",
    selection: { ...initial, operation: "average" },
  },
  {
    question: "How many deals are there by payment status?",
    selection: {
      ...initial,
      status: "",
      operation: "count_rows",
      group: "status",
    },
  },
  {
    question: "What is the total amount of all deals?",
    selection: { ...initial, status: "", group: "" },
  },
];

export const colors: Record<string, string> = {
  Furniture: "#6051e4",
  Electronics: "#4296ea",
  "Home appliances": "#ab8bec",
  Sports: "#f5b545",
  Clothing: "#ef7973",
  Paid: "#6051e4",
  Pending: "#f5b545",
  Cancelled: "#ef7973",
};

export const groupNames = {
  category: "Category",
  status: "Payment status",
  "": "No grouping",
};
export const measures = {
  sum: "Total",
  average: "Average",
  count_rows: "Count",
  min: "Minimum",
  max: "Maximum",
};

export function titleFor({ operation, status, group }: Selection) {
  const title =
    operation === "sum"
      ? status === "Paid"
        ? "Paid sales"
        : "Total amount"
      : operation === "count_rows"
        ? "Deals"
        : measures[operation] + " amount";
  return title + (group ? " by " + groupNames[group].toLowerCase() : "");
}

export function format(
  value: string | number,
  operation: Selection["operation"],
  currency = "USD",
) {
  if (operation === "count_rows") return Number(value).toLocaleString("en-US");
  // Whole nonnegative sales amounts, rounded half up to cents for means.
  const [whole, fraction = ""] = String(value).split(".");
  let cents =
    BigInt(whole!) * 100n + BigInt(fraction.padEnd(2, "0").slice(0, 2));
  if ((fraction[2] ?? "0") >= "5") cents++;
  const amount =
    (cents / 100n).toLocaleString("en-US") +
    (operation === "average"
      ? "." + String(cents % 100n).padStart(2, "0")
      : "");
  return currency === "RUB" ? amount + " RUB" : "$" + amount;
}

export function asSelection(d: SalesDecision) {
  const op = d.operation;
  if (op === "clarify" || op === "unsupported" || op === "unknown_category")
    return op;
  const selection: Selection = {
    operation: op === "count" ? "count_rows" : op,
    category: d.filters.category ?? "",
    status: d.filters.status ?? "",
    group: d.group_by ?? "",
  };
  return selection;
}

export function additive(operation: Selection["operation"]) {
  return operation === "count_rows" || operation === "sum";
}

export function canUseDonut({ selection, result, groups, currency }: Report) {
  return (
    groups.length > 1 &&
    additive(selection.operation) &&
    result.value !== null &&
    Number(result.value) > 0 &&
    format(result.value, selection.operation, currency).length <= 8
  );
}

// Sales values are nonnegative decimals. Only chart geometry needs floating point.
type SalesValue = string | number | null | undefined;
export function compareSales(a: SalesValue, b: SalesValue) {
  if (a == null || b == null) return Number(a != null) - Number(b != null);
  const [wholeA, partA = ""] = String(a).split(".");
  const [wholeB, partB = ""] = String(b).split(".");
  const diff = BigInt(wholeA!) - BigInt(wholeB!);
  if (diff) return diff < 0n ? -1 : 1;
  const length = Math.max(partA.length, partB.length);
  const left = partA.padEnd(length, "0");
  const right = partB.padEnd(length, "0");
  return left === right ? 0 : left < right ? -1 : 1;
}

export function salesCurrency({ profile }: Session) {
  return profile.columns.some((c) => c.name === "amount_rub") ? "RUB" : "USD";
}

export function salesPlan({ profile }: Session, selection: Selection): Plan {
  function id(name: string) {
    const column = profile.columns.find((c) => c.name === name);
    if (!column) throw new Error("Missing sample column");
    return column.id;
  }
  const filters: Plan["filters"] = [];
  for (const field of ["status", "category"] as const) {
    if (selection[field])
      filters.push({
        column: id(field),
        operator: "eq",
        value: selection[field],
      });
  }
  return {
    revision: profile.revision,
    operation: selection.operation,
    filters,
    ...(selection.operation !== "count_rows" && {
      column: id(
        profile.columns.some((c) => c.name === "amount_rub")
          ? "amount_rub"
          : "amount_usd",
      ),
    }),
    ...(selection.group && { group_by: { column: id(selection.group) } }),
  };
}

// The fixed sample fits one API page. Keep totals and averages authoritative in Python.
export async function loadReport(
  session: Session,
  selection: Selection,
  uploaded = false,
) {
  const plan = salesPlan(session, selection);
  const [result, page, averages] = await Promise.all([
    calculate(session, plan),
    getRows(session, plan, uploaded ? 8 : 100),
    plan.group_by && plan.operation === "sum"
      ? calculate(session, { ...plan, operation: "average" })
      : null,
  ]);
  if (
    (uploaded ? Math.min(result.matched_rows, 8) : result.matched_rows) !==
      page.rows.length ||
    !["success", "no_matching_rows"].includes(result.status)
  ) {
    throw new Error("Incomplete sample result");
  }
  const groups = result.groups
    .map((group) => {
      if (typeof group.key !== "string" || group.value === null)
        throw new Error("Invalid sample group");
      return {
        ...group,
        key: group.key,
        value: group.value,
        average: averages?.groups.find((other) => other.key === group.key)
          ?.value,
      };
    })
    .sort((a, b) => compareSales(b.value, a.value));
  return {
    selection,
    plan,
    currency: salesCurrency(session),
    result,
    groups,
    rows: page.rows,
    profile: session.profile,
  };
}

export type Report = Awaited<ReturnType<typeof loadReport>>;
