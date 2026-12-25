import { calculate, getRows, type Plan, type Session } from "./api";

export type Selection = {
  operation: "sum" | "average" | "count_rows";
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
};

export function titleFor({ operation, status, group }: Selection) {
  const title =
    operation === "sum"
      ? status === "Paid"
        ? "Paid sales"
        : "Total amount"
      : operation === "average"
        ? "Average amount"
        : "Deals";
  return title + (group ? " by " + groupNames[group].toLowerCase() : "");
}

export function format(value: string | number, operation: Plan["operation"]) {
  const decimals = operation === "average" ? 2 : 0;
  return (
    (operation === "count_rows" ? "" : "$") +
    Number(value).toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    })
  );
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
    ...(selection.operation !== "count_rows" && { column: id("amount_usd") }),
    ...(selection.group && { group_by: { column: id(selection.group) } }),
  };
}

// The fixed sample fits one API page. Keep totals and averages authoritative in Python.
export async function loadReport(session: Session, selection: Selection) {
  const plan = salesPlan(session, selection);
  const [result, page, averages] = await Promise.all([
    calculate(session, plan),
    getRows(session, plan),
    plan.group_by && plan.operation === "sum"
      ? calculate(session, { ...plan, operation: "average" })
      : null,
  ]);
  if (
    result.matched_rows !== page.rows.length ||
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
    .sort((a, b) => Number(b.value) - Number(a.value));
  return {
    selection,
    result,
    groups,
    rows: page.rows,
    profile: session.profile,
  };
}

export type Report = Awaited<ReturnType<typeof loadReport>>;
