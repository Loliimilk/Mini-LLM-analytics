import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { PlanReview } from "./PlanReview";
import type { Column, Plan } from "./api";

function column(
  id: string,
  name: string,
  kind: string,
  confirmed = false,
): Column {
  return {
    id,
    name,
    kind,
    confirmed,
    inferred: kind,
    reading: kind,
    missing: 0,
    distinct: 2,
  };
}

function review(plan: Plan) {
  const profile = {
    revision: plan.revision,
    total_rows: 2,
    readings: [],
    columns: [
      column("c1", "fees", "number", true),
      column("c2", "branch", "category"),
      column("c3", "year", "year"),
      column("c4", "unused", "text"),
    ],
  };
  return renderToStaticMarkup(
    <PlanReview
      session={{ profile, token: "hidden-token" }}
      original={plan}
      sharedColumns={[
        { id: "c1", label: "amount", type: "number", confirmed: true },
        { id: "c2", label: "branch", type: "category", confirmed: false },
        { id: "c3", label: "year", type: "year", confirmed: false },
      ]}
      apply={() => {}}
      close={() => {}}
    />,
  );
}

it("summarizes each active field once and explains when filters apply", () => {
  const html = review({
    revision: "r",
    operation: "sum",
    column: "c1",
    group_by: { column: "c2" },
    filters: [
      { column: "c3", operator: "gte", value: 2020 },
      { column: "c3", operator: "lt", value: 2023 },
    ],
  });
  expect(html).toContain("Model proposal");
  expect(html).toContain("Sum of fees by branch");
  expect(html).toContain("Match all filters before grouping.");
  expect(html).toContain("Column types (2 inferred, 1 confirmed)");
  expect(html).toContain("Shared as <bdi>amount</bdi>");
  expect(html).toContain("number, confirmed");
  expect(html).toContain("year, inferred");
  expect(html).not.toContain("unused");
  expect(html).not.toContain("hidden-token");
});

it("omits field details for an unrestricted row count", () => {
  const html = review({ revision: "r", operation: "count_rows", filters: [] });
  expect(html).toContain("All rows");
  expect(html).not.toContain("Column types");
  expect(html).not.toContain("Shared as");
});
