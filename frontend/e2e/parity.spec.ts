import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { format, salesPlan, type Selection } from "../src/sales";
import type { Calculation, Session } from "../src/api";

// Both committed fixtures use three unquoted fields and small whole-dollar amounts.
// Read them independently of the Python loader, planner and aggregation code.
type Deal = {
  category: string;
  status: string;
  amount: number;
  number: number;
};
function expected(rows: Deal[], op: Selection["operation"]) {
  const values = rows.map((row) => row.amount);
  const sum = values.reduce((a, b) => a + b, 0);
  switch (op) {
    case "count_rows":
      return String(rows.length);
    case "min":
      return "$" + Math.min(...values).toLocaleString("en-US");
    case "max":
      return "$" + Math.max(...values).toLocaleString("en-US");
    case "sum":
      return "$" + sum.toLocaleString("en-US");
    case "average": {
      const cents = Math.floor((sum * 200 + rows.length) / (2 * rows.length));
      return (
        "$" +
        Math.floor(cents / 100).toLocaleString("en-US") +
        "." +
        String(cents % 100).padStart(2, "0")
      );
    }
  }
}

for (const [name, path] of [
  ["sample", "../src/mini_llm_analytics/sales.csv"],
  ["extension", "../evals/datasets/extension_sales.csv"],
] as const) {
  test(
    "React plans agree with independent CSV calculations on the " + name,
    async ({ request }) => {
      test.setTimeout(120000);
      const file = readFileSync(path);
      const records: Deal[] = file
        .toString("utf8")
        .trim()
        .split(/\r?\n/)
        .slice(1)
        .map((line, i) => {
          const [category, status, value] = line.split(",");
          return {
            category: category!,
            status: status!,
            amount: Number(value),
            number: i + 1,
          };
        });
      const opened =
        name === "sample"
          ? await request.post("/api/v1/samples/sales")
          : await request.post("/api/v1/tables?format=csv&profile=sales", {
              data: file,
              headers: { "Content-Type": "application/octet-stream" },
            });
      expect(opened.status()).toBe(201);
      const session: Session = await opened.json();
      const headers = { Authorization: "Bearer " + session.token };
      let checked = 0;
      try {
        for (const category of [
          "",
          "Clothing",
          "Electronics",
          "Furniture",
          "Home appliances",
          "Sports",
        ]) {
          for (const status of ["", "Paid", "Pending", "Cancelled"]) {
            const rows = records.filter(
              (row) =>
                (!category || row.category === category) &&
                (!status || row.status === status),
            );
            for (const operation of [
              "count_rows",
              "sum",
              "average",
              "min",
              "max",
            ] as const) {
              for (const group of ["", "category", "status"] as const) {
                const data = salesPlan(session, {
                  category,
                  status,
                  operation,
                  group,
                });
                const response = await request.post("/api/v1/query", {
                  data,
                  headers,
                });
                const answer: Calculation = await response.json();
                await response.dispose();
                const context = JSON.stringify({
                  name,
                  category,
                  status,
                  operation,
                  group,
                });
                expect(answer.status, context).toBe(
                  rows.length ? "success" : "no_matching_rows",
                );
                expect(answer.matched_rows, context).toBe(rows.length);
                expect(
                  answer.value === null
                    ? null
                    : format(answer.value, operation),
                  context,
                ).toBe(rows.length ? expected(rows, operation) : null);
                const keys = group
                  ? [...new Set(rows.map((row) => row[group]))]
                  : [];
                expect(
                  answer.groups.map((g) => g.key),
                  context,
                ).toEqual(keys);
                if (group)
                  for (const g of answer.groups) {
                    const members = rows.filter((row) => row[group] === g.key);
                    expect(g.matched_rows, context).toBe(members.length);
                    expect(format(g.value!, operation), context).toBe(
                      expected(members, operation),
                    );
                  }
                if (!group && operation === "count_rows") {
                  const page = await request.post("/api/v1/rows?limit=100", {
                    data,
                    headers,
                  });
                  const numbers = (await page.json()).rows.map(
                    (row: { number: number }) => row.number,
                  );
                  expect(numbers, context).toEqual(
                    rows.map((row) => row.number),
                  );
                  await page.dispose();
                }
                checked++;
              }
            }
          }
        }
        expect(checked).toBe(360);
      } finally {
        await request.delete("/api/v1/table", { headers });
      }
    },
  );
}
