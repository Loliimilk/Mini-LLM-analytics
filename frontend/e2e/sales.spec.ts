import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";

const button = (page: Page, name: string) =>
  page.getByRole("button", { name, exact: true });
async function upload(page: Page, content: string) {
  await button(page, "Upload file").click();
  await page.getByLabel("Use sales profile").check();
  await page.locator("input[type=file]").setInputFiles({
    name: "deals.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(content),
  });
}
async function example(page: Page, text: string) {
  await button(page, "Examples").click();
  await button(page, text).click();
}
test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("$69,519", { exact: true })).toBeVisible();
});
test.afterEach(async ({ page }) => {
  await page.goto("about:blank");
});

test("sales examples clarify, decline, and run offline on the selected file", async ({
  page,
}) => {
  const planned: string[] = [];
  page.on("request", (r) => {
    if (r.url().endsWith("/plan")) planned.push(r.url());
  });
  await example(page, "How much did we sell?");
  await button(page, "Paid only").click();
  await expect(
    page.getByRole("heading", { name: "Paid sales", exact: true }),
  ).toBeVisible();
  await example(page, "What was our net profit after taxes?");
  await expect(page.getByRole("dialog")).toContainText("cost and tax");
  await page.keyboard.press("Escape");
  await example(page, "How many toy deals were paid?");
  await expect(page.getByRole("dialog")).toContainText("Unknown category");
  await page.keyboard.press("Escape");
  await upload(
    page,
    "category,status,amount_usd,private\nSports,Paid,120,secret\nFurniture,Pending,25,other",
  );
  await expect(
    page.getByRole("table", { name: "File preview" }),
  ).not.toContainText("secret");
  await button(page, "Use this file").click();
  await expect(page.getByText("$145", { exact: true })).toBeVisible();
  await expect(button(page, "Export CSV")).toHaveCount(0);
  await example(page, "What is the total amount of paid deals?");
  await expect(
    page.getByRole("heading", { name: "Paid sales", exact: true }),
  ).toBeVisible();
  await expect(page.getByText("1 of 2 deals")).toBeVisible();
  await expect(page.locator("strong", { hasText: "$120" })).toHaveCount(1);
  await upload(page, "category,status,amount_usd\nSports,Paid,-10");
  await expect(page.getByRole("alert")).toContainText("non-negative");
  await page.keyboard.press("Escape");
  await expect(page.getByText("1 of 2 deals")).toBeVisible();
  await button(page, "deals.csv").click();
  await button(page, "Return to sales sample").click();
  await expect(page.getByText("86 of 100 deals")).toBeVisible();
  expect(planned).toEqual([]);
});

test("sales extrema have no shares and the original sample download ignores filters", async ({
  page,
}) => {
  for (const name of ["Minimum", "Maximum"]) {
    await button(page, "Measure").click();
    await button(page, name + " amount").click();
    await expect(
      page.getByRole("heading", { name: name + " amount by category" }),
    ).toBeVisible();
    await expect(page.getByRole("columnheader", { name: "Share" })).toHaveCount(
      0,
    );
    await expect(page.locator("circle[stroke-dasharray]")).toHaveCount(0);
  }
  await button(page, "sales.csv").click();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download sample CSV" }).click();
  const file = await download;
  expect(file.suggestedFilename()).toBe("sales.csv");
  expect(readFileSync(await file.path())).toEqual(
    readFileSync("../src/mini_llm_analytics/sales.csv"),
  );
});

test("large sales uploads retain exact totals, original currency and rows beyond 100", async ({
  page,
}) => {
  const rows = Array.from(
    { length: 101 },
    () => "999999999999999,оплачено,спорт",
  );
  await upload(page, ["сумма_сделки_руб,статус,категория", ...rows].join("\n"));
  await button(page, "Use this file").click();
  await expect(
    page.getByText("100,999,999,999,999,899 RUB", { exact: true }),
  ).toBeVisible();
  for (let i = 0; i < 12; i++) await button(page, "Next rows").click();
  await expect(page.getByText("97–101 of 101 rows")).toBeVisible();
  await expect(
    page.getByRole("cell", { name: "101", exact: true }),
  ).toBeVisible();
  await page.setViewportSize({ width: 320, height: 568 });
  await button(page, "Group by").click();
  await button(page, "Payment status").click();
  await expect(
    page.getByRole("heading", { name: "Total amount by payment status" }),
  ).toBeVisible();
  await page.locator("summary").filter({ hasText: "How it" }).click();
  expect(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth <=
        document.documentElement.clientWidth,
    ),
  ).toBe(true);
});

test("sales AI asks for consent and shows the interpretation before running it", async ({
  page,
}) => {
  let calls = 0;
  await page.route("**/api/v1/planner", (route) =>
    route.fulfill({
      json: {
        enabled: true,
        local: true,
        host: "localhost",
        model: "offline-test",
      },
    }),
  );
  await page.route("**/api/v1/sales/plan", (route) => {
    calls++;
    expect(Object.keys(route.request().postDataJSON()).sort()).toEqual([
      "approved",
      "host",
      "model",
      "question",
      "revision",
    ]);
    return route.fulfill({
      json: {
        decision: {
          operation: calls === 1 ? "count" : "clarify",
          filters: { status: "Paid", category: "Electronics" },
          group_by: null,
        },
        latency_ms: 2,
        attempts: 1,
      },
    });
  });
  await page.getByRole("searchbox").fill("Count all paid electronics deals.");
  await button(page, "Ask").click();
  await expect(page.getByRole("dialog")).toContainText("fixed sales schema");
  expect(calls).toBe(0);
  await button(page, "Send to model").click();
  await expect(page.getByRole("dialog")).toContainText(
    "Category is Electronics",
  );
  await button(page, "Run calculation").click();
  await expect(page.getByText("27 of 100 deals")).toBeVisible();
  expect(calls).toBe(1);
  const question = "What was our average electronics deal?";
  await page.getByRole("searchbox").fill(question);
  await button(page, "Ask").click();
  await button(page, "Send to model").click();
  await expect(page.getByRole("dialog")).toContainText(
    "repeat the full question",
  );
  await expect(button(page, "Paid only")).toHaveCount(0);
  await button(page, "Edit question").click();
  await expect(page.getByRole("searchbox")).toHaveValue(question);
  await expect(page.getByText("27 of 100 deals")).toBeVisible();
  expect(calls).toBe(2);
});

test("legacy Excel warns about stale values and keeps RUB after filtering", async ({
  page,
}) => {
  await button(page, "Upload file").click();
  await page.getByLabel("Use sales profile").check();
  await page
    .locator("input[type=file]")
    .setInputFiles("../tests/fixtures/sales.xls");
  await expect(page.getByText(/stale formula results/)).toBeVisible();
  await button(page, "Use this file").click();
  await expect(page.getByText("145 RUB", { exact: true })).toBeVisible();
  await example(page, "What is the total amount of paid deals?");
  await expect(page.getByText("1 of 2 deals")).toBeVisible();
  await expect(page.locator("strong", { hasText: "120 RUB" })).toHaveCount(1);
});

test("a valid but empty sales selection keeps its filters visible and can be cleared", async ({
  page,
}) => {
  await upload(page, "category,status,amount_usd\nSports,Pending,25");
  await button(page, "Use this file").click();
  await example(page, "How many electronics deals were paid?");
  await expect(page.getByText("0 of 1 deal", { exact: false })).toBeVisible();
  await expect(button(page, "Category is Electronics")).toBeVisible();
  await expect(button(page, "Payment status is Paid")).toBeVisible();
  await button(page, "Filters 2").click();
  await button(page, "Clear all").click();
  await expect(
    page.getByRole("region", { name: "Source rows" }).getByText("Sports"),
  ).toBeVisible();
});
