import { expect, test, type Page } from "@playwright/test";

const text =
  "vehicle_id,sale_year,accident_date,repair_cost\n001,2022,2024-01-15,500\n001,2022,2024-05-10,300\n002,2024,2024-06-08,400\n003,2024,2025-03-20,";
const button = (page: Page, name: string) =>
  page.getByRole("button", { name, exact: true });
async function upload(page: Page, content: string, name = "vehicles.csv") {
  await button(page, "Upload file").click();
  await page.locator("input[type=file]").setInputFiles({
    name,
    mimeType: "text/csv",
    buffer: Buffer.from(content),
  });
}
async function activate(page: Page, content: string, name?: string) {
  await upload(page, content, name);
  await button(page, "Use this file").click();
  await expect(
    page.getByRole("heading", { name: "Table overview" }),
  ).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Source rows" }).getByRole("cell").first(),
  ).toBeVisible();
}
test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("$69,519", { exact: true })).toBeVisible();
});
test.afterEach(async ({ page }) => {
  await page.goto("about:blank");
});

test("cancel, reject and replace files without leaking sample state or sessions", async ({
  page,
}) => {
  await activate(page, text);
  await expect(page.getByText("Sample", { exact: true })).toHaveCount(0);
  await expect(page.getByText("001", { exact: true })).toHaveCount(2);
  await expect(page.getByText("1 missing cell")).toBeVisible();
  await expect(button(page, "History")).toHaveCount(0);
  await upload(page, "a,a\nx,y", "bad.csv");
  await expect(page.getByRole("alert")).toContainText("Duplicate");
  await page.keyboard.press("Escape");
  for (let i = 0; i < 4; i++) {
    await upload(page, "value\n9", "other.csv");
    await expect(button(page, "Use this file")).toBeVisible();
    await page.keyboard.press("Escape");
  }
  await expect(button(page, "vehicles.csv")).toBeVisible();
  await activate(page, "id\nabc", "sales.csv");
  await expect(page.getByText("abc")).toBeVisible();
  await expect(page.getByText("001", { exact: true })).toHaveCount(0);
  await button(page, "sales.csv").click();
  await button(page, "Return to sales sample").click();
  await expect(page.getByText("86 of 100 deals")).toBeVisible();
  // The dialog button may leave the pointer over a group instead of the total.
  await page.mouse.move(0, 0);
  await expect(page.getByText("$69,519", { exact: true })).toBeVisible();
});

test("validate the whole column, preview changes and recover original identifiers", async ({
  page,
}) => {
  await activate(
    page,
    "code,when,bad\n007,03/04/2024,1\n7,04/03/2024,2\n008,,3\n009,,4\n010,,5\n011,,invalid",
  );
  const dialog = page.getByRole("dialog");
  const select = dialog.getByRole("combobox");
  await button(page, "Edit bad").click();
  await select.selectOption("Number (1,234.56)");
  await expect(dialog.getByRole("alert")).toContainText("row 7");
  await expect(button(page, "Apply type")).toBeDisabled();
  await button(page, "Cancel").click();
  await button(page, "Review columns").click();
  await dialog.getByRole("button", { name: /^code/ }).click();
  await select.selectOption("Number (1,234.56)");
  await expect(dialog.getByRole("status")).toContainText(
    "Different values will merge",
  );
  await button(page, "Apply type").click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole("cell", { name: "7", exact: true })).toHaveCount(
    2,
  );
  await button(page, "Edit code").click();
  await select.selectOption("Identifier");
  await expect(
    dialog.getByRole("cell", { name: "007", exact: true }),
  ).toHaveCount(2);
  await button(page, "Apply type").click();
  await expect(dialog).toHaveCount(0);
  await expect(
    page.getByRole("cell", { name: "007", exact: true }),
  ).toBeVisible();
  await button(page, "Edit when").click();
  await select.selectOption("Date (DD/MM/YYYY)");
  await expect(dialog.getByText("2024-04-03")).toBeVisible();
  await button(page, "Apply type").click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole("cell", { name: "2024-04-03" })).toBeVisible();
});

test("a stale edit requires a refreshed profile before another save", async ({
  page,
}) => {
  await activate(page, text);
  await page.route(
    "**/api/v1/table",
    async (route) => {
      if (route.request().method() !== "PATCH") return route.continue();
      // A competing edit claims the same revision before the user's request arrives.
      const change = route.request().postDataJSON();
      const first = await route.fetch({
        postData: { ...change, reading: "Text" },
      });
      expect(first.status()).toBe(200);
      await route.continue();
    },
    { times: 1 },
  );
  await button(page, "Edit sale_year").click();
  await button(page, "Confirm type").click();
  await expect(page.getByRole("alert")).toContainText("Refresh");
  await button(page, "Refresh table").click();
  await expect(button(page, "Edit sale_year")).toContainText("Text");
});

test("long headers and filenames fit a narrow screen, and rows beyond 100 are accessible", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 610 });
  const data = [
    "column".repeat(12) + ",available",
    ...Array.from({ length: 101 }, (_, i) => i + 1 + ",true"),
  ].join("\n");
  await activate(page, data, "filename".repeat(18) + ".csv");
  for (let i = 0; i < 10; i++) await button(page, "Next rows").click();
  await expect(page.getByText("101–101 of 101 rows")).toBeVisible();
  await expect(button(page, "Next rows")).toBeDisabled();
  await expect(
    page.getByRole("cell", { name: "true", exact: true }),
  ).toBeVisible();
  await button(page, "Review columns").click();
  expect(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth <=
        document.documentElement.clientWidth,
    ),
  ).toBe(true);
  expect(
    await page
      .getByRole("dialog")
      .evaluate((node) => node.scrollWidth <= node.clientWidth),
  ).toBe(true);
  await page.keyboard.press("Escape");
  await button(page, "Edit available").click();
  await button(page, "Confirm type").click();
  await expect(page.getByText("1–10 of 101 rows")).toBeVisible();
});

async function choose(page: Page, name: string, label: string) {
  await page
    .getByRole("dialog")
    .getByRole("combobox", { name, exact: true })
    .selectOption({ label });
}
async function measure(page: Page, operation: string, column?: string) {
  await button(page, "Measure").click();
  await choose(page, "Calculation", operation);
  if (column) await choose(page, "Column", column);
  await button(page, "Apply").click();
}
const result = (page: Page) =>
  page.getByRole("region", { name: "Calculation result" });
const source = (page: Page) =>
  page.getByRole("region", { name: "Source rows" });

test("vehicle log distinguishes incidents, unique vehicles and missing costs", async ({
  page,
}) => {
  await activate(page, text);
  await button(page, "Group by").click();
  await choose(page, "Column", "accident_date");
  await choose(page, "Interval", "Year");
  await button(page, "Apply").click();
  await expect(result(page).locator("strong").first()).toHaveText("4");
  await expect(
    result(page).getByRole("row").nth(1).getByRole("cell").last(),
  ).toHaveText("3");
  await measure(page, "Count distinct", "vehicle_id");
  await expect(
    page.getByRole("heading", { name: /^Distinct values/ }),
  ).toBeVisible();
  await expect(result(page)).toHaveCount(1);
  await expect(result(page).locator("strong").first()).toHaveText("3");
  await expect(
    result(page).getByRole("row").nth(1).getByRole("cell").last(),
  ).toHaveText("2");
  await expect(page.locator("option[value=donut]")).toHaveCount(0);
  await measure(page, "Average", "repair_cost");
  await expect(result(page).locator("strong").first()).toHaveText("400");
  await expect(source(page).getByText("Excluded")).toBeVisible();
  await expect(result(page).getByText("—")).toBeVisible();
  await button(page, "2025").click();
  await button(page, "Filter to this group").click();
  await expect(
    page.getByText("All matching values are missing."),
  ).toBeVisible();
  await expect(source(page).getByRole("row")).toHaveCount(2);
  await button(page, "Remove accident_date ≥ 2025-01-01").click();
  await expect(result(page).locator("strong").first()).toHaveText("400");
  await button(page, "Edit repair_cost").click();
  await button(page, "Confirm type").click();
  await expect(
    page.getByRole("heading", { name: "Table overview" }),
  ).toBeVisible();
  await expect(result(page)).toHaveCount(0);
  await expect(button(page, "Filters")).toBeVisible();
});

test("vehicle log supports interactive group slices and compact mobile filters", async ({
  page,
}) => {
  await activate(page, text);
  await button(page, "Group by").click();
  await choose(page, "Column", "vehicle_id");
  await button(page, "Apply").click();
  await expect(result(page).locator("circle")).toHaveCount(3);
  await page.mouse.move(0, 0);
  await page.setViewportSize({ width: 320, height: 590 });
  await button(page, "001").click();
  await button(page, "Filter to this group").click();
  await expect(source(page).getByRole("row")).toHaveCount(3);
  await button(page, "vehicle_id is 001").click();
  await button(page, "+ Add filter").click();
  await page
    .getByLabel("Filter column", { exact: true })
    .last()
    .selectOption({ label: "repair_cost" });
  await page.getByLabel("Comparison").last().selectOption("gt");
  await page.getByLabel("Filter value").last().fill("500");
  await expect(page.getByRole("dialog")).toBeInViewport({ ratio: 1 });
  expect(
    await page
      .getByRole("dialog")
      .evaluate((node) =>
        [node, ...node.querySelectorAll("div")].every(
          (el) => el.scrollWidth <= el.clientWidth,
        ),
      ),
  ).toBe(true);
  await button(page, "Apply").click();
  await expect(page.getByText("No rows match these filters.")).toBeVisible();
  await expect(source(page)).toHaveCount(0);
  expect(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth <=
        document.documentElement.clientWidth,
    ),
  ).toBe(true);
  await button(page, "Reset").click();
  await expect(source(page).getByRole("row")).toHaveCount(5);
});

test("mixed currencies require a single unit and a real zero remains visible", async ({
  page,
}) => {
  await activate(page, "price,currency\n0,USD\n25,EUR\n30,EUR");
  await measure(page, "Sum", "price");
  await expect(
    page.getByText(/Units are missing or inconsistent/),
  ).toBeVisible();
  await button(page, "Filters").click();
  await choose(page, "Filter column", "currency");
  await page.getByLabel("Filter value").fill("USD");
  await button(page, "Apply").click();
  await expect(result(page).locator("strong")).toHaveText("0 USD");
  await expect(source(page).getByRole("row")).toHaveCount(2);
});
test("row and group paging are independent and failed changes preserve the last result", async ({
  page,
}) => {
  const rows = Array.from({ length: 26 }, (_, i) =>
    [i + 1, i % 2 === 0].join(","),
  );
  await activate(page, ["score,available", ...rows].join("\n"));
  await button(page, "Group by").click();
  await choose(page, "Column", "score");
  await button(page, "Apply").click();
  await button(page, "Next groups").click();
  await expect(page.getByText("11–20 of 26 groups")).toBeVisible();
  await expect(page.getByText("1–10 of 26 rows")).toBeVisible();
  await button(page, "Filters").click();
  await choose(page, "Filter column", "available");
  await choose(page, "Filter value", "false");
  await button(page, "Apply").click();
  await expect(page.getByText("1–10 of 13 groups")).toBeVisible();
  await button(page, "Next rows").click();
  await expect(page.getByText("11–13 of 13 rows")).toBeVisible();
  await expect(source(page).getByRole("row")).toHaveCount(4);
  await expect(source(page).getByRole("cell", { name: "false" })).toHaveCount(
    3,
  );
  await page.route("**/api/v1/query", (route) => route.abort(), { times: 1 });
  await measure(page, "Maximum", "score");
  await expect(page.getByRole("alert")).toContainText(
    "Could not apply changes",
  );
  await expect(page.getByText("11–13 of 13 rows")).toBeVisible();
  await measure(page, "Maximum", "score");
  await expect(result(page).locator("strong").first()).toHaveText("26");
  await expect(page.getByRole("alert")).toHaveCount(0);
  await expect(page.getByText("1–10 of 13 rows")).toBeVisible();
});
