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
