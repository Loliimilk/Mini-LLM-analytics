import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  use: {
    actionTimeout: 6000,
    baseURL: "http://127.0.0.1:8001",
    channel: process.env.PLAYWRIGHT_CHANNEL,
    locale: "en-US",
    launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] },
  },
  webServer: {
    command: "uv run --locked mini-llm-analytics --skip-build --port 8001",
    cwd: "..",
    env: { TABLE_AI: "0" },
    url: "http://127.0.0.1:8001/api/v1/health",
    timeout: 60000,
  },
});
