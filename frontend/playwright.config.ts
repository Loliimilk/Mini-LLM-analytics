import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  use: {
    actionTimeout: 6000,
    baseURL: "http://127.0.0.1:4173",
    channel: process.env.PLAYWRIGHT_CHANNEL,
    locale: "en-US",
    launchOptions: { ignoreDefaultArgs: ["--hide-scrollbars"] },
  },
  webServer: [
    {
      command:
        "uv run --locked uvicorn mini_llm_analytics.api:app --host 127.0.0.1 --port 8001 --no-access-log",
      cwd: "..",
      env: { TABLE_AI: "0" },
      url: "http://127.0.0.1:8001/api/v1/health",
      timeout: 60000,
    },
    {
      command:
        "node node_modules/vite/bin/vite.js preview --port 4173 --mode e2e --outDir dist-e2e",
      url: "http://127.0.0.1:4173",
    },
  ],
});
