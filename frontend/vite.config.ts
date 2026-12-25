import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const local = {
  host: "127.0.0.1",
  strictPort: true,
};

export default defineConfig(({ mode }) => {
  const port = mode === "e2e" ? 8001 : 8000;
  const server = {
    ...local,
    proxy: {
      "/api/v1": { target: `http://127.0.0.1:${port}`, changeOrigin: true },
    },
  };
  return { plugins: [react()], server, preview: server };
});
