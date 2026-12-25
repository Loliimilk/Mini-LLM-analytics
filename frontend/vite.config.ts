import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const server = {
  host: "127.0.0.1",
  strictPort: true,
  proxy: {
    "/api/v1": { target: "http://127.0.0.1:8000", changeOrigin: true },
  },
};

export default defineConfig({ plugins: [react()], server, preview: server });
