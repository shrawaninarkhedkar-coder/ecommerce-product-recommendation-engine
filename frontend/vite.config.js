import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/recommend": "http://127.0.0.1:8000",
      "/events": "http://127.0.0.1:8000",
      "/items": "http://127.0.0.1:8000",
      "/users": "http://127.0.0.1:8000",
      "/metrics": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
});
