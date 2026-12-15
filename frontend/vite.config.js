import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies API calls to the FastAPI server; `npm run build` writes into the Python package so that
// `uvicorn birdcoach.api.main:app` serves the compiled app (no Node needed to run it).
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../birdcoach/api/static/app", emptyOutDir: true },
  test: { environment: "jsdom", globals: true, setupFiles: "./src/setupTests.js" },
  server: { port: 5173, proxy: { "/v1": "http://127.0.0.1:8000" } },
});
