import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Recharts is split out automatically: the benchmarks tab is loaded with React.lazy().
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173 },
});
