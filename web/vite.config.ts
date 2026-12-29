import tailwindcss from "@tailwindcss/vite"
import { tanstackStart } from "@tanstack/react-start/plugin/vite"
import viteReact from "@vitejs/plugin-react"
import { defineConfig } from "vite"

export default defineConfig({
  // GitHub Pages serves the site from a folder named like the repository.
  base: process.env.BASE_PATH || "/",
  resolve: { tsconfigPaths: true },
  build: { license: { fileName: "licenses.md" } },
  server: { port: 3000 },
  // Everything runs in the browser, so the result is only files.
  plugins: [tailwindcss(), tanstackStart({ prerender: { enabled: true, crawlLinks: false } }), viteReact()],
})
