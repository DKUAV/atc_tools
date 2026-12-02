import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

export default defineConfig({
  base: "/web/static/",
  build: {
    outDir: fileURLToPath(new URL("../src/atc_service/web/dist/", import.meta.url)),
    emptyOutDir: true,
    license: { fileName: "third-party-licenses.md" },
    rollupOptions: {
      onwarn(warning, warn) {
        // The bundle runs entirely in the browser, so server-component directives add no behavior.
        if (warning.code !== "MODULE_LEVEL_DIRECTIVE" || !warning.message.includes('"use client"')) warn(warning);
      },
      output: { manualChunks: { react: ["react", "react-dom/client"] } },
    },
  },
});
