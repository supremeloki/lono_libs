import * as esbuild from "esbuild";
import { rmSync } from "node:fs";

const watch = process.argv.includes("--watch");

const options = {
  entryPoints: ["src/App.jsx"],
  bundle: true,
  format: "iife",
  target: ["chrome110", "firefox110", "safari16"],
  jsx: "automatic",
  minify: !watch,
  sourcemap: watch ? "inline" : false,
  outfile: "../static/bundle.js",
  loader: { ".css": "css", ".woff2": "file", ".ttf": "file" },
  logLevel: "info",
  define: { "process.env.NODE_ENV": watch ? '"development"' : '"production"' },
};

if (watch) {
  const ctx = await esbuild.context(options);
  await ctx.watch();
} else {
  rmSync("../static/bundle.js", { force: true });
  await esbuild.build(options);
}
