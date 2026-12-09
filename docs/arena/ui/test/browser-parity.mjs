/**
 * Headless check that the in-tab engine agrees with the Python engine on the
 * notebook's own table.  Run with:
 *
 *     npm run test:engine
 *
 * It asserts the things the UI depends on: the prepared block, the twenty
 * metric keys, the seven schemes, and that a full fit produces no empty column.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { BROWSER_ZOO_SIZE, describe, fitRun, parseCsv, prepare, zooSizeFor } from "../src/browser.js";
import { COMBINE_KEYS, METRICS, SCHEMES } from "../src/spec.js";

// run from docs/arena/ui so the bundle can stay simple
const root = resolve(process.cwd(), "..");

const csv = readFileSync(resolve(root, "site/data/synthetic.csv"), "utf8");
const saved = JSON.parse(readFileSync(resolve(root, "runs/synthetic.json"), "utf8"));

const failures = [];
const check = (name, ok, detail) => {
  if (!ok) failures.push(`${name}${detail ? ` — ${detail}` : ""}`);
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${detail ? `  (${detail})` : ""}`);
};

const frame = parseCsv(csv);
const meta = describe(frame, "synthetic.csv");
check("columns", meta.candidates.join(",") === "x1,x2,x3,x4,x5,target", meta.candidates.join(","));
check("rows", meta.rows === 1000, String(meta.rows));

const prepared = prepare(frame, "target");
const p = saved.prepared;
check("task", prepared.task === p.task, prepared.task);
check("poly degree", prepared.polyDegree === p.poly_degree, String(prepared.polyDegree));
check("features in", prepared.featuresIn === p.features_in, String(prepared.featuresIn));
check("features out", prepared.featuresOut === p.features_out, String(prepared.featuresOut));
check("train rows", prepared.rowsTrain === p.rows_train, String(prepared.rowsTrain));
check("test rows", prepared.rowsTest === p.rows_test, String(prepared.rowsTest));

check("20 metric columns", METRICS.length === 20, String(METRICS.length));
check("metric keys match the run", METRICS.map((m) => m.key).join() === saved.metrics.map((m) => m.key).join());
check("scheme names match the run", Object.keys(SCHEMES).join() === Object.keys(saved.schemes).join());
check("combine keys match the run", COMBINE_KEYS.join() === saved.combine_keys.join());

const progress = [];
let last = 0;
const run = await fitRun({
  frame,
  target: "target",
  name: "synthetic.csv",
  onProgress: (pct) => { progress.push(pct); last = pct.done; },
});

const expected = zooSizeFor(prepared.task);
check("zoo size", run.results.length === expected && expected > 0, String(run.results.length));
check("zoo partition", expected < BROWSER_ZOO_SIZE || prepared.task === "classification");
check("progress reached the end", last === expected && progress.length > 1);
check("no failed slots", run.results.every((row) => !row.error));
check("every slot has all 20 columns", run.results.every((row) => METRICS.every((m) => m.key in row.test)));

// A column may legitimately be null for a whole family (ROC-AUC on regression),
// but it must be null for the same reason the saved run is.
const family = run.results[0] && run.results[0].family;
const scoredInSaved = new Set();
for (const row of saved.results) {
  if (row.error || !row.test || row.family !== family) continue;
  for (const m of METRICS) if (Number.isFinite(row.test[m.key])) scoredInSaved.add(m.key);
}
const empty = METRICS.filter((m) => scoredInSaved.has(m.key)
  && run.results.every((row) => !Number.isFinite(row.test[m.key])));
check("no empty metric column", empty.length === 0, empty.map((m) => m.key).join(",") || "none");

const r2 = run.results.map((row) => row.test.R2).filter(Number.isFinite).sort((a, b) => b - a);
check("a model beats the mean (R² > 0)", r2[0] > 0, r2[0]?.toFixed(4));

if (failures.length) {
  console.error(`\n${failures.length} failing check(s):`);
  for (const line of failures) console.error(` - ${line}`);
  process.exit(1);
}
console.log(`\nall checks passed · ${expected} estimators · best R² ${r2[0].toFixed(4)}`);
