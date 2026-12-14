/**
 * Unit checks for the catalogue view helpers. Run with:
 *
 *     npm run test:catalog
 *
 * The rule they encode: the thousand-name list is shared, so a table fitted in
 * the tab may only mark as `scored` the names it actually fitted, and any fitted
 * name the list does not carry has to surface as its own row.
 */

import {
  countsOf, fittedNames, isLocalRun, statesFor, TASK_BY_CATEGORY, taskFor, unlistedNames,
} from "../src/catalog-view.js";

const failures = [];
const check = (name, ok, detail) => {
  if (!ok) failures.push(`${name}${detail ? ` — ${detail}` : ""}`);
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${detail ? `  (${detail})` : ""}`);
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

check("local runs are recognised", isLocalRun("local_88fba2f3") && !isLocalRun("synthetic"));

const run = {
  id: "local_88fba2f3",
  results: [
    { catalog: "Ridge Regression" },
    { catalog: "Ridge Regression" },
    { catalog: "Lasso" },
    { algorithm: "KNN" },
    { catalog: "CART", error: "boom" },
  ],
};
check("fitted names are distinct and skip failures",
  same(fittedNames(run), ["Ridge Regression", "Lasso", "KNN"]), fittedNames(run).join(","));
check("fitted names of an empty run", same(fittedNames({}), []));

const listed = [
  { n: 1, name: "Ridge Regression", state: "scored", reason: null },
  { n: 2, name: "Lasso", state: "scored", reason: null },
  { n: 3, name: "K-Means", state: "blocked", reason: "needs unlabelled groups" },
  { n: 4, name: "XGBoost", state: "available", reason: null },
];

const local = statesFor(listed, { results: [{ catalog: "Ridge Regression" }] }, true);
check("a name this run did not fit falls back to available",
  local[1].state === "available" && local[1].reason === null, local[1].state);
check("the fitted name stays scored", local[0].state === "scored");
check("blocked keeps its reason", local[2].state === "blocked" && Boolean(local[2].reason));
check("available stays available", local[3].state === "available");
check("statesFor does not mutate the shipped list",
  listed[1].state === "scored" && listed[1].reason === null, listed[1].state);

check("a saved binary run is left untouched",
  statesFor(listed, { results: [] }, false) === listed);

check("counts add up", same(countsOf(local), { scored: 1, available: 2, blocked: 1 }),
  JSON.stringify(countsOf(local)));
check("counts of nothing", same(countsOf([]), { scored: 0, available: 0, blocked: 0 }));

const withExtra = [{ name: "Ridge Regression", state: "scored" }];
const extraRun = { results: [{ catalog: "Ridge Regression" }, { catalog: "ExtraTree" }] };
check("a fitted name outside the list is reported",
  same(unlistedNames(withExtra, extraRun, true, ["ignored"]), ["ExtraTree"]),
  unlistedNames(withExtra, extraRun, true, ["ignored"]).join(","));
check("a saved run keeps the list's own extras",
  same(unlistedNames(withExtra, extraRun, false, ["ExtraTree"]), ["ExtraTree"]));
check("no entries yet means no extras",
  same(unlistedNames([], extraRun, true, ["ExtraTree"]), []));

check("all nineteen categories carry a task", Object.keys(TASK_BY_CATEGORY).length === 19,
  String(Object.keys(TASK_BY_CATEGORY).length));
check("a category resolves to the data it learns from",
  taskFor({ category: "Computer Vision" }) === "images", taskFor({ category: "Computer Vision" }));
check("an explicit task on the entry wins",
  taskFor({ category: "Regression", task: "images" }) === "images");
check("an unknown category still gets a neutral tag",
  taskFor({ category: "Not a category" }) === "table");
check("the one-table families are the classifier/regressor ones",
  taskFor({ category: "Classification" }) === "numeric table"
  && taskFor({ category: "Regression" }) === "numeric table");

if (failures.length) {
  console.error(`\n${failures.length} check(s) failed:\n  ${failures.join("\n  ")}`);
  process.exit(1);
}
console.log("\nall catalogue checks passed");
