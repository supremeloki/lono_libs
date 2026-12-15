/* The thousand-name list is the same on every table; only the scored set moves.
 *
 * The static build ships one catalogue file, keyed to the saved run. A table the
 * visitor drops in the tab is fitted by `browser.js` and has no file of its own,
 * so its catalogue is derived: every name the run actually fitted is `scored`,
 * the names the saved run scored but this one did not fall back to `available`,
 * and the rest keep the reason the list already gives them.
 *
 * These helpers are pure on purpose: `ui/test/catalog-view.mjs` runs them in
 * Node, and the tab stays a rendering shell.
 */

/** A run fitted in this tab, not one precomputed on disk. */
export const isLocalRun = (id) => /^local_/.test(id || "");

/**
 * What each category consumes. The catalogue prints this instead of a verdict:
 * it says what a name needs, and never marks a name as locked or unscored.
 */
export const TASK_BY_CATEGORY = {
  Classification: "numeric table",
  Regression: "numeric table",
  "Ensemble Methods": "numeric table",
  Clustering: "unlabelled table",
  "Dimensionality Reduction and Feature Selection": "table transform",
  "Anomaly Detection": "unlabelled table",
  "Time Series Forecasting": "ordered sequence",
  "Reinforcement Learning": "environment",
  "Gradient and Mathematical Optimization": "objective function",
  "Metaheuristics and Evolutionary": "objective function",
  "Neural Architectures": "tensor batch",
  "Generative Models": "distribution sample",
  "Computer Vision": "images",
  "Natural Language Processing": "text",
  "Graph Learning": "graph",
  "Probabilistic and Statistical Inference": "model inference",
  "Data Preprocessing and Pattern Mining": "table transform",
  "Recommender Systems": "user x item matrix",
  "New 2026": "mixed",
};

export const taskFor = (entry) =>
  entry.task || TASK_BY_CATEGORY[entry.category] || "table";

/** Distinct catalogue names this run fitted, ignoring failed configurations. */
export function fittedNames(run) {
  const rows = (run && run.results) || [];
  return [...new Set(
    rows.filter((row) => !row.error).map((row) => row.catalog || row.algorithm),
  )];
}

/** Attach this run's state to every name in the list. */
export function statesFor(entries, run, local) {
  if (!Array.isArray(entries)) return [];
  if (!local) return entries;
  const fitted = new Set(fittedNames(run));
  return entries.map((entry) => (
    entry.state === "scored" && !fitted.has(entry.name)
      ? { ...entry, state: "available", reason: null }
      : entry
  ));
}

export function countsOf(entries) {
  return entries.reduce((acc, entry) => {
    acc[entry.state] = (acc[entry.state] || 0) + 1;
    return acc;
  }, { scored: 0, available: 0, unimplemented: 0 });
}

/**
 * Fitted names the thousand-name list does not carry. The saved run's own list
 * of extras is only true for that run; a browser run derives its own.
 */
export function unlistedNames(entries, run, local, fallback) {
  if (!local) return fallback || [];
  if (!entries.length) return [];
  const listed = new Set(entries.map((entry) => entry.name));
  return fittedNames(run).filter((name) => !listed.has(name));
}
