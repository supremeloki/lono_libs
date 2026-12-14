/* Shared helpers: formatting, distance-to-target, standings, colour. */

export const reduceMotion = () =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export async function getJSON(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

/**
 * Read-only data first from the Flask API, then from the pre-computed copy
 * under ./data/. The same bundle therefore serves the local wizard (which can
 * fit a new table) and a plain static host (which cannot).
 *
 * A static build marks its own index.html with `<meta name="lono-static">`, so
 * there is no probe request and no 404 in the console.
 */
const isStaticBuild = () =>
  typeof document !== "undefined" && Boolean(document.querySelector('meta[name="lono-static"]'));

/** True when the page is the pre-built copy, before any fetch has resolved. */
export const isStaticHost = () => isStaticBuild();

/* One probe per page load: a JSON `{ok:true}` from /api/health means the arena
 * server is in front of the page. A marked static copy skips the probe, so a
 * plain file host never answers it with a 404 in the console. */
let apiProbe = null;
export async function hasApi() {
  if (isStaticBuild()) return false;
  if (apiProbe === null) {
    apiProbe = fetch("/api/health", { cache: "no-store" })
      .then((response) => response.json())
      .then((body) => Boolean(body && body.ok))
      .catch(() => false);
  }
  return apiProbe;
}

/** API first, then the copy that shipped with the page. */
export async function getData(apiUrl, staticUrl) {
  if (await hasApi()) {
    try {
      return await getJSON(apiUrl);
    } catch (err) {
      if (!staticUrl) throw err;
    }
  }
  if (staticUrl) return getJSON(staticUrl);
  return getJSON(apiUrl);
}

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export const pad = (n) => String(n).padStart(2, "0");

export function fmt(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 1e-3 || abs >= 1e5)) return value.toExponential(2);
  return value.toFixed(digits);
}

/** Three significant digits where the column is dense. */
export function fmtTight(value) {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs >= 1e5) return value.toExponential(2);
  if (abs >= 100) return value.toFixed(0);
  if (abs >= 1) return value.toFixed(2);
  if (abs >= 0.01) return value.toFixed(3);
  if (abs >= 1e-4) return value.toFixed(4);
  return abs === 0 ? "0" : value.toExponential(1);
}

export function fmtInt(value) {
  return Number(value || 0).toLocaleString("en-US");
}

export function seconds(value) {
  if (!Number.isFinite(value)) return "—";
  if (value < 90) return `${Math.round(value)}s`;
  const m = Math.floor(value / 60);
  return `${m}m ${Math.round(value - m * 60)}s`;
}

export function paramText(params) {
  const entries = Object.entries(params || {});
  if (!entries.length) return "default";
  return entries.map(([k, v]) => `${k}=${v}`).join(" · ");
}

/** |test - target|: the notebook's own distance. */
export const distance = (metric, value) =>
  Number.isFinite(value) ? Math.abs(value - metric.target) : Infinity;

export const mean = (values) =>
  values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0;

/** The notebook's section-17 reference values, in the notebook's own order. */
export const SCHEME_TARGETS = {
  Accuracy: 0.98,
  Correlation: 0.98,
  MAE: 0.01,
  MSE: 0.01,
  R2: 1.0,
  Skewness: 0.0,
  Kurtosis: 3.0,
};

/**
 * The notebook's own `normalize_metrics`, transliterated from cell 46.
 * MAE/MSE are turned into 1/(1 + v/ref), Kurtosis into 1 - |v-ref|/ref,
 * Skewness into 1 - |v-ref|, and everything else is a plain ratio v/ref.
 */
export function normalizeForScheme(key, value) {
  const ref = SCHEME_TARGETS[key];
  if (!Number.isFinite(value) || ref === undefined) return null;
  if (key === "MAE" || key === "MSE") return 1 / (1 + value / ref);
  if (key === "Kurtosis") return 1 - Math.abs(value - ref) / ref;
  if (key === "Skewness") return 1 - Math.abs(value - ref);
  return value / ref;
}

/**
 * The notebook's section 17: every model gets a weighted score per scheme
 * (`self.weight_schemes`), and the winner of a scheme is its highest score.
 * Rows that are missing any of the seven keys are skipped, exactly as the
 * notebook's loop skips a model whose `calculate_metrics` returned None.
 */
export function schemeScores(run, side = "test") {
  const keys = run.combine_keys && run.combine_keys.length
    ? run.combine_keys
    : Object.keys(SCHEME_TARGETS);
  const schemes = run.schemes || {};
  const names = Object.keys(schemes);
  if (!names.length) return { winners: [], scored: 0 };

  const rows = run.results.filter(
    (row) => !row.error && keys.every((key) => Number.isFinite(row[side] && row[side][key]))
  );

  const scored = rows.map((row) => {
    const scores = {};
    for (const name of names) {
      let total = 0;
      for (const key of keys) {
        const weight = schemes[name][key] || 0;
        if (!weight) continue;
        total += weight * normalizeForScheme(key, row[side][key]);
      }
      scores[name] = total;
    }
    return { id: row.id, label: row.label, algorithm: row.algorithm, scores };
  });

  const winners = names.map((name) => {
    let best = scored[0];
    for (const row of scored) if (row.scores[name] > best.scores[name]) best = row;
    return { name, id: best.id, label: best.label, algorithm: best.algorithm, score: best.scores[name] };
  });
  winners.sort((a, b) => b.score - a.score);
  return { winners, scored: scored.length, rows: scored };
}

export function scalesFor(run, metrics) {
  const scales = {};
  for (const metric of metrics) {
    const distances = [];
    for (const row of run.results) {
      if (row.error) continue;
      const value = row.test && row.test[metric.key];
      if (Number.isFinite(value)) distances.push(Math.abs(value - metric.target));
    }
    distances.sort((a, b) => a - b);
    scales[metric.key] = Math.max(
      1e-9,
      distances[Math.floor(distances.length * 0.9)] || distances[distances.length - 1] || 1
    );
  }
  return scales;
}

/** 0..1 closeness on a per-metric scale; visual only. */
export function closeness(metric, value, scale) {
  if (!Number.isFinite(value)) return 0;
  return clamp(1 - Math.abs(value - metric.target) / (scale || 1), 0, 1);
}

/** Percentile standing per metric across the scored rows: 0 worst, 1 best. */
export function standings(run, metrics, side = "test") {
  const rows = run.results.filter((r) => !r.error);
  const perMetric = new Map();
  for (const metric of metrics) {
    const ordered = rows
      .filter((r) => Number.isFinite(r[side] && r[side][metric.key]))
      .map((r) => ({ id: r.id, d: distance(metric, r[side][metric.key]) }))
      .sort((a, b) => b.d - a.d); // largest distance first = worst = rank 0
    const rank = new Map(ordered.map((x, i) => [x.id, ordered.length > 1 ? i / (ordered.length - 1) : 1]));
    perMetric.set(metric.key, rank);
  }
  const totals = new Map(rows.map((r) => [r.id, 0]));
  for (const rank of perMetric.values()) {
    for (const [id, value] of rank) totals.set(id, (totals.get(id) || 0) + value);
  }
  const counts = new Map();
  for (const metric of metrics) {
    for (const r of rows) {
      if (Number.isFinite(r[side] && r[side][metric.key])) counts.set(r.id, (counts.get(r.id) || 0) + 1);
    }
  }
  const mean = new Map();
  for (const [id, sum] of totals) mean.set(id, counts.get(id) ? sum / counts.get(id) : 0);
  return { perMetric, mean };
}

export const COLOR = {
  ink: "var(--ink)",
  paper: "var(--paper)",
  accent: "var(--accent)",
  teal: "var(--teal)",
  gold: "var(--gold)",
  muted: "var(--muted)",
  line: "var(--line)",
  reg: "var(--teal)",
  cls: "var(--accent)",
};

const THEME_KEY = "lono-theme";
let themeNow = "light";

export function readStoredTheme() {
  try {
    const saved = window.localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch (err) { /* private mode */ }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

/** Sets the attribute the stylesheet reads, and the flag the charts read. */
export function applyTheme(theme) {
  themeNow = theme === "dark" ? "dark" : "light";
  if (typeof document !== "undefined") document.documentElement.dataset.theme = themeNow;
  try { window.localStorage.setItem(THEME_KEY, themeNow); } catch (err) { /* private mode */ }
}

const isDark = () => themeNow === "dark";

/** A ramp shared by the cell fill and its text colour. */
function heatRamp(t) {
  const x = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  const stops = isDark()
    ? [
        [0.0, [0x23, 0x20, 0x1a]],
        [0.25, [0x25, 0x30, 0x2c]],
        [0.5, [0x2a, 0x57, 0x50]],
        [0.75, [0x33, 0x6e, 0x64]],
        [1.0, [0x4c, 0x9e, 0x90]],
      ]
    : [
        [0.0, [0xee, 0xe9, 0xdd]],
        [0.35, [0xcd, 0xd5, 0xc8]],
        [0.65, [0x86, 0xa9, 0x9f]],
        [0.85, [0x2f, 0x71, 0x67]],
        [1.0, [0x10, 0x4c, 0x45]],
      ];
  let a = stops[0];
  let b = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i += 1) {
    if (x >= stops[i][0] && x <= stops[i + 1][0]) {
      a = stops[i];
      b = stops[i + 1];
      break;
    }
  }
  const span = b[0] - a[0] || 1;
  const t2 = (x - a[0]) / span;
  return a[1].map((channel, i) => Math.round(channel + (b[1][i] - channel) * t2));
}

/** Distance -> colour on paper: sand to deep teal, never a rainbow. */
export function heat(t, alpha = 1) {
  const rgb = settled(heatRamp(t));
  return alpha >= 1 ? `rgb(${rgb.join(",")})` : `rgba(${rgb.join(",")},${alpha})`;
}

const INK_ON_CELL = [0x16, 0x15, 0x0f];
const PAPER_ON_CELL = [0xf6, 0xf3, 0xec];
const CELL_DARK = [0x14, 0x13, 0x0f];
const CELL_LIGHT = [0xf9, 0xf7, 0xf1];

const luminance = (rgb) => {
  const [r, g, b] = rgb.map((channel) => {
    const c = channel / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

const contrast = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};

const mix = (a, b, k) => a.map((channel, i) => Math.round(channel + (b[i] - channel) * k));

/**
 * No cell may sit in the band where neither ink reaches 4.5:1. Blending a few
 * percent toward the nearer page colour costs almost no hue and keeps the 9.5px
 * value readable in both themes (worst case measured: 5.07 light, 4.97 dark).
 */
function settled(rgb) {
  const start = luminance(rgb);
  if (start <= 0.13 || start >= 0.235) return rgb;
  const toward = isDark() ? CELL_DARK : CELL_LIGHT;
  for (let k = 0.15; k <= 1.001; k += 0.15) {
    const candidate = mix(rgb, toward, k);
    const lum = luminance(candidate);
    if (lum <= 0.13 || lum >= 0.235) return candidate;
  }
  return mix(rgb, toward, 1);
}

/** Readable ink on top of a heat cell: whichever of the two inks contrasts more. */
export const onHeat = (t) => {
  const cell = settled(heatRamp(t));
  return contrast(INK_ON_CELL, cell) >= contrast(PAPER_ON_CELL, cell) ? "#16150f" : "#f6f3ec";
};
