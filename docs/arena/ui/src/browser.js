/**
 * The arena, without a server.
 *
 * The published page is static: there is no Flask process to POST a CSV to.  This
 * module therefore carries the whole pipeline in the browser — CSV parsing, the
 * notebook's split/standardise/degree-2 expansion, a zoo of estimators, and the
 * same twenty metric columns the Python engine reports.  Nothing leaves the tab.
 *
 * It is deliberately small: the thousand-slot zoo needs sklearn's breadth, so the
 * page says how many models it actually fits here rather than pretending.
 */

import { METRICS, SCHEMES, COMBINE_KEYS } from "./spec.js";

/* ------------------------------------------------------------------ numbers */

const EPS = 1e-12;

export const isNum = (v) => Number.isFinite(v);

function mean(values) {
  return values.length ? values.reduce((s, v) => s + v, 0) / values.length : NaN;
}

function std(values) {
  if (values.length < 2) return 0;
  const m = mean(values);
  return Math.sqrt(values.reduce((s, v) => s + (v - m) ** 2, 0) / values.length);
}

function quantile(values, p) {
  if (!values.length) return NaN;
  const sorted = values.slice().sort((a, b) => a - b);
  const index = (sorted.length - 1) * p;
  const lo = Math.floor(index);
  const hi = Math.ceil(index);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (index - lo);
}

function pearson(a, b) {
  if (a.length < 2) return null;
  const ma = mean(a);
  const mb = mean(b);
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i] - ma;
    const y = b[i] - mb;
    num += x * y;
    da += x * x;
    db += y * y;
  }
  if (da <= EPS || db <= EPS) return null;
  return num / Math.sqrt(da * db);
}

/** scipy.stats.skew(x, bias=True) */
function skewness(values) {
  if (!values.length) return null;
  const m = mean(values);
  let m2 = 0;
  let m3 = 0;
  for (const v of values) {
    const d = v - m;
    m2 += d * d;
    m3 += d * d * d;
  }
  m2 /= values.length;
  m3 /= values.length;
  return m2 <= EPS ? null : m3 / m2 ** 1.5;
}

/** scipy.stats.kurtosis(x, fisher=True, bias=True) */
function kurtosis(values) {
  if (!values.length) return null;
  const m = mean(values);
  let m2 = 0;
  let m4 = 0;
  for (const v of values) {
    const d = v - m;
    m2 += d * d;
    m4 += d * d * d * d;
  }
  m2 /= values.length;
  m4 /= values.length;
  return m2 <= EPS ? null : m4 / m2 ** 2 - 3;
}

/* ------------------------------------------------------------------ rng */

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled(n, seed) {
  const order = Array.from({ length: n }, (_, i) => i);
  const rand = mulberry32(seed);
  for (let i = n - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = order[i];
    order[i] = order[j];
    order[j] = tmp;
  }
  return order;
}

/* ------------------------------------------------------------------ csv */

const MISSING = new Set(["", "na", "n/a", "nan", "null", "none", "?", "-"]);

function splitLine(line) {
  const out = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"') {
        if (line[i + 1] === '"') { cell += '"'; i += 1; } else quoted = false;
      } else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { out.push(cell); cell = ""; } else cell += ch;
  }
  out.push(cell);
  return out;
}

export function parseCsv(text) {
  const clean = text.replace(/^\uFEFF/, "");
  const lines = clean.split(/\r\n|\n|\r/).filter((line) => line.trim().length);
  if (lines.length < 2) throw new Error("need a header row and at least one data row");
  const header = splitLine(lines[0]).map((name, i) => name.trim() || `column_${i + 1}`);
  const rows = lines.slice(1).map((line) => splitLine(line));
  const width = header.length;
  const trimmed = rows.map((row) => (row.length >= width ? row.slice(0, width) : row.concat(Array(width - row.length).fill(""))));
  return { header, rows: trimmed };
}

function numericColumn(frame, index) {
  const values = frame.rows.map((row) => {
    const raw = String(row[index] ?? "").trim();
    if (MISSING.has(raw.toLowerCase())) return NaN;
    const value = Number(raw);
    return Number.isFinite(value) ? value : NaN;
  });
  const present = values.filter(Number.isFinite);
  return { values, present: present.length, ratio: frame.rows.length ? present.length / frame.rows.length : 0 };
}

/** Mirrors engine.describe_bytes: which columns are numeric, what is missing. */
export function describe(frame, name) {
  const numeric = [];
  const missing = {};
  frame.header.forEach((column, index) => {
    const info = numericColumn(frame, index);
    if (info.ratio >= 0.8) numeric.push(column);
    const absent = frame.rows.length - info.present;
    if (absent) missing[column] = absent;
  });
  if (numeric.length < 2) throw new Error("need at least two numeric columns");
  return {
    id: `local_${hash(`${name}:${frame.rows.length}:${frame.header.join("|")}`)}`,
    name,
    rows: frame.rows.length,
    features: numeric.slice(0, -1),
    candidates: numeric,
    missing,
    numericFeatures: numeric.length,
    preview: frame.rows.slice(0, 8).map((row) => row.slice(0, 12)),
    header: frame.header.slice(0, 12),
    browser: true,
  };
}

export function hash(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}

/* ------------------------------------------------------------------ prepare */

function designMatrix(x, poly) {
  if (!poly) return x;
  return x.map((row) => {
    const out = row.slice();
    for (let i = 0; i < row.length; i += 1) {
      for (let j = i; j < row.length; j += 1) out.push(row[i] * row[j]);
    }
    return out;
  });
}

export function prepare(frame, target, { testSize = 0.2 } = {}) {
  const numeric = frame.header
    .map((column, index) => ({ column, index, info: numericColumn(frame, index) }))
    .filter((item) => item.info.ratio >= 0.8)
    .map((item) => item.column);
  if (!numeric.includes(target)) throw new Error(`${target} is not a numeric column`);
  const features = numeric.filter((column) => column !== target);
  const targetIndex = frame.header.indexOf(target);
  const featureIndex = features.map((column) => frame.header.indexOf(column));

  const kept = frame.rows
    .map((row) => ({ row, y: Number(row[targetIndex]) }))
    .filter((item) => Number.isFinite(item.y));
  if (kept.length < 6) {
    throw new Error(`need at least 6 rows with a target value; this table has ${kept.length} with ${target} filled in`);
  }
  const limited = kept.length > 20000 ? kept.filter((_, i) => i % Math.ceil(kept.length / 20000) === 0) : kept;

  // median fill, as the Python engine does
  const medians = featureIndex.map((index) => {
    const values = limited.map((item) => Number(item.row[index])).filter(Number.isFinite);
    return quantile(values, 0.5);
  });
  const x = limited.map((item) => featureIndex.map((index, k) => {
    const value = Number(item.row[index]);
    return Number.isFinite(value) ? value : medians[k];
  }));
  const y = limited.map((item) => item.y);

  const order = shuffled(x.length, 42);
  const split = x.length < 20 ? 0.34 : testSize;
  const cut = Math.max(x.length < 20 ? 2 : 1, Math.round(x.length * split));
  const testIdx = order.slice(0, cut);
  const trainIdx = order.slice(cut);

  const mu = features.map((_, k) => mean(trainIdx.map((i) => x[i][k])));
  const sigma = features.map((_, k) => {
    const s = std(trainIdx.map((i) => x[i][k]));
    return s <= EPS ? 1 : s;
  });
  const scale = (rows) => rows.map((i) => x[i].map((v, k) => (v - mu[k]) / sigma[k]));
  const poly = features.length <= 8 && trainIdx.length >= 50 ? 2 : 1;
  const expand = (rows) => designMatrix(rows, poly === 2);

  const xTrain = expand(scale(trainIdx));
  const xTest = expand(scale(testIdx));
  const yTrain = trainIdx.map((i) => y[i]);
  const yTest = testIdx.map((i) => y[i]);

  const unique = [...new Set(y)].sort((a, b) => a - b);
  let task;
  let yTrainClass;
  let yTestClass;
  let median = 0;
  if (unique.length <= 2 && unique.every((v) => v === 0 || v === 1)) {
    yTrainClass = yTrain.map((v) => (v > 0.5 ? 1 : 0));
    yTestClass = yTest.map((v) => (v > 0.5 ? 1 : 0));
    task = "classification";
  } else {
    median = quantile(yTrain, 0.5);
    yTrainClass = yTrain.map((v) => (v > median ? 1 : 0));
    yTestClass = yTest.map((v) => (v > median ? 1 : 0));
    task = unique.length <= 10 ? "classification" : "regression";
  }

  return {
    xTrain, xTest, yTrain, yTest, yTrainClass, yTestClass, task,
    featuresIn: features.length,
    featuresOut: xTrain[0].length,
    polyDegree: poly,
    rowsTrain: xTrain.length,
    rowsTest: xTest.length,
    targetUnique: unique.length,
    targetMin: Math.min(...y),
    targetMax: Math.max(...y),
    median,
  };
}

/* ------------------------------------------------------------------ metrics */

function r2Score(yTrue, yPred) {
  const m = mean(yTrue);
  const ssTot = yTrue.reduce((s, v) => s + (v - m) ** 2, 0);
  const ssRes = yTrue.reduce((s, v, i) => s + (v - yPred[i]) ** 2, 0);
  return ssTot <= EPS ? null : 1 - ssRes / ssTot;
}

function recallScore(yTrue, yPred) {
  let tp = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yTrue[i] === 1) { if (yPred[i] === 1) tp += 1; else fn += 1; }
  }
  return tp + fn ? tp / (tp + fn) : 0;
}

function precisionScore(yTrue, yPred) {
  let tp = 0;
  let fp = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yPred[i] === 1) { if (yTrue[i] === 1) tp += 1; else fp += 1; }
  }
  return tp + fp ? tp / (tp + fp) : 0;
}

function f1Score(yTrue, yPred) {
  const p = precisionScore(yTrue, yPred);
  const r = recallScore(yTrue, yPred);
  return p + r ? (2 * p * r) / (p + r) : 0;
}

function confusion(yTrue, yPred) {
  const out = { tn: 0, fp: 0, fn: 0, tp: 0 };
  for (let i = 0; i < yTrue.length; i += 1) {
    const t = yTrue[i] === 1;
    const p = yPred[i] === 1;
    if (t && p) out.tp += 1;
    else if (t) out.fn += 1;
    else if (p) out.fp += 1;
    else out.tn += 1;
  }
  return out;
}

function kappa(yTrue, yPred) {
  const n = yTrue.length;
  if (!n) return null;
  const { tn, fp, fn, tp } = confusion(yTrue, yPred);
  const po = (tp + tn) / n;
  const pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n);
  return Math.abs(1 - pe) <= EPS ? null : (po - pe) / (1 - pe);
}

function balancedAccuracy(yTrue, yPred) {
  const { tn, fp, fn, tp } = confusion(yTrue, yPred);
  const tpr = tp + fn ? tp / (tp + fn) : 0;
  const tnr = tn + fp ? tn / (tn + fp) : 0;
  return (tpr + tnr) / 2;
}

function mcc(yTrue, yPred) {
  const { tn, fp, fn, tp } = confusion(yTrue, yPred);
  const num = tp * tn - fp * fn;
  const den = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  return den <= EPS ? 0 : num / den;
}

function logLoss(yTrue, proba) {
  let sum = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const p = Math.min(1 - 1e-15, Math.max(1e-15, proba[i]));
    sum += yTrue[i] === 1 ? -Math.log(p) : -Math.log(1 - p);
  }
  return sum / yTrue.length;
}

function rocAuc(yTrue, scores) {
  const pairs = yTrue.map((t, i) => [scores[i], t]).sort((a, b) => a[0] - b[0]);
  const positives = yTrue.reduce((s, t) => s + t, 0);
  const negatives = yTrue.length - positives;
  if (!positives || !negatives) return null;
  let rankSum = 0;
  let i = 0;
  while (i < pairs.length) {
    let j = i;
    while (j + 1 < pairs.length && pairs[j + 1][0] === pairs[i][0]) j += 1;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k += 1) if (pairs[k][1] === 1) rankSum += avgRank;
    i = j + 1;
  }
  return (rankSum - (positives * (positives + 1)) / 2) / (positives * negatives);
}

function residualMetrics(yTrue, yPred) {
  const residual = yPred.map((p, i) => p - yTrue[i]);
  const mse = mean(residual.map((v) => v * v));
  return {
    Accuracy: mean(yTrue.map((t, i) => (t === yPred[i] ? 1 : 0))),
    Correlation: pearson(yTrue, yPred),
    MAE: mean(residual.map(Math.abs)),
    MSE: mse,
    R2: r2Score(yTrue, yPred),
    Skewness: skewness(residual),
    Kurtosis: kurtosis(residual),
    RMSE: Math.sqrt(mse),
    MedAE: quantile(residual.map(Math.abs), 0.5),
    ExplVar: std(yTrue) <= EPS ? null : 1 - (std(residual) ** 2) / (std(yTrue) ** 2),
  };
}

function classificationMetrics(yTrueClass, yPredClass, proba) {
  const out = residualMetrics(yTrueClass, yPredClass);
  const cm = confusion(yTrueClass, yPredClass);
  out.ROC_AUC = rocAuc(yTrueClass, proba);
  out.Precision = precisionScore(yTrueClass, yPredClass);
  out.Recall = recallScore(yTrueClass, yPredClass);
  out.F1 = f1Score(yTrueClass, yPredClass);
  out.Kappa = kappa(yTrueClass, yPredClass);
  out.BalAcc = balancedAccuracy(yTrueClass, yPredClass);
  out.MCC = mcc(yTrueClass, yPredClass);
  out.LogLoss = logLoss(yTrueClass, proba);
  out.CMAcc = mean(yTrueClass.map((t, i) => (t === yPredClass[i] ? 1 : 0)));
  out.Specificity = cm.tn + cm.fp ? cm.tn / (cm.tn + cm.fp) : 0;
  return { metrics: out, cm };
}

/** The notebook's rule: a regression run still reports the binarised columns. */
function regressionMetrics(yTrue, yPred, yTrueClass, yPredClass, median) {
  const out = residualMetrics(yTrue, yPred);
  const proba = yPred.map((v) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, v - median)))));
  out.ROC_AUC = null;
  out.CMAcc = null;
  out.Specificity = null;
  out.Precision = precisionScore(yTrueClass, yPredClass);
  out.Recall = recallScore(yTrueClass, yPredClass);
  out.F1 = f1Score(yTrueClass, yPredClass);
  out.Kappa = kappa(yTrueClass, yPredClass);
  out.BalAcc = balancedAccuracy(yTrueClass, yPredClass);
  out.MCC = mcc(yTrueClass, yPredClass);
  out.LogLoss = logLoss(yTrueClass, proba);
  return { metrics: out, cm: confusion(yTrueClass, yPredClass) };
}

/* ------------------------------------------------------------------ solvers */

function solve(matrix, vector) {
  const n = vector.length;
  const a = matrix.map((row, i) => [...row, vector[i]]);
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }
    if (Math.abs(a[pivot][col]) < 1e-12) continue;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    const d = a[col][col];
    for (let k = col; k <= n; k += 1) a[col][k] /= d;
    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;
      const factor = a[row][col];
      if (!factor) continue;
      for (let k = col; k <= n; k += 1) a[row][k] -= factor * a[col][k];
    }
  }
  return a.map((row) => row[n]);
}

function ridgeFit(x, y, alpha) {
  const d = x[0].length;
  const xtx = Array.from({ length: d }, () => new Float64Array(d));
  const xty = new Float64Array(d);
  for (let i = 0; i < x.length; i += 1) {
    const row = x[i];
    for (let a = 0; a < d; a += 1) {
      xty[a] += row[a] * y[i];
      for (let b = a; b < d; b += 1) xtx[a][b] += row[a] * row[b];
    }
  }
  for (let a = 0; a < d; a += 1) {
    for (let b = 0; b < a; b += 1) xtx[a][b] = xtx[b][a];
    xtx[a][a] += alpha;
  }
  return solve(xtx, xty);
}

const dot = (row, weights) => row.reduce((s, v, i) => s + v * weights[i], 0);

function lassoFit(x, y, alpha, iterations = 120) {
  const d = x[0].length;
  const weights = new Float64Array(d);
  const norms = new Float64Array(d).map((_, j) => x.reduce((s, row) => s + row[j] * row[j], 0));
  const residual = y.slice();
  for (let it = 0; it < iterations; it += 1) {
    for (let j = 0; j < d; j += 1) {
      if (norms[j] <= EPS) continue;
      const rho = x.reduce((s, row, i) => s + row[j] * (residual[i] + weights[j] * row[j]), 0);
      const next = Math.sign(rho) * Math.max(0, Math.abs(rho) - alpha) / norms[j];
      const delta = next - weights[j];
      if (delta) {
        for (let i = 0; i < x.length; i += 1) residual[i] -= delta * x[i][j];
        weights[j] = next;
      }
    }
  }
  return weights;
}

/* ------------------------------------------------------------------ trees */

function buildTree(x, y, indices, depth, maxDepth, minLeaf, features) {
  const values = indices.map((i) => y[i]);
  const node = { value: mean(values), leaf: true };
  if (depth >= maxDepth || indices.length < 2 * minLeaf) return node;
  const spread = Math.max(...values) - Math.min(...values);
  if (spread <= EPS) return node;

  let best = null;
  for (let f = 0; f < features; f += 1) {
    const sorted = indices.slice().sort((a, b) => x[a][f] - x[b][f]);
    let leftSum = 0;
    let leftCount = 0;
    for (let k = 0; k < sorted.length - 1; k += 1) {
      leftSum += y[sorted[k]];
      leftCount += 1;
      if (leftCount < minLeaf || sorted.length - leftCount < minLeaf) continue;
      const threshold = (x[sorted[k]][f] + x[sorted[k + 1]][f]) / 2;
      const leftMean = leftSum / leftCount;
      const rightMean = (values.reduce((s, v) => s + v, 0) - leftSum) / (sorted.length - leftCount);
      let sse = 0;
      for (let j = 0; j < sorted.length; j += 1) {
        sse += (y[sorted[j]] - (j < leftCount ? leftMean : rightMean)) ** 2;
      }
      if (!best || sse < best.sse) best = { f, threshold, sse, left: sorted.slice(0, leftCount), right: sorted.slice(leftCount) };
    }
  }
  if (!best) return node;
  return {
    leaf: false,
    feature: best.f,
    threshold: best.threshold,
    left: buildTree(x, y, best.left, depth + 1, maxDepth, minLeaf, features),
    right: buildTree(x, y, best.right, depth + 1, maxDepth, minLeaf, features),
  };
}

function treePredict(node, row) {
  let current = node;
  while (!current.leaf) current = row[current.feature] <= current.threshold ? current.left : current.right;
  return current.value;
}

/* ------------------------------------------------------------------ zoo */

// The catalogue name behind each zoo family. A run's rows point at a row of the
// thousand-name list by that name, not by a description string, so the catalogue
// tab can mark exactly the algorithms this table was fitted with.
const CATALOG_FOR = {
  Mean: "ZeroR",
  LinearRegression: "Ordinary Least Squares",
  Ridge: "Ridge Regression",
  Lasso: "Lasso",
  DecisionTree: "CART",
  RandomForest: "Random Forest",
  KNN: "k-Nearest Neighbors",
  DummyClassifier: "ZeroR",
  LogisticRegression: "Logistic Regression",
  GaussianNB: "Gaussian Naive Bayes",
  DecisionTreeClassifier: "CART",
  RandomForestClassifier: "Random Forest",
  KNeighborsClassifier: "k-Nearest Neighbors",
};

const catalogName = (entry) => CATALOG_FOR[entry.algorithm] || entry.algorithm;

const REGRESSION_ZOO = [
  { algorithm: "Mean", label: "mean of the training target", params: {}, fit: (x, y) => { const m = mean(y); return () => m; } },
  { algorithm: "LinearRegression", label: "OLS, normal equations", params: { solver: "normal" }, fit: (x, y) => { const w = ridgeFit(x, y, 1e-8); return (row) => dot(row, w); } },
  { algorithm: "Ridge", label: "Ridge(alpha=1)", params: { alpha: 1 }, fit: (x, y) => { const w = ridgeFit(x, y, 1); return (row) => dot(row, w); } },
  { algorithm: "Ridge", label: "Ridge(alpha=30)", params: { alpha: 30 }, fit: (x, y) => { const w = ridgeFit(x, y, 30); return (row) => dot(row, w); } },
  { algorithm: "Lasso", label: "Lasso(alpha=0.01)", params: { alpha: 0.01 }, fit: (x, y) => { const w = lassoFit(x, y, 0.01); return (row) => dot(row, w); } },
  { algorithm: "DecisionTree", label: "Decision tree, depth 5", params: { max_depth: 5 }, fit: (x, y) => { const tree = buildTree(x, y, x.map((_, i) => i), 0, 5, 20, x[0].length); return (row) => treePredict(tree, row); } },
  { algorithm: "RandomForest", label: "Random forest, 12 trees", params: { n_estimators: 12, max_depth: 6 }, fit: (x, y) => {
    const rand = mulberry32(7);
    const trees = [];
    for (let t = 0; t < 12; t += 1) {
      const bag = Array.from({ length: x.length }, () => Math.floor(rand() * x.length));
      trees.push(buildTree(x, y, bag, 0, 6, 10, x[0].length));
    }
    return (row) => mean(trees.map((tree) => treePredict(tree, row)));
  } },
  { algorithm: "KNN", label: "k-nearest neighbours, k=7", params: { n_neighbors: 7 }, fit: (x, y) => {
    if (x.length > 2500) return null;
    return (row) => {
      const distances = x.map((other, i) => {
        let s = 0;
        for (let k = 0; k < row.length; k += 1) s += (row[k] - other[k]) ** 2;
        return [s, i];
      });
      distances.sort((a, b) => a[0] - b[0]);
      return mean(distances.slice(0, 7).map(([, i]) => y[i]));
    };
  } },
];

const CLASSIFICATION_ZOO = [
  { algorithm: "DummyClassifier", label: "majority class", params: { strategy: "most_frequent" }, fit: (x, y) => {
    const rate = mean(y);
    const cls = rate >= 0.5 ? 1 : 0;
    return () => ({ pred: cls, proba: rate });
  } },
  { algorithm: "LogisticRegression", label: "logistic, 400 steps", params: { max_iter: 400, C: 1 }, fit: (x, y) => {
    const d = x[0].length;
    const w = new Float64Array(d);
    let b = 0;
    const lr = 0.25;
    for (let it = 0; it < 400; it += 1) {
      const gw = new Float64Array(d);
      let gb = 0;
      for (let i = 0; i < x.length; i += 1) {
        const p = 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, dot(x[i], w) + b))));
        const e = p - y[i];
        gb += e;
        for (let k = 0; k < d; k += 1) gw[k] += e * x[i][k];
      }
      for (let k = 0; k < d; k += 1) w[k] -= (lr * gw[k]) / x.length;
      b -= (lr * gb) / x.length;
    }
    return (row) => {
      const p = 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, dot(row, w) + b))));
      return { pred: p >= 0.5 ? 1 : 0, proba: p };
    };
  } },
  { algorithm: "GaussianNB", label: "Gaussian naive Bayes", params: {}, fit: (x, y) => {
    const groups = [0, 1].map((cls) => {
      const rows = x.filter((_, i) => y[i] === cls);
      const mu = x[0].map((_, k) => mean(rows.map((row) => row[k])));
      const va = x[0].map((_, k) => Math.max(1e-9, std(rows.map((row) => row[k])) ** 2));
      return { mu, va, prior: Math.max(1e-9, rows.length / x.length) };
    });
    return (row) => {
      const logs = groups.map((g) => {
        let s = Math.log(g.prior);
        for (let k = 0; k < row.length; k += 1) s += -0.5 * Math.log(2 * Math.PI * g.va[k]) - ((row[k] - g.mu[k]) ** 2) / (2 * g.va[k]);
        return s;
      });
      const p = 1 / (1 + Math.exp(Math.max(-60, Math.min(60, logs[0] - logs[1]))));
      return { pred: logs[1] >= logs[0] ? 1 : 0, proba: p };
    };
  } },
  { algorithm: "DecisionTreeClassifier", label: "tree, depth 5", params: { max_depth: 5 }, fit: (x, y) => {
    const tree = buildTree(x, y, x.map((_, i) => i), 0, 5, 20, x[0].length);
    return (row) => { const p = Math.min(0.999, Math.max(0.001, treePredict(tree, row))); return { pred: p >= 0.5 ? 1 : 0, proba: p }; };
  } },
  { algorithm: "RandomForestClassifier", label: "random forest, 12 trees", params: { n_estimators: 12, max_depth: 6 }, fit: (x, y) => {
    const rand = mulberry32(7);
    const trees = [];
    for (let t = 0; t < 12; t += 1) {
      const bag = Array.from({ length: x.length }, () => Math.floor(rand() * x.length));
      trees.push(buildTree(x, y, bag, 0, 6, 10, x[0].length));
    }
    return (row) => {
      const p = Math.min(0.999, Math.max(0.001, mean(trees.map((tree) => treePredict(tree, row)))));
      return { pred: p >= 0.5 ? 1 : 0, proba: p };
    };
  } },
  { algorithm: "KNeighborsClassifier", label: "k-nearest neighbours, k=7", params: { n_neighbors: 7 }, fit: (x, y) => {
    if (x.length > 2500) return null;
    return (row) => {
      const distances = x.map((other, i) => {
        let s = 0;
        for (let k = 0; k < row.length; k += 1) s += (row[k] - other[k]) ** 2;
        return [s, i];
      });
      distances.sort((a, b) => a[0] - b[0]);
      const p = mean(distances.slice(0, 7).map(([, i]) => y[i]));
      return { pred: p >= 0.5 ? 1 : 0, proba: Math.min(0.999, Math.max(0.001, p)) };
    };
  } },
];

export const BROWSER_ZOO_SIZE = REGRESSION_ZOO.length + CLASSIFICATION_ZOO.length;

/** How many slots a run on this task will actually fill. */
export const zooSizeFor = (task) => (task === "classification" ? CLASSIFICATION_ZOO.length : REGRESSION_ZOO.length);

/* ------------------------------------------------------------------ run */

/**
 * Fit the browser zoo on one table and return the same object shape the saved
 * runs use, so every tab (matrix, profiles, leaders, catalogue) just works.
 */
export async function fitRun({ frame, target, onProgress = () => {}, name = "your table" } = {}) {
  const started = Date.now();
  const data = prepare(frame, target);
  const meta = describe(frame, `${name} · ${frame.rows.length} × ${frame.header.length}`);
  const median = data.median;

  const trainClassFor = (preds) => preds.map((v) => (v > median ? 1 : 0));
  const testClass = data.yTestClass;
  const definitions = data.task === "classification" ? CLASSIFICATION_ZOO : REGRESSION_ZOO;
  const results = [];
  let done = 0;

  for (const entry of definitions) {
    const id = `${data.task === "classification" ? "clf" : "reg"}-${String(done).padStart(3, "0")}`;
    const startedModel = performance.now();
    try {
      const predict = entry.fit(data.xTrain, data.task === "classification" ? data.yTrainClass : data.yTrain);
      if (!predict) throw new Error("too many rows for this estimator in a browser");
      let train;
      let test;
      let cm = null;
      if (data.task === "classification") {
        const rawTrain = data.xTrain.map((row) => predict(row));
        const rawTest = data.xTest.map((row) => predict(row));
        train = classificationMetrics(data.yTrainClass, rawTrain.map((v) => v.pred), rawTrain.map((v) => v.proba));
        test = classificationMetrics(testClass, rawTest.map((v) => v.pred), rawTest.map((v) => v.proba));
        cm = test.cm;
      } else {
        const predTrain = data.xTrain.map((row) => predict(row));
        const predTest = data.xTest.map((row) => predict(row));
        train = regressionMetrics(data.yTrain, predTrain, data.yTrainClass, trainClassFor(predTrain), median);
        test = regressionMetrics(data.yTest, predTest, testClass, trainClassFor(predTest), median);
        cm = test.cm;
      }
      results.push({
        slot: done,
        id,
        algorithm: entry.algorithm,
        catalog: catalogName(entry),
        label: `${entry.algorithm}(${Object.entries(entry.params).map(([k, v]) => `${k}=${v}`).join(", ") || "default"})`,
        family: data.task === "classification" ? "classification" : "regression",
        params: entry.params,
        train: train.metrics,
        test: test.metrics,
        cm,
        seconds: (performance.now() - startedModel) / 1000,
      });
    } catch (error) {
      results.push({
        slot: done, id, algorithm: entry.algorithm, catalog: catalogName(entry),
        label: `${entry.algorithm}(${entry.params ? "" : ""})`,
        family: data.task === "classification" ? "classification" : "regression",
        params: entry.params, error: String(error.message || error),
      });
    }
    done += 1;
    onProgress({ done, total: definitions.length, phase: "fitting", last: entry.algorithm });
    // let React paint the progress bar between fits
    await new Promise((resolve) => { (typeof requestAnimationFrame === "function" ? requestAnimationFrame(resolve) : setTimeout(resolve, 0)); });
  }

  return {
    id: `local_${hash(`${meta.id}:${Date.now()}`)}`,
    created: new Date().toISOString(),
    dataset: meta,
    target,
    prepared: {
      task: data.task,
      features_in: data.featuresIn,
      features_out: data.featuresOut,
      poly_degree: data.polyDegree,
      rows_train: data.rowsTrain,
      rows_test: data.rowsTest,
      target_unique: data.targetUnique,
      target_min: data.targetMin,
      target_max: data.targetMax,
    },
    metrics: METRICS,
    results,
    seconds: (Date.now() - started) / 1000,
    zoo_size: definitions.length,
    combine_keys: COMBINE_KEYS,
    schemes: SCHEMES,
    browser: true,
  };
}
