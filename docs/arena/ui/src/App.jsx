import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  applyTheme, clamp, closeness, COLOR, distance, fmt, fmtInt, fmtTight, getJSON, hasApi, heat, pad,
  getData, isStaticHost, paramText, readStoredTheme, scalesFor, schemeScores, seconds,
  standings as buildStandings,
} from "./lib.js";
import { Bars, CountUp, Distribution, Matrix, ProfileGrid, Radial, Scatter } from "./charts.jsx";
import { BROWSER_ZOO_SIZE, describe, fitRun, parseCsv, prepare, zooSizeFor } from "./browser.js";
import { isLocalRun, statesFor, taskFor, unlistedNames } from "./catalog-view.js";
import { Ico } from "./icons.jsx";
import "./theme.css";

/* ------------------------------------------------------------------ hooks */

function useCached(load, deps) {
  const [state, setState] = useState({ loading: true, data: null, error: null });
  useEffect(() => {
    let alive = true;
    setState((s) => ({ ...s, loading: true }));
    load()
      .then((data) => alive && setState({ loading: false, data, error: null }))
      .catch((error) => alive && setState({ loading: false, data: null, error: error.message }));
    return () => { alive = false; };
  }, deps);
  return state;
}

/* ------------------------------------------------------------------ chrome */

function Header({ dataset, run, job, step, total, labels, onJump, theme, onTheme }) {
  const scored = run ? run.results.filter((r) => !r.error).length : 0;
  return (
    <header className="top">
      <div className="brand">
        <span className="brand-mark">L</span>
        <span className="brand-word">LONO</span>
        <span className="brand-slash" aria-hidden="true">/</span>
        <span className="brand-sub">arena</span>
      </div>

      <div className="context">
        <span className={`chip${dataset ? " on" : ""}`}>
          <Ico name="table" size={13} />
          {dataset ? dataset.name.split("·")[0].trim() : "no table"}
        </span>
        <span className="chip">
          <Ico name="layers" size={13} />
          {fmtInt(run ? run.results.length : 1000)} slots
        </span>
        <span className={`chip${job ? " busy" : run ? " on" : ""}`}>
          <Ico name={job ? "clock" : "dot"} size={12} />
          {job
            ? `${fmtInt(job.done || 0)} / ${fmtInt(job.total || 1000)}`
            : run
              ? `${fmtInt(scored)} scored · ${seconds(run.seconds)}`
              : "idle"}
        </span>
      </div>

      <nav className="stepper" aria-label="steps">
        {Array.from({ length: total }, (_, index) => {
          const locked = !run && index > 1;
          const done = index < step;
          return (
            <button
              key={index}
              type="button"
              className={`notch${index === step ? " on" : ""}${done ? " done" : ""}`}
              title={labels[index] || `step ${index + 1}`}
              aria-label={labels[index] || `step ${index + 1}`}
              aria-current={index === step ? "step" : undefined}
              disabled={locked}
              onClick={() => !locked && onJump(index)}
            />
          );
        })}
      </nav>

      <div className="step-count">
        <b>{pad(step + 1)}</b>
        <span>/ {pad(total)}</span>
      </div>

      <button type="button" className="theme-btn" onClick={onTheme}
        aria-label={theme === "dark" ? "switch to the paper theme" : "switch to the ink theme"}
        title={theme === "dark" ? "paper theme" : "ink theme"}>
        <span className="theme-glyph" key={theme}><Ico name={theme === "dark" ? "sun" : "moon"} size={15} /></span>
      </button>

      <i className="rail" style={{ transform: `scaleX(${(step + 1) / total})` }} aria-hidden="true" />
    </header>
  );
}

function ErrorNote({ children }) {
  if (!children) return null;
  return (
    <p className="error"><Ico name="alert" size={15} />{children}</p>
  );
}

/* ------------------------------------------------------------------ loading */

function BootScreen({ label = "loading the saved run" }) {
  return (
    <div className="boot" role="status" aria-live="polite">
      <div className="boot-mark"><span className="brand-mark">L</span></div>
      <p className="boot-word">LONO <em>/ arena</em></p>
      <div className="boot-bars" aria-hidden="true">
        {Array.from({ length: 23 }, (_, i) => (
          <i key={i} style={{ animationDelay: `${i * 55}ms` }} />
        ))}
      </div>
      <p className="micro">{label}</p>
    </div>
  );
}

function Fitting({ dataset, target, job }) {
  const done = job.done || 0;
  const total = job.total || 1000;
  const pct = clamp((done / Math.max(1, total)) * 100, 0, 100);
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const id = setInterval(() => setElapsed(Math.round((Date.now() - started) / 1000)), 500);
    return () => clearInterval(id);
  }, []);

  return (
    <section className="page fitting">
      <p className="kicker"><span>02</span> fitting · {job.phase || "queued"}</p>
      <h1 className="display">Fitting <em>the field.</em></h1>
      <p className="lede">
        Every one of the thousand configurations is being fitted on this table, right now, by the
        arena server. The page will move on its own when the last slot is scored.
      </p>

      <div className="fit-card">
        <div className="fit-top">
          <div>
            <span className="micro">configurations scored</span>
            <b className="fit-count">
              {fmtInt(done)}<small> / {fmtInt(total)}</small>
            </b>
          </div>
          <dl className="fit-meta">
            <div><dt>elapsed</dt><dd>{elapsed}s</dd></div>
            <div><dt>task</dt><dd>{target ? "one target" : "—"}</dd></div>
          </dl>
        </div>

        <div className="fit-track" aria-hidden="true"><i style={{ width: `${pct}%` }} /></div>

        <div className="lanes" aria-hidden="true">
          {Array.from({ length: 32 }, (_, i) => (
            <span key={i}
              style={{ animationDelay: `${(i % 11) * 140}ms`, animationDuration: `${1.25 + (i % 6) * 0.18}s` }} />
          ))}
        </div>

        <p className="fit-foot mono">
          {dataset ? dataset.name.split("·")[0].trim() : "table"} · target {target || "—"} ·
          500 regression + 500 classification · twenty metrics each
        </p>
      </div>

      <div className="fit-steps">
        {[
          ["prepare", "standardise, expand, split 80/20"],
          ["fit", "batches of 25, three at a time"],
          ["score", "twenty columns on the hold-out"],
          ["synthesis", "all thousand, one picture"],
        ].map(([name, copy], i) => (
          <div key={name} className={`fit-step${i < 2 ? " on" : ""}`} style={{ animationDelay: `${i * 90}ms` }}>
            <span className="micro">0{i + 1}</span>
            <b>{name}</b>
            <em>{copy}</em>
          </div>
        ))}
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ 01 intake */

function StepIntake({ bundled, pick, busy, error, readOnly, onOpen, onUpload, onBrowse, onReset, catalog }) {
  const [dragging, setDragging] = useState(false);
  const input = useRef(null);
  const categories = useMemo(() => {
    const map = new Map();
    for (const entry of catalog || []) {
      if (!map.has(entry.category)) {
        map.set(entry.category, {
          name: entry.category,
          id: `cat-block-${map.size}`,
          entries: [],
        });
      }
      map.get(entry.category).entries.push(entry);
    }
    // The list's own order, not size order: the shelf, the chips and the block
    // below all read the catalogue in the order it was written.
    return [...map.values()].map((row) => {
      const implemented = row.entries.filter(
        (entry) => entry.state === "scored" || entry.state === "available",
      ).length;
      return { ...row, total: row.entries.length, implemented };
    });
  }, [catalog]);
  const implemented = categories.reduce((sum, row) => sum + row.implemented, 0);
  // The shelf reads the catalogue rather than trusting a sentence: if the list or
  // a state changes, the numbers on the landing page change with it.
  const shelfStats = useMemo(() => {
    if (!catalog || !catalog.length) {
      return [["1,000", "named algorithms"], ["19", "categories"], ["20", "metric columns"], ["1", "table you bring"]];
    }
    return [
      [fmtInt(catalog.length), "named algorithms"],
      [String(categories.length), "categories"],
      ["20", "metric columns"],
      ["1", "table you bring"],
    ];
  }, [catalog, categories]);
  const drop = useCallback((event) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) onUpload(file);
  }, [onUpload]);

  return (
    <section className="page intake">
      <p className="kicker"><span>01</span> intake</p>
      <h1 className="display">
        Start with <em>a table,</em><br />not a hunch.
      </h1>
      <p className="lede">
        One numeric table and the column to predict. Every score on the twenty steps ahead is
        fitted {readOnly ? "right here, in this tab, from this file. Nothing is uploaded anywhere." : "on the server from this file, and the whole run comes back here."}
      </p>

      <div className="shelf">
        <div className="shelf-stats">
          {shelfStats.map(([value, label], index) => (
            <div key={label} className="shelf-stat" style={{ animationDelay: `${index * 70}ms` }}>
              <b>{value}</b>
              <span>{label}</span>
            </div>
          ))}
        </div>
        <button type="button" className="btn ghost shelf-go" onClick={onBrowse}>
          browse the 1,000 <Ico name="right" size={14} />
        </button>
      </div>

      {categories.length > 0 && (
        <div className="cat-strip" aria-label="the nineteen categories">
          <span className="cat-strip-label">nineteen categories</span>
          {categories.map((category, index) => (
            <button key={category.name} type="button" className="cat-chip"
              onClick={() => {
                const node = document.getElementById(category.id);
                if (node) {
                  node.scrollIntoView({ behavior: "smooth", block: "center" });
                  node.focus({ preventScroll: true });
                }
              }}
              style={{ animationDelay: `${Math.min(index, 18) * 24}ms` }}>
              <b>{category.total}</b>{category.name}
            </button>
          ))}
        </div>
      )}

      <div className="intake-grid">
        <div
          className={`drop${dragging ? " hot" : ""}${busy ? " busy" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={drop}
          onClick={() => input.current && input.current.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === "Enter" && input.current && input.current.click()}
        >
          <span className="drop-icon"><Ico name="upload" size={30} /></span>
          <div>
            <b>{busy ? "Reading the file…" : "Drop a CSV"}</b>
            <span>or click to choose · one header row · numeric · 6 rows minimum</span>
          </div>
          <span className="drop-foot">parsed locally · never sent</span>
          <input ref={input} type="file" accept=".csv,text/csv" hidden
            onChange={(e) => e.target.files[0] && onUpload(e.target.files[0])} />
        </div>

        <div className="bundled">
          <span className="micro">or start from the notebook&apos;s own recipe</span>
          {(bundled || []).map((item) => (
            <button key={item.id} type="button" className={`pick${pick === "synthetic" ? " on" : ""}`}
              onClick={() => onOpen(item)}>
              <span className="pick-tag">notebook recipe</span>
              <b>randn(1000, 5)</b>
              <span className="pick-meta">
                {fmtInt(item.rows)} rows · {Math.max(1, (item.candidates || []).length - 1)} features ·
                {" "}target <code>{item.candidates[item.candidates.length - 1]}</code>
              </span>
              <span className="pick-go"><Ico name="right" size={15} /></span>
            </button>
          ))}
          {!(bundled || []).length && <span className="micro">loading the recipe…</span>}
        </div>
      </div>

      <ErrorNote>{error}</ErrorNote>
      {error && (
        <div className="error-actions">
          <button type="button" className="btn ghost" onClick={onReset}>
            <Ico name="left" size={14} /> back
          </button>
          <button type="button" className="btn" onClick={() => { onReset(); input.current && input.current.click(); }}>
            <Ico name="upload" size={14} /> choose another file
          </button>
        </div>
      )}

      <div className="protocol">
        <div>
          <span className="micro">01 / fit</span>
          <b>1,000 slots, 2 families</b>
          <em>
            500 regression · 500 classification configurations, built from the estimators that
            have an implementation here
          </em>
        </div>
        <div>
          <span className="micro">02 / score</span>
          <b>20 metrics, same split</b>
          <em>16 columns from the notebook · 4 added and labelled</em>
        </div>
        <div>
          <span className="micro">03 / judge</span>
          <b>closest to target</b>
          <em>|test − target| — the notebook's rule, never the highest number</em>
        </div>
      </div>

      {categories.length > 0 && (
        <section className="catalog-inline" aria-labelledby="catalogue-heading">
          <div className="panel-head">
            <h3 id="catalogue-heading">
              {fmtInt(catalog ? catalog.length : 1000)} named algorithms, {categories.length} categories
            </h3>
            <span className="micro">
              {fmtInt(implemented)} of them run on one numeric table · every one is a published method
            </span>
          </div>
          <p className="catalog-lede">
            The whole list, on this page, in all {categories.length} categories — nothing behind a tab.
            Nothing is locked: each name carries the kind of data it learns from, and the one-table runs
            draw only from the {fmtInt(implemented)} names that have a fit on a numeric table.
          </p>
          <div className="cat-blocks">
            {categories.map((category) => (
              <div className="cat-block" id={category.id} key={category.name} tabIndex={-1}>
                <div className="cat-block-head">
                  <span className="cb-name">{category.name}</span>
                  <span className="cb-meta">{fmtInt(category.total)} names</span>
                </div>
                <ul className="cat-names">
                  {category.entries.map((entry) => (
                    <li
                      key={entry.n}
                      className="cat-name"
                      title={`${entry.name} — learns from ${taskFor(entry)}`}
                    >
                      {entry.name}
                      <span className="task">{taskFor(entry)}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </section>
      )}
    </section>
  );
}

/* ------------------------------------------------------------------ 02 confirm */

function StepConfirm({ dataset, target, onTarget, prepared, cached, onRun, onCached, running, job, error, readOnly, onBack }) {
  if (!dataset) {
    return (
      <section className="page confirm">
        <div className="back-row">
          <button type="button" className="btn ghost" onClick={onBack}>
            <Ico name="left" size={15} /> back to the file
          </button>
        </div>
        <p className="muted">Pick a table first.</p>
      </section>
    );
  }
  const candidates = dataset.candidates || [];
  const hasCached = cached && cached.results ? cached : null;
  // In the static build the run is a smaller browser zoo; say how many it will fit.
  const zooSize = prepared && prepared.task ? zooSizeFor(prepared.task) : BROWSER_ZOO_SIZE;

  return (
    <section className="page confirm">
      <div className="back-row">
        <button type="button" className="btn ghost" onClick={onBack}>
          <Ico name="left" size={15} /> back to the file
        </button>
      </div>
      <p className="kicker"><span>02</span> confirm</p>
      <h1 className="display">Confirm the <em>split.</em></h1>
      <p className="lede">
        Hold out a fifth of the rows, standardise every feature, expand small tables with
        degree-2 interactions, then binarise the target at the training median for the
        classification columns. Same recipe the notebook uses.
      </p>

      <div className="confirm-grid">
        <article className="panel target-panel">
          <header>
            <span className="micro">target column</span>
            <em>{dataset.rows} rows · {dataset.numericFeatures} numeric</em>
          </header>
          <div className="targets">
            {candidates.map((column) => (
              <button key={column} type="button" className={`target${target === column ? " on" : ""}`}
                onClick={() => onTarget(column)}>
                <i className="radio" />
                <span>{column}</span>
                <em>{column === candidates[candidates.length - 1] ? "likely target" : "feature"}</em>
              </button>
            ))}
          </div>
        </article>

        <article className="panel prepared-panel">
          <header>
            <span className="micro">prepared</span>
            <em>{prepared ? prepared.task : "pick a target"}</em>
          </header>
          {prepared ? (
            <dl className="stats">
              <div><dt>features in</dt><dd>{prepared.features_in}</dd></div>
              <div><dt>after expansion</dt><dd>{prepared.features_out}</dd></div>
              <div><dt>train rows</dt><dd>{prepared.rows_train}</dd></div>
              <div><dt>test rows</dt><dd>{prepared.rows_test}</dd></div>
              <div><dt>poly degree</dt><dd>{prepared.poly_degree}</dd></div>
              <div><dt>task</dt><dd className="word">{prepared.task}</dd></div>
            </dl>
          ) : (
            <p className="muted compact">Choose the column to predict; the split is computed from it.</p>
          )}
        </article>

        <article className="panel recipe-panel">
          <header><span className="micro">the recipe</span><em>unchanged from the notebook</em></header>
          <ol className="recipe">
            <li><b>80 / 20</b><span>one stratified-free hold-out, seed 42</span></li>
            <li><b>standardise</b><span>z-score fitted on the training rows only</span></li>
            <li><b>degree 2</b><span>interactions when the table has eight features or fewer</span></li>
            <li><b>binarise</b><span>classification columns use the training median as the cut</span></li>
          </ol>
        </article>
      </div>

      <div className="actionbar">
        <div className="action-text">
          <b>{hasCached ? "This table already has a finished run" : target ? (readOnly ? `Ready to fit ${zooSize} models in this tab` : "Ready to fit 1,000 configurations") : "Pick a target column"}</b>
          <span>
            {hasCached
              ? `${fmtInt(hasCached.results.filter((r) => !r.error).length)} of ${fmtInt(hasCached.results.length)} configurations scored · saved on disk`
              : readOnly
                ? `${zooSize} estimators · twenty metric columns · nothing leaves this tab`
                : "500 regression + 500 classification · twenty metrics each"}
          </span>
        </div>
        {hasCached ? (
          <div className="actions">
            <button type="button" className="btn ghost" onClick={onRun} disabled={!target || running}>
              <Ico name="play" size={14} />{" "}
              {readOnly ? `fit ${zooSize} models here` : "re-fit from scratch"}
            </button>
            <button type="button" className="btn" onClick={onCached}>
              open the saved run <Ico name="right" size={15} />
            </button>
          </div>
        ) : (
          <button type="button" className="btn big" onClick={onRun} disabled={!target || running}>
            <Ico name="play" size={15} />{" "}
            {running ? "fitting…" : readOnly ? `fit ${zooSize} models here` : "fit 1,000 configurations"}
          </button>
        )}
      </div>

      {job && (
        <div className="job">
          <div className="job-track"><i style={{ width: `${((job.done || 0) / Math.max(1, job.total || 1000)) * 100}%` }} /></div>
          <span className="mono">{fmtInt(job.done || 0)} / {fmtInt(job.total || 1000)} · {job.phase}</span>
        </div>
      )}
      <ErrorNote>{error}</ErrorNote>
    </section>
  );
}

/* ------------------------------------------------------------------ metric steps */

function LeaderRow({ row, rank, metric, bestDistance, onOpen, isBest }) {
  const delay = `${Math.min(rank - 1, 34) * 14}ms`;
  if (row.error) {
    return (
      <div className="lrow failed" style={{ animationDelay: delay }}>
        <span className="rank">{pad(rank)}</span>
        <span className="who"><b>{row.algorithm}</b><em>{paramText(row.params)}</em></span>
        <span className="why">could not fit · {row.reason || row.error}</span>
      </div>
    );
  }
  const value = row.test ? row.test[metric.key] : null;
  const train = row.train ? row.train[metric.key] : null;
  const gap = Number.isFinite(value) && Number.isFinite(train) ? value - train : null;
  const d = distance(metric, value);
  const bar = Number.isFinite(d) && bestDistance > 0 ? clamp(d / bestDistance, 0, 1) : 0;
  return (
    <button type="button" className={`lrow${isBest ? " best" : ""}`} onClick={() => onOpen(row)}
      aria-label={`${row.algorithm} ${paramText(row.params)} — ${metric.label} ${fmtTight(value)}`}
      style={{ animationDelay: delay }}>
      <span className="rank">{pad(rank)}</span>
      <span className="who">
        <b><span>{row.algorithm}</span><i className="fam">{row.family === "regression" ? "reg" : "cls"}</i></b>
        <em>{paramText(row.params)}</em>
      </span>
      <span className="num mono">{fmtTight(train)}</span>
      <span className="num mono strong">{fmtTight(value)}</span>
      <span className={`num mono gap${gap > 0 ? " up" : gap < 0 ? " down" : ""}`}>
        {gap === null ? "—" : `${gap >= 0 ? "+" : "−"}${fmtTight(Math.abs(gap))}`}
      </span>
      <span className="dist-cell">
        <i style={{ width: `${Math.max(2, bar * 100)}%` }} />
        <b className="mono">{Number.isFinite(d) ? fmtTight(d) : "—"}</b>
      </span>
      <span className="go"><Ico name="right" size={14} /></span>
    </button>
  );
}

function MetricStep({ run, index, onOpen, onNext, onPrev }) {
  const metric = run.metrics[index];
  const [sort, setSort] = useState("close");
  const [family, setFamily] = useState("all");
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(40);

  const rows = useMemo(() => run.results.filter((r) => !r.error), [run]);
  const failures = useMemo(() => run.results.filter((r) => r.error), [run]);

  const winner = useMemo(() => {
    let best = null;
    for (const row of rows) {
      const value = row.test && row.test[metric.key];
      if (!Number.isFinite(value)) continue;
      const d = Math.abs(value - metric.target);
      if (!best || d < best.d) best = { row, d };
    }
    return best;
  }, [rows, metric]);

  const filtered = useMemo(() => {
    let list = rows.slice();
    if (family !== "all") list = list.filter((r) => r.family === family);
    if (search.trim()) {
      const needle = search.trim().toLowerCase();
      list = list.filter((r) => `${r.algorithm} ${r.label}`.toLowerCase().includes(needle));
    }
    if (sort === "close") {
      list.sort((a, b) => distance(metric, a.test && a.test[metric.key]) - distance(metric, b.test && b.test[metric.key]));
    } else {
      list.sort((a, b) => (b.test?.[metric.key] ?? -Infinity) - (a.test?.[metric.key] ?? -Infinity));
    }
    return list;
  }, [rows, family, search, sort, metric]);

  const visible = filtered.slice(0, limit);
  const worst = visible.reduce((max, row) => Math.max(max, distance(metric, row.test && row.test[metric.key])), 1e-9);
  const scored = rows.filter((r) => Number.isFinite(r.test?.[metric.key])).length;
  const reg = rows.filter((r) => r.family === "regression" && Number.isFinite(r.test?.[metric.key])).length;
  const cls = rows.filter((r) => r.family === "classification" && Number.isFinite(r.test?.[metric.key])).length;
  const scale = useMemo(() => {
    const ds = rows.map((r) => distance(metric, r.test && r.test[metric.key])).filter(Number.isFinite).sort((a, b) => a - b);
    return Math.max(1e-9, ds[Math.floor(ds.length * 0.9)] || ds[ds.length - 1] || 1);
  }, [rows, metric]);

  return (
    <section className="page metric" key={metric.key}>
      <div className="metric-head">
        <div>
          <p className="kicker">
            <span>{pad(index + 3)}</span> metric {pad(index + 1)} of 20
            {metric.section ? ` · Lono.ipynb §${metric.section}` : " · added column"}
          </p>
          <h1 className="display metric-title">
            {metric.label}
            <span className="target-tag">target {fmt(metric.target, 3)}</span>
          </h1>
        </div>
        <div className="formula">
          <span className="micro">{metric.source === "notebook" ? "notebook column" : "added column"}</span>
          <code>{metric.formula}</code>
        </div>
      </div>

      <div className="verdict-grid">
        <article className="winner">
          <span className="tag"><Ico name="trophy" size={13} /> closest to target</span>
          <h2>{winner ? winner.row.algorithm : "no model scored"}</h2>
          <p className="params mono">{winner ? paramText(winner.row.params) : "—"}</p>
          <div className="big-number">
            <CountUp value={winner ? winner.row.test[metric.key] : NaN} digits={4} className="value" />
            <span className="unit">test</span>
          </div>
          <dl className="winner-facts">
            <div><dt>distance</dt><dd className="mono">{winner ? fmtTight(winner.d) : "—"}</dd></div>
            <div><dt>train</dt><dd className="mono">{winner ? fmtTight(winner.row.train[metric.key]) : "—"}</dd></div>
            <div><dt>gap</dt><dd className="mono">{winner ? fmtTight(winner.row.test[metric.key] - winner.row.train[metric.key]) : "—"}</dd></div>
          </dl>
          <Radial ratio={winner ? closeness(metric, winner.row.test[metric.key], scale) : 0} label="closeness" />
        </article>

        <article className="field">
          <header>
            <span className="micro">the field</span>
            <em className="mono">{fmtInt(scored)} scored · {fmtInt(reg)} reg / {fmtInt(cls)} cls</em>
          </header>
          <Distribution
            rows={rows.map((row) => ({ family: row.family, value: row.test ? row.test[metric.key] : null }))}
            target={metric.target}
            winner={winner ? winner.row.test[metric.key] : NaN}
          />
        </article>
      </div>

      <div className="board">
        <div className="board-head">
          <h3>Leaderboard <span className="count">{fmtInt(filtered.length)}</span></h3>
          <div className="seg" role="tablist" aria-label="ranking rule">
            <button type="button" className={sort === "close" ? "on" : ""} onClick={() => setSort("close")}>closest to target</button>
            <button type="button" className={sort === "score" ? "on" : ""} onClick={() => setSort("score")}>highest score</button>
          </div>
        </div>

        <div className="board-tools">
          <div className="chips">
            {[["all", "all"], ["regression", "regression"], ["classification", "classification"]].map(([key, label]) => (
              <button key={key} type="button" className={`pill${family === key ? " on" : ""}`} onClick={() => setFamily(key)}>
                {label}
              </button>
            ))}
          </div>
          <label className="search">
            <Ico name="search" size={13} />
            <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="algorithm or parameter" />
          </label>
        </div>

        <div className="bhead" role="row">
          <span>#</span><span>model</span><span>train</span><span>test</span><span>gap</span><span>|test − target|</span><span />
        </div>
        <div className="brows">
          {visible.map((row, i) => (
            <LeaderRow key={row.id} row={row} rank={i + 1} metric={metric} bestDistance={worst}
              isBest={i === 0 && sort === "close"} onOpen={onOpen} />
          ))}
          {!visible.length && <p className="muted pad">Nothing matches that filter.</p>}
        </div>
        {filtered.length > limit && (
          <button type="button" className="more" onClick={() => setLimit(limit + 80)}>
            show {Math.min(80, filtered.length - limit)} more
          </button>
        )}

        <p className="board-note">
          {fmtInt(scored)} scored for {metric.label}
          {scored < rows.length && ` · ${fmtInt(rows.length - scored)} belong to the other family`}
          {failures.length > 0 && ` · ${failures.length} could not fit`}
          {sort === "close" ? " · winner is the smallest |test − target|" : " · this order is only for reading; the rule stays distance"}
        </p>
      </div>

      <nav className="step-nav">
        <button type="button" className="btn ghost" onClick={onPrev}>
          <Ico name="left" size={15} /> previous
        </button>
        <span className="micro">{index + 1} / 20</span>
        <button type="button" className="btn" onClick={onNext}>
          next metric <Ico name="right" size={15} />
        </button>
      </nav>
    </section>
  );
}

/* ------------------------------------------------------------------ 23 synthesis */

function Tiles({ run, scoreboard, errors }) {
  const best = scoreboard[0];
  return (
    <div className="tiles">
      <div className="tile accent" style={{ animationDelay: "0ms" }}>
        <span className="micro">highest mean standing</span>
        <b>{best ? best.algorithm : "—"}</b>
        <em className="mono">{best ? paramText(best.params) : ""}</em>
      </div>
      <div className="tile" style={{ animationDelay: "70ms" }}>
        <span className="micro">scored</span>
        <b>{fmtInt(run.results.length - errors.length)}<small> / {fmtInt(run.results.length)}</small></b>
        <em>failed slots stay visible, never scored</em>
      </div>
      <div className="tile" style={{ animationDelay: "140ms" }}>
        <span className="micro">fit time</span>
        <b>{seconds(run.seconds)}</b>
        <em>{run.prepared.rows_train} train · {run.prepared.rows_test} test rows</em>
      </div>
      <div className="tile" style={{ animationDelay: "210ms" }}>
        <span className="micro">could not fit</span>
        <b className={errors.length ? "warn" : ""}>{fmtInt(errors.length)}</b>
        <em>{errors.length ? "reason printed on each row" : "every configuration fitted"}</em>
      </div>
    </div>
  );
}

function MatrixTab({ scoreboard, metrics, ranks, onOpen }) {
  const [show, setShow] = useState(30);
  return (
    <>
      <div className="panel-head">
        <h3>Twenty metrics, side by side</h3>
        <span className="micro">sorted by mean standing · click a row for its profile</span>
      </div>
      <Matrix rows={scoreboard.slice(0, show)} metrics={metrics} ranks={ranks} onPick={onOpen} />
      <div className="legend">
        <span><i style={{ background: heat(0) }} />worst in column</span>
        <span><i style={{ background: heat(0.65) }} />median</span>
        <span><i style={{ background: heat(1) }} />best in column</span>
        <span><i className="diamond" />added column</span>
        <span className="spacer" />
        {show < scoreboard.length && (
          <button type="button" className="btn tiny" onClick={() => setShow(show + 30)}>30 more rows</button>
        )}
      </div>
      <p className="note">
        <Ico name="info" size={14} />
        Colour is the column's own percentile, so the eye can compare twenty
        different scales. The twenty step leaderboards still rank by the raw
        <code> |test − target|</code>.
      </p>
    </>
  );
}

function LeadersTab({ run, scoreboard, standings, errors }) {
  const algos = useMemo(() => {
    const map = new Map();
    for (const row of scoreboard) {
      const entry = map.get(row.algorithm) || { label: row.algorithm, best: -1, count: 0 };
      entry.best = Math.max(entry.best, standings.mean.get(row.id) || 0);
      entry.count += 1;
      map.set(row.algorithm, entry);
    }
    return [...map.values()].sort((a, b) => b.best - a.best);
  }, [scoreboard, standings]);

  const schemes = useMemo(() => schemeScores(run), [run]);

  return (
    <>
      <div className="panel-head">
        <h3>Best standing per algorithm</h3>
        <span className="micro">mean percentile over the metrics that configuration was scored on</span>
      </div>
      <Bars rows={algos.slice(0, 18).map((a) => ({ label: a.label, value: a.best }))} />

      <div className="panel-head schemes-head">
        <h3>The notebook&apos;s seven weighting schemes</h3>
        <span className="micro">
          section 17 &middot; weighted score over {schemes.scored} configurations, highest wins
        </span>
      </div>
      <div className="schemes">
        <div className="scheme-head">
          <span>scheme</span><span>winner</span><span>score</span><span>weights</span>
        </div>
        {schemes.winners.map((row) => (
          <div className="scheme-row" key={row.name}>
            <span className="sname">{row.name.replace(/_/g, " ")}</span>
            <span className="swho"><b>{row.algorithm}</b><em>{paramText(run.results.find((r) => r.id === row.id)?.params || {})}</em></span>
            <span className="sscore mono">{row.score.toFixed(4)}</span>
            <span className="sweights">
              {(run.schemes[row.name] ? Object.entries(run.schemes[row.name]) : [])
                .sort((a, b) => b[1] - a[1])
                .map(([key, weight]) => `${key} ${Math.round(weight * 100)}%`)
                .join(" · ")}
            </span>
          </div>
        ))}
      </div>
      <p className="note">
        <Ico name="info" size={14} />
        Every scheme is scored exactly as cell 46 normalises it: <b>MAE</b> and <b>MSE</b> become
        1/(1 + v/0.01), <b>Kurtosis</b> 1 − |v − 3|/3, <b>Skewness</b> 1 − |v − 0|, and the rest
        are v / reference. Section 17 calls its first column &quot;Accuracy&quot; but fills it with
        <code> stats.pearsonr(y_true, y_pred)</code>; this page keeps the accuracy it already shows
        in the twenty-column table, so the two differ for regression rows. The ranking below is a
        rank sum, not this weighted score &mdash; the two are shown side by side on purpose.
      </p>

      {errors.length > 0 && (
        <details className="fails">
          <summary>{errors.length} configurations could not fit this table</summary>
          <ul>
            {errors.slice(0, 12).map((e) => (
              <li key={e.id}><code>{e.label}</code><span>{e.reason || e.error}</span></li>
            ))}
          </ul>
        </details>
      )}
    </>
  );
}

// A browser run has no catalogue file of its own; `catalog-view.js` derives its
// states from the shipped list, so the static page never asks for
// ``./data/catalog-local_*.json`` and never logs a 404.
function CatalogTab({ run }) {
  const local = isLocalRun(run.id);
  const catalog = useCached(
    () => (local
      ? getData("/api/catalog", "./data/catalog-synthetic.json")
      : getData(`/api/catalog?run=${run.id}`, `./data/catalog-${run.id}.json`)),
    [run.id],
  );
  const [category, setCategory] = useState("all");
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(120);
  const [perCategory, setPerCategory] = useState(8);

  const all = useMemo(
    () => statesFor(catalog.data ? catalog.data.entries : [], run, local),
    [catalog.data, local, run],
  );
  const unlisted = useMemo(
    () => unlistedNames(all, run, local, catalog.data && catalog.data.unlisted),
    [all, run, local, catalog.data],
  );
  // Names on the source list that this repository can actually fit on a table.
  const fitted = useMemo(
    () => all.filter((entry) => entry.state === "scored" || entry.state === "available").length,
    [all],
  );

  const categories = useMemo(() => {
    const map = new Map();
    for (const entry of all) {
      const row = map.get(entry.category) || { name: entry.category, total: 0 };
      row.total += 1;
      map.set(entry.category, row);
    }
    return [...map.values()].sort((a, b) => b.total - a.total);
  }, [all]);

  const current = categories.find((item) => item.name === category) || null;

  const entries = all
    .filter((entry) => category === "all" || entry.category === category)
    .filter((entry) => !search.trim() || entry.name.toLowerCase().includes(search.trim().toLowerCase()));

  const choose = (nextCategory) => {
    setCategory(nextCategory);
    setLimit(120);
    setPerCategory(8);
  };

  // Every category is on screen at once: with no filter narrowing the list, each
  // section opens with a few names and its own count, so all nineteen are seen
  // without scrolling past the first two.
  const grouped = category === "all" && !search.trim();
  const groups = useMemo(() => {
    const map = new Map();
    for (const entry of entries) {
      if (!map.has(entry.category)) map.set(entry.category, []);
      map.get(entry.category).push(entry);
    }
    return [...map.entries()].map(([name, list]) => ({
      name,
      list,
      total: (categories.find((item) => item.name === name) || {}).total || list.length,
    }));
  }, [entries, categories]);

  const rowFor = (entry, index) => (
    <div className="cat-row" key={entry.n}
      style={{ animationDelay: `${Math.min(index, 40) * 10}ms` }}>
      <span className="n mono">{pad(entry.n)}</span>
      <span className="nm">{entry.name}</span>
      <span className="cat">{entry.category}</span>
      <span className="task">{taskFor(entry)}</span>
    </div>
  );

  const morePerCategory = groups.some((item) => item.list.length > perCategory);

  return (
    <>
      <div className="panel-head">
        <h3>1,000 algorithms, {categories.length || 19} categories</h3>
        <span className="micro">
          {catalog.data
            ? `${fmtInt(all.length || 1000)} names · every one tagged with the data it learns from`
            : "loading the catalogue…"}
        </span>
      </div>
      <p className="catalog-lede">
        The list is the source, not the zoo: one thousand named algorithms across nineteen
        categories, every one of them a real published method. Nothing here is locked — pick a
        category, or search the whole list. The tag on each row says what the method learns from.
      </p>

      <div className="cat-cards">
        <button type="button" className={`cat-card all${category === "all" ? " on" : ""}`}
          onClick={() => choose("all")} style={{ animationDelay: "0ms" }}>
          <span className="cc-name">All nineteen categories</span>
          <span className="cc-count"><b>{fmtInt(all.length || 1000)}</b><small>names</small></span>
          <span className="cc-meta">one list, nineteen tags</span>
        </button>
        {categories.map((item, index) => (
          <button type="button" key={item.name}
            className={`cat-card${category === item.name ? " on" : ""}`}
            onClick={() => choose(item.name)}
            style={{ animationDelay: `${Math.min(index, 18) * 22}ms` }}>
            <span className="cc-name">{item.name}</span>
            <span className="cc-count"><b>{item.total}</b><small>names</small></span>
            <span className="cc-meta">{taskFor({ category: item.name })}</span>
          </button>
        ))}
      </div>

      <div className="board-tools catalog-tools">
        <div className="chips">
          <button type="button" className={`pill${category === "all" ? " on" : ""}`}
            onClick={() => choose("all")}>
            all {fmtInt(1000)}
          </button>
        </div>
        <label className="search">
          <Ico name="search" size={13} />
          <input value={search} onChange={(e) => { setSearch(e.target.value); setLimit(120); }}
            placeholder="search 1,000 algorithms" />
        </label>
      </div>

      <div className="cat-scope">
        <span className="micro">
          {current ? `${current.name} · ${fmtInt(current.total)} names` : "all nineteen categories"}
          {" · "}
          {grouped
            ? `previewing ${perCategory} per category · ${fmtInt(entries.length)} in this filter`
            : `${fmtInt(entries.length)} shown`}
        </span>
        {category !== "all" && (
          <button type="button" className="link-btn" onClick={() => choose("all")}>
            clear category <Ico name="close" size={11} />
          </button>
        )}
      </div>

      <div className="catalog">
        <div className="cat-head">
          <span>#</span><span>algorithm</span><span>category</span><span>data it learns from</span>
        </div>
        {grouped ? (
          <>
            {groups.map((item) => (
              <div key={item.name}>
                <div className="cat-group">
                  <span>{item.name}</span>
                  <small>{fmtInt(item.total)} names</small>
                </div>
                {item.list.slice(0, perCategory).map((entry, index) => rowFor(entry, index))}
              </div>
            ))}
            {morePerCategory && (
              <button type="button" className="more" onClick={() => setPerCategory(perCategory + 12)}>
                show {perCategory + 12} names in every category
              </button>
            )}
          </>
        ) : (
          <>
            {entries.slice(0, limit).map((entry, index) => rowFor(entry, index))}
            {entries.length > limit && (
              <button type="button" className="more" onClick={() => setLimit(limit + 200)}>
                show {Math.min(200, entries.length - limit)} more
              </button>
            )}
          </>
        )}
        {!entries.length && catalog.data && (
          <p className="muted pad">Nothing matches that category and search.</p>
        )}
      </div>

      {unlisted.length > 0 && (
        <div className="catalog cat-outside">
          <div className="cat-group">
            <span>fitted here, not in the thousand-name list</span>
            <small>{unlisted.length} names · scored, never invented</small>
          </div>
          {unlisted.map((name) => (
            <div className="cat-row" key={name}>
              <span className="n mono">—</span>
              <span className="nm">{name}</span>
              <span className="cat">outside the list</span>
              <span className="task">numeric table</span>
            </div>
          ))}
        </div>
      )}

      <p className="note">
        <Ico name="info" size={14} />
        All <b>{fmtInt(all.length)}</b> names come from the source list, in{" "}
        <b>{categories.length}</b> categories, and the tag on each row is the kind of data that
        method learns from. The arena&apos;s thousand slots are a different set: 500 regression and
        500 classification configurations, expanded from the estimator implementations in this
        repository, so <b>{fmtInt(fitted)}</b> of the names here have a fit on one numeric table
        and the rest name a kind of data this page does not take.{" "}
        {unlisted.length
          ? `${unlisted.length} fitted names (${unlisted.join(", ")}) are not on the list at all; they are still scored and sit in their own group above.`
          : "Every fitted name here is on the list."}
      </p>
    </>
  );
}

function Final({ run, metrics, standings, trainStandings, scoreboard, errors, onOpen, onRestart, initialTab }) {
  const [tab, setTab] = useState(initialTab || "matrix");
  useEffect(() => { if (initialTab) setTab(initialTab); }, [initialTab]);
  const [modelId, setModelId] = useState(scoreboard[0] ? scoreboard[0].id : null);
  const model = run.results.find((r) => r.id === modelId) || scoreboard[0];

  const points = scoreboard.map((row, index) => ({
    x: trainStandings.mean.get(row.id) || 0,
    y: standings.mean.get(row.id) || 0,
    label: row.label,
    top: index < 10,
    family: row.family,
  }));

  return (
    <section className="page final">
      <p className="kicker"><span>23</span> synthesis · all {fmtInt(run.results.length)} slots</p>
      <h1 className="display">Every model, <em>one picture.</em></h1>
      <p className="lede">
        The notebook scores one metric at a time. This page keeps all twenty beside each other,
        so a configuration that is excellent in one column cannot hide a bad one behind an average.
      </p>

      <Tiles run={run} scoreboard={scoreboard} errors={errors} />

      <div className="tabs" role="tablist">
        {[["matrix", "matrix", "grid"], ["profiles", "profiles", "spark"], ["scatter", "train / test", "dot"], ["leaders", "leaders", "trophy"], ["catalog", "catalogue", "layers"]].map(([key, label, icon]) => (
          <button key={key} type="button" role="tab" aria-selected={tab === key}
            className={`tab${tab === key ? " on" : ""}`} onClick={() => setTab(key)}>
            <Ico name={icon} size={14} />{label}
          </button>
        ))}
      </div>

      <div className="tab-body" key={tab}>
        {tab === "matrix" && (
          <MatrixTab scoreboard={scoreboard} metrics={metrics} ranks={standings} onOpen={onOpen} />
        )}

        {tab === "profiles" && (
          <>
            <div className="panel-head">
              <h3>Twenty profiles · {model ? model.algorithm : ""}</h3>
              <label className="select">
                <select value={modelId || ""} onChange={(e) => setModelId(e.target.value)}>
                  {scoreboard.slice(0, 160).map((row) => (
                    <option key={row.id} value={row.id}>{row.label}</option>
                  ))}
                </select>
                <Ico name="chevron" size={14} />
              </label>
            </div>
            {model && <ProfileGrid model={model} metrics={metrics} run={run} />}
            <p className="note">
              <Ico name="info" size={14} />
              Each panel is a different metric: the bars are this run, the dashed line is the
              notebook target, the dot is {model ? model.algorithm : "the model"}. No target is
              rescaled to make anyone look good.
            </p>
          </>
        )}

        {tab === "scatter" && (
          <>
            <div className="panel-head">
              <h3>Does the training score survive the hold-out?</h3>
              <span className="micro">one dot per configuration · the diagonal is equal train and test</span>
            </div>
            <Scatter points={points} />
            <div className="legend">
              <span><i style={{ background: COLOR.teal }} />regression</span>
              <span><i style={{ background: COLOR.gold }} />classification</span>
              <span className="spacer" />
              <span className="micro">below the diagonal: it overfits</span>
            </div>
          </>
        )}

        {tab === "leaders" && <LeadersTab run={run} scoreboard={scoreboard} standings={standings} errors={errors} />}
        {tab === "catalog" && <CatalogTab run={run} />}
      </div>

      <div className="final-actions">
        <button type="button" className="btn ghost" onClick={() => exportRun(run)}>
          <Ico name="download" size={14} /> export run JSON
        </button>
        <button type="button" className="btn ghost" onClick={onRestart}>
          <Ico name="left" size={14} /> another table
        </button>
        <span className="micro">{run.dataset.name} · target {run.target} · {run.created}</span>
      </div>
    </section>
  );
}

function exportRun(run) {
  const blob = new Blob([JSON.stringify(run, null, 1)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `lono-run-${run.id}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 4000);
}

/* ------------------------------------------------------------------ drawer */

function Drawer({ model, metrics, scales, onClose }) {
  useEffect(() => {
    if (!model) return undefined;
    const onKey = (event) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [model, onClose]);

  if (!model) return null;
  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label={`profile of ${model.algorithm}`}>
        <header>
          <div>
            <span className="micro">{model.id.toUpperCase()} · {model.family}</span>
            <h2>{model.algorithm}</h2>
            <p className="mono params">{paramText(model.params)}</p>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="close"><Ico name="close" /></button>
        </header>

        <div className="drawer-body">
          <div className="metric-list">
            {metrics.map((metric, index) => {
              const value = model.test ? model.test[metric.key] : null;
              const train = model.train ? model.train[metric.key] : null;
              const q = closennessSafe(metric, value, scales[metric.key]);
              return (
                <div className={`mrow${q === null ? " na" : ""}`} key={metric.key}
                  style={{ animationDelay: `${Math.min(index, 19) * 18}ms` }}>
                  <span className="nm">
                    {metric.label}
                    {metric.source !== "notebook" && <b className="add">added</b>}
                  </span>
                  <span className="bar">
                    <i style={{ width: q === null ? 0 : `${Math.max(3, q * 100)}%`, background: q === null ? "transparent" : heat(q) }} />
                  </span>
                  <span className="v mono">{Number.isFinite(value) ? fmtTight(value) : "not scored"}</span>
                  <span className="t micro">target {fmt(metric.target, 3)}</span>
                  <span className="tr micro">train {Number.isFinite(train) ? fmtTight(train) : "—"}</span>
                </div>
              );
            })}
          </div>

          {model.cm && (
            <div className="cm">
              <h4>confusion matrix · test</h4>
              <div className="cm-grid">
                <span />
                <span>pred 0</span>
                <span>pred 1</span>
                <span>true 0</span><b className="hit">{model.cm.tn}</b><b>{model.cm.fp}</b>
                <span>true 1</span><b>{model.cm.fn}</b><b className="hit">{model.cm.tp}</b>
              </div>
            </div>
          )}

          <p className="micro drawer-foot">fitted in {model.seconds}s on this machine</p>
        </div>
      </aside>
    </>
  );
}

function closennessSafe(metric, value, scale) {
  if (!Number.isFinite(value)) return null;
  return closeness(metric, value, scale || 1);
}

/* ------------------------------------------------------------------ app */

const CACHED = { synthetic: "target" };
// The bundled notebook table, by id: a renamed copy still opens its saved run.
const CACHED_DATASET_ID = "ds_2434c4743690";

function App() {
  const [step, setStep] = useState(0);
  const [datasets, setDatasets] = useState([]);
  const [catalog, setCatalog] = useState(null);
  const [staticHost, setStaticHost] = useState(isStaticHost);
  const [dataset, setDataset] = useState(null);
  const [csvText, setCsvText] = useState("");
  const [pick, setPick] = useState(null);
  const [target, setTarget] = useState(null);
  const [prepared, setPrepared] = useState(null);
  const [cached, setCached] = useState(null);
  const [run, setRun] = useState(null);
  const [frame, setFrame] = useState(null);
  const [job, setJob] = useState(null);
  const [drawer, setDrawer] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [theme, setTheme] = useState(readStoredTheme);
  const [tabRequest, setTabRequest] = useState(() => new URLSearchParams(window.location.search).get("tab"));
  const [booting, setBooting] = useState(() => new URLSearchParams(window.location.search).has("run"));

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    applyTheme(next);
    setTheme(next);
  };

  useEffect(() => {
    hasApi().then((ok) => setStaticHost(!ok));
    getData("/api/bundled", "./data/bundled.json")
      .then((d) => { setDatasets(d.datasets); })
      .catch(() => {});
    // the landing page lists all nineteen categories, not just their count
    getData("/api/catalog?run=synthetic", "./data/catalog-synthetic.json")
      .then((d) => setCatalog(d.entries || []))
      .catch(() => {});
  }, []);

  // ?run=synthetic&step=22 opens a saved run at a step, so a link can point at
  // a finished analysis and QA can jump straight to a screen.
  const booted = useRef(false);
  useEffect(() => {
    if (booted.current) return;
    booted.current = true;
    const query = new URLSearchParams(window.location.search);
    const slug = query.get("run");
    if (!slug && !query.get("tab")) return;
    // No step means the finished analysis: a link to a tab should land on the
    // summary, not on metric one where no tabs exist.
    const stepParam = query.get("step");
    const wanted = stepParam === null ? 22 : Number(stepParam);
    const wantedSlug = slug || "synthetic";
    getData(`/api/run/${wantedSlug}.json`, `./data/${wantedSlug}.json`)
      .then((payload) => {
        if (!payload || !payload.results) return;
        setRun(payload);
        setDataset(payload.dataset);
        setTarget(payload.target);
        setPick(wantedSlug);
        setStep(Number.isFinite(wanted) ? clamp(wanted, 2, 22) : 22);
      })
      .catch(() => {})
      .finally(() => setBooting(false));
  }, []);

  useEffect(() => {
    if (!target || !dataset) { setPrepared(null); return undefined; }
    if (staticHost) {
      // No Flask process here: run the notebook's prepare step in the tab.
      if (!frame) { setPrepared(null); return undefined; }
      try {
        const p = prepare(frame, target);
        setPrepared({
          task: p.task,
          features_in: p.featuresIn,
          features_out: p.featuresOut,
          poly_degree: p.polyDegree,
          rows_train: p.rowsTrain,
          rows_test: p.rowsTest,
        });
        setError("");
      } catch (err) {
        setPrepared(null);
        setError(err.message);
      }
      return undefined;
    }
    let alive = true;
    const body = JSON.stringify({ csv: csvText, target });
    getJSON("/api/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }).then((body) => {
      if (!alive) return;
      if (body.error) { setPrepared(null); setError(body.error); }
      else { setPrepared(body); setError(""); }
    }).catch(() => {});
    return () => { alive = false; };
  }, [target, dataset, staticHost, csvText]);

  useEffect(() => {
    setCached(null);
    if (!dataset || !target) return;
    const name = dataset.name.toLowerCase();
    let slug = null;
    for (const [key, wanted] of Object.entries(CACHED)) {
      if ((dataset.id === CACHED_DATASET_ID || name.includes(key)) && target === wanted) slug = key;
    }
    if (!slug) return;
    getData(`/api/run/${slug}.json`, `./data/${slug}.json`)
      .then((payload) => { if (payload?.results && payload.target === target) setCached(payload); })
      .catch(() => {});
  }, [dataset, target]);

  const openDataset = async (item) => {
    setError("");
    setDataset(item);
    setPick(item.name.toLowerCase().includes("synthetic") ? "synthetic" : null);
    setTarget((item.candidates || [])[item.candidates.length - 1] || null);
    try {
      const response = await fetch("./data/synthetic.csv");
      if (!response.ok) throw new Error("the notebook recipe is not in this build");
      const text = await response.text();
      setCsvText(text);
      if (staticHost) {
        const parsed = parseCsv(text);
        setFrame(parsed);
        const meta = describe(parsed, item.name);
        setDataset({ ...item, ...meta });
        setTarget(meta.candidates[meta.candidates.length - 1]);
      }
      setStep(1);
    } catch (err) {
      setError(err.message);
      setFrame(null);
    }
  };

  const upload = async (file) => {
    setBusy(true); setError("");
    try {
      const text = await file.text();
      setCsvText(text);
      // The file is read here in the tab; the server only receives it to fit.
      const parsed = parseCsv(text);
      const meta = describe(parsed, file.name);
      setFrame(parsed);
      setDataset(meta);
      setPick(null);
      setTarget(meta.candidates[meta.candidates.length - 1] || null);
      setStep(1);
    } catch (err) {
      setError(err.message);
      setDataset(null);
      setFrame(null);
      setTarget(null);
      setPick(null);
    } finally { setBusy(false); }
  };

  const browse = async () => {
    try {
      const payload = await getData("/api/run/synthetic.json", "./data/synthetic.json");
      if (payload && payload.results) {
        setRun(payload);
        setDataset(payload.dataset);
        setTarget(payload.target);
        setPick("synthetic");
        setTabRequest("catalog");
        setStep(22);
      }
    } catch (err) { setError(err.message); }
  };

  const startJob = async () => {
    setError(""); setBusy(true);
    if (staticHost) {
      if (!frame) { setError("Open a table first."); setBusy(false); return; }
      setJob({ done: 0, total: zooSizeFor(prepared && prepared.task), phase: "fitting" });
      try {
        const result = await fitRun({
          frame,
          target,
          name: dataset ? dataset.name : "your table",
          onProgress: (progress) => setJob(progress),
        });
        setRun(result);
        setJob(null);
        setStep(2);
      } catch (err) {
        setError(err.message);
        setJob(null);
      } finally { setBusy(false); }
      return;
    }
    try {
      const meta = await getJSON("/api/meta");
      const total = Number(meta.zoo) || 1000;
      const size = 25;
      const queue = [];
      for (let offset = 0; offset < total; offset += size) queue.push(offset);
      const collected = new Array(total);
      let done = 0;
      let preparedSummary = prepared;
      const started = Date.now();
      setJob({ done: 0, total, phase: "fitting on the server" });
      const worker = async () => {
        while (queue.length) {
          const offset = queue.shift();
          let body = null;
          for (let attempt = 0; attempt < 3 && !body; attempt += 1) {
            if (attempt > 0) {
              // A batch that timed out on a cold function is worth one more try;
              // wait longer each time instead of hammering the same instance.
              await new Promise((wait) => setTimeout(wait, 700 * 2 ** (attempt - 1)));
            }
            try {
              body = await getJSON("/api/fit", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ csv: csvText, target, offset, limit: size }),
              });
            } catch (err) {
              if (attempt === 2) throw err;
            }
          }
          if (!body || !body.results) throw new Error("a server batch returned no rows");
          for (const row of body.results) collected[row.slot] = row;
          done += body.results.length;
          setJob({ done, total, phase: "fitting on the server" });
        }
      };
      await Promise.all([worker(), worker(), worker()]);
      const results = collected.filter(Boolean);
      setRun({
        id: "live_" + Date.now(),
        created: new Date().toISOString().slice(0, 19),
        dataset,
        target,
        prepared,
        metrics: meta.metrics,
        combine_keys: meta.combine_keys,
        schemes: meta.schemes,
        results,
        seconds: Math.round((Date.now() - started) / 100) / 10,
        zoo_size: total,
      });
      setJob(null);
      setStep(2);
    } catch (err) { setError(err.message); setJob(null); } finally { setBusy(false); }
  };

  useEffect(() => {
    if (!job || !job.id) return undefined;
    const timer = setInterval(async () => {
      try {
        const body = await getJSON(`/api/job/${job.id}`);
        setJob((j) => ({ ...(j || {}), ...body }));
        if (body.phase === "done" && body.result) {
          setRun(body.result);
          setJob(null);
          setStep(2);
        }
        if (body.phase === "failed") { setError(body.error || "fit failed"); setJob(null); }
      } catch (err) { /* keep polling */ }
    }, 900);
    return () => clearInterval(timer);
  }, [job && job.id]);

  const metrics = run ? run.metrics : [];
  const errors = run ? run.results.filter((r) => r.error) : [];

  const analysis = useMemo(() => {
    if (!run) return null;
    const scales = scalesFor(run, run.metrics);
    const stand = buildStandings(run, run.metrics, "test");
    const trainStand = buildStandings(run, run.metrics, "train");
    const scoreboard = run.results.filter((r) => !r.error)
      .map((r) => ({ ...r, standing: stand.mean.get(r.id) || 0 }))
      .sort((a, b) => b.standing - a.standing);
    return { scales, standings: stand, trainStandings: trainStand, scoreboard };
  }, [run]);

  const labels = useMemo(() => {
    const list = ["Intake", "Confirm"];
    if (run) run.metrics.forEach((m) => list.push(`${m.label} · target ${fmt(m.target, 2)}`));
    else for (let i = 0; i < 20; i += 1) list.push(`metric ${pad(i + 1)}`);
    list.push("Synthesis");
    return list;
  }, [run]);

  const total = 23;

  useEffect(() => {
    const onKey = (event) => {
      const tag = event.target.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (event.key === "ArrowRight" && step < total - 1) setStep(step + 1);
      if (event.key === "ArrowLeft" && step > 0) setStep(step - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [step]);

  const metricIndex = clamp(step - 2, 0, 19);
  const drawerModel = drawer ? run?.results.find((r) => r.id === drawer) : null;
  const stepKey = `${step}-${run?.id || "none"}`;

  return (
    <>
      <Header dataset={dataset} run={run} job={job} step={step} total={total}
        labels={labels} onJump={setStep} theme={theme}
        onTheme={toggleTheme} />
      <main className="stage">
        {booting ? (
          <BootScreen />
        ) : (
          <div className="page-swap" key={stepKey}>
            {step === 0 && (
              <StepIntake bundled={datasets} pick={pick} busy={busy} error={error}
                readOnly={staticHost} onOpen={openDataset} onUpload={upload} onBrowse={browse}
                onReset={() => {
                  setError(""); setDataset(null); setFrame(null); setCsvText("");
                  setTarget(null); setPick(null);
                }}
                catalog={catalog} />
            )}
            {step === 1 && (job ? (
              <Fitting dataset={dataset} target={target} job={job} />
            ) : (
              <StepConfirm dataset={dataset} target={target} onTarget={setTarget}
                prepared={prepared} cached={cached} running={!!job} readOnly={staticHost}
                onBack={() => setStep(0)}
                onRun={startJob} onCached={() => { setRun(cached); setStep(2); }} job={job} error={error} />
            ))}
            {step >= 2 && step <= 21 && run && (
              <MetricStep run={run} index={metricIndex} onOpen={(row) => setDrawer(row.id)}
                onNext={() => setStep(Math.min(total - 1, step + 1))}
                onPrev={() => setStep(Math.max(0, step - 1))} />
            )}
            {step === 22 && run && analysis && (
              <Final run={run} metrics={metrics} standings={analysis.standings}
                trainStandings={analysis.trainStandings}
                scoreboard={analysis.scoreboard} errors={errors}
                initialTab={tabRequest}
                onOpen={(row) => setDrawer(row.id)}
                onRestart={() => {
                  setRun(null); setDataset(null); setTarget(null); setCached(null);
                  setPick(null); setFrame(null); setTabRequest(null); setStep(0);
                }} />
            )}
            {step >= 2 && !run && <section className="page"><p className="muted">Open or fit a run first.</p></section>}
          </div>
        )}
      </main>
      <Drawer model={drawerModel} metrics={metrics} scales={analysis ? analysis.scales : {}} onClose={() => setDrawer(null)} />
    </>
  );
}

applyTheme(readStoredTheme());
createRoot(document.getElementById("root")).render(<App />);
