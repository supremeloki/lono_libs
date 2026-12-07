import React, { useEffect, useMemo, useRef, useState } from "react";
import { COLOR, clamp, fmt, fmtTight, heat, onHeat, reduceMotion } from "./lib.js";

/* ------------------------------------------------------------------ count */

export function CountUp({ value, digits = 4, className = "" }) {
  const [shown, setShown] = useState(reduceMotion() ? value : 0);
  const from = useRef(0);
  useEffect(() => {
    if (!Number.isFinite(value)) return undefined;
    if (reduceMotion()) { setShown(value); return undefined; }
    const start = performance.now();
    const origin = from.current;
    const span = 620;
    let frame;
    const tick = (now) => {
      const t = clamp((now - start) / span, 0, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      setShown(origin + (value - origin) * eased);
      if (t < 1) frame = requestAnimationFrame(tick);
      else from.current = value;
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value]);
  return <span className={className}>{Number.isFinite(value) ? shown.toFixed(digits) : "—"}</span>;
}

/* ------------------------------------------------------------------ distribution */

export function Distribution({ rows, target, winner, height = 210 }) {
  const width = 680;
  const values = rows.map((r) => r.value).filter(Number.isFinite);
  const stats = useMemo(() => {
    if (!values.length) return null;
    // A handful of unstable fits can reach 1e22 and flatten every other bar.
    // The axis covers the 1st..99th percentile plus the target; the clipped
    // rest is counted and printed, never silently dropped.
    const sorted = values.slice().sort((a, b) => a - b);
    const at = (p) => sorted[clamp(Math.floor(p * (sorted.length - 1)), 0, sorted.length - 1)];
    let lo = Math.min(at(0.01), target);
    let hi = Math.max(at(0.99), target);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
    if (hi - lo < 1e-9) { hi += 0.5; lo -= 0.5; }
    if (lo > 0 && hi / lo > 1e3) {
      // Six orders of magnitude in one column: a linear axis would be a
      // single spike. Log space keeps the target and the field readable.
      lo /= 1.4; hi *= 1.4;
      const logLo = Math.log10(lo);
      const logHi = Math.log10(hi);
      const bins = 34;
      const counts = Array.from({ length: bins }, () => ({ reg: 0, cls: 0 }));
      let below = 0;
      let above = 0;
      for (const row of rows) {
        if (!Number.isFinite(row.value)) continue;
        if (row.value < lo) { below += 1; continue; }
        if (row.value > hi) { above += 1; continue; }
        const index = clamp(Math.floor(((Math.log10(row.value) - logLo) / (logHi - logLo)) * bins), 0, bins - 1);
        counts[index][row.family === "classification" ? "cls" : "reg"] += 1;
      }
      const peak = Math.max(1, ...counts.map((c) => c.reg + c.cls));
      return { lo, hi, log: true, logLo, logHi, bins, counts, peak, below, above };
    }
    const pad = (hi - lo) * 0.04;
    lo -= pad; hi += pad;
    const bins = 34;
    const counts = Array.from({ length: bins }, () => ({ reg: 0, cls: 0 }));
    let below = 0;
    let above = 0;
    for (const row of rows) {
      if (!Number.isFinite(row.value)) continue;
      if (row.value < lo) { below += 1; continue; }
      if (row.value > hi) { above += 1; continue; }
      const index = clamp(Math.floor(((row.value - lo) / (hi - lo)) * bins), 0, bins - 1);
      counts[index][row.family === "classification" ? "cls" : "reg"] += 1;
    }
    const peak = Math.max(1, ...counts.map((c) => c.reg + c.cls));
    return { lo, hi, log: false, bins, counts, peak, below, above };
  }, [rows, target]);

  if (!stats) return <p className="chart-empty">No scored model for this column.</p>;

  const padL = 8;
  const padR = 8;
  const top = 26;
  const base = height - 30;
  const plot = width - padL - padR;
  const t = (v) => {
    if (!Number.isFinite(v)) return 0;
    if (stats.log) {
      const safe = Math.max(v, stats.lo);
      return (Math.log10(safe) - stats.logLo) / (stats.logHi - stats.logLo);
    }
    return (v - stats.lo) / (stats.hi - stats.lo);
  };
  const x = (v) => padL + clamp(t(v), 0, 1) * plot;
  const at = (f) => (stats.log
    ? 10 ** (stats.logLo + f * (stats.logHi - stats.logLo))
    : stats.lo + f * (stats.hi - stats.lo));
  const binW = plot / stats.bins;
  const tx = x(target);
  const wx = Number.isFinite(winner) ? clamp(x(winner), padL + 2, width - padR - 2) : null;
  const decades = stats.log
    ? Array.from({ length: 24 }, (_, i) => 10 ** (i - 12))
        .filter((v) => v > stats.lo * 1.05 && v < stats.hi * 0.95)
    : [];

  return (
    <div className="dist">
      <svg viewBox={`0 0 ${width} ${height}`} className="dist-svg" role="img" aria-label="distribution of scored models against the target">
        {[0.25, 0.5, 0.75].map((g) => (
          <line key={g} x1={padL} x2={width - padR} y1={base - (base - top) * g} y2={base - (base - top) * g}
            stroke={COLOR.line} strokeWidth="1" strokeDasharray="1 5" />
        ))}
        {decades.map((v) => (
          <g key={v}>
            <line x1={x(v)} x2={x(v)} y1={top - 6} y2={base} stroke={COLOR.line} strokeWidth="1" strokeDasharray="1 4" />
            <text x={x(v)} y={base + 12} textAnchor="middle" className="svg-label">{fmtTight(v)}</text>
          </g>
        ))}
        {stats.counts.map((count, index) => {
          const total = count.reg + count.cls;
          if (!total) return null;
          const h = (total / stats.peak) * (base - top);
          const hReg = (count.reg / stats.peak) * (base - top);
          const cx = padL + ((index + 0.5) / stats.bins) * plot;
          const from = at(index / stats.bins);
          const to = at((index + 1) / stats.bins);
          return (
            <g key={index}>
              <rect x={cx - binW / 2 + 0.6} y={base - hReg} width={Math.max(1, binW - 1.2)} height={hReg}
                fill={COLOR.teal} opacity="0.82" style={{ animationDelay: `${index * 9}ms` }}>
                <title>{`${count.reg} regression · ${fmtTight(from)} to ${fmtTight(to)}`}</title>
              </rect>
              <rect x={cx - binW / 2 + 0.6} y={base - h} width={Math.max(1, binW - 1.2)} height={h - hReg}
                fill={COLOR.accent} opacity="0.82" style={{ animationDelay: `${index * 9 + 40}ms` }}>
                <title>{`${count.cls} classification · ${fmtTight(from)} to ${fmtTight(to)}`}</title>
              </rect>
            </g>
          );
        })}
        <line x1={padL} x2={width - padR} y1={base} y2={base} stroke={COLOR.ink} strokeWidth="1.2" />
        <line x1={tx} x2={tx} y1={top - 10} y2={base} stroke={COLOR.accent} strokeWidth="1.4" strokeDasharray="5 4" />
        <text x={clamp(tx, 62, width - 40)} y={top - 14} textAnchor="middle" className="svg-label accent">
          target {fmtTight(target)}
        </text>
        {wx !== null && (
          <g>
            <path d={`M${wx} ${base + 2} l-5 8 h10 Z`} fill={COLOR.ink} />
          </g>
        )}
        {!stats.log && <text x={padL} y={height - 8} className="svg-label">{fmtTight(stats.lo)}</text>}
        {!stats.log && <text x={width - padR} y={height - 8} textAnchor="end" className="svg-label">{fmtTight(stats.hi)}</text>}
        {stats.log && <text x={width - padR} y={height - 8} textAnchor="end" className="svg-label">log scale</text>}
      </svg>
      <div className="dist-key">
        <span><i style={{ background: COLOR.teal }} />regression</span>
        <span><i style={{ background: COLOR.accent }} />classification</span>
        <span><i className="pin" style={{ background: COLOR.ink }} />winner</span>
        {stats.below + stats.above > 0 && (
          <span className="clip" title="Fits outside the 1st–99th percentile range are counted, not drawn">
            axis clipped · {stats.below + stats.above} outside
          </span>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ radial */

export function Radial({ ratio, label }) {
  const r = 40;
  const c = Math.PI * 2 * r;
  const value = clamp(ratio, 0, 1);
  return (
    <div className="radial">
      <svg viewBox="0 0 100 100" width="100" height="100" aria-hidden="true">
        <circle cx="50" cy="50" r={r} fill="none" stroke={COLOR.line} strokeWidth="7" />
        <circle cx="50" cy="50" r={r} fill="none" stroke={COLOR.accent} strokeWidth="7"
          strokeDasharray={`${value * c} ${c}`} strokeLinecap="round"
          transform="rotate(-90 50 50)" className="radial-arc" style={{ "--len": c }} />
      </svg>
      <div className="radial-copy">
        <b>{Math.round(value * 100)}<em>%</em></b>
        <span>{label}</span>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ matrix */

export function Matrix({ rows, metrics, ranks, onPick }) {
  return (
    <div className="matrix-wrap">
      <table className="matrix">
        <thead>
          <tr>
            <th className="sticky-col">model</th>
            {metrics.map((metric) => (
              <th key={metric.key} title={`${metric.label} · target ${metric.target}`}
                className={metric.source === "notebook" ? "" : "added"}>
                {metric.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={row.id} onClick={() => onPick(row)} tabIndex={0}
              onKeyDown={(e) => e.key === "Enter" && onPick(row)}
              style={{ animationDelay: `${Math.min(index, 24) * 14}ms` }}>
              <td className="sticky-col name">
                <span className="rank">{String(index + 1).padStart(2, "0")}</span>
                <b>{row.algorithm}</b>
                <em>{row.family === "regression" ? "reg" : "cls"}</em>
              </td>
              {metrics.map((metric) => {
                const value = row.test ? row.test[metric.key] : null;
                const rank = ranks.perMetric.get(metric.key)?.get(row.id);
                const t = Number.isFinite(rank) ? rank : 0;
                return (
                  <td key={metric.key} className="cell"
                    style={{ background: Number.isFinite(rank) ? heat(t) : "transparent", color: onHeat(t) }}>
                    {Number.isFinite(value) ? fmtTight(value) : "·"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ------------------------------------------------------------------ scatter */

export function Scatter({ points }) {
  const width = 860;
  const height = 470;
  const padL = 58;
  const padR = 20;
  const padT = 20;
  const padB = 46;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;
  const y = (v) => padT + (1 - v) * innerH;
  const x = (v) => padL + v * innerW;
  return (
    <div className="scatter-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="scatter" role="img" aria-label="training standing against testing standing">
        {[0, 0.25, 0.5, 0.75, 1].map((g) => (
          <g key={g}>
            <line x1={x(g)} x2={x(g)} y1={padT} y2={padT + innerH} stroke={COLOR.line} strokeWidth="1" />
            <line x1={padL} x2={padL + innerW} y1={y(g)} y2={y(g)} stroke={COLOR.line} strokeWidth="1" />
            <text x={x(g)} y={height - 20} textAnchor="middle" className="svg-label">{g.toFixed(2)}</text>
            <text x={18} y={y(g) + 4} className="svg-label">{g.toFixed(2)}</text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke={COLOR.ink} strokeWidth="1.2" strokeDasharray="6 5" />
        {points.map((point, index) => (
          <circle key={index} cx={x(clamp(point.x, 0, 1))} cy={y(clamp(point.y, 0, 1))}
            r={point.top ? 5.5 : 3.2}
            fill={point.top ? COLOR.accent : point.family === "regression" ? COLOR.teal : COLOR.gold}
            opacity={point.top ? 1 : 0.62} stroke={point.top ? COLOR.paper : "none"} strokeWidth="1.4"
            style={{ animationDelay: `${Math.min(index, 180) * 3}ms` }}>
            <title>{`${point.label} · train ${fmt(point.x, 3)} · test ${fmt(point.y, 3)}`}</title>
          </circle>
        ))}
        <text x={padL + innerW - 6} y={y(0.02)} textAnchor="end" className="svg-label">equal train and test</text>
        <text x={padL + innerW / 2} y={height - 2} textAnchor="middle" className="svg-axis">train standing</text>
        <text x={14} y={padT + innerH / 2} textAnchor="middle" transform={`rotate(-90 14 ${padT + innerH / 2})`} className="svg-axis">test standing</text>
      </svg>
    </div>
  );
}

/* ------------------------------------------------------------------ bars */

export function Bars({ rows, height }) {
  const [on, setOn] = useState(reduceMotion());
  useEffect(() => { const id = requestAnimationFrame(() => setOn(true)); return () => cancelAnimationFrame(id); }, []);
  const labelW = 250;
  const width = 900;
  const rowH = 30;
  const total = Math.max(height || rows.length * rowH + 20, rows.length * rowH + 20);
  const max = Math.max(1e-9, ...rows.map((r) => r.value));
  return (
    <div className="bars-wrap">
      <svg viewBox={`0 0 ${width} ${total}`} className="bars" role="img" aria-label="best standing per algorithm">
        {rows.map((row, index) => {
          const y = 12 + index * rowH;
          const w = on ? (row.value / max) * (width - labelW - 78) : 0;
          return (
            <g key={row.label}>
              <text x={0} y={y + 14} className="svg-label strong">{row.label}</text>
              <rect x={labelW} y={y + 3} width={width - labelW - 78} height={13} fill={COLOR.line} opacity="0.5" />
              <rect x={labelW} y={y + 3} width={w} height={13} fill={index < 3 ? COLOR.accent : COLOR.teal}
                style={{ transition: `width 700ms cubic-bezier(.2,.8,.2,1) ${index * 40}ms` }} />
              <text x={width - 4} y={y + 15} textAnchor="end" className="svg-label mono">{fmt(row.value, 3)}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

/* ------------------------------------------------------------------ profiles */

function MiniHist({ values, target, value, width = 200, height = 84 }) {
  if (!values.length) return <div className="mini empty">no scores</div>;
  let lo = Math.min(...values, target);
  let hi = Math.max(...values, target);
  if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
  const bins = 18;
  const counts = Array.from({ length: bins }, () => 0);
  for (const v of values) counts[clamp(Math.floor(((v - lo) / (hi - lo)) * bins), 0, bins - 1)] += 1;
  const peak = Math.max(1, ...counts);
  const base = height - 14;
  const bw = width / bins;
  const px = ((target - lo) / (hi - lo)) * width;
  const vx = Number.isFinite(value) ? ((value - lo) / (hi - lo)) * width : null;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="mini" aria-hidden="true">
      {counts.map((count, index) => (
        <rect key={index} x={index * bw + 0.5} y={base - (count / peak) * (base - 6)}
          width={Math.max(1, bw - 1)} height={(count / peak) * (base - 6)} fill={COLOR.teal} opacity="0.55" />
      ))}
      <line x1={px} x2={px} y1={4} y2={base} stroke={COLOR.accent} strokeWidth="1.2" strokeDasharray="4 3" />
      {vx !== null && <circle cx={clamp(vx, 1, width - 1)} cy={9} r="4" fill={COLOR.ink} />}
    </svg>
  );
}

export function ProfileGrid({ model, metrics, run }) {
  const rows = run.results.filter((r) => !r.error);
  return (
    <div className="profiles">
      {metrics.map((metric, index) => (
        <div className="profile" key={metric.key} style={{ animationDelay: `${Math.min(index, 19) * 26}ms` }}>
          <header>
            <span>{metric.label}</span>
            <em>{metric.source === "notebook" ? `§${metric.section}` : "added"}</em>
          </header>
          <MiniHist
            values={rows.map((r) => r.test && r.test[metric.key]).filter(Number.isFinite)}
            target={metric.target}
            value={model.test ? model.test[metric.key] : null}
          />
          <footer>
            <b>{fmt(model.test ? model.test[metric.key] : null, 4)}</b>
            <span>target {fmt(metric.target, 3)}</span>
          </footer>
        </div>
      ))}
    </div>
  );
}
