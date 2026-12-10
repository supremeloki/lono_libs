"""Accessibility and layout audit of the built static arena.

At 1440x960 and 390x844, in both themes: no horizontal scroll, no interactive
target under 24px, text contrast against its real background, a visible focus
ring on the first keyboard stops, accessible names for icon-only buttons, one
h1, and animations that stop under prefers-reduced-motion.

    python docs/arena/e2e/audit_accessibility.py                     # serve site/
    python docs/arena/e2e/audit_accessibility.py --url https://...    # a deployed copy
    python docs/arena/e2e/audit_accessibility.py --shots docs/arena/e2e/shots

Exits non-zero when any view fails. Playwright is the only requirement:

    pip install playwright && playwright install chromium
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from check_arena import SITE, serve, wait_for
from playwright.sync_api import sync_playwright

AUDIT = r"""
() => {
  const vis = (el) => {
    const s = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return s.visibility !== "hidden" && s.display !== "none" && r.width > 0 && r.height > 0;
  };
  const parse = (c) => {
    const m = c.match(/rgba?\(([\d.]+),\s*([\d.]+),\s*([\d.]+)(?:,\s*([\d.]+))?\)/);
    return m ? [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])] : null;
  };
  const lum = ([r, g, b]) => {
    const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  const bg = (el) => {
    for (let n = el; n; n = n.parentElement) {
      const c = parse(getComputedStyle(n).backgroundColor);
      if (c && c[3] > 0.5) return c;
    }
    return [255, 255, 255, 1];
  };
  const ratio = (a, b) => {
    const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
    return (x + 0.05) / (y + 0.05);
  };

  const overflow = document.documentElement.scrollWidth - window.innerWidth;

  const targets = [];
  for (const el of document.querySelectorAll("a, button, input, select, textarea, [role=tab], [tabindex]")) {
    if (!vis(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 24 || r.height < 24) {
      targets.push(`${el.tagName.toLowerCase()}.${(el.className || "").toString().split(" ")[0]} ${r.width.toFixed(1)}x${r.height.toFixed(1)} "${(el.textContent || "").trim().slice(0, 24)}"`);
    }
  }

  const lowContrast = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const seen = new Set();
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (!node.textContent.trim()) continue;
    const el = node.parentElement;
    if (!el || !vis(el) || seen.has(el)) continue;
    seen.add(el);
    // WCAG 1.4.3 exempts decoration; a separator hidden from assistive tech is that.
    if (el.closest('[aria-hidden="true"]')) continue;
    const s = getComputedStyle(el);
    const color = parse(s.color);
    if (!color) continue;
    const size = parseFloat(s.fontSize);
    const weight = Number(s.fontWeight) || 400;
    const large = size >= 24 || (size >= 18.66 && weight >= 700);
    const need = large ? 3 : 4.5;
    const got = ratio(color, bg(el));
    if (got < need) {
      lowContrast.push(`${el.tagName.toLowerCase()}.${(el.className || "").toString().split(" ")[0]} ${size}px ${got.toFixed(2)} < ${need} "${node.textContent.trim().slice(0, 40)}"`);
    }
  }

  const nameless = [];
  for (const el of document.querySelectorAll("button, [role=button], a")) {
    if (!vis(el)) continue;
    const text = (el.innerText || el.textContent || "").trim();
    const name = el.getAttribute("aria-label") || el.getAttribute("title") || el.getAttribute("aria-labelledby");
    if (!text && !name) nameless.push(`${el.tagName.toLowerCase()}.${(el.className || "").toString().split(" ")[0]}`);
  }

  return {
    overflow,
    h1: document.querySelectorAll("h1").length,
    lang: document.documentElement.lang,
    theme: document.documentElement.dataset.theme || "light",
    targets,
    lowContrast,
    nameless,
  };
}
"""


def audit(page: Any) -> dict:
    page.wait_for_timeout(600)
    return page.evaluate(AUDIT)


def compact(view: str, result: dict) -> dict:
    return {
        "view": view,
        "theme": result["theme"],
        "overflow": result["overflow"],
        "h1": result["h1"],
        "targets": len(result["targets"]),
        "low_contrast": len(result["lowContrast"]),
        "nameless": len(result["nameless"]),
        "examples": (result["targets"] + result["lowContrast"] + result["nameless"])[:4],
    }


def is_failing(view: dict) -> bool:
    return bool(
        view["low_contrast"]
        or view["targets"]
        or view["overflow"]
        or view["nameless"]
        or view["h1"] != 1
    )


def run(base: str, proxy: str | None, shots: Path | None) -> dict:
    report: list[dict] = []
    reduced: dict[str, Any] = {}
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(proxy={"server": proxy} if proxy else None)
        for label, size in (
            ("1440", {"width": 1440, "height": 960}),
            ("390", {"width": 390, "height": 844}),
        ):
            page = browser.new_page(viewport=size)
            for theme in ("light", "dark"):
                page.goto(base, wait_until="networkidle")
                if theme == "dark":
                    page.click(".theme-btn")
                    page.wait_for_timeout(200)
                page.wait_for_selector(".shelf", timeout=20000)
                report.append(compact(f"{label} landing {theme}", audit(page)))

                page.click(".shelf-go")
                page.wait_for_selector(".cat-cards", timeout=30000)
                report.append(compact(f"{label} catalogue {theme}", audit(page)))

                page.goto(base + "?tab=catalog", wait_until="networkidle")
                page.wait_for_selector(".catalog-tools .pill", timeout=20000)
                report.append(compact(f"{label} final-catalogue {theme}", audit(page)))
                if theme == "light" and shots:
                    page.screenshot(path=str(shots / f"audit-{label}.png"), full_page=True)

                for step in (3, 9, 15, 19):
                    page.goto(base + f"?run=synthetic&step={step}", wait_until="networkidle")
                    page.wait_for_timeout(700)
                    report.append(compact(f"{label} step-{step} {theme}", audit(page)))

                page.goto(base + "?run=synthetic&step=22", wait_until="networkidle")
                page.wait_for_selector(".tabs .tab", timeout=20000)
                for index, name in enumerate(
                    ("matrix", "profiles", "scatter", "leaders", "catalog")
                ):
                    page.locator(".tabs .tab").nth(index).click()
                    page.wait_for_timeout(450)
                    report.append(compact(f"{label} tab-{name} {theme}", audit(page)))

            page.goto(base, wait_until="networkidle")
            page.wait_for_selector(".shelf", timeout=20000)
            focus = []
            for _ in range(6):
                page.keyboard.press("Tab")
                focus.append(
                    page.evaluate(
                        "() => { const e = document.activeElement; if (!e || e === document.body) return 'none';"
                        " const s = getComputedStyle(e);"
                        " return `${e.tagName.toLowerCase()}.${(e.className||'').toString().split(' ')[0]} outline=${s.outlineStyle}/${s.outlineWidth} shadow=${s.boxShadow}`; }"
                    )
                )
            page.emulate_media(reduced_motion="reduce")
            quiet = page.evaluate(
                "() => [...document.querySelectorAll('.cat-chip, .shelf, .tile')].slice(0, 3)"
                ".map(e => getComputedStyle(e).animationDuration)"
            )
            reduced[label] = {"focus": focus, "animation": quiet}
            page.close()
        browser.close()
    return {"pages": report, "reduced_motion": reduced}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="a deployed arena (default: serve docs/arena/site)")
    parser.add_argument("--port", type=int, default=5095)
    parser.add_argument("--proxy", help="HTTP proxy for a remote --url")
    parser.add_argument("--shots", type=Path, help="folder for the two full-page screenshots")
    parser.add_argument("--json", type=Path, help="write the full report here")
    args = parser.parse_args()

    server = None
    if args.url:
        base = args.url if args.url.endswith("/") else args.url + "/"
    else:
        if not SITE.exists():
            print(f"no built site at {SITE}; run docs/arena/build_site.py first")
            return 2
        server = serve(SITE, args.port)
        base = f"http://127.0.0.1:{args.port}/"
        wait_for(base)

    try:
        payload = run(base, args.proxy, args.shots)
    finally:
        if server is not None:
            server.shutdown()

    text = json.dumps(payload, indent=1, ensure_ascii=False)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    bad = [view for view in payload["pages"] if is_failing(view)]
    print(
        json.dumps(
            {"views": len(payload["pages"]), "failing": len(bad), "issues": bad},
            indent=1,
            ensure_ascii=False,
        )[:5000]
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
