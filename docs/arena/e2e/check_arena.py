"""End-to-end walk of the arena, from a folder or from a live URL.

This is the harness behind the audit report, kept in the repository so the next
person can rerun it instead of trusting a screenshot:

    python docs/arena/e2e/check_arena.py                     # serve docs/arena/site
    python docs/arena/e2e/check_arena.py --url https://...   # a deployed copy
    python docs/arena/e2e/check_arena.py --proxy http://127.0.0.1:10808

It walks the landing shelf and its nineteen categories, opens the catalogue,
fits the notebook recipe and an uploaded table, and returns non-zero on any
console error, HTTP >= 400, or missing expectation. Playwright is the only
requirement:

    pip install playwright && playwright install chromium
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import random
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve()
SITE = HERE.parents[1] / "site"


def serve(directory: Path, port: int) -> http.server.ThreadingHTTPServer:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: Any, **kwargs: Any) -> None:  # noqa: D102, ARG002
            pass

    handler = functools.partial(Quiet, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def wait_for(url: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return
        except Exception:  # noqa: BLE001 - the server may still be binding
            time.sleep(0.25)
    raise RuntimeError(f"{url} never answered")


def write_upload(path: Path, rows: int = 240) -> None:
    rng = random.Random(7)
    lines = ["height,width,age,score"]
    for _ in range(rows):
        h, w, a = rng.uniform(140, 200), rng.uniform(40, 120), rng.uniform(18, 70)
        lines.append(
            f"{h:.3f},{w:.3f},{a:.1f},{0.6 * h + 0.9 * w - 0.3 * a + rng.uniform(-2, 2):.3f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def walk(base: str, proxy: str | None, shots: Path | None) -> tuple[dict, list[str]]:
    errors: list[str] = []
    report: dict[str, Any] = {}
    shortfalls: list[str] = []
    csv_path = Path(tempfile.gettempdir()) / "lono-e2e-upload.csv"
    write_upload(csv_path)
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    def shot(page: Any, name: str) -> None:
        if shots:
            page.screenshot(path=str(shots / f"{name}.png"), full_page=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(proxy={"server": proxy} if proxy else None)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.on(
            "console",
            lambda m: errors.append(f"{m.type}: {m.text}") if m.type == "error" else None,
        )
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on(
            "response",
            lambda r: errors.append(f"HTTP {r.status} {r.url}") if r.status >= 400 else None,
        )

        page.goto(base, wait_until="networkidle", timeout=60000)
        # The intro is a document of its own, framed over the arena. It closes on
        # the visitor's first key or tap, and only once per session.
        report["splash"] = page.locator("#lono-splash").count()
        if report["splash"]:
            page.keyboard.press("Escape")
            try:
                page.wait_for_selector("#lono-splash", state="detached", timeout=15000)
            except Exception:  # noqa: BLE001 - the shortfall below carries the reason
                shortfalls.append("the splash did not close on Escape")
            page.wait_for_timeout(200)
        page.wait_for_selector(".shelf", timeout=20000)
        page.wait_for_function(
            "document.querySelectorAll('.cat-chip').length === 19", timeout=20000
        )
        report["shelf"] = dict(
            zip(
                page.eval_on_selector_all(
                    ".shelf-stat span", "e => e.map(x => x.textContent.trim())"
                ),
                page.eval_on_selector_all(".shelf-stat b", "e => e.map(x => x.textContent.trim())"),
            )
        )
        shot(page, "01-landing")

        # The thousand names must be on the landing page itself, in all nineteen
        # categories: a catalogue that only lives behind a tab is not the
        # requirement this build is measured against.
        report["landing_names"] = page.locator(".cat-name").count()
        report["landing_blocks"] = page.locator(".cat-block").count()
        # No name is left without the kind of data it learns from: that tag is the
        # replacement for the old scored/unimplemented verdict, so every row must carry it.
        report["landing_tasks"] = page.locator(".cat-name .task").count()
        if report["landing_names"] != 1000:
            shortfalls.append(f"{report['landing_names']} names on the landing page, expected 1000")
        if report["landing_blocks"] != 19:
            shortfalls.append(
                f"{report['landing_blocks']} category blocks on the landing page, expected 19"
            )
        if report["landing_tasks"] != report["landing_names"]:
            shortfalls.append(
                f"{report['landing_tasks']} names carry a task tag, expected {report['landing_names']}"
            )

        page.click(".shelf-go")
        page.wait_for_selector(".cat-cards", timeout=30000)
        page.wait_for_function("document.querySelectorAll('.cat-row').length > 100", timeout=30000)
        report["catalogue"] = page.locator(".tab-body h3").first.inner_text()
        report["catalogue_cards"] = page.locator(".cat-card:not(.all)").count()
        if report["catalogue_cards"] != 19:
            shortfalls.append(f"{report['catalogue_cards']} catalogue sections, expected 19")
        shot(page, "02-catalogue")

        page.goto(base, wait_until="networkidle", timeout=60000)
        page.wait_for_selector(".bundled .pick", timeout=20000)
        page.click(".bundled .pick")
        page.wait_for_selector(".target", timeout=20000)
        page.locator(".actionbar button", has_text="fit").first.click()
        page.wait_for_selector("section.page h1", timeout=90000)
        page.locator(".stepper .notch").last.click()
        page.wait_for_selector("section.final", timeout=30000)
        page.wait_for_timeout(500)
        report["recipe_tiles"] = page.eval_on_selector_all(
            ".tile b", "e => e.map(x => x.textContent.trim())"
        )
        shot(page, "03-recipe-run")

        page.click(".final-actions .btn.ghost >> nth=1")
        page.wait_for_selector(".drop", timeout=20000)
        page.set_input_files(".drop input[type=file]", str(csv_path))
        page.wait_for_selector(".target", timeout=20000)
        report["upload"] = page.locator(".target-panel header em").inner_text()
        page.locator(".actionbar button", has_text="fit").first.click()
        page.wait_for_selector("section.page h1", timeout=90000)
        page.locator(".stepper .notch").last.click()
        page.wait_for_selector("section.final", timeout=30000)
        page.wait_for_timeout(500)
        report["upload_tiles"] = page.eval_on_selector_all(
            ".tile b", "e => e.map(x => x.textContent.trim())"
        )
        shot(page, "04-upload-run")

        page.locator(".tabs .tab").nth(4).click()
        page.wait_for_selector(".catalog-tools .pill", timeout=20000)
        report["local_catalogue"] = page.locator(".panel-head .micro").inner_text()
        report["local_pills"] = page.eval_on_selector_all(
            ".catalog-tools .pill", "e => e.map(x => x.textContent.trim())"
        )
        shot(page, "05-local-catalogue")

        page.goto(base + "?tab=catalog", wait_until="networkidle", timeout=60000)
        page.wait_for_selector(".catalog-tools .pill", timeout=20000)
        page.wait_for_timeout(300)
        report["saved_catalogue"] = page.locator(".panel-head .micro").inner_text()
        report["saved_pills"] = page.eval_on_selector_all(
            ".catalog-tools .pill", "e => e.map(x => x.textContent.trim())"
        )
        report["outside_rows"] = page.eval_on_selector_all(
            ".cat-outside .cat-row .nm", "e => e.map(x => x.textContent.trim())"
        )
        shot(page, "06-saved-catalogue")
        browser.close()

    csv_path.unlink(missing_ok=True)
    for label, tiles in (("recipe", report["recipe_tiles"]), ("upload", report["upload_tiles"])):
        if "8 / 8" not in tiles:
            shortfalls.append(f"{label} fitted {tiles}, expected 8 / 8")
    if len(report["outside_rows"]) != 3:
        shortfalls.append(f"{len(report['outside_rows'])} out-of-list rows, expected 3")
    report["console_errors"] = errors
    report["shortfalls"] = shortfalls
    return report, shortfalls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="a deployed arena (default: serve docs/arena/site)")
    parser.add_argument("--port", type=int, default=5099)
    parser.add_argument("--proxy", help="HTTP proxy for a remote --url")
    parser.add_argument("--shots", type=Path, help="folder for full-page screenshots")
    parser.add_argument("--json", type=Path, help="write the report here")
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
        report, shortfalls = walk(base, args.proxy, args.shots)
    finally:
        if server is not None:
            server.shutdown()

    text = json.dumps(report, indent=1, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    return 1 if (report["console_errors"] or shortfalls) else 0


if __name__ == "__main__":
    raise SystemExit(main())
