"""Make the arena's splash page out of the MK18 splash design.

The design was authored for another app (Article Finder).  This script keeps its
markup, motion and self-contained fonts/images, and rewrites only the copy that
names the app, plus adds the one line that lets the arena page close the splash
(finish -> postMessage to the parent frame).
"""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(
    r"C:\Users\Notebook\OpenBot\Agents\agent-605e604f-2c11-494b-92ea-8cb10872a8e4"
    r"\work\splash-v2\preview\index.html"
)
DST = Path(__file__).resolve().parent / "static" / "splash.html"

REPLACEMENTS = [
    # <title>: the design's own working title
    ("<title>اسپلش MK18 — سه جهت</title>", "<title>LONO arena — میدان هزار مدل</title>"),
    # the layer behind the splash
    ('<span class="au-app">Article Finder</span>', '<span class="au-app">LONO arena</span>'),
    ('<p class="au-eyebrow">ARTICLE FINDER</p>', '<p class="au-eyebrow">LONO ARENA</p>'),
    (
        '<h1 id="appTitle" tabindex="-1">کارگاهی که به هر ادعا شاهد می‌خواهد</h1>',
        '<h1 id="appTitle" tabindex="-1">یک جدول، هزار مدل، بیست سنجه</h1>',
    ),
    (
        '<p class="au-sub">جست‌وجو در منابع، بررسی شاهد، و ثبت یادداشت.</p>',
        '<p class="au-sub">عددی‌ها را بکشید، سنجه‌ها را بخوانید، خطا را از نزدیک ببینید.</p>',
    ),
    ("<span>نشانی، ادعا یا عبارت…</span>", "<span>نام ستون، مدل یا سنجه…</span>"),
    (
        '<div class="au-card"><span>منبع</span><b>—</b></div>',
        '<div class="au-card"><span>داده</span><b>—</b></div>',
    ),
    (
        '<div class="au-card"><span>شاهد</span><b>—</b></div>',
        '<div class="au-card"><span>سنجه</span><b>—</b></div>',
    ),
    (
        '<div class="au-card"><span>یادداشت</span><b>—</b></div>',
        '<div class="au-card"><span>مدل</span><b>—</b></div>',
    ),
    (
        '<footer class="au-foot">این سطح، جای برنامهٔ واقعی است؛ اسپلش رد شد.</footer>',
        '<footer class="au-foot">پیش‌نمایش صفحهٔ آغازین؛ با بستن آن، میدان باز می‌شود.</footer>',
    ),
    # the wordmark and the caption under it
    (
        '<h1 class="b-wordmark" id="b-title" dir="ltr" lang="en">Article <em>Finder</em></h1>',
        '<h1 class="b-wordmark" id="b-title" dir="ltr" lang="en">LONO <em>arena</em></h1>',
    ),
    (
        '<p class="b-tag">کارگاهی که به هر ادعا شاهد می‌خواهد</p>',
        '<p class="b-tag">هزار مدل نام‌دار، بیست سنجه، هفت وزن‌دهی</p>',
    ),
    # the running rails around the emblem
    ("ARTICLE.FINDER", "LONO.ARENA"),
    # the vocabulary on the rails belongs to a claim-checking workshop; point it
    # at this page's own three steps instead.
    ("SOURCE.READY", "TABLE.READY"),
    ("CLAIM.CHECK", "METRIC.RUN"),
    ("EVIDENCE", "FIT.OK"),
    ("WORKSHOP.INIT", "ARENA.INIT"),
    ("SIG.018", "SIG.LONO"),
    ("آماده‌سازی کارگاه", "آماده‌سازی میدان"),
    # the stage label reads as this page's own
    ('<p class="b-kicker">Signal · 018</p>', '<p class="b-kicker">Signal · LONO</p>'),
]

EMBED = """
    // Embedded on the arena page: the closing frame is what reveals the site.
    try {
      if (window.parent !== window) {
        window.parent.postMessage({ type: "lono-splash-dismissed" }, location.origin);
      }
    } catch (err) {}
"""


def main() -> int:
    html = SRC.read_text(encoding="utf-8")
    for old, new in REPLACEMENTS:
        if old not in html:
            print(f"missing in source: {old[:70]!r}")
            return 1
        html = html.replace(old, new)

    # Close animation end -> tell the parent page it can show the arena.
    anchor = """    markSeen(dir);
    sec.classList.add("is-leaving");"""
    if anchor not in html:
        print("missing dismiss() anchor")
        return 1
    html = html.replace(
        anchor, "    markSeen(dir);" + EMBED + '    sec.classList.add("is-leaving");', 1
    )

    # A splash that hides a real page must not leave the fake one focusable.
    html = html.replace(
        'id="appUnder" aria-hidden="true" inert', 'id="appUnder" aria-hidden="true" inert'
    )

    DST.write_text(html, encoding="utf-8")
    print(f"wrote {DST} ({len(html)} chars, {DST.stat().st_size} bytes)")
    if re.search(r"Article\s*Finder|ARTICLE FINDER|ARTICLE\.FINDER", html):
        print("leftover app name!")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
