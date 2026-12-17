"""Install the owner's splash over the arena, without touching its design.

By default the copy is rewritten for this app: the design stays exactly as the
owner made it, only the words name the arena instead of the other app they were
written for. One hook is always added, because the splash is a document of its
own and cannot reveal the site any other way.

    python make_splash.py              # same design, copy rewritten for the arena
    python make_splash.py --verbatim   # owner's words untouched, hook only

Branded is the default because the committed file is branded: regenerating it
without the flag must not silently put another app's name back on this site.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(
    r"C:\Users\Notebook\OpenBot\Agents\agent-605e604f-2c11-494b-92ea-8cb10872a8e4"
    r"\work\splash-v2\preview\index.html"
)
DST = Path(__file__).resolve().parent / "static" / "splash.html"

BRAND_REPLACEMENTS = [
    ("<title>اسپلش MK18 — سه جهت</title>", "<title>LONO arena — میدان هزار مدل</title>"),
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
    (
        '<h1 class="b-wordmark" id="b-title" dir="ltr" lang="en">Article <em>Finder</em></h1>',
        '<h1 class="b-wordmark" id="b-title" dir="ltr" lang="en">LONO <em>arena</em></h1>',
    ),
    (
        '<p class="b-tag">کارگاهی که به هر ادعا شاهد می‌خواهد</p>',
        '<p class="b-tag">هزار مدل نام‌دار، بیست سنجه، هفت وزن‌دهی</p>',
    ),
    ("ARTICLE.FINDER", "LONO.ARENA"),
    ("SOURCE.READY", "TABLE.READY"),
    ("CLAIM.CHECK", "METRIC.RUN"),
    ("EVIDENCE", "FIT.OK"),
    ("WORKSHOP.INIT", "ARENA.INIT"),
    ("SIG.018", "SIG.LONO"),
    ("آماده‌سازی کارگاه", "آماده‌سازی میدان"),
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
    branded = "--verbatim" not in sys.argv[1:]
    html = SRC.read_text(encoding="utf-8")

    if branded:
        for old, new in BRAND_REPLACEMENTS:
            if old not in html:
                print(f"missing in source: {old[:70]!r}")
                return 1
            html = html.replace(old, new)

    anchor = """    markSeen(dir);
    sec.classList.add("is-leaving");"""
    if anchor not in html:
        print("missing dismiss() anchor")
        return 1
    html = html.replace(
        anchor, "    markSeen(dir);" + EMBED + '    sec.classList.add("is-leaving");', 1
    )

    DST.write_text(html, encoding="utf-8")
    mode = "branded" if branded else "verbatim"
    print(f"wrote {DST} ({mode}, {len(html)} chars, {DST.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
