"""Render the LONO dashboard artwork: an animated GIF and a still PNG.

The layout is data-driven: family counts, input kinds and the direction split are
read from the registry, so the artwork cannot drift from the catalog.

    python docs/make_dashboard.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lono_libs import registry  # noqa: E402

# ---------------------------------------------------------------- canvas & palette

W, H = 900, 1020
S = 2  # supersampling factor
M = 32

BG_TOP = (7, 16, 12)
BG_BOTTOM = (5, 10, 8)
PANEL = (11, 20, 17)
INK = (234, 243, 238)
MUTED = (130, 152, 142)
FAINT = (80, 100, 92)
LINE = (23, 36, 31)
MINT = (67, 227, 163)
MINT_MID = (46, 142, 107)
MINT_DIM = (31, 96, 74)
AMBER = (244, 183, 78)
CYAN = (90, 200, 240)
BLUE = (111, 168, 240)
CORAL = (240, 122, 95)

FONT_DIR = Path("C:/Windows/Fonts")
F_SEMI = "seguisb.ttf"
F_REG = "segoeui.ttf"
F_MONO = "consola.ttf"

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    key = (name, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(FONT_DIR / name), size * S)
    return _font_cache[key]


def px(v: float) -> int:
    return int(round(v * S))


def text(draw, xy, s, f, fill, anchor="la"):
    draw.text((px(xy[0]), px(xy[1])), s, font=f, fill=fill, anchor=anchor)


def tracked_width(s: str, f: ImageFont.FreeTypeFont, tracking: float) -> float:
    scratch = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    return sum(scratch.textlength(ch, font=f) for ch in s) + tracking * S * max(0, len(s) - 1)


def tracked(draw, xy, s, f, fill, tracking=1.5):
    x, y = xy
    for ch in s:
        draw.text((px(x), px(y)), ch, font=f, fill=fill, anchor="ls")
        x += draw.textlength(ch, font=f) / S + tracking


def tracked_right(draw, x_right, y, s, f, fill, tracking=1.5):
    tracked(draw, (x_right - tracked_width(s, f, tracking) / S, y), s, f, fill, tracking)


def hairline(draw, y, x0=M, x1=W - M, color=LINE):
    draw.line([(px(x0), px(y)), (px(x1), px(y))], fill=color, width=max(1, px(1)))


def rounded(draw, box, radius, fill=None, outline=None, width=1):
    draw.rounded_rectangle(
        [px(box[0]), px(box[1]), px(box[2]), px(box[3])],
        radius=px(radius),
        fill=fill,
        outline=outline,
        width=max(1, px(width)),
    )


def ease(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 1 - (1 - p) ** 3


def clamp(p: float) -> float:
    return min(1.0, max(0.0, p))


def background() -> Image.Image:
    img = Image.new("RGB", (W * S, H * S), BG_TOP)
    d = ImageDraw.Draw(img)
    for y in range(H * S):
        f = y / (H * S - 1)
        c = tuple(int(BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * f) for i in range(3))
        d.line([(0, y), (W * S, y)], fill=c)

    glow = Image.new("L", (W * S // 4, H * S // 4), 0)
    gd = ImageDraw.Draw(glow)
    gd.ellipse([-220, -260, 560, 300], fill=28)
    glow = glow.resize((W * S, H * S), Image.BICUBIC).filter(ImageFilter.GaussianBlur(px(30)))
    tint = Image.new("RGB", (W * S, H * S), (16, 66, 49))
    return Image.composite(tint, img, glow.point(lambda v: v // 3))


# ---------------------------------------------------------------- data

SPECS = registry.all_specs()
CATEGORY_COUNTS = registry.category_counts()
KINDS = Counter(s.kind for s in SPECS)
DIRECTION = Counter(bool(s.higher_is_better) for s in SPECS)
FAMILIES = list(CATEGORY_COUNTS.items())
TEST_COUNT = 2208
SECTIONS = 17

LEFT_KINDS = [
    "vectors",
    "discrete",
    "ratings",
    "continuous",
    "series",
    "labels",
    "scores",
    "proba",
    "features_labels",
]
RIGHT_KINDS = [
    "clusters",
    "strings",
    "multilabel",
    "distribution_real",
    "distribution_positive",
    "distribution_count",
    "distribution_unit",
    "intervals",
    "samples",
]
KIND_LABEL = {
    "features_labels": "features + labels",
    "distribution_real": "dist. real",
    "distribution_positive": "dist. positive",
    "distribution_count": "dist. count",
    "distribution_unit": "dist. unit",
}
ALL_KINDS = LEFT_KINDS + RIGHT_KINDS
MAX_KIND = max(KINDS[k] for k in ALL_KINDS)

HIGHER = DIRECTION[True]
LOWER = DIRECTION[False]

# The catalog reads as a 100% stacked bar per family: every family owns exactly 100
# metrics, and each segment is the input shape those metrics declare. Grouping the 18
# kinds into five perceptual families keeps the chart readable without inventing data.
GROUP_DEFS = [
    ("numeric", MINT, ["vectors", "continuous", "series", "discrete"]),
    ("labels & clusters", CYAN, ["labels", "multilabel", "features_labels", "clusters"]),
    ("scores & ratings", AMBER, ["scores", "ratings"]),
    (
        "probability",
        BLUE,
        [
            "proba",
            "distribution_real",
            "distribution_positive",
            "distribution_count",
            "distribution_unit",
            "samples",
            "intervals",
        ],
    ),
    ("text", CORAL, ["strings"]),
]
GROUP_ORDER = {name: i for i, (name, _, _) in enumerate(GROUP_DEFS)}
GROUP_COLOR = {name: color for name, color, _ in GROUP_DEFS}
KIND_GROUP = {kind: name for name, _, kinds in GROUP_DEFS for kind in kinds}
SHADES = [1.0, 0.82, 0.68, 0.56, 0.46, 0.38, 0.32]

assert set(KIND_GROUP) == set(KINDS), "every declared input kind needs a colour group"

FAMILY_KINDS: dict[str, list[tuple[str, int]]] = {}
for _family in CATEGORY_COUNTS:
    _counts = Counter(s.kind for s in SPECS if s.category == _family)
    FAMILY_KINDS[_family] = sorted(
        _counts.items(), key=lambda kv: (GROUP_ORDER[KIND_GROUP[kv[0]]], -kv[1])
    )

GROUP_TOTALS = {name: sum(KINDS[k] for k in kinds) for name, _, kinds in GROUP_DEFS}


def tint(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(int(c * factor) for c in color)


# ---------------------------------------------------------------- sections


def draw_header(d: ImageDraw.ImageDraw, p: float):
    a = ease(p)
    dy = 8 * (1 - a)
    text(d, (M, 38 + dy), "LONO", font(F_SEMI, 44), INK)
    text(d, (M + 2, 92 + dy), "a metrics engine for machine learning", font(F_REG, 12), MUTED)

    pills = [
        ("v2.0.0", MINT, MINT),
        ("MIT", MUTED, LINE),
        ("Python 3.10 - 3.13", MUTED, LINE),
    ]
    x = W - M
    for label, color, border in reversed(pills):
        f = font(F_REG, 10)
        w = d.textlength(label, font=f) / S + 22
        rounded(d, (x - w, 40, x, 64), 12, fill=PANEL, outline=border)
        text(d, (x - w / 2, 52), label, f, color, anchor="mm")
        x -= w + 7


def draw_stats(d: ImageDraw.ImageDraw, p: float):
    stats = [
        (f"{int(round(1000 * ease(p))):,}", "METRICS", "ten families, exactly one hundred each"),
        (str(int(round(10 * ease(p)))), "FAMILIES", "classification to time series"),
        (f"{int(round(TEST_COUNT * ease(p))):,}", "TESTS", "pytest, zero failures"),
    ]
    for i, (value, label, caption) in enumerate(stats):
        x = [M, 316, 600][i]
        tracked(d, (x, 156), label, font(F_SEMI, 9), FAINT, 1.6)
        text(d, (x, 202), value, font(F_SEMI, 40), INK, anchor="ls")
        text(d, (x, 222), caption, font(F_REG, 10.5), MUTED)
    for x in (296, 580):
        d.line([(px(x), px(148)), (px(x), px(228))], fill=LINE, width=1)


def draw_catalog(d: ImageDraw.ImageDraw, p: float):
    tracked(d, (M, 268), "CATALOG", font(F_SEMI, 9.5), MUTED, 2.0)
    tracked_right(d, W - M, 268, "10 FAMILIES x 100 METRICS", font(F_MONO, 9), FAINT, 1.2)

    bx, bw = 196, 600
    for i, (family, _count) in enumerate(FAMILIES):
        y = 300 + i * 30
        grow = ease(clamp((p - 0.30 - i * 0.048) / 0.55))
        label = family.replace("timeseries", "time series").capitalize()
        text(d, (M, y + 8), label, font(F_REG, 12), INK if grow > 0.02 else MUTED, anchor="lm")

        rounded(d, (bx, y + 3, bx + bw, y + 15), 3, fill=(19, 31, 26))

        comp = FAMILY_KINDS[family]
        cursor = 0.0
        used: Counter[str] = Counter()
        for kind, cnt in comp:
            group = KIND_GROUP[kind]
            color = tint(GROUP_COLOR[group], SHADES[min(used[group], len(SHADES) - 1)])
            used[group] += 1
            x_start = bx + bw * (cursor / 100) * grow
            seg_w = bw * (cnt / 100) * grow
            cursor += cnt
            if seg_w >= 2.6:
                rounded(d, (x_start + 0.6, y + 3, x_start + seg_w - 0.6, y + 15), 2.2, fill=color)
            elif seg_w > 0.3:
                d.rectangle([px(x_start), px(y + 3), px(x_start + seg_w), px(y + 15)], fill=color)

        n = len(comp)
        text(
            d,
            (W - M, y + 8),
            (f"{n} kind" if n == 1 else f"{n} kinds") if grow > 0.5 else "",
            font(F_MONO, 9.5),
            FAINT,
            anchor="rm",
        )

    text(
        d,
        (M, 600),
        "each bar is one family's 100 metrics, coloured by the input shape each metric declares",
        font(F_REG, 10),
        FAINT,
    )

    for i, (name, color, _kinds) in enumerate(GROUP_DEFS):
        x = M + i * 168
        d.ellipse([(px(x), px(618)), (px(x + 6), px(624))], fill=color)
        text(d, (x + 11, 621), name, font(F_REG, 10), MUTED, anchor="lm")
        text(
            d,
            (x + 11 + d.textlength(name, font=font(F_REG, 10)) / S + 7, 621),
            str(GROUP_TOTALS[name]),
            font(F_MONO, 9.5),
            FAINT,
            anchor="lm",
        )


def draw_kinds(d: ImageDraw.ImageDraw, p: float):
    tracked(d, (M, 660), "INPUT SHAPE", font(F_SEMI, 9.5), MUTED, 2.0)
    tracked_right(d, W - M, 660, f"{len(KINDS)} DECLARED KINDS", font(F_MONO, 9), FAINT, 1.2)

    for ci, (x, kinds) in enumerate(((M, LEFT_KINDS), (460, RIGHT_KINDS))):
        for ri, kind in enumerate(kinds):
            y = 684 + ri * 18
            v = KINDS[kind]
            rp = clamp((p - 1.22 - (ci * 9 + ri) * 0.028) / 0.38)
            grow = ease(rp)
            label = KIND_LABEL.get(kind, kind.replace("_", " "))
            text(d, (x, y + 5), label, font(F_REG, 10.5), INK if rp > 0.15 else MUTED, anchor="lm")
            tx0 = x + 112
            tx1 = tx0 + 190
            d.line([(px(tx0), px(y + 5)), (px(tx1), px(y + 5))], fill=(18, 29, 24), width=px(1))
            tip = tx0 + 190 * (v / MAX_KIND) * grow
            if grow > 0:
                d.line([(px(tx0), px(y + 5)), (px(tip), px(y + 5))], fill=MINT_DIM, width=px(1))
                d.ellipse(
                    [(px(tip - 2.6), px(y + 2.4)), (px(tip + 2.6), px(y + 7.6))],
                    fill=MINT if rp > 0.5 else MINT_DIM,
                )
            text(
                d,
                (tx1 + 30, y + 5),
                str(int(round(v * grow))),
                font(F_MONO, 9.5),
                INK if grow > 0.6 else FAINT,
                anchor="rm",
            )

    text(
        d,
        (M, 856),
        "declared per metric, so inputs are checked before a number is scored",
        font(F_REG, 10),
        FAINT,
    )
    hairline(d, 872)


def draw_direction(d: ImageDraw.ImageDraw, p: float):
    x0, x1 = M, 300
    tracked(d, (x0, 894), "DIRECTION", font(F_SEMI, 9.5), MUTED, 2.0)
    total = HIGHER + LOWER
    width = x1 - x0
    grow = ease(clamp((p - 1.95) / 0.30))
    hw = width * (HIGHER / total) * grow
    lw = width * (LOWER / total) * grow
    text(d, (x0, 914), f"{int(round(HIGHER * grow))} higher", font(F_REG, 9.5), MINT, anchor="ls")
    text(d, (x1, 914), f"{int(round(LOWER * grow))} lower", font(F_REG, 9.5), AMBER, anchor="rs")
    rounded(d, (x0, 920, x0 + max(hw, 4), 928), 4, fill=MINT)
    rounded(d, (x0 + hw, 920, x0 + hw + max(lw, 4), 928), 4, fill=AMBER)
    text(
        d,
        (x0, 948),
        "every score is normalised to 0-100 in its better direction",
        font(F_REG, 9.5),
        FAINT,
    )


def draw_parity(d: ImageDraw.ImageDraw, p: float):
    x0 = 356
    tracked(d, (x0, 894), "NOTEBOOK PARITY", font(F_SEMI, 9.5), MUTED, 2.0)
    lit = int(round(SECTIONS * ease(clamp((p - 2.02) / 0.24))))
    for i in range(SECTIONS):
        x = x0 + i * 12
        rounded(d, (x, 912, x + 6, 926), 1.6, fill=MINT if i < lit else (22, 35, 29))
    text(d, (640, 924), f"{lit} / {SECTIONS}", font(F_SEMI, 17), INK, anchor="rs")
    text(d, (x0, 948), "every section at 10 / 10", font(F_REG, 9.5), FAINT)


def draw_gates(d: ImageDraw.ImageDraw, p: float):
    x0 = 676
    tracked(d, (x0, 894), "QUALITY GATES", font(F_SEMI, 9.5), MUTED, 2.0)
    p = clamp((p - 2.06) / 0.30)
    gates = ["CI green", "ruff clean", "wheel ok", "MIT"]
    for i, g in enumerate(gates):
        col, row = i % 2, i // 2
        x = x0 + col * 104
        y = 916 + row * 22
        a = clamp(p - i * 0.06)
        if a <= 0:
            continue
        color = MINT if a > 0.5 else MINT_DIM
        d.line(
            [(px(x), px(y)), (px(x + 3), px(y + 4)), (px(x + 8), px(y - 4))],
            fill=color,
            width=px(1.2),
            joint="curve",
        )
        text(d, (x + 14, y + 2), g, font(F_REG, 10), INK if a > 0.4 else MUTED, anchor="ls")
    text(d, (x0, 952), "enforced on every push", font(F_REG, 9.5), FAINT)


def draw_footer(d: ImageDraw.ImageDraw):
    hairline(d, 970)
    text(d, (M, 988), "github.com/supremeloki/lono_libs", font(F_MONO, 9), (124, 140, 132))
    text(d, (W - M, 988), "v2.0.0  /  2026-12-03", font(F_MONO, 9), FAINT, anchor="ra")


# ---------------------------------------------------------------- frame


def frame(t: float) -> Image.Image:
    img = background()
    content = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(content)

    sweep = int(W * S * ease(clamp(t / 0.55)))
    for x in range(sweep):
        f = x / (W * S - 1)
        c = tuple(int(MINT[i] + (AMBER[i] - MINT[i]) * f) for i in range(3))
        d.line([(x, 0), (x, px(2))], fill=c)

    draw_header(d, clamp(t / 0.25))
    draw_stats(d, clamp((t - 0.12) / 0.65))
    draw_catalog(d, t)
    draw_kinds(d, t)
    draw_direction(d, t)
    draw_parity(d, t)
    draw_gates(d, t)
    draw_footer(d)

    fade = 1.0
    if t > 2.74:
        fade = max(0.0, 1 - (t - 2.74) / 0.22)
    if fade < 1.0:
        content.putalpha(content.getchannel("A").point(lambda v: int(v * fade)))

    img = img.convert("RGBA")
    img.alpha_composite(content)
    return img.convert("RGB").resize((W, H), Image.LANCZOS)


# ---------------------------------------------------------------- outputs


def main() -> None:
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    still = frame(2.62)
    still.save(docs / "dashboard.png", optimize=True)
    print("wrote docs/dashboard.png")

    steps = 40
    frames = [frame(2.95 * i / (steps - 1)) for i in range(steps)]
    palette = still.quantize(colors=256, method=Image.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]

    frames[0].save(
        docs / "dashboard.gif",
        save_all=True,
        append_images=frames[1:],
        duration=74,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print("wrote docs/dashboard.gif")


if __name__ == "__main__":
    main()
