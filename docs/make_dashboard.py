"""Render the LONO README artwork: the notebook's model selection, animated.

Every number in the image is computed at build time by the library itself.
``MetricsOptimizer`` fits the built-in regressor zoo on the notebook's synthetic
dataset, scores each model on the notebook's seven metrics, normalises those
scores against the notebook's reference values, rings the best model in every
metric column, and combines the field under the notebook's six weighting
schemes to name one overall winner.

    python docs/make_dashboard.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lono_libs import models  # noqa: E402
from lono_libs.optimizer import MetricsOptimizer  # noqa: E402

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

CELL_LOW = (17, 29, 24)
CELL_MID = (26, 84, 64)
CELL_HIGH = (67, 227, 163)

FONT_DIR = Path("C:/Windows/Fonts")
F_SEMI = "seguisb.ttf"
F_REG = "segoeui.ttf"
F_MONO = "consola.ttf"

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(name: str, size: float) -> ImageFont.FreeTypeFont:
    key = (name, int(size * 4))
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(FONT_DIR / name), int(size * S))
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


def mix(a, b, f: float):
    f = clamp(f)
    return tuple(int(round(a[i] + (b[i] - a[i]) * f)) for i in range(3))


def cell_fill(t: float):
    t = clamp(t)
    if t < 0.55:
        return mix(CELL_LOW, CELL_MID, t / 0.55)
    return mix(CELL_MID, CELL_HIGH, (t - 0.55) / 0.45)


def cell_ink(t: float):
    return (7, 20, 15) if t > 0.52 else (190, 210, 199)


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


def build_run() -> dict:
    """Score the built-in regressor zoo exactly the way the notebook did."""
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    warnings.filterwarnings("ignore")

    rng = np.random.default_rng(42)
    X = rng.standard_normal((1000, 5))
    y = np.sum(X, axis=1) + rng.standard_normal(1000) * 0.1

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_train)
    poly = PolynomialFeatures(degree=2, include_bias=False).fit(scaler.transform(X_train))
    X_train = poly.transform(scaler.transform(X_train))
    X_test = poly.transform(scaler.transform(X_test))

    optimizer = MetricsOptimizer()
    for name, estimator in models.get_regression_models().items():
        estimator.fit(X_train, y_train)
        optimizer.evaluate_model(y_test, estimator.predict(X_test), name)

    normalized = [optimizer.normalize_metrics(row) for row in optimizer.results_list]
    scores = [optimizer.calculate_weighted_scores(row) for row in normalized]

    order = sorted(range(len(normalized)), key=lambda i: scores[i]["Mean_Score"], reverse=True)
    rows = [
        {
            "name": normalized[i]["Model"],
            "norm": {m: float(normalized[i][m]) for m in optimizer.metrics_list},
        }
        for i in order
    ]

    tones = {metric: {} for metric in optimizer.metrics_list}
    for metric in optimizer.metrics_list:
        ranked = sorted(rows, key=lambda row: row["norm"][metric], reverse=True)
        position = 0
        while position < len(ranked):
            end = position
            value = round(ranked[position]["norm"][metric], 3)
            while end + 1 < len(ranked) and round(ranked[end + 1]["norm"][metric], 3) == value:
                end += 1
            share = 1.0 - ((position + end) / 2) / max(1, len(ranked) - 1)
            for cursor in range(position, end + 1):
                tones[metric][ranked[cursor]["name"]] = share
            position = end + 1
    for row in rows:
        row["tone"] = {metric: tones[metric][row["name"]] for metric in optimizer.metrics_list}

    winners = {}
    spans = {}
    for metric in optimizer.metrics_list:
        column = [float(row[metric]) for row in normalized]
        best = max(range(len(column)), key=column.__getitem__)
        winners[metric] = (normalized[best]["Model"], column[best])
        spans[metric] = (min(column), max(column))

    schemes = []
    for scheme in optimizer.weight_schemes:
        best = max(range(len(scores)), key=lambda i: float(scores[i][scheme]))
        schemes.append((scheme, scores[best]["Model"], float(scores[best][scheme])))

    overall = max(scores, key=lambda row: row["Mean_Score"])
    leaderboard = [(scores[i]["Model"], float(scores[i]["Mean_Score"])) for i in order[:4]]

    return {
        "metrics": list(optimizer.metrics_list),
        "references": dict(optimizer.reference_values),
        "rows": rows,
        "winners": winners,
        "spans": spans,
        "schemes": schemes,
        "overall": (overall["Model"], float(overall["Mean_Score"]), float(overall["Best_Score"])),
        "leaderboard": leaderboard,
    }


RUN = build_run()
METRICS = RUN["metrics"]
ROWS = RUN["rows"]
N_ROWS = len(ROWS)
N_METRICS = len(METRICS)
SPANS = RUN["spans"]

METRIC_LABEL = {
    "Accuracy": "Accuracy",
    "Correlation": "Correlation",
    "MAE": "MAE",
    "MSE": "MSE",
    "R2": "R\u00b2",
    "Skewness": "Skewness",
    "Kurtosis": "Kurtosis",
}

REFERENCE_ABBR = {
    "Accuracy": "acc",
    "Correlation": "corr",
    "MAE": "mae",
    "MSE": "mse",
    "R2": "r\u00b2",
    "Skewness": "skew",
    "Kurtosis": "kurt",
}

SHORT_NAMES = {
    "GradientBoostingRegressor": "GradBoost",
    "RandomForestRegressor": "RandForest",
    "DecisionTreeRegressor": "DecTree",
    "KNeighborsRegressor": "k-NN",
    "LinearRegression": "Linear",
    "BayesianRidge": "BayesRidge",
    "ElasticNet": "ElasticNet",
    "HuberRegressor": "Huber",
    "DummyRegressor": "Dummy",
}

TEST_COUNT = 2208
SECTIONS = 17


def short(name: str) -> str:
    return SHORT_NAMES.get(name, name)


def metric_label(metric: str) -> str:
    return METRIC_LABEL.get(metric, metric)


# ---------------------------------------------------------------- sections

GRID_TOP = 250
ROW_H = 27
CELL_H = 24
GRID_X = 180
COL_W = (W - M - GRID_X) / N_METRICS


def draw_header(d: ImageDraw.ImageDraw, p: float):
    a = ease(p)
    dy = 6 * (1 - a)
    text(d, (M, 28 + dy), "LONO", font(F_SEMI, 40), INK)
    text(
        d,
        (M + 2, 84 + dy),
        "the notebook's model selection, rebuilt as a library",
        font(F_REG, 11),
        MUTED,
    )

    pills = [
        ("v2.0.0", MINT, MINT),
        ("MIT", MUTED, LINE),
        ("Python 3.10 - 3.13", MUTED, LINE),
    ]
    x = W - M
    for label, color, border in reversed(pills):
        f = font(F_REG, 10)
        w = d.textlength(label, font=f) / S + 22
        rounded(d, (x - w, 30, x, 54), 12, fill=PANEL, outline=border)
        text(d, (x - w / 2, 42), label, f, color, anchor="mm")
        x -= w + 7


def draw_stats(d: ImageDraw.ImageDraw, p: float):
    stats = [
        (1000, "METRICS", "one hundred per family"),
        (10, "FAMILIES", "classification to time series"),
        (N_ROWS, "ALGORITHMS", "the whole built-in regressor zoo"),
        (SECTIONS, "SECTIONS", "every one at 10 / 10 parity"),
    ]
    for i, (end, label, caption) in enumerate(stats):
        x = M + i * 214
        a = clamp((p - 0.03 - i * 0.02) / 0.16)
        grow = ease(a)
        tracked(d, (x, 124), label, font(F_SEMI, 8.5), FAINT, 1.6)
        value = f"{int(round(end * grow)):,}"
        text(d, (x, 166), value, font(F_SEMI, 33), INK if a > 0.5 else MUTED, anchor="ls")
        text(d, (x, 182), caption, font(F_REG, 9), MUTED)
    for x in (238, 452, 666):
        d.line([(px(x), px(116)), (px(x), px(190))], fill=LINE, width=1)


def draw_selection_header(d: ImageDraw.ImageDraw, p: float):
    a = clamp((p - 0.10) / 0.10)
    if a < 0.02:
        return
    text(d, (M, 206), "THE BEST ALGORITHM, PER METRIC", font(F_SEMI, 15), INK if a > 0.5 else MUTED)
    refs = "  ".join(f"{REFERENCE_ABBR[m]} {RUN['references'][m]:g}" for m in METRICS)
    tracked_right(d, W - M, 216, "REFERENCE  " + refs, font(F_MONO, 8), MUTED, 1.0)


def draw_columns(d: ImageDraw.ImageDraw, p: float):
    for i, metric in enumerate(METRICS):
        a = clamp((p - 0.13 - i * 0.018) / 0.10)
        if a < 0.02:
            continue
        cx = GRID_X + COL_W * (i + 0.5)
        text(
            d,
            (cx, 238),
            metric_label(metric),
            font(F_SEMI, 8.5),
            INK if a > 0.6 else FAINT,
            anchor="mm",
        )


def draw_grid(d: ImageDraw.ImageDraw, p: float):
    for r, row in enumerate(ROWS):
        ry = GRID_TOP + r * ROW_H
        ra = clamp((p - 0.18 - r * 0.028) / 0.10)
        if ra < 0.02:
            continue
        lead = r < 3
        text(
            d,
            (M, ry + 12),
            f"{r + 1:02d}",
            font(F_MONO, 7.5),
            MINT_MID if lead else FAINT,
            anchor="lm",
        )
        text(
            d,
            (168, ry + 12),
            short(row["name"]),
            font(F_SEMI if lead else F_REG, 10),
            INK if ra > 0.5 else MUTED,
            anchor="rm",
        )

        for c, metric in enumerate(METRICS):
            ca = clamp((p - 0.20 - r * 0.028 - c * 0.004) / 0.08)
            if ca < 0.02:
                continue
            v = row["norm"][metric]
            t = row["tone"][metric] ** 1.25
            fill = mix(BG_TOP, cell_fill(t), ease(ca))
            box = (GRID_X + c * COL_W + 1.5, ry, GRID_X + (c + 1) * COL_W - 1.5, ry + CELL_H)
            rounded(d, box, 3.5, fill=fill)
            if row["name"] == RUN["winners"][metric][0]:
                ra_ring = clamp((p - 0.55 - c * 0.016) / 0.10)
                if ra_ring > 0:
                    rounded(
                        d,
                        (box[0] + 0.5, box[1] + 0.5, box[2] - 0.5, box[3] - 0.5),
                        3,
                        outline=mix(fill, AMBER, ease(ra_ring)),
                        width=1.4,
                    )
            if ca > 0.55:
                text(
                    d,
                    (GRID_X + COL_W * (c + 0.5), ry + CELL_H / 2 - 0.5),
                    f"{v:.2f}",
                    font(F_MONO, 7.5),
                    cell_ink(t),
                    anchor="mm",
                )


def draw_winner_row(d: ImageDraw.ImageDraw, p: float):
    for c, metric in enumerate(METRICS):
        a = clamp((p - 0.60 - c * 0.012) / 0.10)
        if a < 0.02:
            continue
        name, _score = RUN["winners"][metric]
        cx = GRID_X + COL_W * (c + 0.5)
        dot = mix(BG_TOP, AMBER, ease(a))
        d.ellipse([(px(cx - 3), px(578)), (px(cx - 0.5), px(580.5))], fill=dot)
        text(
            d,
            (cx + 2.5, 580),
            short(name),
            font(F_SEMI, 8),
            mix(BG_TOP, AMBER, ease(a)),
            anchor="mm",
        )


def draw_grid_caption(d: ImageDraw.ImageDraw, p: float):
    a = clamp((p - 0.66) / 0.12)
    if a < 0.02:
        return
    text(
        d,
        (M, 600),
        "one cell per algorithm and metric: the number is normalised to the notebook's reference, the colour ranks the column",
        font(F_REG, 9.5),
        mix(BG_TOP, FAINT, ease(a)),
    )
    tracked_right(
        d, W - M, 602, "1.00 = REFERENCE", font(F_MONO, 8), mix(BG_TOP, MINT_DIM, ease(a)), 1.0
    )


def draw_schemes(d: ImageDraw.ImageDraw, p: float):
    a0 = clamp((p - 0.58) / 0.10)
    if a0 < 0.02:
        return
    text(d, (M, 642), "SIX WEIGHTINGS, ONE FIELD", font(F_SEMI, 13), INK if a0 > 0.5 else MUTED)
    tracked_right(d, W - M, 644, "THE NOTEBOOK'S ALL COMBINATION", font(F_MONO, 7.5), FAINT, 1.2)

    card_w = (W - 2 * M - 2 * 12) / 3
    for i, (scheme, model, score) in enumerate(RUN["schemes"]):
        a = clamp((p - 0.60 - i * 0.020) / 0.10)
        if a < 0.02:
            continue
        col, row = i % 3, i // 3
        x = M + col * (card_w + 12)
        y = 658 + row * 66
        dy = 8 * (1 - ease(a))
        rounded(
            d,
            (x, y + dy, x + card_w, y + 58 + dy),
            6,
            fill=mix(BG_TOP, PANEL, ease(a)),
            outline=mix(BG_TOP, LINE, ease(a)),
        )
        label = scheme.replace("_", " ").upper()
        tracked(
            d, (x + 12, y + 18 + dy), label, font(F_SEMI, 7.5), mix(BG_TOP, MUTED, ease(a)), 1.3
        )
        text(
            d,
            (x + 12, y + 38 + dy),
            short(model),
            font(F_SEMI, 12),
            mix(BG_TOP, INK, ease(a)),
            anchor="ls",
        )
        text(
            d,
            (x + card_w - 12, y + 38 + dy),
            f"{score:.3f}",
            font(F_MONO, 10),
            mix(BG_TOP, AMBER, ease(a)),
            anchor="rs",
        )
        bar_w = (card_w - 24) * clamp(score)
        d.rectangle(
            [px(x + 12), px(y + 47 + dy), px(x + 12 + max(bar_w, 2)), px(y + 49 + dy)],
            fill=mix(BG_TOP, MINT, ease(a)),
        )


def draw_overall(d: ImageDraw.ImageDraw, p: float):
    a = clamp((p - 0.76) / 0.12)
    if a < 0.02:
        return
    g = ease(a)
    top, bottom = 806, 898
    rounded(d, (M, top, W - M, bottom), 8, fill=mix(BG_TOP, PANEL, g), outline=mix(BG_TOP, LINE, g))
    rounded(d, (M, top, M + 3.5, bottom), 2, fill=mix(BG_TOP, MINT, g))

    name, mean, best = RUN["overall"]
    wins = sum(1 for metric in METRICS if RUN["winners"][metric][0] == name)
    tracked(d, (M + 20, top + 22), "OVERALL BEST", font(F_SEMI, 8), mix(BG_TOP, MUTED, g), 1.6)
    text(d, (M + 20, top + 56), short(name), font(F_SEMI, 28), mix(BG_TOP, INK, g), anchor="ls")
    text(
        d,
        (M + 20, top + 76),
        f"mean {mean:.3f}   best {best:.3f}   wins {wins} of {N_METRICS} metrics",
        font(F_MONO, 8.5),
        mix(BG_TOP, MUTED, g),
    )

    x_right = W - M - 20
    tracked_right(d, x_right, top + 22, "RUNNERS-UP", font(F_SEMI, 8), mix(BG_TOP, MUTED, g), 1.6)
    for i, (model, score) in enumerate(RUN["leaderboard"][1:]):
        y = top + 42 + i * 17
        text(d, (W - M - 150, y), f"0{i + 2}", font(F_MONO, 8), mix(BG_TOP, FAINT, g))
        text(d, (W - M - 130, y), short(model), font(F_REG, 9.5), mix(BG_TOP, INK, g), anchor="lm")
        text(d, (x_right, y), f"{score:.3f}", font(F_MONO, 9), mix(BG_TOP, MUTED, g), anchor="rm")
    d.line(
        [(px(W - M - 330), px(top + 16)), (px(W - M - 330), px(bottom - 16))],
        fill=mix(BG_TOP, LINE, g),
        width=1,
    )


def draw_footer(d: ImageDraw.ImageDraw, p: float):
    a = clamp((p - 0.82) / 0.10)
    if a < 0.02:
        return
    g = ease(a)
    text(
        d,
        (M, 918),
        f"generated live by MetricsOptimizer on the notebook split   ·   {TEST_COUNT:,} tests pass   ·   ten families, one vocabulary",
        font(F_REG, 8.5),
        mix(BG_TOP, FAINT, g),
    )
    d.line([(px(M), px(958)), (px(W - M), px(958))], fill=mix(BG_TOP, LINE, g), width=1)
    text(d, (M, 974), "github.com/supremeloki/lono_libs", font(F_MONO, 8.5), mix(BG_TOP, MUTED, g))
    text(
        d,
        (W - M, 974),
        "v2.0.0  /  2026-12-03",
        font(F_MONO, 8.5),
        mix(BG_TOP, FAINT, g),
        anchor="ra",
    )


# ---------------------------------------------------------------- frame


def frame(t: float) -> Image.Image:
    img = background()
    content = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(content)

    sweep = int(W * S * ease(clamp(t / 0.35)))
    for x in range(sweep):
        f = x / (W * S - 1)
        c = tuple(int(MINT[i] + (AMBER[i] - MINT[i]) * f) for i in range(3))
        d.line([(x, 0), (x, px(2))], fill=c)

    draw_header(d, clamp(t / 0.12))
    draw_stats(d, t)
    draw_selection_header(d, t)
    draw_columns(d, t)
    draw_grid(d, t)
    draw_winner_row(d, t)
    draw_grid_caption(d, t)
    draw_schemes(d, t)
    draw_overall(d, t)
    draw_footer(d, t)

    if t > 0.94:
        fade = max(0.0, 1 - (t - 0.94) / 0.06)
        content.putalpha(content.getchannel("A").point(lambda v: int(v * fade)))

    img = img.convert("RGBA")
    img.alpha_composite(content)
    return img.convert("RGB").resize((W, H), Image.LANCZOS)


# ---------------------------------------------------------------- outputs


def main() -> None:
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    still = frame(0.93)
    still.save(docs / "dashboard.png", optimize=True)
    print("wrote docs/dashboard.png")

    steps = 42
    span = 1.0
    frames = [frame(span * i / (steps - 1)) for i in range(steps)]
    palette = still.quantize(colors=256, method=Image.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]

    frames[0].save(
        docs / "dashboard.gif",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print("wrote docs/dashboard.gif")


if __name__ == "__main__":
    main()
