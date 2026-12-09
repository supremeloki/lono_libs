"""Command line interface for LONO.

Run ``python -m lono_libs --help`` or, after installation, ``lono --help``.

Commands
--------
``list``     show metrics (optionally one category)
``search``   full-text search over names, formulas and tags
``info``     print the full specification of one metric
``demo``     benchmark scikit-learn models on a synthetic dataset
``docs``     write the generated metric reference to Markdown
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from . import __version__
from .registry import (
    all_specs,
    assert_catalog,
    categories,
    category_counts,
    get_spec,
    search,
)
from .types import UnknownMetricError

__all__ = ["build_parser", "main"]


def _cmd_list(args: argparse.Namespace) -> int:
    specs = all_specs(args.category)
    if args.json:
        print(json.dumps([spec.as_dict() for spec in specs], indent=2))
        return 0
    if args.category:
        print(f"{args.category}: {len(specs)} metrics")
    else:
        print(f"{len(specs)} metrics in {len(categories())} categories")
        for name, count in category_counts().items():
            print(f"  {name:<14} {count}")
        print()
    for spec in specs:
        print(spec.name)
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    matches = search(args.query, category=args.category)
    if not matches:
        print(f"no metric matches {args.query!r}")
        return 1
    for spec in matches:
        direction = "↑" if spec.higher_is_better else "↓"
        print(f"{spec.name:<40} {spec.category:<14} {direction}  {spec.formula}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    try:
        spec = get_spec(args.name)
    except UnknownMetricError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(spec.as_dict(), indent=2))
    else:
        print(f"name:            {spec.name}")
        print(f"category:        {spec.category}")
        print(f"input kind:      {spec.kind}")
        print(f"higher is better:{spec.higher_is_better}")
        print(f"tier:            {spec.tier}")
        print(f"formula:         {spec.formula}")
        if spec.tags:
            print(f"tags:            {', '.join(spec.tags)}")
        if spec.notes:
            print(f"notes:           {spec.notes}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    import numpy as np

    from .evaluation import ModelBenchmark

    rng = np.random.default_rng(args.seed)
    if args.task == "regression":
        X = rng.normal(size=(args.samples, 5))
        y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(scale=0.3, size=args.samples)
    else:
        X = rng.normal(size=(args.samples, 5))
        logits = X[:, 0] + X[:, 1] - X[:, 2]
        y = (logits + rng.normal(scale=0.5, size=args.samples) > 0).astype(int)
    bench = ModelBenchmark(task=args.task, random_state=args.seed)
    board = bench.run(X, y)
    print(f"LONO {__version__} — {args.task} leaderboard ({args.samples} samples)")
    print()
    print(board.to_markdown())
    best = board.best()
    if best is not None:
        print()
        print(f"best model: {best.model} ({best.score:.1f}/100)")
    if args.json:
        board.to_json(args.json)
        print(f"written: {args.json}")
    return 0


def _cmd_docs(args: argparse.Namespace) -> int:
    lines = ["# Metric reference", ""]
    lines.append(f"LONO {__version__} ships **{len(all_specs())}** metrics.")
    lines.append("")
    for category in categories():
        specs = all_specs(category)
        lines.append(f"## {category.capitalize()} ({len(specs)})")
        lines.append("")
        lines.append("| Metric | Kind | Better | Formula |")
        lines.append("|---|---|---|---|")
        for spec in specs:
            direction = "higher" if spec.higher_is_better else "lower"
            lines.append(f"| `{spec.name}` | {spec.kind} | {direction} | {spec.formula} |")
        lines.append("")
    text = "\n".join(lines)
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"written {args.output} ({len(text)} bytes, {len(all_specs())} metrics)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lono",
        description="LONO — 1000 metrics for machine-learning evaluation.",
    )
    parser.add_argument("--version", action="version", version=f"lono {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list", help="list metrics")
    listing.add_argument("category", nargs="?", choices=categories() + [None])
    listing.add_argument("--json", action="store_true", help="emit JSON")
    listing.set_defaults(func=_cmd_list)

    finder = sub.add_parser("search", help="search metric names and formulas")
    finder.add_argument("query")
    finder.add_argument("--category", choices=categories())
    finder.set_defaults(func=_cmd_search)

    info = sub.add_parser("info", help="show one metric")
    info.add_argument("name")
    info.add_argument("--json", action="store_true", help="emit JSON")
    info.set_defaults(func=_cmd_info)

    demo = sub.add_parser("demo", help="benchmark models on synthetic data")
    demo.add_argument("--task", choices=["classification", "regression"], default="classification")
    demo.add_argument("--samples", type=int, default=300)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--json", help="also write the leaderboard as JSON")
    demo.set_defaults(func=_cmd_demo)

    docs = sub.add_parser("docs", help="write the metric reference to Markdown")
    docs.add_argument("output", nargs="?", default="docs/metrics-reference.md")
    docs.set_defaults(func=_cmd_docs)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    assert_catalog()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
