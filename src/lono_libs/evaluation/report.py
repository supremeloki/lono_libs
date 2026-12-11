"""Report helpers for evaluation results.

They intentionally depend on nothing but the standard library, so a CI job can
print a table without pandas or matplotlib installed.  When pandas *is*
available :func:`to_frame` returns a ``DataFrame``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

__all__ = ["format_table", "leaderboard_markdown", "markdown_report", "to_frame"]


def format_table(
    rows: Sequence[Dict[str, Any]],
    columns: Optional[Sequence[str]] = None,
    *,
    floatfmt: str = ".4f",
) -> str:
    """Render a list of dictionaries as a fixed-width text table."""

    if not rows:
        return ""
    columns = list(columns) if columns is not None else list(rows[0])
    widths = {column: len(column) for column in columns}
    rendered: List[List[str]] = []
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column, "")
            text = f"{value:{floatfmt}}" if isinstance(value, float) else str(value)
            cells.append(text)
            widths[column] = max(widths[column], len(text))
        rendered.append(cells)
    line = "  ".join("-" * widths[column] for column in columns)
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    body = [
        "  ".join(cell.ljust(widths[column]) for cell, column in zip(cells, columns))
        for cells in rendered
    ]
    return "\n".join([header, line, *body])


def leaderboard_markdown(board: Any) -> str:
    """Markdown table for a :class:`~lono_libs.evaluation.ModelBenchmark` result."""

    return str(board.to_markdown())


def markdown_report(board: Any, *, title: str = "Model leaderboard") -> str:
    """A short standalone Markdown report."""

    best = board.best()
    lines = [f"# {title}", ""]
    if best is not None:
        lines += [
            f"**Best model:** `{best.model}` with a composite score of **{best.score:.1f}/100**.",
            "",
        ]
    lines += ["## Leaderboard", "", board.to_markdown(), ""]
    return "\n".join(lines)


def to_frame(results: Sequence[Any]) -> Any:
    """Convert metric results or leaderboard rows to a ``pandas.DataFrame``."""

    import pandas as pd

    return pd.DataFrame([item.as_dict() for item in results])
