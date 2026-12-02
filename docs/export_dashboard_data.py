"""Export LONO's real metric registry for the interactive dashboard.

Run from the repository root:
    python docs/export_dashboard_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lono_libs import registry  # noqa: E402
from lono_libs.types import CATEGORIES  # noqa: E402

KIND_GROUPS = {
    "numeric": {"vectors", "continuous", "series", "discrete"},
    "labels": {"labels", "multilabel", "features_labels", "clusters"},
    "scores": {"scores", "ratings"},
    "probability": {
        "proba",
        "distribution",
        "distribution_real",
        "distribution_positive",
        "distribution_unit",
        "distribution_count",
        "intervals",
        "samples",
    },
    "text": {"strings"},
}
GROUP_LABELS = {
    "numeric": "Numeric",
    "labels": "Labels & clusters",
    "scores": "Scores & ratings",
    "probability": "Probability",
    "text": "Text",
}


def _version() -> str:
    try:
        return metadata.version("lono_libs")
    except metadata.PackageNotFoundError:
        return "source checkout"


def build_payload() -> dict[str, Any]:
    specs = registry.all_specs()
    category_counts = registry.category_counts()
    kind_counts = Counter(spec.kind for spec in specs)
    direction_counts = Counter(spec.higher_is_better for spec in specs)
    tier_counts = Counter(spec.tier for spec in specs)

    families = []
    for category in CATEGORIES:
        family_specs = [spec for spec in specs if spec.category == category]
        local_kinds = Counter(spec.kind for spec in family_specs)
        families.append(
            {
                "name": category,
                "label": category.replace("timeseries", "time series").replace("_", " ").title(),
                "count": category_counts[category],
                "kind_count": len(local_kinds),
                "kind_counts": [
                    {"name": name, "count": count}
                    for name, count in sorted(
                        local_kinds.items(), key=lambda item: (-item[1], item[0])
                    )
                ],
            }
        )

    kinds = []
    for name, count in sorted(kind_counts.items(), key=lambda item: (-item[1], item[0])):
        group = next((key for key, members in KIND_GROUPS.items() if name in members), "other")
        kinds.append(
            {
                "name": name,
                "label": name.replace("_", " "),
                "count": count,
                "group": group,
                "group_label": GROUP_LABELS.get(group, "Other"),
            }
        )

    expected_metrics = len(CATEGORIES) * 100
    complete = len(specs) == expected_metrics and all(
        category_counts[name] == 100 for name in CATEGORIES
    )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": _version(),
        "totals": {
            "metrics": len(specs),
            "families": len(CATEGORIES),
            "active_kinds": len(kind_counts),
            "higher_is_better": direction_counts[True],
            "lower_is_better": direction_counts[False],
            "expected_metrics": expected_metrics,
            "catalog_complete": complete,
            "tiers": dict(sorted(tier_counts.items())),
        },
        "families": families,
        "kinds": kinds,
        "metrics": [spec.as_dict() for spec in specs],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LONO's metric registry for the dashboard.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs" / "dashboard-data.json",
        help="Output JSON path (default: docs/dashboard-data.json).",
    )
    args = parser.parse_args()
    payload = build_payload()
    if not payload["totals"]["catalog_complete"]:
        raise SystemExit(
            "Refusing to export an incomplete catalog: "
            f"{payload['totals']['metrics']} metrics across "
            f"{payload['totals']['families']} families."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        f"Exported {payload['totals']['metrics']} metrics, "
        f"{payload['totals']['families']} families and "
        f"{payload['totals']['active_kinds']} active input kinds to {args.output}"
    )


if __name__ == "__main__":
    main()
