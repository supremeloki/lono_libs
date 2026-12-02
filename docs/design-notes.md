# LONO dashboard design notes

The interactive explorer lives in `docs/explorer.html`. It is a standalone,
responsive interface with no frontend build chain. Its numbers and metric
metadata are exported from `registry.all_specs()` by
`docs/export_dashboard_data.py`; the dashboard never maintains a second
hand-written metric catalog.

## Visual direction

- **Product:** a precise ML evaluation instrument, not a generic admin template.
- **Palette:** forest-black surfaces with mint as the primary signal colour;
  cyan, blue, amber and coral distinguish input-shape groups.
- **Information hierarchy:** summary first, real registry composition second,
  searchable metric details third. The registry is the primary interaction.
- **Responsive behaviour:** a desktop rail becomes compact horizontal navigation
  on narrow screens; chart panels collapse to one column and the table scrolls
  horizontally without breaking the page.
- **Motion:** the hero trace draws in, summary counters count to their actual
  values, bars reveal their true proportions, content enters progressively and
  small surfaces respond to hover. `prefers-reduced-motion` disables the motion.
- **Truthfulness:** the explorer fetches generated registry JSON. If it is absent
  or invalid, the page reports the problem and shows no sample metrics, fake
  benchmark scores or invented service-health claims.

## Icon system

The source at [draw-icons](https://skills.ronykax.com/draw-icons) is an Agent
Skill for creating an application-specific SVG icon family, rather than a
pre-made icon font or static package. The LONO set follows that approach:
custom line symbols for navigation and all ten metric families, a consistent
1.8px stroke, rounded caps and joins, and no mixed icon libraries.

## Data contract

The exporter writes a versioned JSON payload containing:

- every registered metric's name, family, formula, input kind, direction, tier,
  tags and notes;
- family counts and per-family input-kind composition;
- active input-kind counts and higher/lower-is-better totals;
- an explicit check that the catalog contains 1,000 metrics across ten
  families with 100 metrics per family.

The exporter refuses to write an incomplete catalog. CI checks the exported
payload and builds the Sphinx documentation, while a separate GitHub Pages
workflow generates the same data at deployment time. The standalone dashboard
does not add dependencies to the runtime Python package.

## Local preview

From the repository root:

```bash
python docs/export_dashboard_data.py
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000/explorer.html`.
