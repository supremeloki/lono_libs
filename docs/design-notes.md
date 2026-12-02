# Dashboard design notes

The README artwork is generated from the live registry by `docs/make_dashboard.py`.
Its layout follows ten skills and references that were read before drawing anything.

| # | Skill | Source | What it contributed here |
|---|-------|--------|--------------------------|
| 1 | dashboard-design | [abdiraimov-otabek/dashboard-design-skill](https://github.com/abdiraimov-otabek/dashboard-design-skill) | One question per screen, calm colour only where it means something, honest numbers, a screenshot QA pass. |
| 2 | frontend-design | [Anthropic frontend-design skill](https://www.claudecodeagents.com/skills/anthropic-frontend-design) | Distinctive typography and a deliberate palette instead of generic AI cards. |
| 3 | data-visualization | [NTCoding/claude-skillz](https://github.com/NTCoding/claude-skillz/blob/main/data-visualization/SKILL.md) | Perceptual foundations, chart choice, contrast and accessibility. |
| 4 | tufte-claude-skill | [aref-vc/tufte-claude-skill](https://github.com/aref-vc/tufte-claude-skill) | Maximum data-ink: no decorative frames, no gradients on data, no shadow. |
| 5 | dataviz-skill | [indi256s/dataviz-skill](https://github.com/indi256s/dataviz-skill) | A dark instrument-panel aesthetic with a single accent per meaning. |
| 6 | chart-designer | [claude-office-skills](https://github.com/claude-office-skills/skills/blob/main/chart-designer/SKILL.md) | The distribution is a lollipop chart: 18 kinds on one shared scale, not a pie. |
| 7 | draw-icons | [skills.ronykax.com/draw-icons](https://skills.ronykax.com/draw-icons) | Icon rules: one stroke weight, rounded caps, no filled decoration; the check marks follow it. |
| 8 | animated-svg | [omkamal/animated-diagrams-skill](https://github.com/omkamal/animated-diagrams-skill) | Motion must explain the data: ticks fill, bars grow, counters count. |
| 9 | dashmotion | [csthink/dashmotion](https://github.com/csthink/dashmotion) | A build-up sequence with a hold and a clean loop, not constant noise. |
| 10 | motion-design-skills | [PHANTOMTONYT/motion-design-skills](https://github.com/PHANTOMTONYT/motion-design-skills) | Staggered timing and a data-chart motion style rather than ornamental animation. |

## Rules applied

- **No purple.** The palette is near-black green with five data tones: mint (`#43E3A3`),
  cyan (`#5AC8F0`), blue (`#6FA8F0`), amber (`#F4B74E`) and coral (`#F07A5F`). Amber is
  the only warm tone used for a negative direction, and nothing sits in the violet range.
- **Every mark is data.** Each catalog bar is one family's 100 metrics, split by the input
  shape those metrics declare. The 18 lollipops are the exact kind counts, read from
  `registry.all_specs()` at build time. The 17 parity ticks are the notebook sections.
- **One scale.** Every family bar is 600 px for 100 metrics, and both input-kind columns
  share one pixels-per-metric scale, so lengths are comparable.
- **Motion has a reason.** The top edge sweeps once, counters count to their real values,
  family bars fill in sequence, lollipops grow to their counts, then the frame holds and
  fades. Nothing moves for decoration.
- **The artwork cannot drift.** `python docs/make_dashboard.py` re-reads the catalog, so a
  new metric, family or input kind changes the image instead of leaving a stale claim behind.
