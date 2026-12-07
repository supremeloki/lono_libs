# Icon rules — LONO arena

The set is drawn, not imported. Every icon lives in `src/icons.jsx` as plain path data
so the bundle carries no icon library and no font.

## The rules

- **Grid** 24 × 24, artwork inside 2.5–21.5 on both axes.
- **Stroke** 1.5px, `stroke-linecap="round"`, `stroke-linejoin="round"`.
- **No fill**, no gradients, no shadows. `currentColor` only.
- **Hand-drawn drift** coordinates land on .1/.2/.3/.4/.6/.8, never on a perfect 0.5
  grid; parallel lines differ by 0.1–0.2px.
- **Open forms** wherever an icon can be one continuous wander (arrow → up → right),
  rather than closed boxes.
- **One idea per icon**: the mark carries the meaning at 13px, so no secondary detail.

## What the set covers

| name | used for |
| --- | --- |
| `upload` `download` | CSV drop zone, export run |
| `left` `right` `up` `play` | step nav, open run, fit |
| `close` `search` `info` `alert` `check` | drawer, filters, notes, errors |
| `grid` `spark` `table` `layers` `clock` `dot` | tabs, chips, catalogue, timing |
| `chevron` `trophy` | selects, winner tags |

## Adding one

1. Draw inside 24 × 24 at 1.5px with round caps on a paper sketch.
2. Add the path array to `PATHS` in `src/icons.jsx` under the existing name.
3. Render at 13, 14, or 16px and check it against `paper` and `ink` backgrounds.
4. Keep the count of curves low enough that the shape is legible at 13px.

The style is the `draw-icons` approach (skills.ronykax.com/draw-icons): take weight,
corners, and tone from the UI, draw every icon from scratch, then fix what does not
read at real size. There is no icon dependency in `package.json` on purpose.
