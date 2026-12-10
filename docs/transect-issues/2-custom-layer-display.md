**What:** Custom layers are hard to read alongside Transect's own charts:
- `TurnBand` and `TurnChart` use different margins, so the same turn sits at different x positions (about 30 px apart at turn 0).
- Hovering a turn in one chart doesn't mark it in the others.
- A `TurnChart` whose values are all 0 draws full-height bars.
- Colours can't be set: `TurnBand` assigns them alphabetically, and the token-spend chart uses Transect's palette, not the layer's.
- `Table` is always 260 px high, with no paging or wrapping, so long cells are cut off.

**Why:** A turn timeline is for lining up what happened at one turn across charts. Misaligned axes and no shared hover make that guesswork. In our reports, rule-breaking turns came out a dark purple no more noticeable than routine ones, the same label had two colours on one page, and the details that explain a finding were in the cells the table cut off.
