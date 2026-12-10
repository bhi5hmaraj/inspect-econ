**What:** In a custom layer, the turn charts are hard to read together:
- `TurnBand` and `TurnChart` use different margins, so the same turn sits at different x positions (about 30 px apart at turn 0).
- A `TurnChart` whose values are all 0 draws full-height bars.
- Hovering a turn in one chart doesn't mark it in the others.

**Why:** The main use of a turn timeline is lining up what happened at one turn across charts. Misaligned axes and no shared hover make that guesswork, and the all-zero case shows a large value where there is none.
