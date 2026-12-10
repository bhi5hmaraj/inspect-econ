**What:** A custom layer can't set its own colours or table layout:
- `TurnBand` assigns colours by alphabetical order of the labels.
- The token-spend chart colours a layer's tags with Transect's palette, not the layer's.
- `Table` is always 260 px high, with no paging and no text wrapping, so long cells are cut off.

**Why:** In our reports, rule-breaking turns came out a dark purple, no more noticeable than routine ones, labels changed colour from run to run, and the same label had two colours on one page. The details that explain a finding are the long cells the table cuts off.
