# Flagged turns can't open the transcript

**Why:** A custom layer that flags a turn should let the reader open that turn and check it. Without a link, readers search the transcript by hand.

**What:** Transect
- builds viewer links for its own sections, but not for custom layers.
- builds links only to a Scout viewer it starts itself (see #23), never to a bundled Inspect log viewer.
- counts turns from 0 while the Inspect viewer counts from 1, so a linked turn reads off by one.

**PR:** We would like to send a PR that fixes this. Are you open to one, and is there an approach you would prefer?
