**What:** A custom layer can't link a turn to the transcript:
- Transect builds viewer links for its own sections, but custom layers don't get the link builder.
- Links only work with a Scout viewer that Transect starts itself (related: #23). There's no way to point them at a bundled Inspect log viewer.
- Turns count from 0 in the report and from 1 in the Inspect viewer.

**Why:** A layer that flags a turn should let the reader open that turn and check it. Without links they search the transcript by hand, and once there the turn numbers are off by one.
