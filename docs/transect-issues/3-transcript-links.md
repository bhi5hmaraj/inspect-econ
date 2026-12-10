## Problem

A custom layer that finds a suspicious turn can't send the reader to it in the transcript:

1. **No link builder for custom layers.** Transect builds viewer deep links for its own sections ([`_viewer_link`, render.py#L781](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/render.py#L781): Scout viewer, `?event=<uuid>`), but `SectionContext` gives a component only `transcript_id`, `frame` and `n_turns` ([custom.py#L43-L54](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/custom.py#L43-L54)), and `Table` cells can't hold links.
2. **Only a Scout viewer that Transect starts itself.** This builds on #23: with `viewer=False` (the recommended setting for scripted reports) there are no links at all. Beyond a `viewer_url`, we'd like the Inspect log viewer as a target: our reports sit next to an `inspect view bundle`, which opens a sample at an event with
   `index.html#/logs/<log file>/samples/sample/<sample id>/<epoch>/transcript?event=<uuid>`.
3. **Turns count from 0 in the report and from 1 in the Inspect viewer.** An event the report places at turn 40 opens in the viewer as "turn 41/48", so anyone following a link reads it as off by one.

## Direction

```python
# 1. the same builder Transect uses, on the context
Markdown(lambda ctx: f"[turn 40 →]({ctx.link(event_id=uuid_of_turn_40)})")

# a link column in Table: the cell shows `turn`, links to that row's event
Table(["turn", "route", "detail"], frame=findings, links={"turn": "event_uuid"})

# 2. a viewer URL without starting one (#23), and the Inspect log viewer as a target
transect(log, spec, viewer=False,
         viewer_url="../../inspect_view/index.html", viewer_kind="inspect")  # or "scout"
```

3. Count turns from 1 in the report, or label both in tooltips and links, e.g. `turn 40 (41 in the viewer)`.

Our workaround today: a Markdown "Key turns" list of links into the bundled Inspect viewer, built from each turn's `event_uuid` and our own URL builder.

Versions: transect `bcd3bd3` (first seen on `2655747`), inspect-ai 0.3.285.
