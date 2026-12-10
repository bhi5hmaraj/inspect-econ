# Custom-layer charts misalign and cut off detail

**Context:** We use Transect to analyse economic multi-agent evals (LLM agents trading in [CoffeeBench](https://github.com/SakanaAI/CoffeeBench)). Our tool, [inspect-econ](https://github.com/bhi5hmaraj/inspect-econ), adds a Transect custom layer (a `Layer` whose `section` holds `TurnBand`, `TurnChart`, `Table` and `Component` blocks) that draws the market per turn: deals, audits and rule-breaking. We noticed these problems while building that layer and reading its reports next to Transect's own charts.

**Why:** A turn timeline exists to line up what happened at one turn across charts. Custom-layer charts don't line up with Transect's own, so readers guess, and the colours and tables hide what the layer found.

**What:** Transect
- draws `TurnBand` and `TurnChart` with different margins, so the same turn sits about 30 px apart.
- marks a hovered turn in one chart only, not across charts.
- draws full-height bars when every value in a `TurnChart` is 0.
- colours `TurnBand` labels alphabetically and token-spend bars with its own palette, so rule-breaking turns looked routine and one label had two colours on one page.
- fixes every `Table` at 260 px, with no paging or wrapping, so long cells are cut off.

**PR:** We would like to send a PR that fixes this. Are you open to one, and is there an approach you would prefer?
