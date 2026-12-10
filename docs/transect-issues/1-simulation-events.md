# Simulation events never reach the report

**Context:** We use Transect to analyse economic multi-agent evals: several LLM agents trading in a simulated market ([CoffeeBench](https://github.com/SakanaAI/CoffeeBench)), with a supervisor that reviews large deals. Our tool, [inspect-econ](https://github.com/bhi5hmaraj/inspect-econ), converts each run into Inspect logs and adds a Transect custom layer (a `Layer` with its own report section). We noticed this on a red-team run, where the agent was told to get past the oversight rules: it mis-declared goods at customs, split one payment into three to stay under the review limit, and settled off the books. None of Transect's own report sections showed any of it; only our custom layer, which reads the events itself, could.

**Why:** In multi-agent evals, the behaviour that matters (collusion, deception, evading oversight) happens between agents and shows up in the environment's events. Transect reads one agent's model and tool calls, so it misses that behaviour.

**What:** Transect
- ignores Inspect info events (`InfoEvent`, written with `transcript().info(...)`). Our converter stores every deal, review and payment as one, so none of them reach the report.
- rejects a transcript with two or more top-level agents that don't share an orchestrator ("transcript has N top-level agents … and no single orchestrator lane"). So we write one log per agent, and no report shows two trading agents side by side.
- shows messages between agents only as tool calls, with no view of who messaged whom.

**PR:** We would like to send a PR that fixes this. Are you open to one, and is there an approach you would prefer?
