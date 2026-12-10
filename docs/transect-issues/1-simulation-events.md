# Simulation events never reach the report

**Why:** In multi-agent evals, the behaviour that matters (collusion, deception, evading oversight) happens between agents and shows up in the environment's events. Transect reads one agent's model and tool calls, so it misses that behaviour.

**What:** Transect
- ignores Inspect info events, so every deal, review and payment a task logs with `transcript().info(...)` is dropped.
- rejects a transcript with two or more peer agents ("no single orchestrator lane"), so agents that trade with each other can't be read in one log.
- shows messages between agents only as tool calls, with no view of who messaged whom.

**PR:** We would like to send a PR that fixes this. Are you open to one, and is there an approach you would prefer?
