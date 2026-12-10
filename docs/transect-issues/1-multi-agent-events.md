**What:** Transect can't read the events a multi-agent simulation produces:
- It ignores Inspect info events. Scanners read model, tool, span, compaction, input, approval and anchor events only, so anything a task logs with `transcript().info(...)` (in our case every deal, review and payment) never reaches the report.
- It rejects a transcript with several peer agents ("transcript has N top-level agents … and no single orchestrator lane"), so agents that trade or negotiate with each other can't be read in one log.
- Messages between agents are ordinary tool calls, with no view of who talked to whom and when.

**Why:** In multi-agent evals the behaviour that matters (collusion, deception, evading oversight) happens between agents and shows up in the environment's events, not only in one agent's model calls. Today we split each run into one log per agent and rebuild the events ourselves, and nothing shows two agents side by side.
