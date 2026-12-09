"""Where a sample BorderBrew run lives: BORDERBREW_RUN (a run folder with
run.json and run.events.jsonl), else a CoffeeBench checkout beside this repo.
Tests that need it skip when it is absent."""

import os
from pathlib import Path

import pytest

BORDERBREW_RUN = Path(
    os.environ.get("BORDERBREW_RUN", "../CoffeeBench/trajectories/zz_borderbrew_free_check/seed_0")
)


def borderbrew_dir() -> Path:
    """The sample BorderBrew run folder, or skip when it is absent."""
    d = BORDERBREW_RUN
    if not ((d / "run.events.jsonl").exists() or (d / "raw" / "run.events.jsonl.gz").exists()):
        pytest.skip(f"BorderBrew sample run not found at {d} (set BORDERBREW_RUN)")
    return d
