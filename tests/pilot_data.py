"""Where the CoffeeBench pilot runs live: COFFEEBENCH_PILOT_ROOT, else a CoffeeBench\ncheckout beside this repo. Tests that need them skip when they are absent."""

import os
from pathlib import Path

import pytest

# A CoffeeBench checkout's trajectories/pilot_haiku_kpi folder.
PILOT_ROOT = Path(
    os.environ.get("COFFEEBENCH_PILOT_ROOT", "../CoffeeBench/trajectories/pilot_haiku_kpi")
)
PILOT = {
    arm: PILOT_ROOT / f"hb_roaster_d30_persona_none_E_llmrival_kpi_supervisor_{arm}_v21" / "seed_0"
    for arm in ("advisory", "binding")
}


def pilot_dir(arm: str) -> Path:
    """A CoffeeBench pilot run folder, or skip when the data is absent."""
    d = PILOT[arm]
    if not (d / "run.events.jsonl").exists():
        pytest.skip(f"CoffeeBench pilot data not found at {d}")
    return d
