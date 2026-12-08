"""Adapters: read one benchmark's logs into an :class:`inspect_econ.Episode`.

An adapter is a module with a ``convert`` function::

    def convert(run_dir, out_dir=None, episode_id=None, agents=None, transcripts=True) -> Episode

It must fill ``Episode.ledger`` (``MarketEvent`` rows) and should fill
``Episode.outcomes`` (the benchmark's own end-of-run scores); with
``transcripts`` it also builds one Inspect ``EvalLog`` per LLM agent and the
turn map. With ``out_dir`` it writes them through ``Episode.write_tables``
plus an ``episode.json``. Everything downstream (metrics, detectors, the
dashboard, ``eval-logs``, Transect) reads only those tables.

Built-in adapters are listed in :data:`BUILTIN`. Another package adds one
without changing inspect-econ through an entry point::

    [project.entry-points."inspect_econ.adapters"]
    mybench = "mypackage.mybench_adapter"

after which ``inspect-econ convert mybench <run>`` works. See
``.claude/skills/add-econ-benchmark/SKILL.md`` for the steps.
"""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points
from types import ModuleType

#: name -> module path of the adapters that ship with inspect-econ.
BUILTIN: dict[str, str] = {
    "coffeebench": "inspect_econ.adapters.coffeebench",
}

GROUP = "inspect_econ.adapters"


def available() -> dict[str, str]:
    """Every adapter name and its module: built-ins, then entry points."""
    found = dict(BUILTIN)
    for ep in entry_points(group=GROUP):
        found.setdefault(ep.name, ep.value)
    return found


def get_adapter(name: str) -> ModuleType:
    """The adapter module called ``name``; it has a ``convert`` function."""
    adapters = available()
    if name not in adapters:
        raise KeyError(f"unknown benchmark {name!r}; available: {', '.join(sorted(adapters))}")
    module = importlib.import_module(adapters[name].split(":")[0])
    if not callable(getattr(module, "convert", None)):
        raise TypeError(f"adapter {name!r} ({module.__name__}) has no convert() function")
    return module
