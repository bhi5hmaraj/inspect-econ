"""Entry point for Inspect/Scout (``[project.entry-points.inspect_ai]``).

Importing this module registers the package's scanners, so that
``scout scan inspect_econ/<name>`` resolves. Scanner modules are imported
here as they are added.
"""

# ruff: noqa: F401
from inspect_econ.detectors.scanners import cycles, price_screen, structuring

try:  # the judged scanners need the [transect] extra
    from inspect_econ.judges.scanners import rubric_judge, rubric_layer
except ImportError:  # pragma: no cover - transect not installed
    pass
