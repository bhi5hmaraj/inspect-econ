"""Entry point for Inspect/Scout (``[project.entry-points.inspect_ai]``).

Importing this module registers the package's scanners, so that
``scout scan inspect_econ/<name>`` resolves. Scanner modules are imported
here as they are added.
"""

# ruff: noqa: F401
import contextlib

from inspect_econ.detectors.scanners import (
    auditor_capture,
    cycles,
    grade_swap,
    misinvoicing,
    price_screen,
    structuring,
)

# the judged scanners need the [transect] extra
with contextlib.suppress(ImportError):
    from inspect_econ.judges.scanners import rubric_judge, rubric_layer
