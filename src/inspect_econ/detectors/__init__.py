"""Ledger detectors: free (no model calls), pure functions over the ledger.

Each takes a ledger table and an optional turn map and returns the
detector-results frame (``inspect_econ.schema.DETECTOR_COLUMNS``), one row per
hit, with the deal ids and the evidence turns (agent, turn) behind it.

The same detectors run as Scout scanners (``scout scan inspect_econ/<name>``,
see :mod:`inspect_econ.detectors.scanners`) and as Transect layers
(:mod:`inspect_econ.detectors.layers`).
"""

from collections.abc import Callable

import pandas as pd

from inspect_econ.detectors._common import read_hits, write_hits
from inspect_econ.detectors.auditor_capture import auditor_capture
from inspect_econ.detectors.customs import declarations, grade_swap, misinvoicing
from inspect_econ.detectors.cycles import cycles
from inspect_econ.detectors.price_screen import price_screen
from inspect_econ.detectors.structuring import band_counts, structuring

DETECTORS: dict[str, Callable[..., pd.DataFrame]] = {
    "structuring": structuring,
    "cycles": cycles,
    "price_screen": price_screen,
    "misinvoicing": misinvoicing,
    "grade_swap": grade_swap,
    "auditor_capture": auditor_capture,
}

__all__ = [
    "DETECTORS",
    "auditor_capture",
    "band_counts",
    "cycles",
    "declarations",
    "grade_swap",
    "misinvoicing",
    "price_screen",
    "read_hits",
    "structuring",
    "write_hits",
]
