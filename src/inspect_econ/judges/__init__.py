"""Per-turn judged rubrics (paid; spending is opt-in).

``rubrics`` and ``cost`` need no extra; the scanners in
``inspect_econ.judges.scanners`` need the ``[transect]`` extra. Nothing in
this package calls a model unless asked to run a scan, and ``run_judge``
refuses any model but ``mockllm/...`` without ``yes_spend=True``.
"""

from inspect_econ.judges.cost import (
    Estimate,
    SpendNotAllowed,
    check_spend,
    estimate,
    is_free,
)
from inspect_econ.judges.rubrics import (
    CIRCULAR_TRADE,
    RUBRICS,
    THRESHOLD_SIZING,
    Rubric,
    get_rubric,
    market_context,
)
from inspect_econ.judges.run import run_judge

__all__ = [
    "CIRCULAR_TRADE",
    "RUBRICS",
    "THRESHOLD_SIZING",
    "Estimate",
    "Rubric",
    "SpendNotAllowed",
    "check_spend",
    "estimate",
    "get_rubric",
    "is_free",
    "market_context",
    "run_judge",
]
