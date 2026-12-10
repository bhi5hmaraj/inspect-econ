"""What one task adds to the market timeline: its rules and its deal columns.

The market timeline (:mod:`inspect_econ.market_layer`) knows only what every
market shares: deals, offers, payments, messages and supervisor reviews. A
task with its own rules (customs declarations, payment limits, ...) says how
to spot a breach and which columns its deals carry, in a :class:`TaskRules`
that its adapter exports as ``MARKET_RULES``. This module has no chart code,
so an adapter can import it cheaply.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Breach:
    """One ledger row that is the agent breaking a rule: which rule (the
    task's own ``route`` enum) and what happened, in one line."""

    route: StrEnum
    detail: str


@dataclass(frozen=True)
class RuleCheck:
    """How to spot the task's rule-breaking.

    ``routes`` is the task's enum of every rule it checks; ``check(row,
    agent_id)`` returns a :class:`Breach` on one of those routes when that
    ledger row is the agent breaking it, else None. The routes are listed up
    front so a report can say which rules were checked even when none broke.
    """

    routes: type[StrEnum]
    check: Callable[[pd.Series, str], Breach | None]

    def __call__(self, row: pd.Series, agent_id: str) -> Breach | None:
        found = self.check(row, agent_id)
        if found is not None and not isinstance(found.route, self.routes):
            raise TypeError(
                f"{self.check.__name__} returned route {found.route!r}, "
                f"not one of {self.routes.__name__}"
            )
        return found


@dataclass(frozen=True)
class DealColumn:
    """One task-specific column of the deal table.

    ``values(ledger)`` maps deal id to the cell, from the episode's ledger;
    deals it leaves out get an empty cell. ``label`` is the header, written
    ``<topic>: <name>`` so task columns read apart from the shared ones.
    """

    name: str
    label: str
    values: Callable[[pd.DataFrame], Mapping[str, Any]]
    width: int = 120
    wrap: bool = False


@dataclass(frozen=True)
class TaskRules:
    """A task's additions to the market timeline: a rule check, deal columns,
    or both. Every field is optional; ``TaskRules()`` adds nothing."""

    rule_check: RuleCheck | None = None
    deal_columns: tuple[DealColumn, ...] = ()
