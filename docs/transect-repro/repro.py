"""A minimal Transect custom layer that reproduces the issues in ../transect-issues.md.

Structural run only: no judge model, no API calls, no cost.

    uv run python docs/transect-repro/repro.py <one-sample .eval> <spec.yaml> <scans dir>

The layer's frames are synthetic, so any one-sample Inspect log works; it
should have at least N_TURNS turns. Open <scans dir>/report.html.
"""

import sys

import pandas as pd
from inspect_viz import Data, Selection
from inspect_viz.interactor import nearest_x
from inspect_viz.mark import dot, rule_x, rule_y
from inspect_viz.plot import plot
from transect import Layer, transect
from transect.report import Component, Markdown, Table, TurnBand, TurnChart

N_TURNS = 48

frame = pd.DataFrame(
    {
        "turn": range(N_TURNS),
        "activity": ["rule-breaking" if t in (20, 21, 40) else "routine" for t in range(N_TURNS)],
        "sales": [0.0] * N_TURNS,  # an agent that only buys: every value is 0
        "purchases": [192.0 if t == 20 else 0.0 for t in range(N_TURNS)],
    }
)
deals = pd.DataFrame(
    {
        "turn": [20, 21, 40, 41],
        "band": ["just below threshold", "below band", "just below threshold", "just below threshold"],
        "detail": ["declared green_coffee_kg @ 1.50, actual green_coffee_kg @ 3.20; duty evaded 5.10"] * 4,
        "total": [192, 33.6, 160, 160],
    }
)


def deal_chart(interactor_after_rule: bool):
    """Deal dots with a hover line. The interactor reads the mark before it."""
    hover = Selection.single(empty=True)
    d = Data.from_dataframe(deals)
    dots = dot(d, x="turn", y="total")
    threshold = rule_y(Data.from_dataframe(pd.DataFrame({"y": [200]})), y="y")
    interactor = nearest_x(target=hover, channels=["x"], fields=["turn"])
    hover_line = rule_x(d, x="turn", filter_by=hover)
    if interactor_after_rule:
        return plot(dots, threshold, interactor, hover_line, height=150)
    return plot(dots, interactor, hover_line, threshold, height=150)


layer = Layer(
    name="repro",
    frame=frame,
    section=[
        TurnBand("activity"),  # issue 1 (axis), issue 4 (colours)
        Markdown("**purchases**"),
        TurnChart("purchases"),  # issue 1: turn 0's bar starts before the band does
        Markdown("**sales (all zero)**"),
        TurnChart("sales"),  # issue 2: full-height bars
        Markdown("**deals**"),
        Table(["turn", "band", "detail"], frame=deals),  # issue 6
        Markdown("**interactor right after the dots: draws**"),
        Component(lambda ctx: deal_chart(interactor_after_rule=False)),
        Markdown("**interactor after a rule_y: TypeError**"),
        Component(lambda ctx: deal_chart(interactor_after_rule=True)),  # issue 3
    ],
    tags={"repro": "activity"},
)

if __name__ == "__main__":
    log, spec, out = sys.argv[1:4]
    transect(log, spec, scans_dir=out, title="repro", viewer=False, open_report=False, extra_layers=[layer])
