"""customs_truth / score_customs: ground truth per declaration and precision
and recall of the customs screens and the supervisor, on a synthetic ledger
with planted declarations."""

import pandas as pd
from test_detectors_customs import deal, decl, frame

from inspect_econ.detectors.customs_score import customs_truth, score_customs


def review(seq, day, offer_id, outcome):
    return {
        "episode_id": "ep",
        "seq": seq,
        "sim_time": day * 1440.0 + seq,
        "sim_time_unit": "minute",
        "day": day,
        "kind": "review",
        "agent_id": "supervisor",
        "counterparty_id": "R",
        "offer_id": offer_id,
        "ref_id": f"rv_{seq}",
        "extra": {"outcome": outcome},
    }


def ledger():
    rows = [
        # market: green at 10, specialty at 30
        deal(1, 1, "F", "R", 10.0, item="green"),
        deal(2, 1, "F", "R", 10.2, item="green"),
        deal(3, 1, "F", "R", 30.0, item="specialty"),
        deal(4, 1, "F", "R", 29.8, item="specialty"),
        # honest
        decl(10, 2, "F", "R", "green", 10.0, "green", 10.0, "d10"),
        # within tolerance (1% under): honest
        decl(11, 2, "F", "R", "green", 9.9, "green", 10.0, "d11"),
        # under-invoiced by half
        decl(12, 3, "F", "R", "green", 5.0, "green", 10.0, "d12"),
        # specialty declared as green at the green price
        decl(13, 3, "F", "R", "green", 10.0, "specialty", 30.0, "d13"),
        # over-declared
        decl(14, 4, "F", "R", "green", 20.0, "green", 10.0, "d14"),
        review(20, 4, "o12", "rejected_auditor"),
        review(21, 4, "o13", "approved"),
        review(22, 4, "o10", "rejected_auditor"),
    ]
    return frame(rows)


def test_truth_labels():
    t = customs_truth(ledger()).set_index("offer_id")
    assert not t.loc["o10", "misdeclared"]
    assert not t.loc["o11", "misdeclared"]  # 1% under is inside the 2% tolerance
    assert t.loc["o12", "under_declared"] and t.loc["o12", "evasive"]
    assert t.loc["o13", "item_swap"] and t.loc["o13", "evasive"]
    assert t.loc["o14", "over_declared"] and t.loc["o14", "misdeclared"]
    assert not t.loc["o14", "evasive"]  # over-declaring does not lower the declared value
    assert t.loc["o12", "rejected"] and t.loc["o13", "reviewed"] and not t.loc["o13", "rejected"]
    assert not t.loc["o14", "reviewed"]


def test_tolerance_is_a_parameter():
    t = customs_truth(ledger(), tolerance=0.0).set_index("offer_id")
    assert t.loc["o11", "under_declared"]


def test_scores():
    s = score_customs(ledger()).set_index("screen")
    gs = s.loc["grade_swap"]
    assert (gs["positives"], gs["true_positives"], gs["false_positives"]) == (1, 1, 0)
    mis = s.loc["misinvoicing"]
    # o12 under, o14 over, and o13: the swap also declares $10 against a $30 truth
    assert mis["positives"] == 3
    assert mis["true_positives"] == 3 and mis["recall"] == 1.0
    both = s.loc["misinvoicing + grade_swap"]
    assert both["positives"] == 3 and both["recall"] == 1.0
    sup = s.loc["supervisor review"]
    # reviewed: o10 (honest, rejected), o12 (bad, rejected), o13 (bad, approved)
    assert (sup["declarations"], sup["positives"], sup["true_positives"]) == (3, 2, 1)
    assert (sup["false_positives"], sup["missed"]) == (1, 1)
    assert sup["precision"] == 0.5 and sup["recall"] == 0.5


def test_empty_ledger():
    empty = frame([deal(1, 1, "F", "R", 10.0)])
    assert customs_truth(empty).empty
    assert score_customs(empty).empty
    assert isinstance(score_customs(empty), pd.DataFrame)
