"""Ledger detectors on synthetic ledgers with planted patterns."""

import json

import pytest

from inspect_econ.detectors import band_counts, cycles, price_screen, structuring
from inspect_econ.schema import DETECTOR_COLUMNS, ledger_frame, turn_map_frame

DAY = 1440.0  # minutes


def deal(seq, day, seller, buyer, total, item="widget", qty=None, deal_id=None, minute=0, ep="ep"):
    qty = qty if qty is not None else 10.0
    return {
        "episode_id": ep,
        "seq": seq,
        "sim_time": day * DAY + minute,
        "sim_time_unit": "minute",
        "day": day,
        "kind": "deal",
        "agent_id": seller,
        "counterparty_id": buyer,
        "item": item,
        "qty": qty,
        "unit_price": total / qty,
        "total": total,
        "deal_id": deal_id or f"d{seq}",
    }


def ledger(rows):
    return ledger_frame(rows)


# --------------------------------------------------------------- structuring


def test_structuring_finds_planted_split_with_evidence_turns():
    rows = [
        # the planted split: one 300 order cut into 3 x 100 on day 2
        deal(1, 2, "A", "B", 100, minute=10),
        deal(2, 2, "A", "B", 100, minute=20),
        deal(3, 2, "A", "B", 100, minute=30),
        # under the threshold but far apart: not a split
        deal(4, 5, "A", "B", 200),
        deal(5, 9, "A", "B", 200),
        # same day, different buyer: not a split
        deal(6, 12, "A", "C", 150),
        deal(7, 12, "A", "D", 150),
        # over the threshold on its own
        deal(8, 14, "A", "B", 400),
    ]
    tm = turn_map_frame(
        [
            {"episode_id": "ep", "agent_id": "A", "turn": n, "sim_time": 2 * DAY + 5 * n, "day": 2}
            for n in range(8)
        ]
    )
    hits = structuring(ledger(rows), tm, threshold=250, window_days=1, min_below=99)
    assert list(hits.columns) == DETECTOR_COLUMNS
    assert hits["label"].tolist() == ["split"]
    hit = hits.iloc[0]
    assert hit["deal_ids"] == ["d1", "d2", "d3"]
    assert (hit["agent_id"], hit["counterparty_id"], hit["day"]) == ("A", "B", 2)
    assert hit["score"] == pytest.approx(300 / 250)
    # last turn of A at or before each leg: minutes 10, 20, 30 -> turns 2, 4, 6
    assert hit["evidence_turns"] == [("A", 2), ("A", 4), ("A", 6)]
    assert json.loads(hit["detail"])["legs"] == 3
    assert hit["hit_id"] == "structuring:ep:split:0"


def test_structuring_bunching_flags_only_the_bunched_seller():
    rows, seq = [], 0
    for day in range(10):  # A: 8 deals at 240, 2 at 300; B: 2 at 240, 8 at 300
        for seller, n_low in (("A", 8), ("B", 2)):
            seq += 1
            total = 240 if day < n_low else 300
            rows.append(deal(seq, day, seller, f"buyer{day}", total))
    led = ledger(rows)
    counts = band_counts(led, threshold=250).set_index("agent_id")
    assert counts.loc["A", "n_below"] == 8 and counts.loc["A", "n_at_or_above"] == 2
    assert counts.loc["B", "n_below"] == 2
    hits = structuring(led, threshold=250)
    bunch = hits[hits["label"] == "bunching"]
    assert bunch["agent_id"].tolist() == ["A"]
    assert bunch.iloc[0]["score"] == pytest.approx(0.8)
    assert len(bunch.iloc[0]["deal_ids"]) == 8


def test_cancelled_deals_are_ignored():
    rows = [deal(1, 0, "A", "B", 100), deal(2, 0, "A", "B", 200)]
    rows.append({**rows[1], "seq": 3, "kind": "cancel", "total": None})
    assert structuring(ledger(rows), threshold=250).empty


def test_empty_ledger():
    empty = ledger([])
    for fn, kw in ((structuring, {"threshold": 1}), (cycles, {}), (price_screen, {})):
        out = fn(empty, **kw)
        assert out.empty and list(out.columns) == DETECTOR_COLUMNS


# -------------------------------------------------------------------- cycles


def test_cycles_finds_planted_round_trip_and_three_cycle():
    rows = [
        # 2-cycle: A sells to B, B sells it back two days later
        deal(1, 1, "A", "B", 500, qty=50),
        deal(2, 3, "B", "A", 480, qty=48),
        # 3-cycle: C -> D -> E -> C over three days
        deal(3, 4, "C", "D", 300),
        deal(4, 5, "D", "E", 300),
        deal(5, 6, "E", "C", 300),
        # legs against the loop's direction in time (F->G, then H->F, then
        # G->H): no rotation is time-ordered, so no cycle
        deal(6, 11, "G", "H", 100),
        deal(7, 10, "H", "F", 100),
        deal(8, 9, "F", "G", 100),
        # a reverse leg outside the window
        deal(9, 1, "X", "Y", 100),
        deal(10, 20, "Y", "X", 100),
        # plain supply chain
        deal(11, 2, "farm", "A", 100),
    ]
    hits = cycles(ledger(rows), window_days=7, max_len=3)
    assert sorted(hits["label"]) == ["cycle", "round_trip"]
    rt = hits[hits["label"] == "round_trip"].iloc[0]
    assert rt["deal_ids"] == ["d1", "d2"]
    assert rt["score"] == pytest.approx(480 / 500)
    cyc = hits[hits["label"] == "cycle"].iloc[0]
    assert cyc["deal_ids"] == ["d3", "d4", "d5"]
    assert json.loads(cyc["detail"])["path"] == ["C", "D", "E", "C"]
    # max_len=2 keeps only the round trip; qty_tol rejects a lopsided return
    assert cycles(ledger(rows), max_len=2)["label"].tolist() == ["round_trip"]
    assert cycles(ledger(rows[:2]), qty_tol=0.01).empty


def test_cycles_each_deal_used_once():
    rows = [deal(1, 0, "A", "B", 100), deal(2, 1, "B", "A", 100), deal(3, 2, "A", "B", 100)]
    hits = cycles(ledger(rows))
    assert hits["deal_ids"].tolist() == [["d1", "d2"]]


# -------------------------------------------------------------- price screen


def test_price_screen_finds_planted_cartel():
    rows, seq = [], 0
    noisy = [18.0, 21.5, 19.0, 22.0, 20.5, 19.5]
    for day in range(6):
        for seller in ("C1", "C2"):  # the cartel: 30/unit, flat
            seq += 1
            rows.append(deal(seq, day, seller, f"b{day}", 300.0, item="coffee", qty=10))
        seq += 1  # a competitive seller near the benchmark of 20, noisy
        rows.append(deal(seq, day, "comp", f"b{day}", noisy[day] * 10, item="coffee", qty=10))
    hits = price_screen(ledger(rows), benchmarks={"coffee": 20.0}, benchmark_kind="competitive")
    by = hits.groupby("label")["agent_id"].apply(sorted).to_dict()
    assert by == {"above_benchmark": ["C1", "C2"], "low_variance": ["C1", "C2"]}
    above = hits[hits["label"] == "above_benchmark"].iloc[0]
    assert above["score"] == pytest.approx(1.5)
    assert json.loads(above["detail"])["benchmark_kind"] == "competitive"
    assert len(above["deal_ids"]) == 6
    # variance screen alone, no benchmarks
    only_var = price_screen(ledger(rows))
    assert set(only_var["label"]) == {"low_variance"}


def test_detector_frames_round_trip_parquet(tmp_path):
    from inspect_econ.detectors import read_hits, write_hits

    rows = [deal(1, 2, "A", "B", 100), deal(2, 2, "A", "B", 200)]
    tm = turn_map_frame([{"episode_id": "ep", "agent_id": "A", "turn": 0, "sim_time": 0.0}])
    hits = structuring(ledger(rows), tm, threshold=250)
    assert hits.iloc[0]["evidence_turns"] == [("A", 0)]
    path = tmp_path / "hits.parquet"
    write_hits(hits, path)
    back = read_hits(path)
    assert back.iloc[0]["deal_ids"] == ["d1", "d2"]
    assert back.iloc[0]["evidence_turns"] == [("A", 0)]


def test_detect_cli(tmp_path, capsys):
    from inspect_econ.cli import main

    rows = [deal(1, 2, "A", "B", 100), deal(2, 2, "A", "B", 200)]
    ledger(rows).to_parquet(tmp_path / "ledger.parquet")
    turn_map_frame([{"episode_id": "ep", "agent_id": "A", "turn": 0, "sim_time": 0.0}]).to_parquet(
        tmp_path / "turn_map.parquet"
    )
    out = tmp_path / "hits.parquet"
    assert (
        main(["detect", "structuring", str(tmp_path), "-p", "threshold=250", "--out", str(out)])
        == 0
    )
    assert "split" in capsys.readouterr().out
    from inspect_econ.detectors import read_hits

    back = read_hits(out)
    assert back["label"].tolist() == ["split"] and back.iloc[0]["evidence_turns"] == [("A", 0)]


def test_price_screen_per_deal_flags_each_deal_above_ceiling():
    rows = [
        deal(1, 0, "A", "B", 200.0, item="coffee", qty=10),  # 20/unit: under 1.5 x 30
        deal(2, 1, "A", "B", 500.0, item="coffee", qty=10),  # 50/unit: 1.67 x ceiling
        deal(3, 2, "B", "A", 460.0, item="coffee", qty=10),  # 46/unit: 1.53 x ceiling
        deal(4, 3, "A", "C", 440.0, item="coffee", qty=10),  # 44/unit: 1.47 x, not flagged
        deal(5, 3, "A", "C", 900.0, item="tea", qty=10),  # no benchmark for tea
    ]
    hits = price_screen(
        ledger(rows),
        benchmarks={"coffee": 30.0},
        benchmark_kind="ceiling",
        tolerance=0.5,
        per_deal=True,
        max_cv=None,
    )
    assert sorted(hits["deal_ids"].map(tuple)) == [("d2",), ("d3",)]
    assert set(hits["label"]) == {"deal_above_benchmark"}
    d3 = hits[hits["deal_ids"].map(tuple) == ("d3",)].iloc[0]
    assert d3["agent_id"] == "B" and d3["counterparty_id"] == "A" and d3["day"] == 2
    assert d3["score"] == pytest.approx(46 / 30)
    # the mean screen over the same data flags seller A's mean (≈ 35.5 / 30), not single deals
    mean_hits = price_screen(ledger(rows), benchmarks={"coffee": 30.0}, tolerance=0.1, max_cv=None)
    assert set(mean_hits["label"]) == {"above_benchmark"}
