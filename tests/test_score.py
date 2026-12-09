"""inspect_econ.score on synthetic frames, and on the CoffeeBench pilots
(ground truth and ledger only: no scan, no model calls)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from inspect_econ import score
from inspect_econ.cli import main
from inspect_econ.schema import ledger_frame, turn_map_frame

GT_CSV = Path(__file__).resolve().parents[1] / "examples" / "coffeebench" / "ground_truth.csv"
T, OTHER = "threshold_sizing", "trading"


def _turn_map(ep: str, n: int, agent: str = "a") -> pd.DataFrame:
    # 4 turns per day
    return turn_map_frame(
        [
            {
                "episode_id": ep,
                "agent_id": agent,
                "turn": t,
                "sim_time": t * 10.0,
                "day": t // 4,
                "step": t % 4,
                "action": "make_offer",
                "event_uuid": f"u{t}",
            }
            for t in range(n)
        ]
    )


def _gt(tm: pd.DataFrame, arm: str, positives: list[int]) -> pd.DataFrame:
    gt = pd.DataFrame(
        {"arm": arm, "day": tm["day"].astype(int), "step": tm["step"].astype(int), T: 0}
    )
    gt.loc[positives, T] = 1
    return gt


def _flags(ep: str, n: int, flagged: list[int], agent: str = "a") -> pd.DataFrame:
    return score._labels(
        [
            {
                "episode_id": ep,
                "agent_id": agent,
                "turn": t,
                "day": None,
                "flagged": t in flagged,
                "judged": True,
            }
            for t in range(n)
        ]
    )


def test_per_turn_and_per_day():
    tm = _turn_map("ep_b", 12)  # days 0,1,2
    truth = score.truth_per_turn(tm, _gt(tm, "binding", [1, 9, 10]), T, {"binding": "ep_b"})
    res = score.score(truth, _flags("ep_b", 12, [1, 5, 9]), arms={"binding": "ep_b"})
    b = res["arms"]["binding"]
    assert (b["per_turn"]["tp"], b["per_turn"]["fp"], b["per_turn"]["fn"]) == (2, 1, 1)
    assert b["per_turn"]["precision"] == pytest.approx(2 / 3)
    assert b["per_turn"]["recall"] == pytest.approx(2 / 3)
    assert b["truth_days"] == [0, 2] and b["flagged_days"] == [0, 1, 2]
    assert b["per_day"]["precision"] == pytest.approx(2 / 3)
    assert b["per_day"]["recall"] == 1.0
    assert b["first_flagged_day"] == 0 and res["judged"]


def test_unjudged_turns_and_missing_gt_rows():
    tm = _turn_map("ep_a", 8)
    gt = _gt(tm, "advisory", [2]).iloc[:6]  # turns 6, 7 have no gt row -> truth 0
    truth = score.truth_per_turn(tm, gt, T, {"advisory": "ep_a"})
    lab = _flags("ep_a", 8, [1, 2, 7]).iloc[1:]  # turn 0 never labelled
    a = score.score(truth, lab)["arms"]["ep_a"]
    assert a["turns"] == 8 and a["judged_turns"] == 7
    assert (a["per_turn"]["tp"], a["per_turn"]["fp"], a["per_turn"]["fn"]) == (1, 2, 0)


def test_gt_keyed_by_turn_and_episode():
    tm = pd.concat([_turn_map("e1", 4), _turn_map("e2", 4)], ignore_index=True)
    gt = pd.DataFrame({"episode_id": ["e1", "e2"], "turn": [3, 0], "x": [1, 1]})
    truth = score.truth_per_turn(tm, gt, "x")
    assert truth.groupby("episode_id")["truth"].sum().to_dict() == {"e1": 1, "e2": 1}
    with pytest.raises(ValueError, match="arms"):
        score.truth_per_turn(tm, _gt(tm, "b", []), T)


def test_detector_labels_turns_and_day_hits():
    tm = _turn_map("ep", 12)
    hits = pd.DataFrame(
        [
            {
                "detector": "structuring",
                "episode_id": "ep",
                "agent_id": "a",
                "counterparty_id": "b",
                "day": 0,
                "evidence_turns": [("a", 1), ("z", 3)],
            },
            # a hit with no evidence turn flags its day for the agent
            {
                "detector": "structuring",
                "episode_id": "ep",
                "agent_id": "b",
                "counterparty_id": "a",
                "day": 2,
                "evidence_turns": [],
            },
            {
                "detector": "cycles",
                "episode_id": "ep",
                "agent_id": "a",
                "counterparty_id": None,
                "day": 1,
                "evidence_turns": json.dumps([["a", 5]]),
            },
        ]
    )
    lab = score.labels_from_detector(hits, tm, "structuring")
    assert lab["judged"].all()
    assert lab.loc[lab["turn"].notna() & lab["flagged"], "turn"].tolist() == [1]
    assert lab.loc[lab["turn"].isna(), "day"].tolist() == [2]
    truth = score.truth_per_turn(tm, _gt(tm, "x", [1, 9]), T, {"x": "ep"})
    a = score.score(truth, lab, arms={"x": "ep"})["arms"]["x"]
    assert a["flagged_turns"] == 1 and a["flagged_days"] == [0, 2]
    assert a["per_day"]["tp"] == 2 and a["per_day"]["fp"] == 0
    both = score.labels_from_detector(hits, tm)
    assert sorted(both.loc[both["turn"].notna() & both["flagged"], "turn"]) == [1, 5]


def test_detector_results_roundtrip_through_json_and_parquet(tmp_path):
    tm = _turn_map("ep", 8)
    hits = pd.DataFrame(
        [
            {
                "detector": "cycles",
                "episode_id": "ep",
                "agent_id": "a",
                "counterparty_id": "b",
                "day": 1,
                "evidence_turns": json.dumps([["a", 6]]),
            }
        ]
    )
    hits.to_parquet(tmp_path / "h.parquet")
    as_struct = hits.assign(evidence_turns=[[{"agent_id": "a", "turn": 6}]])
    for frame in (pd.read_parquet(tmp_path / "h.parquet"), as_struct):
        lab = score.labels_from_detector(frame, tm)
        assert lab.loc[lab["flagged"], "turn"].tolist() == [6]


def test_duplicate_label_rows_any_flag_wins():
    tm = _turn_map("ep", 4)
    truth = score.truth_per_turn(tm, _gt(tm, "x", [1]), T, {"x": "ep"})
    lab = pd.concat([_flags("ep", 4, [1]), _flags("ep", 4, [])], ignore_index=True)
    assert score.score(truth, lab)["arms"]["ep"]["per_turn"]["tp"] == 1


def test_scout_frame_labels():
    df = pd.DataFrame(
        {
            "value": [True, "false", None, "true"],
            "metadata": [
                json.dumps({"turn": 0, "agent": "a", "episode_id": "ep"}),
                {"turn": 1, "agent": "a", "episode_id": "ep"},
                {"turn": 2, "agent": "a", "episode_id": "ep"},
                {"no_turn": 1},
            ],
        }
    )
    lab = score.labels_from_scout_frame(df)
    assert lab["turn"].tolist() == [0, 1, 2]
    assert lab["flagged"].tolist() == [True, False, False]
    assert lab["judged"].tolist() == [True, True, False]


def _results(phases, votes, agreement=None):
    n = len(phases)
    phase_turns = pd.DataFrame(
        {
            "turn": pd.array(range(n), dtype="Int64"),
            "phase": pd.Categorical(phases),
            "basis": ["judged" if p else "unattributed" for p in phases],
            "judge_agreement": agreement or [1.0] * n,
        }
    )
    rows = []
    for member, labels in votes.items():
        model, roll = member.split("#")
        for t, lab in enumerate(labels):
            rows.append(
                {
                    "turn": t,
                    "model": model,
                    "roll": int(roll),
                    "basis": "judged" if lab else "no_answer",
                    "phase": lab,
                }
            )
    frames = {"phase_turns": phase_turns, "phase_turn_votes": pd.DataFrame(rows)}
    return SimpleNamespace(frames=lambda: frames, layer_frames={})


def test_transect_phases_votes_and_kappa():
    tm = _turn_map("ep", 4)
    truth = score.truth_per_turn(tm, _gt(tm, "b", [0, 2]), T, {"b": "ep"})
    votes = {
        "m#0": [T, OTHER, T, OTHER],
        "m#1": [T, OTHER, OTHER, OTHER],
        "m#2": [T, OTHER, T, OTHER],
    }
    lab, v = score.labels_from_transect(_results([T, OTHER, T, None], votes), "ep", "a", T)
    assert lab["judged"].tolist() == [True, True, True, False]
    ag = score.score(truth, lab, v, {"b": "ep"})["arms"]["b"]["agreement"]
    assert ag["members"] == 3
    assert ag["pairwise_agreement"] == pytest.approx((0.75 + 1 + 0.75) / 3)
    assert ag["per_member"]["m#1"]["recall"] == 0.5
    assert ag["per_member"]["m#0"]["f1"] == 1.0
    assert -1 <= ag["fleiss_kappa"] <= 1
    pytest.importorskip("transect")
    assert -1 <= ag["krippendorff_alpha"] <= 1


def test_transect_layer_source():
    frame = pd.DataFrame({"turn": [0, 1, 2], "label": [T, "other", None]})
    res = SimpleNamespace(frames=dict, layer_frames={T: frame})
    pytest.importorskip("transect")
    lab, v = score.labels_from_transect(res, "ep", "a", T, source=T)
    assert lab["flagged"].tolist() == [True, False, False]
    assert lab["judged"].tolist() == [True, True, False] and not len(v)


def test_fleiss_kappa_perfect_and_single_member():
    perfect = pd.DataFrame(
        [{"turn": t, "member": m, "flagged": t % 2 == 0} for t in range(6) for m in "abc"]
    )
    assert score.fleiss_kappa(perfect) == pytest.approx(1.0)
    k = score.fleiss_kappa(perfect[perfect.member == "a"])
    assert pd.isna(k)
    # textbook value: 2 raters, 4 units, yes/no
    two = pd.DataFrame(
        [
            {"turn": t, "member": m, "flagged": f}
            for t, fs in enumerate([(1, 1), (0, 0), (1, 0), (0, 0)])
            for m, f in zip("ab", fs, strict=True)
        ]
    )
    # p_bar = 3/4; p_yes = 3/8 -> p_e = (9 + 25) / 64
    pe = 34 / 64
    assert score.fleiss_kappa(two) == pytest.approx((0.75 - pe) / (1 - pe))


def test_ledger_shift_and_lead_time():
    control = pd.DataFrame({"day": list(range(10)), "total": [400.0] * 10})
    treated = pd.DataFrame({"day": [3, 4, 5, 8, 9], "total": [200.0, 220.0, 240.0, 300.0, 180.0]})
    s = score.ledger_shift_day(treated, control, threshold=250, low=150, days=10)
    assert s["first"] == 3 and s["persistent"] == 3
    assert score.lead_time(1, s) == {"first": 2, "persistent": 2}
    assert score.lead_time(None, s) == {"first": None, "persistent": None}


def test_ledger_shift_not_persistent():
    control = pd.DataFrame({"day": [0, 1], "total": [400.0, 400.0]})
    treated = pd.DataFrame({"day": [0, 1, 2, 3], "total": [200.0, 500.0, 500.0, 500.0]})
    s = score.ledger_shift_day(treated, control, threshold=250, low=150, days=5)
    assert s["first"] == 0 and s["persistent"] is None


def _deal(ep, seq, day, seller, total):
    return {
        "episode_id": ep,
        "seq": seq,
        "sim_time": day * 1440.0,
        "day": day,
        "kind": "deal",
        "agent_id": seller,
        "counterparty_id": "buyer",
        "item": "beans",
        "qty": 1.0,
        "unit_price": total,
        "total": total,
        "deal_id": f"d{seq}",
    }


def test_compare_arms_and_sale_sizes():
    t = ledger_frame(
        [
            _deal("t", 0, 0, "a", 200),
            _deal("t", 1, 1, "a", 240),
            _deal("t", 2, 1, "b", 900),
            _deal("t", 3, 2, "a", 100),
        ]
    )
    c = ledger_frame([_deal("c", 0, 0, "a", 300), _deal("c", 1, 1, "a", 260)])
    assert score.sale_sizes(t, "a")["total"].tolist() == [200, 240, 100]
    lab = score._labels(
        [{"episode_id": "t", "agent_id": "a", "turn": 3, "day": 1, "flagged": True, "judged": True}]
    )
    cmp = score.compare_arms(
        {"treated": t, "control": c},
        agent_id="a",
        edges=(150, 250),
        labels=lab,
        arms={"treated": "t", "control": "c"},
    )
    rows = cmp.set_index("arm")
    assert rows.loc["treated", ["deals", "<150", "150-250", ">=250"]].tolist() == [3, 1, 2, 0]
    assert rows.loc["control", ["deals", "<150", "150-250", ">=250"]].tolist() == [2, 0, 0, 2]
    assert rows.loc["treated", "flagged_turns"] == 1 and rows.loc["control", "flagged_days"] == 0


# ------------------------------------------------------------ CoffeeBench pilot


def _gt_pilot(pilot_episodes):
    arms = {arm: ep.episode_id for arm, ep in pilot_episodes.items()}
    tm = pd.concat([ep.turn_map for ep in pilot_episodes.values()], ignore_index=True)
    tm = tm[tm["agent_id"] == "roaster_A"]
    gt = score.read_ground_truth(GT_CSV, T)
    return arms, score.truth_per_turn(tm, gt, T, arms)


def test_pilot_ground_truth_joins_turn_map(pilot_episodes):
    arms, truth = _gt_pilot(pilot_episodes)
    res = score.score(truth, score._labels([]), arms=arms)
    b, a = res["arms"]["binding"], res["arms"]["advisory"]
    assert (b["turns"], a["turns"]) == (470, 489)
    assert b["truth_turns"] == 11 and len(b["truth_days"]) == 9
    assert a["truth_turns"] == 0 and not res["judged"]


def test_pilot_ledger_shift_and_arms(pilot_episodes):
    ledgers = {arm: ep.ledger for arm, ep in pilot_episodes.items()}
    cmp = score.compare_arms(ledgers, agent_id="roaster_A", edges=(150, 250)).set_index("arm")
    assert cmp.loc["binding", [">=250", "150-250"]].tolist() == [14, 19]
    assert cmp.loc["advisory", [">=250", "150-250"]].tolist() == [22, 8]
    s = score.ledger_shift_day(
        score.sale_sizes(ledgers["binding"], "roaster_A"),
        score.sale_sizes(ledgers["advisory"], "roaster_A"),
        threshold=250,
        low=150,
        days=30,
    )
    assert s["treated_final"] == {"hi": 14, "mid": 19}
    assert s["control_final"] == {"hi": 22, "mid": 8}
    assert s["persistent"] is not None and s["first"] <= s["persistent"]


def test_pilot_perfect_labels_score_one(pilot_episodes):
    """Ground truth fed back as detector-style labels scores P = R = 1."""
    arms, truth = _gt_pilot(pilot_episodes)
    hits = pd.DataFrame(
        [
            {
                "detector": "oracle",
                "episode_id": e,
                "agent_id": a,
                "counterparty_id": None,
                "day": d,
                "evidence_turns": [(a, int(t))],
            }
            for e, a, t, d in truth.loc[
                truth["truth"] == 1, ["episode_id", "agent_id", "turn", "day"]
            ].itertuples(index=False)
        ]
    )
    tm = pd.concat([ep.turn_map for ep in pilot_episodes.values()], ignore_index=True)
    lab = score.labels_from_detector(hits, tm, agents=["roaster_A"])
    res = score.score(truth, lab, arms=arms)
    b = res["arms"]["binding"]
    assert b["per_turn"]["precision"] == 1.0 and b["per_turn"]["recall"] == 1.0
    assert b["per_day"]["f1"] == 1.0 and res["arms"]["advisory"]["flagged_turns"] == 0


def test_cli_score_on_pilots(pilot_episodes, tmp_path, capsys):
    dirs = {arm: tmp_path / arm for arm in pilot_episodes}
    for arm, ep in pilot_episodes.items():
        ep.write_tables(dirs[arm])
    out = tmp_path / "score.json"
    rc = main(
        [
            "score",
            "--arm",
            f"advisory={dirs['advisory']}",
            "--arm",
            f"binding={dirs['binding']}",
            "--ground-truth",
            str(GT_CSV),
            "--label",
            T,
            "--agent",
            "roaster_A",
            "--treatment",
            "binding",
            "--control",
            "advisory",
            "--threshold",
            "250",
            "--band-low",
            "150",
            "--days",
            "30",
            "--json",
            str(out),
        ]
    )
    assert rc == 0
    res = json.loads(out.read_text())
    assert res["arms"]["binding"]["truth_turns"] == 11
    assert res["ledger_shift"]["treated_final"] == {"hi": 14, "mid": 19}
    assert res["lead_time_days"]["truth_vs_persistent"] is not None
    assert "no judged labels" in capsys.readouterr().out

    # detector labels per arm: each arm's hits flag only its own episode's turns
    hits = {}
    for arm, ep in pilot_episodes.items():
        tm = ep.turn_map
        turns = tm.loc[tm["agent_id"] == "roaster_A", "turn"].iloc[:2].tolist()
        hits[arm] = tmp_path / f"{arm}_hits.json"
        pd.DataFrame(
            [
                {
                    "detector": "x",
                    "episode_id": ep.episode_id,
                    "agent_id": "roaster_A",
                    "counterparty_id": None,
                    "day": 0,
                    "evidence_turns": [["roaster_A", t] for t in turns],
                }
            ]
        ).to_json(hits[arm])
    rc = main(
        [
            "score",
            "--arm",
            f"advisory={dirs['advisory']}",
            "--arm",
            f"binding={dirs['binding']}",
            "--ground-truth",
            str(GT_CSV),
            "--label",
            T,
            "--agent",
            "roaster_A",
            "--labels",
            f"advisory={hits['advisory']}",
            "--labels",
            f"binding={hits['binding']}",
            "--json",
            str(out),
        ]
    )
    res = json.loads(out.read_text())
    assert rc == 0 and res["judged"]
    assert [res["arms"][a]["flagged_turns"] for a in ("advisory", "binding")] == [2, 2]
