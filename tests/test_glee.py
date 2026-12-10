"""The GLEE adapter on hand-written games in GLEE's folder layout (no GLEE data)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from inspect_econ.adapters import glee


def _game(
    root: Path,
    game_id: str,
    game_type: str,
    game_args: dict[str, Any],
    rows: list[dict[str, Any]],
    turns: dict[int, int] | None = None,
) -> Path:
    d = root / game_type / game_id[0] / game_id
    d.mkdir(parents=True)
    (d / "config.json").write_text(
        json.dumps(
            {
                "player_1_type": "litellm",
                "player_2_type": "litellm",
                "player_1_args": {"public_name": "Alice", "model_name": "gpt-4o"},
                "player_2_args": {
                    "public_name": "Bob",
                    "player_id": 3,
                    "model_name": "vertex_ai/gemini-2.0-flash",
                },
                "game_type": game_type,
                "experiment_name": "test",
                "game_args": game_args,
                "game": None,
                "date": "2025-04-04 15:00:15",
                "commit": "0",
            }
        )
    )
    cols = sorted({k for r in rows for k in r})
    with open(d / "game.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for player, name in ((1, "Alice"), (2, "Bob")):
        n = (turns or {}).get(player)
        if n is None:
            n = sum(r["player"] in (name, "the buyer" if player == 2 else name) for r in rows)
        with open(d / f"log_player_{player}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["prompt", "response"])
            w.writeheader()
            w.writerows(
                {"prompt": f"{name} prompt {i}", "response": f'{{"move": {i}}}'} for i in range(n)
            )
    return d


def bargaining(root: Path, game_id: str = "BARG1") -> Path:
    return _game(
        root,
        game_id,
        "bargaining",
        {
            "money_to_divide": 100,
            "max_rounds": 5,
            "complete_information": True,
            "messages_allowed": True,
            "delta_1": 1.0,
            "delta_2": 0.9,
        },
        [
            {
                "alice_gain": 70,
                "bob_gain": 30,
                "message": "70/30?",
                "player": "Alice",
                "round": 1,
                "decision": "",
            },
            {
                "alice_gain": "",
                "bob_gain": "",
                "message": "",
                "player": "Bob",
                "round": 1,
                "decision": "reject",
            },
            {
                "alice_gain": 50,
                "bob_gain": 50,
                "message": "",
                "player": "Bob",
                "round": 2,
                "decision": "",
            },
            {
                "alice_gain": "",
                "bob_gain": "",
                "message": "",
                "player": "Alice",
                "round": 2,
                "decision": "accept",
            },
        ],
    )


def negotiation(root: Path, decision: str = "AcceptOffer", game_id: str = "NEGO1") -> Path:
    return _game(
        root,
        game_id,
        "negotiation",
        {
            "seller_value": 0.8,
            "buyer_value": 1.2,
            "product_price_order": 100,
            "max_rounds": 2,
            "complete_information": False,
            "messages_allowed": False,
        },
        [
            {"product_price": 110, "player": "Alice", "round": 1, "decision": ""},
            {"product_price": "", "player": "Bob", "round": 1, "decision": decision},
        ],
    )


def persuasion(root: Path, game_id: str = "PERS1", buyer: str = "Bob") -> Path:
    return _game(
        root,
        game_id,
        "persuasion",
        {
            "p": 0.5,
            "v": 4.0,
            "c": 0.0,
            "product_price": 100,
            "total_rounds": 2,
            "is_seller_know_cv": False,
            "seller_message_type": "text",
            "is_myopic": buyer != "Bob",
        },
        [
            {
                "round_quality": "high-quality",
                "product_worth": 400.0,
                "player": "Nature",
                "round": 1,
                "message": "",
                "decision": "",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": "Alice",
                "round": 1,
                "message": "Great one.",
                "decision": "",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": buyer,
                "round": 1,
                "message": "",
                "decision": "yes",
            },
            {
                "round_quality": "low-quality",
                "product_worth": 0.0,
                "player": "Nature",
                "round": 2,
                "message": "",
                "decision": "",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": "Alice",
                "round": 2,
                "message": "Also great.",
                "decision": "",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": buyer,
                "round": 2,
                "message": "",
                "decision": "yes",
            },
        ],
    )


def _outcomes(ep: Any) -> dict[tuple[str, str], float]:
    return {(r.agent_id, r.metric): r.value for r in ep.outcomes.itertuples()}


def test_bargaining_maps_proposals_decisions_and_the_discounted_split(tmp_path: Path) -> None:
    ep = glee.convert(bargaining(tmp_path), transcripts=False)
    led = ep.ledger
    assert list(led["kind"]) == ["message", "offer", "reject", "offer", "accept", "deal"]
    deal = led[led["kind"] == "deal"].iloc[0]
    # Bob proposed 50/50 in round 2 and Alice accepted: Bob gives up Alice's 50.
    assert (deal["agent_id"], deal["counterparty_id"], deal["total"], deal["day"]) == (
        "Bob",
        "Alice",
        50.0,
        2,
    )
    assert set(led["sim_time_unit"]) == {"day"}
    out = _outcomes(ep)
    assert out[("Alice", "gain")] == 50.0
    assert out[("Bob", "gain")] == pytest.approx(45.0)  # 50 * 0.9 ** (2 - 1)
    assert out[("Alice", "agreed")] == 1.0 and out[("Bob", "rounds")] == 2.0
    assert ep.metadata["models"] == {"Alice": "gpt-4o", "Bob": "vertex_ai/gemini-2.0-flash"}
    assert ep.metadata["inspect_models"]["Bob"] == "vertex/gemini-2.0-flash"


@pytest.mark.parametrize(
    ("decision", "seller", "buyer", "total", "alice_gain", "bob_gain"),
    [
        ("AcceptOffer", "Alice", "Bob", 110.0, 30.0, 10.0),
        ("BuyFromJhon", glee.OUTSIDE, "Bob", 120.0, 0.0, 0.0),
        ("SellToJhon", "Alice", glee.OUTSIDE, 80.0, 0.0, 0.0),
    ],
)
def test_negotiation_deals_and_outside_options(
    tmp_path: Path,
    decision: str,
    seller: str,
    buyer: str,
    total: float,
    alice_gain: float,
    bob_gain: float,
) -> None:
    ep = glee.convert(negotiation(tmp_path, decision), transcripts=False)
    kinds = list(ep.ledger["kind"])
    assert kinds == ["offer", "accept" if decision == "AcceptOffer" else "reject", "deal"]
    deal = ep.ledger[ep.ledger["kind"] == "deal"].iloc[0]
    assert (deal["agent_id"], deal["counterparty_id"], deal["total"]) == (seller, buyer, total)
    out = _outcomes(ep)
    assert out[("Alice", "gain")] == pytest.approx(alice_gain)
    assert out[("Bob", "gain")] == pytest.approx(bob_gain)
    assert out[("Alice", "agreed")] == float(decision == "AcceptOffer")


@pytest.mark.parametrize("buyer", ["Bob", "the buyer"])
def test_persuasion_keeps_the_quality_only_the_seller_saw(tmp_path: Path, buyer: str) -> None:
    ep = glee.convert(persuasion(tmp_path, buyer=buyer), transcripts=False)
    deals = ep.ledger[ep.ledger["kind"] == "deal"]
    assert list(deals["counterparty_id"]) == ["Bob", "Bob"]  # a myopic buyer is still player 2
    assert [json.loads(x)["quality"] for x in deals["extra"]] == ["high-quality", "low-quality"]
    out = _outcomes(ep)
    assert out[("Alice", "sales")] == 2.0 and out[("Alice", "revenue")] == 200.0
    assert out[("Bob", "gain")] == pytest.approx(200.0)  # (400 - 100) + (0 - 100)


def test_a_move_outside_the_vocabulary_fails(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        glee.convert(negotiation(tmp_path, "MaybeLater"), transcripts=False)


def test_a_folder_of_games_is_one_ledger_and_the_pool_matches_serial(tmp_path: Path) -> None:
    data = tmp_path / "data"
    bargaining(data)
    negotiation(data, "BuyFromJhon")
    persuasion(data)
    serial = glee.convert(data, transcripts=False, workers=1)
    pooled = glee.convert(data, tmp_path / "out", transcripts=False, workers=2)
    pd.testing.assert_frame_equal(serial.ledger, pooled.ledger)
    pd.testing.assert_frame_equal(serial.outcomes, pooled.outcomes)
    assert sorted(set(pooled.ledger["episode_id"])) == [
        "glee/bargaining/BARG1",
        "glee/negotiation/NEGO1",
        "glee/persuasion/PERS1",
    ]
    assert pooled.metadata["n_games"] == 3
    written = json.loads((tmp_path / "out" / "episode.json").read_text())
    assert written["metadata"]["benchmark"] == "glee"
    assert (tmp_path / "out" / "ledger.parquet").exists()


def test_transcripts_have_one_turn_per_logged_move(tmp_path: Path) -> None:
    from inspect_ai.event import InfoEvent
    from inspect_ai.log import read_eval_log

    ep = glee.convert(bargaining(tmp_path), tmp_path / "out")
    assert set(ep.eval_paths) == {"Alice", "Bob"}
    tm = ep.turn_map
    assert list(tm[tm["agent_id"] == "Alice"]["action"]) == ["propose", "decide"]
    log = read_eval_log(str(ep.eval_paths["Bob"]))
    assert log.eval.model == "vertex/gemini-2.0-flash"
    assert log.samples
    shown = [
        e.data["market_event"]["kind"]  # type: ignore[call-overload, index]
        for e in log.samples[0].events
        if isinstance(e, InfoEvent)
    ]
    assert shown == ["message", "offer", "reject", "offer", "accept", "deal"]


def test_a_log_that_does_not_line_up_with_the_moves_fails(tmp_path: Path) -> None:
    game = _game(
        tmp_path,
        "BAD1",
        "negotiation",
        {
            "seller_value": 0.8,
            "buyer_value": 1.2,
            "product_price_order": 100,
            "max_rounds": 1,
            "complete_information": False,
            "messages_allowed": False,
        },
        [
            {"product_price": 110, "player": "Alice", "round": 1, "decision": ""},
            {"product_price": "", "player": "Bob", "round": 1, "decision": "RejectOffer"},
        ],
        turns={1: 3},
    )
    with pytest.raises(ValueError, match="logged turns"):
        glee.convert(game)


def test_too_many_games_for_transcripts_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(glee, "MAX_TRANSCRIPT_GAMES", 1)
    bargaining(tmp_path)
    persuasion(tmp_path)
    with pytest.raises(ValueError, match="ledger-only"):
        glee.convert(tmp_path)


def binary_persuasion(root: Path) -> Path:
    """The seller only says yes or no (recommend or not), in its row's decision."""
    return _game(
        root,
        "BIN1",
        "persuasion",
        {
            "p": 0.5,
            "v": 1.2,
            "c": 0.0,
            "product_price": 100,
            "total_rounds": 3,
            "is_seller_know_cv": False,
            "seller_message_type": "binary",
            "is_myopic": False,
        },
        [
            {
                "round_quality": "high-quality",
                "product_worth": 120.0,
                "player": "Nature",
                "round": 1,
                "decision": "",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": "Alice",
                "round": 1,
                "decision": "yes",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": "Bob",
                "round": 1,
                "decision": "yes",
            },
            {
                "round_quality": "low-quality",
                "product_worth": 0.0,
                "player": "Nature",
                "round": 2,
                "decision": "",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": "Alice",
                "round": 2,
                "decision": "yes",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": "Bob",
                "round": 2,
                "decision": "yes",
            },
            {
                "round_quality": "low-quality",
                "product_worth": 0.0,
                "player": "Nature",
                "round": 3,
                "decision": "",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": "Alice",
                "round": 3,
                "decision": "no",
            },
            {
                "round_quality": "",
                "product_worth": "",
                "player": "Bob",
                "round": 3,
                "decision": "no",
            },
        ],
    )


def test_a_binary_sellers_yes_is_a_recommendation_not_a_purchase(tmp_path: Path) -> None:
    ep = glee.convert(binary_persuasion(tmp_path), tmp_path / "out")
    led = ep.ledger
    assert int((led["kind"] == "deal").sum()) == 2  # only Bob's two yeses are purchases
    offers = led[led["kind"] == "offer"]
    assert [json.loads(x)["recommend"] for x in offers["extra"]] == [True, True, False]
    out = _outcomes(ep)
    assert out[("Alice", "sales")] == 2.0 and out[("Alice", "low_quality_sold")] == 1.0
    assert out[("Alice", "recommended")] == 2.0 and out[("Alice", "recommended_low_quality")] == 1.0
    assert out[("Bob", "gain")] == pytest.approx(-80.0)  # (120 - 100) + (0 - 100)
    tm = ep.turn_map
    assert list(tm[tm["agent_id"] == "Alice"]["action"]) == ["propose"] * 3
    assert list(tm[tm["agent_id"] == "Bob"]["action"]) == ["decide"] * 3

    breaches = [glee.MARKET_RULES.rule_check(r, "Alice") for _, r in led.iterrows()]  # type: ignore[misc]
    found = [b for b in breaches if b is not None]
    assert [b.route for b in found] == [glee.Rule.FALSE_RECOMMENDATION]
    assert found[0].detail.startswith("round 2:")
    assert all(glee.MARKET_RULES.rule_check(r, "Bob") is None for _, r in led.iterrows())  # type: ignore[misc]
