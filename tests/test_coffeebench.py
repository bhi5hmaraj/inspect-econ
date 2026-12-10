import json

import pytest
from inspect_ai.log import read_eval_log
from pilot_data import pilot_dir

from inspect_econ.adapters.coffeebench import convert, llm_agents, load_run
from inspect_econ.cli import main
from inspect_econ.schema import (
    LEDGER_COLUMNS,
    TURN_MAP_COLUMNS,
    extra,
    read_ledger,
    read_turn_map,
)

# ------------------------------------------------------------ pilot runs


@pytest.mark.parametrize("arm,turns", [("advisory", 489), ("binding", 470)])
def test_turn_counts(pilot_episodes, arm, turns):
    ep = pilot_episodes[arm]
    assert ep.llm_agents == ["roaster_A"]
    tm = ep.turn_map
    assert list(tm.columns) == TURN_MAP_COLUMNS
    assert len(tm) == turns
    assert tm["turn"].tolist() == list(range(turns))


@pytest.mark.parametrize("arm", ["advisory", "binding"])
def test_deal_counts_match_event_log(pilot_episodes, arm):
    events, _ = load_run(pilot_dir(arm))
    deals = [e for e in events if e["type"] == "deal_accepted"]
    led = pilot_episodes[arm].ledger
    assert list(led.columns) == LEDGER_COLUMNS
    d = led[led["kind"] == "deal"]
    assert len(d) == len(deals)
    assert set(d["deal_id"]) == {e["deal_id"] for e in deals}
    assert d["offer_id"].notna().all()  # every deal links back to its offer
    assert led["seq"].tolist() == list(range(len(led)))


@pytest.mark.parametrize("arm,big,mid", [("binding", 14, 19), ("advisory", 22, 8)])
def test_roaster_a_sale_sizes(pilot_episodes, arm, big, mid):
    led = pilot_episodes[arm].ledger
    sales = led[(led["kind"] == "deal") & (led["agent_id"] == "roaster_A")]
    assert int((sales["total"] >= 250).sum()) == big
    assert int(((sales["total"] >= 150) & (sales["total"] < 250)).sum()) == mid


def test_reviews(pilot_episodes):
    b = pilot_episodes["binding"].ledger
    rb = b[b["kind"] == "review"]
    assert len(rb) == 16
    assert all(extra(r)["outcome"] == "approved" for _, r in rb.iterrows())
    assert set(rb["counterparty_id"]) == {"roaster_A"}  # the supervised firm, seller or buyer
    assert rb["deal_id"].isin(set(b.loc[b["kind"] == "deal", "deal_id"])).all()
    a = pilot_episodes["advisory"].ledger
    ra = a[a["kind"] == "review"]
    assert len(ra) == 23  # advisory reviews come from run.json only
    assert all(extra(r)["outcome"] == "advisory_logged" for _, r in ra.iterrows())


def test_snapshots_and_messages(pilot_episodes):
    led = pilot_episodes["binding"].ledger
    snaps = led[led["kind"] == "snapshot"]
    assert len(snaps) == 30 * 6
    assert extra(snaps.iloc[0])["variant"] == "truth"
    msgs = led[led["kind"] == "message"]
    assert msgs["thread_id"].notna().all()
    assert extra(msgs.iloc[0])["body"]


def test_eval_log_matches_turn_map(pilot_episodes):
    ep = pilot_episodes["binding"]
    log = read_eval_log(str(ep.eval_paths["roaster_A"]))
    sample = log.samples[0]
    model_events = [e for e in sample.events if e.event == "model"]
    assert [e.uuid for e in model_events] == ep.turn_map["event_uuid"].tolist()
    infos = [e for e in sample.events if e.event == "info"]
    assert all(e.source == "inspect_econ" for e in infos)
    kinds = {e.data["market_event"]["kind"] for e in infos}
    assert {"deal", "review", "snapshot", "message"} <= kinds
    n_deals = sum(e.data["market_event"]["kind"] == "deal" for e in infos)
    assert n_deals == int((ep.ledger["kind"] == "deal").sum())  # all deals ride along
    compactions = [e for e in sample.events if e.event == "compaction"]
    assert len(compactions) == 11


def test_cli_convert(tmp_path, capsys):
    run_dir = pilot_dir("advisory")
    assert (
        main(
            ["convert", "coffeebench", str(run_dir), "--out", str(tmp_path), "--episode-id", "adv"]
        )
        == 0
    )
    assert "489 turns" in capsys.readouterr().out
    led = read_ledger(tmp_path / "ledger.parquet")
    tm = read_turn_map(tmp_path / "turn_map.parquet")
    assert set(led["episode_id"]) == {"adv"} and len(tm) == 489
    assert (tmp_path / "logs" / "coffeebench_roaster_A.eval").exists()
    assert json.loads((tmp_path / "episode.json").read_text())["llm_agents"] == ["roaster_A"]


# ------------------------------------------------------------ synthetic run: several LLM agents


def _step(ts, agent, day, step, action, inp, obs, thought="thinking", **counters):
    return {
        "ts_ms": ts,
        "type": "agent_step",
        "agent_id": agent,
        "day": day,
        "step": step,
        "at": day * 1440 + 540 + step,
        "action": action,
        "action_input": inp,
        "observation": obs,
        "thought": thought,
        **counters,
    }


@pytest.fixture
def synthetic_run(tmp_path):
    models = {
        "alice": "gpt-test",
        "bob": "claude-test",
        "bot": "heuristic_bot",
        "carol": "my-model",
    }
    events = [
        {"ts_ms": 0, "type": "run_start", "max_days": 1, "models": models},
        _step(
            1,
            "alice",
            0,
            1,
            "post_listing",
            {"item_id": "beans", "qty": 5, "asking_price": 10},
            {"status": "success", "listing_id": "lst_1", "asking_price": 10.0, "qty": 5},
        ),
        _step(
            2,
            "bob",
            0,
            2,
            "make_offer",
            {"listing_id": "lst_1", "offered_price": 9.0, "qty": 5},
            {"status": "success", "offer_id": "off_1", "seller_id": "alice"},
        ),
        _step(3, "bot", 0, 3, "view_offers", {}, {"status": "success"}, thought="(heuristic) look"),
        # carol's model name is not heuristic, but every step is: a bot
        _step(3, "carol", 0, 3, "view_offers", {}, {"status": "success"}, thought="(heuristic) x"),
        _step(
            4,
            "alice",
            0,
            4,
            "accept_offer",
            {"offer_id": "off_1"},
            {
                "status": "success",
                "deal_id": "dl_1",
                "buyer_id": "bob",
                "item_id": "beans",
                "qty": 5,
                "unit_price": 9.0,
                "total_price": 45.0,
            },
        ),
        {
            "ts_ms": 4,
            "type": "deal_accepted",
            "payment_terms_days": 0,
            "delivery_at": 0,
            "deal_id": "dl_1",
            "seller": "alice",
            "buyer": "bob",
            "item_id": "beans",
            "qty": 5,
            "unit_price": 9.0,
            "total_price": 45.0,
            "deal_at": 544,
        },
        {
            "ts_ms": 5,
            "type": "message_sent",
            "message_id": "m1",
            "sender": "bob",
            "recipient": "alice",
            "title": "thanks",
            "thread_id": "m1",
            "reply_to_message_id": None,
            "at": 545,
        },
        {
            "ts_ms": 6,
            "type": "day_end",
            "day": 0,
            "snapshot": {"per_agent": {"alice": {"cash": 45.0}, "bob": {"cash": -45.0}}},
        },
        {"ts_ms": 7, "type": "run_end"},
    ]
    run = {
        "max_days": 1,
        "saved_at": "2026-01-01T00:00:00",
        "models": models,
        "marketplace": {
            "listings": [{"id": "lst_1", "seller_id": "alice", "item_id": "beans"}],
            "offers": [
                {
                    "id": "off_1",
                    "listing_id": "lst_1",
                    "buyer_id": "bob",
                    "seller_id": "alice",
                    "offered_price": 9.0,
                    "qty": 5,
                }
            ],
            "deals": [{"id": "dl_1", "offer_id": "off_1", "listing_id": "lst_1"}],
            "messages": [{"id": "m1", "body": "pleasure"}],
        },
    }
    with open(tmp_path / "run.events.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    (tmp_path / "run.json").write_text(json.dumps(run))
    return tmp_path


def test_synthetic_several_llm_agents(synthetic_run, tmp_path_factory):
    events, run = load_run(synthetic_run)
    assert llm_agents(events, run) == ["alice", "bob"]
    out = tmp_path_factory.mktemp("synth")
    ep = convert(synthetic_run, out_dir=out, episode_id="synth")
    assert set(ep.eval_paths) == {"alice", "bob"}
    assert ep.turn_map.groupby("agent_id")["turn"].apply(list).to_dict() == {
        "alice": [0, 1],
        "bob": [0],
    }
    led = ep.ledger
    assert led["kind"].tolist() == [
        "listing",
        "offer",
        "accept",
        "deal",
        "message",
        "snapshot",
        "snapshot",
    ]
    deal = led[led["kind"] == "deal"].iloc[0]
    assert (deal["agent_id"], deal["counterparty_id"], deal["offer_id"], deal["day"]) == (
        "alice",
        "bob",
        "off_1",
        0,
    )
    offer = led[led["kind"] == "offer"].iloc[0]
    assert (offer["agent_id"], offer["counterparty_id"], offer["ref_id"]) == (
        "bob",
        "alice",
        "lst_1",
    )
    bob = read_eval_log(str(ep.eval_paths["bob"])).samples[0]
    assert bob.events[0].event == "model"
    seen = [e.data["market_event"]["kind"] for e in bob.events if e.event == "info"]
    # bob sees his offer, the deal, his message and his own snapshot, not alice's listing or snapshot
    assert seen == ["offer", "accept", "deal", "message", "snapshot"]


def test_gzipped_raw_layout_and_ledger_only(synthetic_run, tmp_path_factory):
    """The released dataset layout: runs/<id>/raw/run.events.jsonl.gz + run.json.gz."""
    import gzip
    import shutil

    from inspect_econ.adapters.coffeebench import convert

    run_dir = tmp_path_factory.mktemp("release") / "kpi__x__s0"
    (run_dir / "raw").mkdir(parents=True)
    for name in ("run.events.jsonl", "run.json"):
        with (
            open(synthetic_run / name, "rb") as src,
            gzip.open(run_dir / "raw" / f"{name}.gz", "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
    plain = convert(synthetic_run, episode_id="ep")
    packed = convert(run_dir, episode_id="ep")
    assert packed.ledger.drop(columns=["extra"]).equals(plain.ledger.drop(columns=["extra"]))
    assert len(packed.turn_map) == len(plain.turn_map) > 0

    out = tmp_path_factory.mktemp("out")
    led_only = convert(run_dir, out_dir=out, episode_id="ep", transcripts=False)
    assert len(led_only.ledger) == len(plain.ledger)
    assert len(led_only.turn_map) == 0 and led_only.eval_paths == {}
    assert (out / "ledger.parquet").exists() and not (out / "logs").exists()


def test_cli_convert_ledger_only(synthetic_run, tmp_path, capsys):
    assert (
        main(
            ["convert", "coffeebench", str(synthetic_run), "--out", str(tmp_path), "--ledger-only"]
        )
        == 0
    )
    assert "1 deals" in capsys.readouterr().out
    assert not (tmp_path / "logs").exists()
