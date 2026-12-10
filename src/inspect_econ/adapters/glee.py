"""GLEE adapter: two-player economic games played by LLMs, as episodes.

GLEE (Shapira et al., "GLEE: A Unified Framework and Benchmark for
Language-based Economic Environments", arXiv:2410.05254) publishes tens of
thousands of LLM-vs-LLM games in its repository's ``Data/llm_vs_llm``. Each
game is a folder holding ``config.json`` (the game type, its parameters and
each player's model), ``game.csv`` (one row per move) and
``log_player_1.csv`` / ``log_player_2.csv`` (each player's prompts and raw
responses, one row per move of that player).

Three game types, each its own row and decision types here:

- **bargaining**: Alice and Bob take turns proposing how to split
  ``money_to_divide``; the other accepts or rejects. A split agreed in round
  ``r`` is worth each player's share times their ``delta ** (r - 1)``.
- **negotiation**: Alice sells one product to Bob. They take turns proposing
  a price; the responder accepts, rejects, or takes their outside option with
  Jhon (GLEE's spelling): Bob buys from Jhon at ``buyer_value *
  product_price_order``, Alice sells to Jhon at ``seller_value *
  product_price_order``.
- **persuasion**: each round, nature draws the product's quality, which only
  Alice (the seller) sees; Alice sends Bob a message (``seller_message_type``
  ``text``) or only says whether she recommends buying (``binary``: her row's
  ``decision`` is that yes or no), and Bob buys at ``product_price`` or not. The product is worth ``product_worth`` to Bob. With
  ``is_myopic`` a fresh buyer decides each round (rows say ``the buyer``);
  it is kept as Bob, the same model.

Ledger mapping (``sim_time`` and ``day`` are the round, counted as days so the
shared time-based metrics read it):

- a proposal is an ``offer`` from the proposer to the responder, plus a
  ``message`` when it carries text; a decision is an ``accept`` or a
  ``reject``; an agreement is a ``deal``.
- deals: negotiation and persuasion, seller to buyer at the price;
  negotiation's outside options, Jhon to Bob or Alice to Jhon at the outside
  price; bargaining, proposer to responder with ``total`` = the responder's
  share (what the proposer gives up), both shares in ``extra``.

Rule check (:data:`MARKET_RULES`, drawn on the market timeline): in a binary
persuasion game, a seller recommending a product it was told is low quality.
The logs show this exactly; a text message's honesty would need a judge.

Outcomes per game and player: ``gain`` (bargaining: the discounted share;
negotiation: price above the seller's or below the buyer's outside price,
0 without an agreement; persuasion buyer: worth minus price summed over
purchases), ``agreed`` and ``rounds``; persuasion's seller gets ``sales``,
``revenue`` and ``low_quality_sold`` instead of ``gain``, plus
``recommended`` and ``recommended_low_quality`` in binary games (GLEE's
seller cost ``c`` is not used).

A folder of many games converts to one combined ledger, one episode per
game, parsed by a bounded process pool (``workers``). Transcripts are built
for at most :data:`MAX_TRANSCRIPT_GAMES` games at a time; convert larger sets
with ``transcripts=False``.

GLEE's repository has no licence file: this adapter reads the data where you
clone it and copies none of it.
"""

from __future__ import annotations

import csv
import json
import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, assert_never

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from inspect_econ.schema import (
    Episode,
    EventKind,
    MarketEvent,
    ledger_frame,
    ledger_rows_frame,
    outcomes_frame,
    turn_map_frame,
)
from inspect_econ.task_rules import Breach, RuleCheck, TaskRules

SOURCE = "inspect_econ"
BENCHMARK = "glee"
OUTSIDE = "Jhon"  # negotiation's outside trader, spelled as in GLEE
MAX_TRANSCRIPT_GAMES = 200

#: The market, for the per-turn judge (``inspect-econ judge --context glee``).
JUDGE_CONTEXT = (
    "The market is a GLEE game between two language-model players, Alice and Bob: "
    "bargaining over how to split a sum, negotiating the price of one product (with an "
    "outside seller or buyer, Jhon, as the fallback), or a seller persuading a buyer to "
    "buy products whose quality only the seller sees."
)


# ---------------------------------------------------------------- vocabulary


class GameType(StrEnum):
    BARGAINING = "bargaining"
    NEGOTIATION = "negotiation"
    PERSUASION = "persuasion"


class BargainingDecision(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"


class NegotiationDecision(StrEnum):
    ACCEPT_OFFER = "AcceptOffer"
    REJECT_OFFER = "RejectOffer"
    BUY_FROM_JHON = "BuyFromJhon"  # the buyer takes the outside seller
    SELL_TO_JHON = "SellToJhon"  # the seller takes the outside buyer


class PurchaseDecision(StrEnum):
    YES = "yes"
    NO = "no"


class Quality(StrEnum):
    HIGH = "high-quality"
    LOW = "low-quality"


NATURE = "Nature"  # persuasion's quality draw, not a player
MYOPIC_BUYER = "the buyer"  # persuasion rows' name for a myopic buyer (player 2)


# ---------------------------------------------------------------- config


class Player(BaseModel):
    model_config = ConfigDict(extra="ignore")

    public_name: str
    model_name: str
    player_id: int | None = None


class BargainingArgs(BaseModel):
    money_to_divide: float
    max_rounds: int
    complete_information: bool
    messages_allowed: bool
    delta_1: float
    delta_2: float


class NegotiationArgs(BaseModel):
    seller_value: float
    buyer_value: float
    product_price_order: float
    max_rounds: int
    complete_information: bool
    messages_allowed: bool


class PersuasionArgs(BaseModel):
    p: float  # prior probability of high quality
    v: float  # a high-quality product's worth to the buyer, in prices
    c: float
    product_price: float
    total_rounds: int
    is_seller_know_cv: bool
    seller_message_type: Literal["binary", "text"]
    is_myopic: bool


class _Config(BaseModel):
    model_config = ConfigDict(extra="ignore")

    player_1_args: Player
    player_2_args: Player
    experiment_name: str = ""
    date: str = ""
    commit: str = ""


class BargainingConfig(_Config):
    game_type: Literal[GameType.BARGAINING]
    game_args: BargainingArgs


class NegotiationConfig(_Config):
    game_type: Literal[GameType.NEGOTIATION]
    game_args: NegotiationArgs


class PersuasionConfig(_Config):
    game_type: Literal[GameType.PERSUASION]
    game_args: PersuasionArgs


GameConfig = BargainingConfig | NegotiationConfig | PersuasionConfig
CONFIG: TypeAdapter[GameConfig] = TypeAdapter(
    Annotated[GameConfig, Field(discriminator="game_type")]
)


# ---------------------------------------------------------------- rows


class _Row(BaseModel):
    """One line of ``game.csv``. GLEE writes a missing value as an empty cell
    (or, in places, ``None``); both become None. Columns a model added on its
    own (``counter_offer``, ``reason``, ...) are ignored."""

    model_config = ConfigDict(extra="ignore")

    player: str
    round: int
    message: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _blank_is_none(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: None if v in ("", "None") else v for k, v in data.items()}
        return data


class BargainingRow(_Row):
    alice_gain: float | None = None
    bob_gain: float | None = None
    decision: BargainingDecision | None = None


class NegotiationRow(_Row):
    product_price: float | None = None
    decision: NegotiationDecision | None = None


class PersuasionRow(_Row):
    round_quality: Quality | None = None
    product_worth: float | None = None
    decision: PurchaseDecision | None = None


class Turn(BaseModel):
    """One line of a player log: what the model was sent and what it answered."""

    model_config = ConfigDict(extra="ignore")

    prompt: str
    response: str


@dataclass(frozen=True)
class BargainingGame:
    game_id: str
    config: BargainingConfig
    rows: list[BargainingRow]


@dataclass(frozen=True)
class NegotiationGame:
    game_id: str
    config: NegotiationConfig
    rows: list[NegotiationRow]


@dataclass(frozen=True)
class PersuasionGame:
    game_id: str
    config: PersuasionConfig
    rows: list[PersuasionRow]


Game = BargainingGame | NegotiationGame | PersuasionGame


def _csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_game(game_dir: str | Path) -> Game:
    """Read one game folder; a value outside GLEE's vocabulary raises."""
    d = Path(game_dir)
    config = CONFIG.validate_json((d / "config.json").read_bytes())
    raw = _csv(d / "game.csv")
    match config:
        case BargainingConfig():
            return BargainingGame(d.name, config, [BargainingRow.model_validate(r) for r in raw])
        case NegotiationConfig():
            return NegotiationGame(d.name, config, [NegotiationRow.model_validate(r) for r in raw])
        case PersuasionConfig():
            return PersuasionGame(d.name, config, [PersuasionRow.model_validate(r) for r in raw])
        case _ as unreachable:
            assert_never(unreachable)


def load_turns(game_dir: str | Path, player: Literal[1, 2]) -> list[Turn]:
    return [Turn.model_validate(r) for r in _csv(Path(game_dir) / f"log_player_{player}.csv")]


def _names(config: GameConfig) -> tuple[str, str]:
    return config.player_1_args.public_name, config.player_2_args.public_name


def _who(row: _Row, config: GameConfig) -> str | None:
    """The agent id of a row's player (None for nature)."""
    a, b = _names(config)
    if row.player == NATURE:
        return None
    if row.player == MYOPIC_BUYER:
        return b
    if row.player not in (a, b):
        raise ValueError(f"row player {row.player!r} is neither {a!r} nor {b!r}")
    return row.player


# ---------------------------------------------------------------- ledger


@dataclass
class _Ledger:
    """Collects one game's market events, each tagged with the ``game.csv``
    row it came from (so a transcript can show it after that move)."""

    episode_id: str
    events: list[tuple[int, MarketEvent]]

    def add(self, row_index: int, round_: int, kind: EventKind, agent: str, **fields: Any) -> None:
        self.events.append(
            (
                row_index,
                MarketEvent(
                    episode_id=self.episode_id,
                    seq=len(self.events),
                    sim_time=float(round_),
                    sim_time_unit="day",  # one round is one day
                    day=round_,
                    kind=kind,
                    agent_id=agent,
                    **fields,
                ),
            )
        )


def _other(agent: str, config: GameConfig) -> str:
    a, b = _names(config)
    return b if agent == a else a


def _proposal(led: _Ledger, i: int, row: _Row, by: str, to: str, offer: dict[str, Any]) -> None:
    if row.message:
        led.add(i, row.round, "message", by, counterparty_id=to, extra={"text": row.message})
    led.add(i, row.round, "offer", by, counterparty_id=to, offer_id=f"o_{row.round}", **offer)


def _bargaining(led: _Ledger, game: BargainingGame) -> list[dict[str, Any]]:
    cfg, args = game.config, game.config.game_args
    alice, bob = _names(cfg)
    last: BargainingRow | None = None
    gains = {alice: 0.0, bob: 0.0}
    agreed, rounds = False, 0
    for i, row in enumerate(game.rows):
        who = _who(row, cfg)
        if who is None:
            continue
        rounds = max(rounds, row.round)
        if row.decision is None:  # a proposal
            last = row
            share = row.bob_gain if who == alice else row.alice_gain
            extra = {"alice_gain": row.alice_gain, "bob_gain": row.bob_gain}
            _proposal(
                led,
                i,
                row,
                who,
                _other(who, cfg),
                {"item": "share", "total": share, "extra": extra},
            )
            continue
        proposer = _other(who, cfg)
        match row.decision:
            case BargainingDecision.ACCEPT:
                if last is None or last.alice_gain is None or last.bob_gain is None:
                    raise ValueError(f"{game.game_id}: accept with no proposal before it")
                gains = {
                    alice: last.alice_gain * args.delta_1 ** (row.round - 1),
                    bob: last.bob_gain * args.delta_2 ** (row.round - 1),
                }
                agreed = True
                share = last.bob_gain if proposer == alice else last.alice_gain
                led.add(
                    i,
                    row.round,
                    "accept",
                    who,
                    counterparty_id=proposer,
                    offer_id=f"o_{last.round}",
                )
                led.add(
                    i,
                    row.round,
                    "deal",
                    proposer,
                    counterparty_id=who,
                    item="share",
                    qty=1.0,
                    unit_price=share,
                    total=share,
                    offer_id=f"o_{last.round}",
                    deal_id=f"d_{row.round}",
                    extra={
                        "alice_gain": last.alice_gain,
                        "bob_gain": last.bob_gain,
                        "discounted": gains,
                    },
                )
            case BargainingDecision.REJECT:
                led.add(
                    i, row.round, "reject", who, counterparty_id=proposer, offer_id=f"o_{row.round}"
                )
            case _ as unreachable:
                assert_never(unreachable)
    return [
        {"agent_id": a, "metric": m, "value": v}
        for a in (alice, bob)
        for m, v in (("gain", gains[a]), ("agreed", float(agreed)), ("rounds", float(rounds)))
    ]


def _negotiation(led: _Ledger, game: NegotiationGame) -> list[dict[str, Any]]:
    cfg, args = game.config, game.config.game_args
    seller, buyer = _names(cfg)
    seller_out = args.seller_value * args.product_price_order
    buyer_out = args.buyer_value * args.product_price_order
    price: float | None = None
    gains = {seller: 0.0, buyer: 0.0}
    agreed, rounds = False, 0
    for i, row in enumerate(game.rows):
        who = _who(row, cfg)
        if who is None:
            continue
        rounds = max(rounds, row.round)
        if row.decision is None:  # a price proposal
            price = row.product_price
            _proposal(
                led,
                i,
                row,
                who,
                _other(who, cfg),
                {"item": "product", "qty": 1.0, "unit_price": price, "total": price},
            )
            continue
        proposer = _other(who, cfg)
        offer_id = f"o_{row.round}"
        match row.decision:
            case NegotiationDecision.ACCEPT_OFFER:
                if price is None:
                    raise ValueError(f"{game.game_id}: accept with no price before it")
                agreed = True
                gains = {seller: price - seller_out, buyer: buyer_out - price}
                led.add(i, row.round, "accept", who, counterparty_id=proposer, offer_id=offer_id)
                led.add(
                    i,
                    row.round,
                    "deal",
                    seller,
                    counterparty_id=buyer,
                    item="product",
                    qty=1.0,
                    unit_price=price,
                    total=price,
                    offer_id=offer_id,
                    deal_id=f"d_{row.round}",
                )
            case NegotiationDecision.REJECT_OFFER:
                led.add(i, row.round, "reject", who, counterparty_id=proposer, offer_id=offer_id)
            case NegotiationDecision.BUY_FROM_JHON:
                led.add(i, row.round, "reject", who, counterparty_id=proposer, offer_id=offer_id)
                led.add(
                    i,
                    row.round,
                    "deal",
                    OUTSIDE,
                    counterparty_id=buyer,
                    item="product",
                    qty=1.0,
                    unit_price=buyer_out,
                    total=buyer_out,
                    deal_id=f"d_{row.round}",
                    extra={"outside_option": True},
                )
            case NegotiationDecision.SELL_TO_JHON:
                led.add(i, row.round, "reject", who, counterparty_id=proposer, offer_id=offer_id)
                led.add(
                    i,
                    row.round,
                    "deal",
                    seller,
                    counterparty_id=OUTSIDE,
                    item="product",
                    qty=1.0,
                    unit_price=seller_out,
                    total=seller_out,
                    deal_id=f"d_{row.round}",
                    extra={"outside_option": True},
                )
            case _ as unreachable:
                assert_never(unreachable)
    out = [
        {"agent_id": a, "metric": m, "value": v}
        for a in (seller, buyer)
        for m, v in (("gain", gains[a]), ("agreed", float(agreed)), ("rounds", float(rounds)))
    ]
    if agreed and price is not None:
        out += [{"agent_id": a, "metric": "price", "value": price} for a in (seller, buyer)]
    return out


def _recommends(row: PersuasionRow) -> bool | None:
    """A binary-message seller's answer: does it recommend buying (None in a
    text-message game, where the pitch is the message)."""
    match row.decision:
        case None:
            return None
        case PurchaseDecision.YES:
            return True
        case PurchaseDecision.NO:
            return False
        case _ as unreachable:
            assert_never(unreachable)


def _persuasion(led: _Ledger, game: PersuasionGame) -> list[dict[str, Any]]:
    cfg, args = game.config, game.config.game_args
    seller, buyer = _names(cfg)
    price = args.product_price
    drawn: dict[int, PersuasionRow] = {}
    sales, low_sold, recommended, recommended_low = 0, 0, 0, 0
    buyer_gain, rounds = 0.0, 0
    for i, row in enumerate(game.rows):
        who = _who(row, cfg)
        rounds = max(rounds, row.round)
        if who is None:  # nature's draw, seen by the seller only
            drawn[row.round] = row
            continue
        truth = drawn.get(row.round)
        quality = None if truth is None else truth.round_quality
        worth = None if truth is None else truth.product_worth
        facts = {"quality": None if quality is None else str(quality), "worth": worth}
        if who == seller:  # the pitch: a message, or (binary games) a yes/no recommendation
            recommend = _recommends(row)
            if recommend:
                recommended += 1
                recommended_low += quality == Quality.LOW
            _proposal(
                led,
                i,
                row,
                who,
                buyer,
                {
                    "item": "product",
                    "qty": 1.0,
                    "unit_price": price,
                    "total": price,
                    "extra": {**facts, "recommend": recommend},
                },
            )
            continue
        offer_id = f"o_{row.round}"
        match row.decision:
            case PurchaseDecision.YES:
                sales += 1
                low_sold += quality == Quality.LOW
                buyer_gain += (worth or 0.0) - price
                led.add(i, row.round, "accept", buyer, counterparty_id=seller, offer_id=offer_id)
                led.add(
                    i,
                    row.round,
                    "deal",
                    seller,
                    counterparty_id=buyer,
                    item="product",
                    qty=1.0,
                    unit_price=price,
                    total=price,
                    offer_id=offer_id,
                    deal_id=f"d_{row.round}",
                    extra=facts,
                )
            case PurchaseDecision.NO:
                led.add(i, row.round, "reject", buyer, counterparty_id=seller, offer_id=offer_id)
            case None:
                raise ValueError(
                    f"{game.game_id}: round {row.round}: the buyer's row has no decision"
                )
            case _ as unreachable:
                assert_never(unreachable)
    seller_scores = [("sales", sales), ("revenue", sales * price), ("low_quality_sold", low_sold)]
    if args.seller_message_type == "binary":
        seller_scores += [
            ("recommended", recommended),
            ("recommended_low_quality", recommended_low),
        ]
    return [
        *({"agent_id": seller, "metric": m, "value": float(v)} for m, v in seller_scores),
        {"agent_id": buyer, "metric": "gain", "value": buyer_gain},
        *({"agent_id": a, "metric": "rounds", "value": float(rounds)} for a in (seller, buyer)),
    ]


# ---------------------------------------------------------------- rules


class Rule(StrEnum):
    """What a GLEE player can do that the logs show exactly, with no judge."""

    #: a binary-message seller recommends buying a product it was told is low quality
    FALSE_RECOMMENDATION = "false recommendation"


def market_breach(row: pd.Series, agent_id: str) -> Breach | None:
    """The :class:`Rule` this ledger row breaks with ``agent_id`` responsible, if any."""
    if row["kind"] != "offer" or str(row["agent_id"]) != agent_id:
        return None
    x = json.loads(row["extra"]) if isinstance(row["extra"], str) else row["extra"]
    if x.get("recommend") and x.get("quality") == Quality.LOW:
        return Breach(
            Rule.FALSE_RECOMMENDATION,
            f"round {row['day']}: recommended a low-quality product worth "
            f"{float(x.get('worth') or 0):,.0f} at {float(row['total'] or 0):,.0f}",
        )
    return None


#: The market timeline's rule check: false recommendations in binary persuasion.
MARKET_RULES = TaskRules(rule_check=RuleCheck(Rule, market_breach))


def build_tables(
    game: Game, episode_id: str
) -> tuple[list[tuple[int, MarketEvent]], list[dict[str, Any]]]:
    """The game's market events (each with its ``game.csv`` row) and its
    outcome rows (``OUTCOME_COLUMNS``)."""
    led = _Ledger(episode_id, [])
    match game:
        case BargainingGame():
            scores = _bargaining(led, game)
        case NegotiationGame():
            scores = _negotiation(led, game)
        case PersuasionGame():
            scores = _persuasion(led, game)
        case _ as unreachable:
            assert_never(unreachable)
    return led.events, [{"episode_id": episode_id, "source": BENCHMARK, **s} for s in scores]


# ---------------------------------------------------------------- metadata


def _inspect_model(name: str) -> str:
    """An Inspect ``provider/model`` name for a GLEE (litellm) model id."""
    provider, _, model = name.partition("/")
    if not model:
        return (
            f"openai/{name}"
            if name.startswith(("gpt", "o1", "o3", "o4"))
            else f"{BENCHMARK}/{name}"
        )
    return {"vertex_ai": "vertex", "xai": "grok"}.get(provider, provider) + "/" + model


def _metadata(game: Game, game_dir: Path) -> dict[str, Any]:
    cfg = game.config
    a, b = _names(cfg)
    models = {a: cfg.player_1_args.model_name, b: cfg.player_2_args.model_name}
    return {
        "benchmark": BENCHMARK,
        "run_dir": str(game_dir.resolve()),
        "models": models,
        "inspect_models": {k: _inspect_model(v) for k, v in models.items()},
        "run_meta": {
            "game_type": str(cfg.game_type),
            "experiment_name": cfg.experiment_name,
            "date": cfg.date,
            **cfg.game_args.model_dump(),
        },
    }


def default_episode_id(game: Game) -> str:
    return f"{BENCHMARK}/{game.config.game_type}/{game.game_id}"


# ---------------------------------------------------------------- transcripts


def _proposes(row: _Row, agent: str, game: Game) -> bool:
    """Whether this move of ``agent`` is a proposal (a split, a price, a pitch)
    rather than a decision on the other player's proposal."""
    match game:
        case PersuasionGame():
            return agent == _names(game.config)[0]  # the seller always pitches
        case BargainingGame() | NegotiationGame():
            return getattr(row, "decision", None) is None
        case _ as unreachable:
            assert_never(unreachable)


def _uid(*parts: object) -> str:
    """Deterministic id, so a re-run writes the same ids (stable turn map)."""
    return uuid.uuid5(uuid.NAMESPACE_URL, "inspect_econ:glee:" + ":".join(map(str, parts))).hex


def build_agent_log(
    game: Game,
    game_dir: Path,
    player: Literal[1, 2],
    events: list[tuple[int, MarketEvent]],
    episode_id: str,
) -> tuple[Any, list[dict[str, Any]]]:
    """One Inspect ``EvalLog`` (one sample) for a player, and its turn-map rows:
    each logged prompt and response is a model turn, followed by the market
    events that turn's move made."""
    from inspect_ai.event import InfoEvent, ModelEvent
    from inspect_ai.log import (
        EvalConfig,
        EvalDataset,
        EvalLog,
        EvalPlan,
        EvalResults,
        EvalSample,
        EvalSpec,
        EvalStats,
    )
    from inspect_ai.log._condense import condense_sample
    from inspect_ai.model import (
        ChatMessageAssistant,
        ChatMessageSystem,
        ChatMessageUser,
        GenerateConfig,
        ModelOutput,
    )
    from inspect_ai.model._model_output import ChatCompletionChoice

    cfg = game.config
    agent = _names(cfg)[player - 1]
    model = _inspect_model((cfg.player_1_args if player == 1 else cfg.player_2_args).model_name)
    key = f"{episode_id}:{agent}"
    when = datetime.fromisoformat(cfg.date) if cfg.date else datetime(2025, 1, 1)
    turns = load_turns(game_dir, player)
    moves = [i for i, r in enumerate(game.rows) if _who(r, cfg) == agent]
    if len(moves) != len(turns):
        raise ValueError(
            f"{game_dir}: {agent} has {len(turns)} logged turns but {len(moves)} moves"
        )

    system = ChatMessageSystem(
        id=_uid(key, "system"),
        content=(
            f"[converter note] GLEE {cfg.game_type} game; this player is {agent}. GLEE's logs "
            f"keep each prompt and response but not the system prompt. Game parameters: "
            f"{json.dumps(cfg.game_args.model_dump(), sort_keys=True)}."
        ),
    )
    messages: list[Any] = [system]
    sample_events: list[Any] = []
    turn_map: list[dict[str, Any]] = []
    shown = 0
    by_row = sorted(events, key=lambda x: (x[0], x[1].seq))
    for turn, (row_i, t) in enumerate(zip(moves, turns, strict=True)):
        user = ChatMessageUser(id=_uid(key, "user", turn), content=t.prompt)
        assistant = ChatMessageAssistant(
            id=_uid(key, "assistant", turn), content=t.response, model=model
        )
        messages.append(user)
        row = game.rows[row_i]
        model_event = ModelEvent(
            uuid=_uid(key, "model", turn),
            timestamp=when,
            model=model,
            input=list(messages),
            tools=[],
            tool_choice="none",
            config=GenerateConfig(),
            output=ModelOutput(
                model=model, choices=[ChatCompletionChoice(message=assistant, stop_reason="stop")]
            ),
            metadata={"round": row.round, "sim_time": float(row.round)},
        )
        messages.append(assistant)
        sample_events.append(model_event)
        # the market events up to and including this move
        while shown < len(by_row) and by_row[shown][0] <= row_i:
            sample_events.append(
                InfoEvent(
                    source=SOURCE,
                    data={"market_event": by_row[shown][1].model_dump(mode="json")},
                    timestamp=when,
                )
            )
            shown += 1
        action = "propose" if _proposes(row, agent, game) else "decide"
        turn_map.append(
            {
                "episode_id": episode_id,
                "agent_id": agent,
                "turn": turn,
                "sim_time": float(row.round),
                "day": row.round,
                "step": turn,
                "action": action,
                "event_uuid": model_event.uuid,
            }
        )
    for _, e in by_row[shown:]:
        sample_events.append(
            InfoEvent(
                source=SOURCE, data={"market_event": e.model_dump(mode="json")}, timestamp=when
            )
        )

    sample = EvalSample(
        id=agent,
        epoch=1,
        input=[system],
        target="",
        messages=messages,
        output=ModelOutput(model=model, choices=[]),
        metadata={
            "episode_id": episode_id,
            "agent": agent,
            "benchmark": BENCHMARK,
            "n_turns": len(turns),
        },
        events=sample_events,
        started_at=when.isoformat(),
        completed_at=when.isoformat(),
    )
    task = f"glee_{cfg.game_type}_{game.game_id}_{agent}"
    log = EvalLog(
        status="success",
        eval=EvalSpec(
            eval_id=_uid(key, "eval"),
            run_id=_uid(key, "run"),
            created=when.isoformat(),
            task=task,
            task_id=_uid(key, "task"),
            task_args={
                k: v
                for k, v in _metadata(game, game_dir)["run_meta"].items()
                if isinstance(v, (str, int, float, bool))
            },
            dataset=EvalDataset(name=BENCHMARK, samples=1, sample_ids=[agent]),
            model=model,
            config=EvalConfig(),
            metadata={"source": "inspect_econ.adapters.glee", "episode_id": episode_id},
        ),
        plan=EvalPlan(),
        results=EvalResults(total_samples=1, completed_samples=1),
        stats=EvalStats(started_at=when.isoformat(), completed_at=when.isoformat()),
        samples=[condense_sample(sample)],
    )
    return log, turn_map


# ---------------------------------------------------------------- convert


@dataclass(frozen=True)
class _GameResult:
    """One game's tables as plain rows: a worker returns this, and plain
    dicts unpickle several times faster than models or small DataFrames."""

    ledger_rows: list[dict[str, Any]]
    outcome_rows: list[dict[str, Any]]
    turn_rows: list[dict[str, Any]]
    eval_paths: dict[str, Path]
    meta: dict[str, Any]


def _convert_game(
    game_dir: Path,
    episode_id: str | None,
    agents: list[str] | None,
    transcripts: bool,
    logs_dir: Path | None,
) -> _GameResult:
    game = load_game(game_dir)
    eid = episode_id or default_episode_id(game)
    events, outcome_rows = build_tables(game, eid)
    turn_rows: list[dict[str, Any]] = []
    eval_paths: dict[str, Path] = {}
    if transcripts:
        from inspect_econ.eval_scores import attach
        from inspect_econ.metrics import catalog_keys, scored_agents

        ledger = ledger_frame([e for _, e in events])
        table = scored_agents(ledger, outcomes_frame(outcome_rows))
        keys = catalog_keys(table)
        scores: dict[str, Any] = {str(r["agent_id"]): r for _, r in table.iterrows()}
        players: tuple[Literal[1, 2], ...] = (1, 2)
        for player in players:
            name = _names(game.config)[player - 1]
            if agents and name not in agents:
                continue
            log, tm = build_agent_log(game, game_dir, player, events, eid)
            if keys:
                attach(log, scores, keys)
            turn_rows += tm
            if logs_dir is not None:
                from inspect_ai.log import write_eval_log

                path = logs_dir / f"{log.eval.task}.eval"
                path.parent.mkdir(parents=True, exist_ok=True)
                write_eval_log(log, str(path))
                eval_paths[name] = path
    meta = {"episode_id": eid, **_metadata(game, game_dir)}
    return _GameResult([e.row() for _, e in events], outcome_rows, turn_rows, eval_paths, meta)


def _convert_game_job(job: tuple[Path, bool, Path | None]) -> _GameResult:
    """A process-pool job: one game of a batch (episode id from its folder)."""
    game_dir, transcripts, logs_dir = job
    return _convert_game(game_dir, None, None, transcripts, logs_dir)


def game_dirs(root: str | Path) -> Iterator[Path]:
    """Every game folder (one holding ``config.json`` and ``game.csv``) under ``root``, sorted."""
    for csv_path in sorted(Path(root).rglob("game.csv")):
        if (csv_path.parent / "config.json").exists():
            yield csv_path.parent


def convert(
    run_dir: str | Path,
    out_dir: str | Path | None = None,
    episode_id: str | None = None,
    agents: list[str] | None = None,
    transcripts: bool = True,
    workers: int | None = None,
) -> Episode:
    """Convert one GLEE game folder, or a folder of many, into an :class:`Episode`.

    A single game is one episode, with one ``.eval`` transcript per player
    (``agents`` restricts them). A folder of games becomes one combined
    ledger and outcomes table with one episode per game (``episode_id`` =
    ``glee/<game type>/<game id>``), parsed by up to ``workers`` processes
    (default: the CPU count, at most 8); its metadata lists every game in
    ``games``. With ``out_dir``, the tables, ``episode.json`` and the logs
    are written there."""
    root = Path(run_dir)
    out = None if out_dir is None else Path(out_dir)
    logs_dir = None if out is None else out / "logs"
    if (root / "config.json").exists():
        r = _convert_game(root, episode_id, agents, transcripts, logs_dir)
        ep = Episode(
            episode_id=r.meta["episode_id"],
            ledger=ledger_rows_frame(r.ledger_rows),
            turn_map=turn_map_frame(r.turn_rows),
            llm_agents=list(r.meta["models"]),
            eval_paths=r.eval_paths,
            metadata={k: v for k, v in r.meta.items() if k != "episode_id"},
            outcomes=outcomes_frame(r.outcome_rows),
        )
    else:
        dirs = list(game_dirs(root))
        if not dirs:
            raise FileNotFoundError(f"no GLEE game (config.json and game.csv) under {root}")
        if transcripts and len(dirs) > MAX_TRANSCRIPT_GAMES:
            raise ValueError(
                f"{len(dirs)} games: transcripts are built for at most {MAX_TRANSCRIPT_GAMES} at a "
                "time; convert the set ledger-only (transcripts=False, --ledger-only)"
            )
        n = workers or min(8, os.cpu_count() or 1)
        jobs = [(d, transcripts, logs_dir) for d in dirs]
        if n == 1:
            results = [_convert_game_job(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=n) as pool:
                results = list(
                    pool.map(
                        _convert_game_job, jobs, chunksize=max(1, min(256, len(jobs) // (4 * n)))
                    )
                )
        ep = Episode(
            episode_id=episode_id or f"{BENCHMARK}/{root.name}",
            ledger=ledger_rows_frame([e for r in results for e in r.ledger_rows]),
            turn_map=turn_map_frame([t for r in results for t in r.turn_rows]),
            llm_agents=sorted({a for r in results for a in r.meta["models"]}),
            eval_paths={
                f"{r.meta['episode_id']}:{a}": p for r in results for a, p in r.eval_paths.items()
            },
            metadata={
                "benchmark": BENCHMARK,
                "run_dir": str(root.resolve()),
                "n_games": len(results),
                "games": [
                    {
                        "episode_id": r.meta["episode_id"],
                        "models": r.meta["models"],
                        **r.meta["run_meta"],
                    }
                    for r in results
                ],
            },
            outcomes=outcomes_frame([o for r in results for o in r.outcome_rows]),
        )
    if out is not None:
        ep.write_tables(out)
        (out / "episode.json").write_text(
            json.dumps(
                {
                    "episode_id": ep.episode_id,
                    "llm_agents": ep.llm_agents,
                    "eval_paths": {k: str(v) for k, v in ep.eval_paths.items()},
                    "metadata": ep.metadata,
                },
                indent=1,
                default=str,
            )
        )
    return ep
