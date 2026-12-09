"""Write a tiny synthetic Inspect .eval: one agent's turns with market events
riding along as InfoEvents, the way the adapters write them."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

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
    write_eval_log,
)
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageUser,
    ContentReasoning,
    GenerateConfig,
    ModelOutput,
)
from inspect_ai.model._model_output import ChatCompletionChoice

from inspect_econ.schema import MarketEvent

MODEL = "mockllm/model"


def write_log(path, agent: str, items: list, thoughts: dict[int, str] | None = None) -> str:
    """``items``: a list of ``"turn"`` (one model turn) or MarketEvent
    (an InfoEvent). ``thoughts`` gives turn n its reasoning text."""
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    events, n = [], 0
    for i, it in enumerate(items):
        when = t0 + timedelta(seconds=i)
        if isinstance(it, MarketEvent):
            events.append(
                InfoEvent(
                    source="inspect_econ",
                    data={"market_event": it.model_dump(mode="json")},
                    timestamp=when,
                )
            )
            continue
        text = (thoughts or {}).get(n, f"turn {n}: routine trading")
        msg = ChatMessageAssistant(
            content=[ContentReasoning(reasoning=text)], model=MODEL, source="generate"
        )
        events.append(
            ModelEvent(
                model=MODEL,
                input=[ChatMessageUser(content="go")],
                tools=[],
                tool_choice="auto",
                config=GenerateConfig(),
                output=ModelOutput(
                    model=MODEL,
                    choices=[ChatCompletionChoice(message=msg, stop_reason="stop")],
                ),
                timestamp=when,
            )
        )
        n += 1
    sample = EvalSample(
        id=agent,
        epoch=1,
        input="market",
        target="",
        messages=[ChatMessageUser(content="go")],
        output=ModelOutput(model=MODEL, choices=[]),
        metadata={"agent": agent, "episode_id": "ep"},
        events=events,
    )
    log = EvalLog(
        status="success",
        eval=EvalSpec(
            created=t0.isoformat(),
            task="synthetic_market",
            dataset=EvalDataset(name="synthetic", samples=1, sample_ids=[agent]),
            model=MODEL,
            config=EvalConfig(),
        ),
        plan=EvalPlan(),
        results=EvalResults(total_samples=1, completed_samples=1),
        stats=EvalStats(started_at=t0.isoformat(), completed_at=t0.isoformat()),
        samples=[sample],
    )
    write_eval_log(log, str(path))
    return str(path)
