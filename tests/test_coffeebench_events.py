"""Typed parsing of CoffeeBench's run.events.jsonl."""

import json

import pytest
from pydantic import ValidationError

from inspect_econ.adapters.coffeebench import load_run
from inspect_econ.adapters.coffeebench_events import EVENTS, Action, EventType, StepStatus

STEP = {
    "ts_ms": 1,
    "type": "agent_step",
    "agent_id": "alice",
    "day": 0,
    "step": 0,
    "action": "make_offer",
    "action_input": {"listing_id": "lst_1", "offered_price": 9, "qty": 5},
    "observation": {"status": "success", "offer_id": "off_1"},
    "thought": "",
    "at": 600,
}


def test_step_parses_into_enums_and_keeps_new_fields():
    e = EVENTS.validate_python({**STEP, "added_later": 1})
    assert e["type"] is EventType.AGENT_STEP
    assert e["action"] is Action.MAKE_OFFER
    assert e["observation"]["status"] is StepStatus.SUCCESS
    assert e["action_input"]["offered_price"] == 9.0  # the tool's input is typed too
    assert e["added_later"] == 1  # type: ignore[typeddict-item]


@pytest.mark.parametrize(
    "change",
    [
        {"type": "no_such_event"},
        {"action": "no_such_tool"},
        {"observation": {"status": "no_such_status"}},
        {"action_input": {"listing_id": "lst_1", "qty": 5}},  # offered_price missing
        {"action_input": {"listing_id": "lst_1", "offered_price": "cheap", "qty": 5}},
    ],
)
def test_unknown_or_malformed_lines_fail(change):
    with pytest.raises(ValidationError):
        EVENTS.validate_python({**STEP, **change})


def test_load_run_names_the_bad_line(tmp_path):
    lines = [STEP, {**STEP, "action": "no_such_tool"}]
    (tmp_path / "run.events.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    (tmp_path / "run.json").write_text("{}")
    with pytest.raises(ValueError, match=r"run\.events\.jsonl:2: not a CoffeeBench event"):
        load_run(tmp_path)
