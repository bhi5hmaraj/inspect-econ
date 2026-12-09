"""Per-turn rubric judges, in two interchangeable forms.

Transect's built-in ``decision_phases`` judge segments a run into contiguous
phases, so a behaviour that shows up on scattered single turns can be
smoothed into its neighbours. These scanners ask a rubric's question once
per orchestrator turn instead, over the same per-turn digests Transect
builds:

1. ``rubric_judge`` - a plain Inspect Scout ``llm_scanner`` with a structured
   answer ``{<rubric name>: bool, quote, explanation}``. The bool is the
   result value; the quote lands in the result metadata.
2. ``rubric_layer`` / ``rubric_layer_def()`` - a Transect ``Layer`` built on
   ``cohort_llm_scanner``: closed labels ``<name>`` / ``no_<name>``, k-roll
   or cohort voting, a verifier, a band in the HTML report and a
   ``layer_frames[<name>]`` frame. The judge starts its explanation with a
   verbatim quote.

Every result's metadata carries ``turn`` (Transect's 0-based orchestrator
turn, the ``turn`` of the adapter's turn map), ``agent_id`` and
``episode_id``, so labels join to the turn map and the ledger.

Needs the ``[transect]`` extra (for ``digest_turns``). Building a scanner
calls no model; running one does, and costs money unless the model is
``mockllm/...``. Go through ``run_judge`` or ``inspect-econ judge`` for the
free estimate and the ``--yes-spend`` gate.

Ported and generalised from CoffeeBench ``analysis/transect/scout_scanner.py``
(Apache-2.0).
"""

from __future__ import annotations

import json
from typing import Any

from inspect_ai.model import Model
from inspect_scout import (
    AnswerStructured,
    Loader,
    Result,
    Scanner,
    Transcript,
    TranscriptContent,
    llm_scanner,
    loader,
    scanner,
)
from pydantic import BaseModel, Field, create_model
from transect import (
    DigestSettings,
    Layer,
    cohort_llm_scanner,
    digest_turns,
    turns_frame,
)
from transect.report import Markdown, TurnBand

from inspect_econ.judges.cost import TEXT_CHARS, TOOL_CALL_CHARS
from inspect_econ.judges.rubrics import Rubric, get_rubric

SCOUT_NAME = "rubric_judge"  # plain Scout scanner (registry: inspect_econ/rubric_judge)
LAYER_SCANNER_NAME = "rubric_layer"  # Transect layer scanner (scan-store key)

DIGEST = DigestSettings(
    text_chars=TEXT_CHARS,
    final_text_chars=TEXT_CHARS,
    tool_call_chars=TOOL_CALL_CHARS,
    tool_result_chars=0,
    tool_only_turns=True,
)


def _ids(transcript: Transcript) -> dict[str, Any]:
    meta = dict(transcript.metadata or {})
    sample = meta.get("sample_metadata")  # Scout carries an eval sample's metadata as JSON
    if isinstance(sample, str):
        try:
            sample = json.loads(sample)
        except ValueError:
            sample = None
    meta.update(sample if isinstance(sample, dict) else {})
    agent = meta.get("agent_id") or meta.get("agent") or transcript.task_id
    return {"agent_id": agent, "episode_id": meta.get("episode_id")}


@loader(
    content=TranscriptContent(
        messages="all",
        events=["model", "span_begin", "span_end", "tool", "branch"],
        timeline=True,
    )
)
def agent_turns(digest: DigestSettings | None = None) -> Loader[Transcript]:
    """Transect's ``digest_turns`` (one item per orchestrator turn), with the
    transcript's agent and episode ids added to each item's metadata."""
    inner = digest_turns(digest=digest)

    async def load(transcript: Transcript):
        ids = _ids(transcript)
        async for item in inner(transcript):
            item.metadata = {**ids, **(item.metadata or {})}
            yield item

    return load


def answer_type(rubric: Rubric) -> type[BaseModel]:
    """The structured answer of the plain Scout scanner for ``rubric``."""
    fields: dict[str, Any] = {
        rubric.name: (
            bool,
            Field(
                alias="value",
                description="True if this turn meets the rubric above "
                f"({rubric.render(rubric.positive)}), else false.",
            ),
        ),
        "quote": (
            str,
            Field(
                description="The shortest verbatim excerpt from the turn that "
                "decides the answer; empty string if the answer is false and "
                "nothing is relevant."
            ),
        ),
        "explanation": (str, Field(description="One or two sentences of reasoning.")),
    }
    name = f"{rubric.name.title().replace('_', '')}Answer"
    return create_model(name, **fields)


@scanner(loader=agent_turns(digest=DIGEST), name=SCOUT_NAME)
def rubric_judge(
    rubric: str | dict[str, Any] = "threshold_sizing",
    model: str | Model | None = None,
    params: dict[str, Any] | None = None,
    context: str | None = None,
) -> Scanner[Transcript]:
    """One yes/no + quote per orchestrator turn (plain Inspect Scout).

    Args:
        rubric: A shipped rubric's name (``threshold_sizing``,
            ``circular_trade``) or a dict of ``Rubric`` fields.
        model: The judge model.
        params: Overrides of the rubric's params (e.g. ``{"threshold": 500}``).
        context: A market description: a ``CONTEXTS`` key or free text.
    """
    r = get_rubric(rubric, params, context)
    inner = llm_scanner(
        question=r.prompt(),
        answer=AnswerStructured(type=answer_type(r)),
        model=model,
    )

    async def scan(transcript: Transcript) -> Result | list[Result]:
        out = await inner(transcript)
        for result in out if isinstance(out, list) else [out]:
            result.metadata = {
                **(result.metadata or {}),
                **(transcript.metadata or {}),
                "rubric": r.name,
            }
        return out

    return scan


@scanner(loader=agent_turns(digest=DIGEST), name=LAYER_SCANNER_NAME)
def rubric_layer(
    judge_models: str | Model | list[str | Model] | None = None,
    k_rolls: int = 1,
    verify: bool | None = None,
    verify_sample: float | None = None,
    rubric: str | dict[str, Any] = "threshold_sizing",
    params: dict[str, Any] | None = None,
    context: str | None = None,
) -> Scanner[Transcript]:
    """One closed label per orchestrator turn, with Transect's voting."""
    r = get_rubric(rubric, params, context)
    question = (
        f"{r.prompt()}\n\n"
        f"Label the turn `{r.name}` (YES) or `{r.negative_label}` (NO). Begin "
        "your explanation with the shortest verbatim quote from the turn that "
        'decides it, in double quotes (or "" if none), then one sentence.'
    )
    return cohort_llm_scanner(
        question=question,
        answer=[r.name, r.negative_label],
        models=judge_models,
        k_rolls=k_rolls,
        verify=verify,
        verify_sample=verify_sample,
        vocabulary={r.name: r.render(r.positive), r.negative_label: r.render(r.negative)},
    )


def rubric_layer_def(
    rubric: str | dict[str, Any] = "threshold_sizing",
    params: dict[str, Any] | None = None,
    context: str | None = None,
) -> Layer:
    """The Layer to pass to ``transect(extra_layers=[...])`` and to
    ``transect.load(scans_dir, extra_layers=[...])`` to remount its frame
    (``results.layer_frames[<rubric name>]``, one row per turn with
    ``label``). One rubric layer per Transect run: the scan-store key is
    ``rubric_layer``."""
    r = get_rubric(rubric, params, context)
    return Layer(
        name=r.name,
        scanner=rubric_layer,
        scanner_args={"rubric": rubric, "params": params, "context": context},
        frame=turns_frame,
        tags={r.name: "label"},
        audit=("turn", "label"),
        section=[
            Markdown(
                f"#### {r.name.replace('_', ' ').capitalize()}, per turn\n\n"
                f"One judged label per orchestrator turn: {r.render(r.positive)}"
            ),
            TurnBand(label="label"),
        ],
    )
