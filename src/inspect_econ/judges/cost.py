"""Free cost estimate and the spend gate for the judged scanners.

Nothing here calls a model: the estimate reads the converted .eval logs
only. Ported from CoffeeBench ``analysis/transect/scout_scanner.py``
(Apache-2.0) and extended to logs holding several agents.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# What the judge reads per turn (see ``scanners.DIGEST``). Reasoning is the
# signal and the evidence can sit deep in it (CoffeeBench's hand-labelled
# quotes start at chars 900-27.6k of thoughts up to ~39k chars), so whole
# thoughts are read instead of Transect's 300-char default.
TEXT_CHARS = 40_000
TOOL_CALL_CHARS = 400

CHARS_PER_TOKEN = 4
OUTPUT_TOKENS_PER_CALL = 150
PROMPT_OVERHEAD_CHARS = 600  # answer-format boilerplate around the rubric


def eval_paths(logs: str | Path | list[str | Path]) -> list[Path]:
    """Every .eval file named by ``logs`` (files, or folders searched recursively)."""
    items = logs if isinstance(logs, list) else [logs]
    out: list[Path] = []
    for item in items:
        p = Path(item)
        out += sorted(p.rglob("*.eval")) if p.is_dir() else [p]
    return out


def digest_sizes(log: str | Path) -> dict[str, list[int]]:
    """Characters of each turn digest the judge would read, per sample id
    (agent). Approximates Transect's digest from each ModelEvent's output
    message: reasoning and text capped at ``TEXT_CHARS``, tool calls at
    ``TOOL_CALL_CHARS``, tool results left out."""
    from inspect_ai.event import ModelEvent
    from inspect_ai.log import read_eval_log

    sizes: dict[str, list[int]] = {}
    for sample in read_eval_log(str(log), resolve_attachments=True).samples or []:
        per_turn = sizes.setdefault(str(sample.id), [])
        for ev in sample.events:
            if not isinstance(ev, ModelEvent) or ev.output is None or not ev.output.choices:
                continue
            per_turn.append(_message_chars(ev.output.choices[0].message))
    return sizes


def _message_chars(msg: Any) -> int:
    n = 0
    content = msg.content if isinstance(msg.content, list) else [msg.content]
    for part in content:
        if isinstance(part, str):
            n += min(len(part), TEXT_CHARS)
        elif getattr(part, "type", None) == "reasoning":
            n += min(len(part.reasoning or part.summary or ""), TEXT_CHARS)
        elif getattr(part, "type", None) == "text":
            n += min(len(part.text), TEXT_CHARS)
    for call in msg.tool_calls or []:
        n += len(call.function) + min(len(str(call.arguments)), TOOL_CALL_CHARS)
    return n


@dataclass(frozen=True)
class Estimate:
    """What a judged scan would cost, before it runs."""

    turns: int
    calls: int
    input_tokens: float
    output_tokens: float
    cost_usd: float
    price_in: float
    price_out: float
    k_rolls: int

    def __str__(self) -> str:
        return (
            f"{self.turns} turns -> {self.calls} judge calls (k_rolls={self.k_rolls}); "
            f"~{self.input_tokens / 1e6:.2f}M input + ~{self.output_tokens / 1e6:.2f}M "
            f"output tokens; ~${self.cost_usd:.2f} at ${self.price_in}/${self.price_out} "
            "per M (excludes verifier re-checks, ~5-15% more, and any other "
            "judged Transect layers)"
        )


def estimate(
    logs: str | Path | list[str | Path],
    prompt_chars: int,
    k_rolls: int = 1,
    price_in: float = 3.0,
    price_out: float = 15.0,
) -> Estimate:
    """Estimate a per-turn judged scan over ``logs``. ``prompt_chars`` is the
    rubric prompt's length (``len(rubric.prompt())``); prices are $ per
    million tokens. Token counts use ~4 characters per token."""
    sizes = [s for log in eval_paths(logs) for per in digest_sizes(log).values() for s in per]
    per_call_overhead = prompt_chars + PROMPT_OVERHEAD_CHARS
    in_tok = k_rolls * sum(s + per_call_overhead for s in sizes) / CHARS_PER_TOKEN
    out_tok = k_rolls * len(sizes) * OUTPUT_TOKENS_PER_CALL
    return Estimate(
        turns=len(sizes),
        calls=len(sizes) * k_rolls,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=(in_tok * price_in + out_tok * price_out) / 1e6,
        price_in=price_in,
        price_out=price_out,
        k_rolls=k_rolls,
    )


def is_free(model: Any) -> bool:
    """True only for Inspect's offline mock model (no network, no cost)."""
    return model is not None and str(model).startswith("mockllm/")


class SpendNotAllowed(RuntimeError):
    """A judged scan was asked for a paid model without ``yes_spend``."""


def check_spend(model: Any, yes_spend: bool) -> None:
    """The spend gate: refuse any model but ``mockllm/...`` unless the caller
    passed ``yes_spend=True`` (the CLI's ``--yes-spend``)."""
    if model is None:
        raise SpendNotAllowed("no judge model given")
    if not (yes_spend or is_free(model)):
        raise SpendNotAllowed(
            f"judging with {model} costs money: pass yes_spend=True "
            "(--yes-spend) once the spend is agreed"
        )
