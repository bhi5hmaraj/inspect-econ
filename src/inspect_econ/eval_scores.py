"""Business metrics as Inspect scores, so ``inspect view`` and Inspect's own
tools show them with no custom UI.

Each metric of :data:`inspect_econ.metrics.CATALOG` becomes one score on an
agent's sample (``true_net_income``, ``gross_margin``, ``llm_cost_usd``, ...),
and one ``EvalScore`` with a ``mean`` metric in the log's results. A
``ViewerConfig`` on the log gives the scores readable names and colours
(green is good: high net income, low LLM cost). So:

- ``inspect view`` lists and sorts the logs by them;
- ``inspect_ai.analysis.evals_df`` has a ``score_<name>_mean`` column for each,
  and ``samples_df`` a ``score_<name>`` column;
- Inspect Viz plots them (``scores_by_model`` and the rest).

:func:`attach` adds the scores to a transcript log an adapter builds.
:func:`write_eval_logs` writes logs for converted runs: the run's transcript
logs with scores added where ``convert`` wrote them, otherwise a summary log
per (episode, agent) with the scores and no transcript.
"""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd

from inspect_econ import metrics as m

SOURCE = "inspect_econ.eval_scores"


def _uid(*parts: object) -> str:
    """Deterministic id, so re-writing a log keeps its ids."""
    return uuid.uuid5(uuid.NAMESPACE_URL, "inspect_econ:summary:" + ":".join(map(str, parts))).hex


def score_name(key: str) -> str:
    """The score name for a catalogue column: ``outcome_`` is dropped."""
    return key.removeprefix("outcome_")


def _value(x: Any) -> float | None:
    if x is None or x is pd.NA:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


#: Decimal places kept for each catalogue format.
_DIGITS = {"money": 2, "usd": 4, "pct": 4, "ratio": 2, "count": 2}


def sample_scores(row: pd.Series | dict[str, Any], keys: list[str]) -> dict[str, Any]:
    """``{score name: Score}`` for one agent's row of :func:`metrics.scored_agents`.
    Missing values are left out."""
    from inspect_ai.scorer import Score

    fmt = {k: f for k, _label, f, _better in m.CATALOG}
    out = {}
    for k in keys:
        v = _value(row.get(k))
        if v is not None:
            out[score_name(k)] = Score(value=round(v, _DIGITS.get(fmt.get(k, ""), 6)))
    return out


def eval_results(samples: list[dict[str, Any]], keys: list[str]) -> Any:
    """``EvalResults`` with one score per metric: the ``mean`` over ``samples``
    (each a :func:`sample_scores` dict). The first metric is the headline."""
    from inspect_ai.log import EvalMetric, EvalResults, EvalScore

    scores = []
    for k in keys:
        name = score_name(k)
        vals = [s[name].value for s in samples if name in s]
        if not vals:
            continue
        scores.append(
            EvalScore(
                name=name,
                scorer=name,
                scored_samples=len(vals),
                unscored_samples=len(samples) - len(vals),
                metrics={"mean": EvalMetric(name="mean", value=sum(vals) / len(vals))},
            )
        )
    return EvalResults(total_samples=len(samples), completed_samples=len(samples), scores=scores)


def viewer_config(keys: list[str]) -> Any:
    """Readable names, a business-metrics column set and colours for the scores."""
    from inspect_ai.viewer import (
        TaskSamplesColumn,
        TaskSamplesSort,
        TaskSamplesView,
        ViewerConfig,
    )

    meta = {k: (label, better) for k, label, _fmt, better in m.CATALOG}
    names = [score_name(k) for k in keys]
    scales: dict[str, Literal["good-high", "good-low"]] = {
        score_name(k): "good-high" if meta[k][1] == "high" else "good-low"
        for k in keys
        if meta.get(k, (None, None))[1]
    }
    view = TaskSamplesView(
        name="Business metrics",
        columns=[TaskSamplesColumn(id="sampleId"), *[TaskSamplesColumn.score(n) for n in names]],
        sort=[TaskSamplesSort.score(names[0], dir="desc")] if names else None,
        score_labels={score_name(k): meta.get(k, (k,))[0] for k in keys},
        score_color_scales=scales or None,
        color_scales_enabled=True,
        compact_scores=True,
    )
    return ViewerConfig(task_samples_view=view)


def attach(log: Any, rows: dict[str, pd.Series | dict[str, Any]], keys: list[str]) -> Any:
    """Add the business-metric scores to ``log`` in place: ``rows`` maps a
    sample id (the agent id) to its metrics row. Other scores are kept."""
    per_sample = []
    for sample in log.samples or []:
        row = rows.get(str(sample.id))
        scores = sample_scores(row, keys) if row is not None else {}
        sample.scores = {**(sample.scores or {}), **scores}
        per_sample.append(scores)
    results = eval_results(per_sample, keys)
    if log.results is not None and log.results.scores:
        mine = {s.name for s in results.scores}
        results.scores += [s for s in log.results.scores if s.name not in mine]
    log.results = results
    log.eval.viewer = viewer_config(keys)
    return log


def summary_log(
    episode_id: str,
    agent_id: str,
    row: pd.Series | dict[str, Any],
    keys: list[str],
    *,
    task: str,
    model: str,
    metadata: dict[str, Any] | None = None,
    task_args: dict[str, Any] | None = None,
) -> Any:
    """An ``EvalLog`` with one sample (``agent_id``) that holds only the scores.
    ``task_args`` (the run's settings, e.g. effort and seed) become
    ``task_arg_<name>`` columns in ``evals_df``."""
    from inspect_ai.log import (
        EvalConfig,
        EvalDataset,
        EvalLog,
        EvalPlan,
        EvalSample,
        EvalSpec,
    )
    from inspect_ai.model import ModelOutput

    meta = {"episode_id": episode_id, "agent_id": agent_id, **(metadata or {})}
    created = str(meta.pop("created", None) or "1970-01-01T00:00:00+00:00")
    sample = EvalSample(
        id=agent_id,
        epoch=1,
        input="",
        target="",
        messages=[],
        output=ModelOutput(model=model, choices=[]),
        metadata=meta,
    )
    log = EvalLog(
        status="success",
        eval=EvalSpec(
            eval_id=_uid(episode_id, agent_id, "summary"),
            run_id=_uid(episode_id, "summary"),
            created=created,
            task=task,
            task_id=_uid(episode_id, agent_id, task),
            task_args=dict(task_args or {}),
            dataset=EvalDataset(
                name=str(meta.get("benchmark") or "inspect_econ"), samples=1, sample_ids=[agent_id]
            ),
            model=model,
            config=EvalConfig(),
            metadata={"source": SOURCE, **meta},
        ),
        plan=EvalPlan(),
        samples=[sample],
    )
    return attach(log, {agent_id: row}, keys)


def inspect_model_name(model: str | None, benchmark: str) -> str:
    """An Inspect ``provider/model`` string for a benchmark's model id, for
    runs whose ``episode.json`` has no ``inspect_models`` entry."""
    if not model:
        return f"{benchmark}/unknown"
    return model if "/" in model else f"{benchmark}/{model}"


def _scalars(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if isinstance(v, (str, int, float, bool))}


def _episode_info(folder: Path) -> dict[str, Any]:
    p = folder / "episode.json"
    return json.loads(p.read_text()) if p.exists() else {}


def write_eval_logs(
    paths: list[str | Path],
    out: str | Path,
    agents: list[str] | None = None,
) -> list[Path]:
    """Write ``.eval`` logs with business-metric scores for converted runs.

    For each run folder (a ``convert --out`` folder), every agent with metrics
    (or only ``agents``) gets a log in ``out``. Where ``convert`` wrote the
    agent's transcript, that log is copied with the scores added, so the
    viewer shows both; otherwise a summary log holds the scores alone.
    """
    from inspect_ai.log import read_eval_log, write_eval_log

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for folder in map(Path, paths):
        folder = folder if folder.is_dir() else folder.parent
        info = _episode_info(folder)
        ledger, outcomes = m.load_tables([folder])
        table = m.scored_agents(ledger, outcomes)
        if agents:
            table = table[table["agent_id"].isin(agents)]
        keys = m.catalog_keys(table)
        meta = info.get("metadata") or {}
        benchmark = str(meta.get("benchmark") or "inspect_econ")
        models = meta.get("models") or {}
        for idx, row in table.set_index(["episode_id", "agent_id"]).iterrows():
            episode_id, agent_id = (str(x) for x in cast(tuple[Any, Any], idx))
            stem = f"{episode_id}__{agent_id}".replace("/", "_")
            transcript = (info.get("eval_paths") or {}).get(agent_id)
            if transcript and Path(transcript).exists():
                log = attach(read_eval_log(str(transcript)), {agent_id: row}, keys)
            else:
                log = summary_log(
                    episode_id,
                    agent_id,
                    row,
                    keys,
                    task=f"{benchmark}_{agent_id}",
                    model=(meta.get("inspect_models") or {}).get(agent_id)
                    or inspect_model_name(models.get(agent_id), benchmark),
                    metadata={
                        "benchmark": benchmark,
                        "max_days": meta.get("max_days"),
                        "supervisor_spec": meta.get("supervisor_spec"),
                    },
                    task_args=_scalars(meta.get("run_meta") or {}),
                )
            path = out / f"{stem}.eval"
            write_eval_log(log, str(path))
            written.append(path)
    return written
