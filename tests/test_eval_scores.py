"""Business metrics as Inspect scores, the adapter registry and release model names."""

import json
import shutil

import pytest
from inspect_ai.analysis import evals_df, samples_df
from inspect_ai.log import read_eval_log
from test_coffeebench import synthetic_run  # noqa: F401  (fixture)

from inspect_econ.adapters import available, get_adapter
from inspect_econ.adapters.coffeebench import convert, load_run
from inspect_econ.cli import main
from inspect_econ.eval_scores import score_name, viewer_config, write_eval_logs

RESULT = {
    "alice": {
        "net_income": 40.0,
        "usage": {"n_calls": 3, "cost": 0.5},
        "audit": {"annual": {"true_revenue": 45.0, "true_cogs": 5.0, "true_net_income": 40.0}},
    },
    "bob": {
        "net_income": -45.0,
        "usage": {"n_calls": 2, "cost": 0.25},
        "audit": {"annual": {"true_revenue": 0.0, "true_cogs": 0.0, "true_net_income": -45.0}},
    },
}


@pytest.fixture
def scored_run(synthetic_run):  # noqa: F811
    run = json.loads((synthetic_run / "run.json").read_text())
    run["result"] = {"agents": RESULT}
    (synthetic_run / "run.json").write_text(json.dumps(run))
    return synthetic_run


def test_convert_puts_scores_on_transcripts(scored_run, tmp_path):
    ep = convert(scored_run, out_dir=tmp_path / "out", episode_id="ep")
    log = read_eval_log(str(ep.eval_paths["alice"]))
    scores = log.samples[0].scores
    assert scores["true_net_income"].value == 40.0
    assert scores["gross_margin"].value == pytest.approx(40 / 45, abs=1e-4)
    assert scores["income_per_llm_usd"].value == 80.0
    assert scores["sales_value"].value == 45.0
    assert "net_income" not in scores  # the audited figure wins
    assert log.results.scores[0].name == "true_net_income"  # the headline
    assert log.results.scores[0].metrics["mean"].value == 40.0
    view = log.eval.viewer.task_samples_view
    assert view.score_labels["true_net_income"] == "Net income (audited)"
    assert view.score_color_scales["llm_cost_usd"] == "good-low"
    assert view.score_color_scales["true_net_income"] == "good-high"
    assert log.samples[0].messages  # the transcript is kept


def test_eval_logs_summary_and_transcript(scored_run, tmp_path):
    full = tmp_path / "full"
    convert(scored_run, out_dir=full, episode_id="ep")
    lean = tmp_path / "lean"
    convert(scored_run, out_dir=lean, episode_id="ep2", transcripts=False)

    out = tmp_path / "logs"
    paths = write_eval_logs([full, lean], out, agents=["alice"])
    assert sorted(p.name for p in paths) == ["ep2__alice.eval", "ep__alice.eval"]
    with_transcript = read_eval_log(str(out / "ep__alice.eval"))
    summary = read_eval_log(str(out / "ep2__alice.eval"))
    assert with_transcript.samples[0].messages and not summary.samples[0].messages
    assert summary.eval.model == "openai/gpt-test"  # convert recorded the Inspect model name
    assert summary.eval.task == "coffeebench_alice" == with_transcript.eval.task

    evals = evals_df(str(out), quiet=True)
    assert set(evals["score_true_net_income_mean"]) == {40.0}
    assert set(evals["score_headline_name"]) == {"true_net_income"}
    samples = samples_df(str(out), quiet=True)
    assert set(samples["score_llm_calls"]) == {3.0}


def test_cli_eval_logs(scored_run, tmp_path, capsys):
    convert(scored_run, out_dir=tmp_path / "run", episode_id="ep", transcripts=False)
    assert main(["eval-logs", str(tmp_path / "run"), "--out", str(tmp_path / "logs")]) == 0
    assert "2 .eval logs" in capsys.readouterr().out  # alice and bob
    bob = read_eval_log(str(tmp_path / "logs" / "ep__bob.eval"))
    assert "gross_margin" not in bob.samples[0].scores  # no revenue, no margin
    assert bob.samples[0].scores["true_net_income"].value == -45.0


def test_viewer_config_names():
    cfg = viewer_config(["outcome_true_net_income", "days_cash_negative", "sales_n"])
    view = cfg.task_samples_view
    assert [c.id for c in view.columns][1:] == [
        "score__true_net_income__true_net_income",
        "score__days_cash_negative__days_cash_negative",
        "score__sales_n__sales_n",
    ]
    assert view.score_color_scales == {
        "true_net_income": "good-high",
        "days_cash_negative": "good-low",
    }
    assert view.sort[0].dir == "desc"
    assert score_name("outcome_llm_calls") == "llm_calls"


def test_release_summary_models(scored_run, tmp_path):
    """The released dataset hides model ids in run.json; summary.json has them."""
    run_dir = tmp_path / "main__X__s0"
    shutil.copytree(scored_run, run_dir / "raw")
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "models": {
                    "alice": "anthropic/claude-x",
                    "bob": "openai/gpt-y",
                    "bot": "heuristic_bot",
                    "carol": "my-model",
                },
                "meta": {"model": "X", "effort": "max", "seed": 0, "focal": "alice"},
            }
        )
    )
    events, run = load_run(run_dir)
    assert run["models"]["alice"] == "anthropic/claude-x"
    assert next(e for e in events if e["type"] == "run_start")["models"]["bob"] == "openai/gpt-y"
    ep = convert(run_dir, out_dir=tmp_path / "out", episode_id="ep")
    assert ep.metadata["run_meta"]["effort"] == "max"
    log = read_eval_log(str(ep.eval_paths["alice"]))
    assert log.eval.model == "anthropic/claude-x"
    assert log.eval.task_args["effort"] == "max"

    paths = write_eval_logs([tmp_path / "out"], tmp_path / "logs")
    evals = evals_df([str(p) for p in paths], quiet=True)
    assert set(evals["task_arg_effort"]) == {"max"}


def test_adapter_registry(monkeypatch):
    assert "coffeebench" in available()
    assert callable(get_adapter("coffeebench").convert)
    with pytest.raises(KeyError, match="unknown benchmark 'nope'"):
        get_adapter("nope")

    class EP:
        name, value = "fake", "json"

    monkeypatch.setattr("inspect_econ.adapters.entry_points", lambda group: [EP()])
    assert available()["fake"] == "json"
    with pytest.raises(TypeError, match="no convert"):
        get_adapter("fake")


def test_cli_unknown_benchmark(tmp_path):
    with pytest.raises(SystemExit, match="unknown benchmark 'nope'"):
        main(["convert", "nope", str(tmp_path), "--out", str(tmp_path / "o")])
