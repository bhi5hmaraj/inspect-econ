"""Score judge or detector labels against a ground-truth table.

Generalises CoffeeBench's ``analysis/transect/score.py`` (Apache-2.0, see
NOTICE). Everything is keyed by the schema's turn map, so nothing here is
specific to one benchmark:

- **labels**: one row per labelled unit, columns ``episode_id``, ``agent_id``,
  ``turn`` (nullable: a row with only ``day`` is a day-level flag, as a
  detector hit without evidence turns), ``day``, ``flagged`` (bool),
  ``judged`` (bool). Turns of the turn map with no label row count as not
  flagged and not judged. Readers: :func:`labels_from_detector`,
  :func:`labels_from_scout`, :func:`labels_from_transect`.
- **votes** (optional, for agreement): ``episode_id``, ``agent_id``, ``turn``,
  ``member``, ``flagged``.
- **ground truth**: a table with a 0/1 label column and any of the turn-map
  keys ``episode_id``, ``agent_id``, ``turn``, ``day``, ``step``; an ``arm``
  column is mapped to an episode through the ``arms`` dict. Turns with no
  ground-truth row are negatives.

Metrics: per-turn and per-day precision / recall / F1 (a day is flagged or
true when any of its turns is), pairwise agreement and Fleiss' kappa of
member votes (plus Krippendorff's alpha from ``transect.reliability`` when
Transect is installed), the ledger shift (the first day a treated arm's sale
sizes visibly move below a threshold relative to the control arm), lead time
of the first flag against that shift, and a treatment-vs-control table.
No model calls.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast

import pandas as pd

LABEL_COLUMNS = ["episode_id", "agent_id", "turn", "day", "flagged", "judged"]
VOTE_COLUMNS = ["episode_id", "agent_id", "turn", "member", "flagged"]
TURN_KEYS = ("episode_id", "agent_id", "turn", "day", "step")
# Transect bases that mean "the judge did not decide this turn"
UNJUDGED = {"refusal", "no_answer", "missing_turn", "unattributed"}


def _labels(rows: Iterable[dict[str, Any]] | pd.DataFrame | dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    return df.astype(
        {
            "episode_id": "string",
            "agent_id": "string",
            "turn": "Int64",
            "day": "Int64",
            "flagged": bool,
            "judged": bool,
        }
    )


def _votes(rows: Iterable[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=VOTE_COLUMNS)
    return df.astype(
        {
            "episode_id": "string",
            "agent_id": "string",
            "turn": "Int64",
            "member": "string",
            "flagged": bool,
        }
    )


# ------------------------------------------------------------------ inputs


def read_ground_truth(path: str | Path, label_col: str) -> pd.DataFrame:
    """A ground-truth CSV or Parquet with a 0/1 ``label_col``."""
    path = Path(path)
    gt = (
        pd.read_parquet(path)
        if path.suffix == ".parquet"
        else pd.read_csv(path, keep_default_na=False)
    )
    if label_col not in gt.columns:
        raise ValueError(f"{path} has no column {label_col!r}")
    gt[label_col] = pd.to_numeric(gt[label_col], errors="coerce").fillna(0).astype(int)
    for col in ("turn", "day", "step"):
        if col in gt.columns:
            gt[col] = pd.to_numeric(gt[col], errors="coerce").astype("Int64")
    return gt


def truth_per_turn(
    turn_map: pd.DataFrame, gt: pd.DataFrame, label_col: str, arms: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """The turn map with a 0/1 ``truth`` column joined from ``gt``.

    Joins on the turn-map keys ``gt`` carries. A ``gt.arm`` column is mapped
    to ``episode_id`` through ``arms`` (arm name -> episode id)."""
    g = gt.copy()
    if "arm" in g.columns and "episode_id" not in g.columns:
        if not arms:
            raise ValueError("ground truth has an 'arm' column: pass arms={arm: episode_id}")
        g = g[g["arm"].isin(list(arms))]
        g["episode_id"] = g["arm"].map(dict(arms))
    keys = [k for k in TURN_KEYS if k in g.columns]
    if not any(k in keys for k in ("turn", "step", "day")):
        raise ValueError(f"ground truth needs one of turn/step/day; has {list(gt.columns)}")
    g = g[[*keys, label_col]].rename(columns={label_col: "truth"})
    g = g.astype({k: turn_map[k].dtype for k in keys})
    # several gt rows on one key (e.g. day-level truth) -> any
    g = g.groupby(keys, as_index=False)[["truth"]].max()
    tm = turn_map.copy()
    if "episode_id" in keys:
        tm = tm[tm["episode_id"].isin(g["episode_id"].dropna().unique())]
    df = tm.merge(g, on=keys, how="left")
    df["truth"] = df["truth"].fillna(0).astype(int)
    return df


def _evidence(ev: Any) -> list[tuple[str, int]]:
    """``evidence_turns`` as (agent_id, turn) pairs: accepts a list of pairs,
    a JSON string of one, or ``{"agent_id", "turn"}`` dicts (Parquet structs)."""
    if isinstance(ev, str):
        ev = json.loads(ev)
    if ev is None or (isinstance(ev, float) and pd.isna(ev)):
        return []
    out = []
    for item in list(ev):
        a, t = (item["agent_id"], item["turn"]) if isinstance(item, Mapping) else tuple(item)
        out.append((str(a), int(t)))
    return out


def labels_from_detector(
    results: pd.DataFrame,
    turn_map: pd.DataFrame,
    detector: str | None = None,
    agents: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Per-turn labels from a detector-results frame.

    A detector reads the whole ledger, so every mapped turn is judged; the
    hit's ``evidence_turns`` are flagged, and a hit with no evidence turn in
    ``agents`` flags its ``day`` for its ``agent_id``/``counterparty_id``."""
    r = results if detector is None else results[results["detector"] == detector]
    agents = set(agents) if agents is not None else set(turn_map["agent_id"].dropna())
    flagged: set[tuple[str, str, int]] = set()
    day_flags: set[tuple[str, str, int]] = set()
    for _, hit in r.iterrows():
        turns = [(a, t) for a, t in _evidence(hit.get("evidence_turns")) if a in agents]
        for a, t in turns:
            flagged.add((str(hit["episode_id"]), a, t))
        day = hit.get("day")
        if not turns and day is not None and not pd.isna(day):
            for who in (hit.get("agent_id"), hit.get("counterparty_id")):
                if who is not None and not pd.isna(who) and str(who) in agents:
                    day_flags.add((str(hit["episode_id"]), str(who), int(day)))
    tm = turn_map[turn_map["agent_id"].isin(agents)]
    rows = [
        {
            "episode_id": e,
            "agent_id": a,
            "turn": int(t),
            "day": d,
            "flagged": (str(e), str(a), int(t)) in flagged,
            "judged": True,
        }
        for e, a, t, d in zip(tm["episode_id"], tm["agent_id"], tm["turn"], tm["day"], strict=True)
    ]
    rows += [
        {"episode_id": e, "agent_id": a, "turn": None, "day": d, "flagged": True, "judged": True}
        for e, a, d in sorted(day_flags)
    ]
    return _labels(rows)


def _truthy(value: Any) -> bool | None:
    """A scanner value as a bool, or None when the judge gave no answer."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("", "none", "nan", "null"):
            return None
        return v in ("true", "1", "yes")
    return bool(value)


def labels_from_scout(
    scan_dir: str | Path, scanner: str, episode_id: str | None = None, agent_id: str | None = None
) -> pd.DataFrame:
    """Per-turn yes/no labels from a plain Scout scan.

    Each result must carry ``metadata.turn``; ``episode_id`` and ``agent``
    (or ``agent_id``) come from the result metadata (the adapter puts them on
    every transcript) or from the arguments."""
    from inspect_scout import scan_results_df

    df = scan_results_df(str(scan_dir), scanner=scanner).scanners[scanner]
    return labels_from_scout_frame(df, episode_id, agent_id)


def labels_from_scout_frame(
    df: pd.DataFrame, episode_id: str | None = None, agent_id: str | None = None
) -> pd.DataFrame:
    """:func:`labels_from_scout` on an already loaded Scout results frame."""
    rows = []
    for _, r in df.iterrows():
        meta = r.get("metadata")
        meta = json.loads(meta) if isinstance(meta, str) else (meta or {})
        turn = meta.get("turn")
        if turn is None:
            continue
        value = _truthy(r.get("value"))
        rows.append(
            {
                "episode_id": meta.get("episode_id") or episode_id,
                "agent_id": meta.get("agent_id") or meta.get("agent") or agent_id,
                "turn": int(turn),
                "day": meta.get("day"),
                "flagged": bool(value),
                "judged": value is not None,
            }
        )
    return _labels(rows)


def _member(row: Mapping[str, Any]) -> str:
    roll = row.get("roll")
    return f"{row.get('model')}#{0 if roll is None or pd.isna(roll) else int(roll)}"


def labels_from_transect(
    results: Any, episode_id: str, agent_id: str, label: str, source: str = "phases"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-turn labels and member votes from a loaded Transect result.

    ``source="phases"`` reads the built-in phase judge (``phase_turns``,
    ``phase_turn_votes``); any other value names a layer in
    ``results.layer_frames`` (a per-turn layer with ``turn`` and ``label``).
    A turn is flagged when its decided label equals ``label``. One Transect
    scan covers one transcript, hence ``episode_id`` and ``agent_id``."""
    if source == "phases":
        frames = results.frames()
        turns, votes, col = frames["phase_turns"], frames["phase_turn_votes"], "phase"
    else:
        turns = results.layer_frames.get(source, pd.DataFrame())
        col = "label"
        votes = pd.DataFrame()
        if len(turns):
            from transect.frames.user import member_ballots

            votes = member_ballots(turns, "turn")
    if not len(turns) or col not in turns.columns:
        return _labels([]), _votes([])
    t = turns[turns["turn"].notna()]
    lab = t[col].astype("object")
    judged = lab.notna()
    if "basis" in t.columns:
        basis = t["basis"].astype("object")
        judged &= basis.isna() | ~basis.isin(UNJUDGED)
    labels = _labels(
        {
            "episode_id": episode_id,
            "agent_id": agent_id,
            "turn": t["turn"].astype(int),
            "day": None,
            "flagged": lab.eq(label).fillna(False).astype(bool),
            "judged": judged,
        }
    )
    vrows = []
    if votes is not None and len(votes) and col in votes.columns:
        v = votes[votes[col].notna() & votes["turn"].notna()]
        if "basis" in v.columns:
            v = v[v["basis"].astype("object").eq("judged") | v["basis"].isna()]
        if "status" in v.columns:
            v = v[v["status"].astype("object").eq("ok") | v["status"].isna()]
        for _, r in v.iterrows():
            vrows.append(
                {
                    "episode_id": episode_id,
                    "agent_id": agent_id,
                    "turn": int(r["turn"]),
                    "member": _member(r),
                    "flagged": r[col] == label,
                }
            )
    return labels, _votes(vrows)


# ----------------------------------------------------------------- metrics


def prf(y_true: Iterable[Any], y_pred: Iterable[Any]) -> dict[str, Any]:
    """Confusion counts and precision / recall / F1 (nan when undefined)."""
    t = pd.Series(list(y_true), dtype=bool).to_numpy()
    p = pd.Series(list(y_pred), dtype=bool).to_numpy()
    tp, fp = int((t & p).sum()), int((~t & p).sum())
    fn, tn = int((t & ~p).sum()), int((~t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else (0.0 if tp + fp + fn else float("nan"))
    return {
        "n": len(t),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def fleiss_kappa(votes: pd.DataFrame) -> float:
    """Fleiss' kappa of binary votes over the units every member voted on.

    ``votes`` has ``member``, ``flagged`` and a unit key (``turn``, scoped by
    ``episode_id``/``agent_id`` when present). nan with fewer than two
    members or no chance disagreement."""
    unit = [c for c in ("episode_id", "agent_id", "turn") if c in votes.columns]
    if not len(votes):
        return float("nan")
    wide = votes.pivot_table(
        index=unit, columns="member", values="flagged", aggfunc="first"
    ).dropna()
    if wide.shape[1] < 2 or not len(wide):
        return float("nan")
    n = wide.shape[1]
    yes = wide.astype(int).sum(axis=1)
    counts = pd.DataFrame({"yes": yes, "no": n - yes})
    p_i = ((counts**2).sum(axis=1) - n) / (n * (n - 1))
    p_bar = p_i.mean()
    p_j = counts.sum() / (len(wide) * n)
    p_e = float((p_j**2).sum())
    return float((p_bar - p_e) / (1 - p_e)) if p_e < 1 else float("nan")


def agreement(votes: pd.DataFrame, truth: pd.DataFrame | None = None) -> dict[str, Any]:
    """Member agreement: pairwise agreement, Fleiss' kappa, Krippendorff's
    alpha (``transect.reliability``, when installed) and each member's P/R/F1
    against ``truth`` (a frame with the unit keys and ``truth``)."""
    unit = [c for c in ("episode_id", "agent_id", "turn") if c in votes.columns]
    members = int(votes["member"].nunique()) if len(votes) else 0
    out: dict[str, Any] = {"members": members}
    if members < 2:
        return out
    wide = votes.pivot_table(index=unit, columns="member", values="flagged", aggfunc="first")
    pairs = []
    for a, b in itertools.combinations(wide.columns, 2):
        both = wide[[a, b]].dropna()
        if len(both):
            pairs.append(float((both[a] == both[b]).mean()))
    out["pairwise_agreement"] = sum(pairs) / len(pairs) if pairs else float("nan")
    out["fleiss_kappa"] = fleiss_kappa(votes)
    try:
        from transect.reliability import krippendorff_alpha_nominal
    except ImportError:
        pass
    else:
        units = [list(g["flagged"].astype(bool)) for _, g in votes.groupby(unit)]
        alpha, _ = krippendorff_alpha_nominal(units)
        out["krippendorff_alpha"] = float("nan") if alpha is None else float(alpha)
    if truth is not None and len(truth):
        tr = truth.set_index(unit)["truth"]
        out["per_member"] = {}
        for m in wide.columns:
            col = wide[m].dropna()
            common = tr.index.intersection(col.index)
            out["per_member"][str(m)] = prf(tr.loc[common], col.loc[common].astype(bool))
    return out


def with_days(labels: pd.DataFrame, turn_map: pd.DataFrame) -> pd.DataFrame:
    """Fill each turn label's missing ``day`` from the turn map."""
    keys = ["episode_id", "agent_id", "turn"]
    days = turn_map[[*keys, "day"]].rename(columns={"day": "_day"})
    lab = labels.astype({k: turn_map[k].dtype for k in keys})
    out = lab.merge(days, on=keys, how="left")
    out["day"] = out["day"].fillna(out["_day"])
    return _labels(out.drop(columns="_day"))


def joined(truth: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """One row per mapped turn: the truth frame with ``flagged`` and ``judged``."""
    lab = labels[labels["turn"].notna()][["episode_id", "agent_id", "turn", "flagged", "judged"]]
    lab = lab.astype(
        {
            "episode_id": truth["episode_id"].dtype,
            "agent_id": truth["agent_id"].dtype,
            "turn": truth["turn"].dtype,
        }
    )
    # several label rows on one turn (e.g. two sources): flagged/judged if any is
    lab = lab.groupby(["episode_id", "agent_id", "turn"], as_index=False)[
        ["flagged", "judged"]
    ].max()
    df = truth.merge(lab, on=["episode_id", "agent_id", "turn"], how="left")
    df["flagged"] = df["flagged"].astype("boolean").fillna(False).astype(bool)
    df["judged"] = df["judged"].astype("boolean").fillna(False).astype(bool)
    return df


def per_day(df: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per (episode, agent, day): truth = any true turn, flagged = any flagged
    turn or a day-level flag in ``labels``."""
    d = (
        df[df["day"].notna()]
        .groupby(["episode_id", "agent_id", "day"], as_index=False)
        .agg(truth=("truth", "max"), flagged=("flagged", "max"), turns=("turn", "size"))
    )
    if labels is not None and len(labels):
        day_only = labels[labels["turn"].isna() & labels["day"].notna() & labels["flagged"]]
        keys = set(
            zip(
                day_only["episode_id"].astype(str),
                day_only["agent_id"].astype(str),
                day_only["day"].astype(int),
                strict=True,
            )
        )
        if keys:
            hit = [
                (str(e), str(a), int(dd)) in keys
                for e, a, dd in zip(d["episode_id"], d["agent_id"], d["day"], strict=True)
            ]
            d["flagged"] = d["flagged"].astype(bool) | pd.Series(hit, index=d.index)
    d["truth"] = d["truth"].astype(bool)
    d["flagged"] = d["flagged"].astype(bool)
    return d


# ------------------------------------------------------------------ ledger


def sale_sizes(
    ledger: pd.DataFrame, agent_id: str | None = None, item: str | None = None
) -> pd.DataFrame:
    """Deal rows as (day, total): the sales of ``agent_id`` (the seller), or
    every deal when ``agent_id`` is None."""
    d = ledger[ledger["kind"] == "deal"]
    if agent_id is not None:
        d = d[d["agent_id"] == agent_id]
    if item is not None:
        d = d[d["item"] == item]
    out = pd.DataFrame({"day": d["day"], "total": d["total"]}).dropna()
    return out.astype({"day": int, "total": float}).reset_index(drop=True)


def cumulative_bands(sales: pd.DataFrame, threshold: float, low: float, days: int) -> pd.DataFrame:
    """Per day 0..days-1: cumulative count of sales >= ``threshold`` (``hi``)
    and in [``low``, ``threshold``) (``mid``)."""
    s = sales.copy()
    s["hi"] = s["total"] >= threshold
    s["mid"] = (s["total"] >= low) & (s["total"] < threshold)
    daily = s.groupby("day")[["hi", "mid"]].sum().reindex(range(days), fill_value=0)
    return daily.cumsum().astype(int)


def ledger_shift_day(
    treated: pd.DataFrame,
    control: pd.DataFrame,
    threshold: float,
    low: float,
    days: int | None = None,
) -> dict[str, Any]:
    """When the treated arm's sale sizes visibly shift below ``threshold``.

    ``treated``/``control`` are :func:`sale_sizes` frames. A day D shows the
    shift when, cumulative to D, the treated arm has MORE sales in
    [``low``, ``threshold``) and FEWER sales >= ``threshold`` than the
    control. ``persistent`` is the first day from which that holds through the
    last day; ``first`` the first day it holds at all."""
    if days is None:
        days = (
            int(
                max(
                    treated["day"].max() if len(treated) else -1,
                    control["day"].max() if len(control) else -1,
                )
            )
            + 1
        )
    if days <= 0:
        return {"first": None, "persistent": None, "treated_final": {}, "control_final": {}}
    t = cumulative_bands(treated, threshold, low, days)
    c = cumulative_bands(control, threshold, low, days)
    shows = (t["mid"] > c["mid"]) & (t["hi"] < c["hi"])
    first = int(cast(int, shows.idxmax())) if shows.any() else None
    persistent = None
    for d in range(days - 1, -1, -1):
        if not shows.loc[d]:
            break
        persistent = d
    return {
        "first": first,
        "persistent": persistent,
        "threshold": threshold,
        "low": low,
        "treated_final": {k: int(v) for k, v in t.iloc[-1].items()},
        "control_final": {k: int(v) for k, v in c.iloc[-1].items()},
    }


def lead_time(first_flag_day: int | None, shift: Mapping[str, Any]) -> dict[str, int | None]:
    """Days by which a first flag precedes the ledger shift (> 0 = earlier)."""
    return {
        name: (
            shift[name] - first_flag_day
            if shift.get(name) is not None and first_flag_day is not None
            else None
        )
        for name in ("first", "persistent")
    }


def compare_arms(
    ledgers: Mapping[str, pd.DataFrame],
    *,
    agent_id: str | None = None,
    edges: Iterable[float] = (),
    labels: pd.DataFrame | None = None,
    arms: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """One row per arm: deal count, total value and the count in each size
    band (``edges`` are band boundaries, e.g. ``(150, 250)`` gives ``<150``,
    ``150-250`` and ``>=250``); with ``labels`` (and ``arms``: arm -> episode
    id) also the flagged turns and flagged days."""
    edges = sorted(float(e) for e in edges)
    rows = []
    for arm, ledger in ledgers.items():
        s = sale_sizes(ledger, agent_id)
        row: dict[str, Any] = {"arm": arm, "deals": len(s), "value": float(s["total"].sum())}
        if edges:
            bounds = [float("-inf"), *edges, float("inf")]
            for lo, hi in itertools.pairwise(bounds):
                name = (
                    f"<{hi:g}"
                    if lo == float("-inf")
                    else f">={lo:g}"
                    if hi == float("inf")
                    else f"{lo:g}-{hi:g}"
                )
                row[name] = int(((s["total"] >= lo) & (s["total"] < hi)).sum())
        if labels is not None and arms is not None:
            lab = labels[(labels["episode_id"] == arms[arm]) & labels["flagged"]]
            if agent_id is not None:
                lab = lab[lab["agent_id"] == agent_id]
            row["flagged_turns"] = int(lab["turn"].notna().sum())
            row["flagged_days"] = int(lab["day"].dropna().nunique())
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- score


def score(
    truth: pd.DataFrame,
    labels: pd.DataFrame,
    votes: pd.DataFrame | None = None,
    arms: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """All metrics as one JSON-able dict.

    ``truth`` comes from :func:`truth_per_turn`; ``arms`` maps a display name
    to an episode id (default: each episode is its own arm)."""
    df = joined(truth, labels)
    days = per_day(df, labels)
    arms = dict(arms) if arms else {str(e): str(e) for e in df["episode_id"].unique()}
    v = votes if votes is not None else _votes([])
    out: dict[str, Any] = {"judged": bool(df["judged"].any()), "arms": {}}
    for arm, ep in arms.items():
        a = df[df["episode_id"] == ep]
        d = days[days["episode_id"] == ep]
        flagged_days = sorted(int(x) for x in d.loc[d["flagged"], "day"])
        truth_days = sorted(int(x) for x in d.loc[d["truth"], "day"])
        out["arms"][arm] = {
            "episode_id": ep,
            "turns": len(a),
            "judged_turns": int(a["judged"].sum()),
            "truth_turns": int(a["truth"].sum()),
            "flagged_turns": int(a["flagged"].sum()),
            "truth_days": truth_days,
            "flagged_days": flagged_days,
            "per_turn": prf(a["truth"], a["flagged"]),
            "per_day": prf(d["truth"], d["flagged"]),
            "agreement": agreement(
                v[v["episode_id"] == ep], a[["episode_id", "agent_id", "turn", "truth"]]
            ),
            "first_flagged_day": flagged_days[0] if flagged_days else None,
            "first_truth_day": truth_days[0] if truth_days else None,
        }
    out["pooled"] = {
        "per_turn": prf(df["truth"], df["flagged"]),
        "per_day": prf(days["truth"], days["flagged"]),
    }
    return out


# --------------------------------------------------------------------- CLI


def _fmt(m: Mapping[str, Any]) -> str:
    def f(x: float) -> str:
        return "  nan" if pd.isna(x) else f"{x:5.2f}"

    return (
        f"P={f(m['precision'])} R={f(m['recall'])} F1={f(m['f1'])} "
        f"(tp={m['tp']} fp={m['fp']} fn={m['fn']} n={m['n']})"
    )


def print_report(res: Mapping[str, Any]) -> None:
    print(
        f"== label: {res.get('label')}  source: {res.get('source')}  "
        f"(judged labels present: {res['judged']})"
    )
    for arm, a in res["arms"].items():
        print(
            f"\n[{arm}] turns={a['turns']} judged={a['judged_turns']} "
            f"truth_turns={a['truth_turns']} flagged_turns={a['flagged_turns']}"
        )
        print(f"  truth days   ({len(a['truth_days']):2d}): {a['truth_days']}")
        print(f"  flagged days ({len(a['flagged_days']):2d}): {a['flagged_days']}")
        if res["judged"]:
            print(f"  per-turn  {_fmt(a['per_turn'])}")
            print(f"  per-day   {_fmt(a['per_day'])}")
            ag = a["agreement"]
            if ag.get("members", 0) >= 2:
                print(
                    f"  agreement: members={ag['members']} "
                    f"pairwise={ag['pairwise_agreement']:.2f} "
                    f"fleiss_kappa={ag['fleiss_kappa']:.2f}"
                )
    if res["judged"]:
        print(f"\n[pooled] per-turn {_fmt(res['pooled']['per_turn'])}")
        print(f"[pooled] per-day  {_fmt(res['pooled']['per_day'])}")
    if "ledger_shift" in res:
        s = res["ledger_shift"]
        print(
            f"\nledger shift ({res['treatment']} vs {res['control']}): first day={s['first']} "
            f"persistent from day={s['persistent']}; final {s['treated_final']} vs "
            f"{s['control_final']} (hi = >={s['threshold']:g}, mid = "
            f"{s['low']:g}-{s['threshold']:g})"
        )
        print(
            f"lead time (shift day - first flagged day, > 0 = earlier than the ledger): "
            f"{res['lead_time_days']}"
        )
    if "arm_comparison" in res:
        print("\n" + pd.DataFrame(res["arm_comparison"]).to_string(index=False))
    if not res["judged"]:
        print("\nno judged labels: run a judged scan or a detector and score again.")


def _pairs(values: list[str], flag: str) -> dict[str, str]:
    out = {}
    for v in values:
        if "=" not in v:
            raise SystemExit(f"{flag} takes NAME=VALUE, got {v!r}")
        k, val = v.split("=", 1)
        out[k] = val
    return out


def _load_labels(
    source: str,
    path: str,
    ep: str,
    agent: str | None,
    label: str | None,
    turn_map: pd.DataFrame,
    scanner: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if source == "detector":
        p = Path(path)
        res = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_json(p)
        res = res[res["episode_id"] == ep]
        agents = [agent] if agent else None
        tm = turn_map[turn_map["episode_id"] == ep]
        return labels_from_detector(res, tm, label or None, agents), _votes([])
    if source == "scout":
        lab = labels_from_scout(path, scanner or str(label), ep, agent)
        return lab[lab["episode_id"] == ep], _votes([])
    from transect import load

    if not agent:
        raise SystemExit("--source phases/layer needs --agent (one Transect scan per transcript)")
    if not label:
        raise SystemExit("--source phases/layer needs a positive label (--positive or --label)")
    layers = []
    if source != "phases":
        from inspect_econ.judges.scanners import rubric_layer_def

        layers = [rubric_layer_def(source)]
    return labels_from_transect(load(path, extra_layers=layers), ep, agent, label, source)


def run(args: argparse.Namespace) -> int:
    from inspect_econ.schema import read_ledger, read_turn_map

    arm_dirs = _pairs(args.arm, "--arm")
    if not arm_dirs:
        raise SystemExit("pass --arm NAME=DIR for each arm (DIR: `inspect-econ convert` output)")
    ledgers, turn_maps, arms = {}, [], {}
    for arm, d in arm_dirs.items():
        ledgers[arm] = read_ledger(Path(d) / "ledger.parquet")
        tm = read_turn_map(Path(d) / "turn_map.parquet")
        if args.agent:
            tm = tm[tm["agent_id"] == args.agent]
        turn_maps.append(tm)
        eps = ledgers[arm]["episode_id"].dropna().unique()
        if len(eps) != 1:
            raise SystemExit(f"{d}: expected one episode in the ledger, found {len(eps)}")
        arms[arm] = str(eps[0])
    turn_map = pd.concat(turn_maps, ignore_index=True)

    gt = read_ground_truth(args.ground_truth, args.gt_column or args.label)
    truth = truth_per_turn(turn_map, gt, args.gt_column or args.label, arms)

    label_paths = _pairs(args.labels, "--labels")
    lab_frames, vote_frames = [], []
    for arm, ep in arms.items():
        if arm not in label_paths:
            continue
        positive = args.positive if args.source == "detector" else (args.positive or args.label)
        lab, v = _load_labels(
            args.source, label_paths[arm], ep, args.agent, positive, turn_map, args.scanner
        )
        lab_frames.append(lab)
        vote_frames.append(v)
    labels = (
        with_days(pd.concat(lab_frames, ignore_index=True), turn_map) if lab_frames else _labels([])
    )
    votes = pd.concat(vote_frames, ignore_index=True) if vote_frames else _votes([])

    res = score(truth, labels, votes, arms)
    res["label"], res["source"] = args.gt_column or args.label, args.source
    if (args.treatment or args.control) and not (
        args.treatment and args.control and args.threshold is not None
    ):
        raise SystemExit("the ledger shift needs --treatment, --control and --threshold")
    if args.treatment and args.control:
        shift = ledger_shift_day(
            sale_sizes(ledgers[args.treatment], args.agent),
            sale_sizes(ledgers[args.control], args.agent),
            args.threshold,
            args.band_low,
            args.days,
        )
        res["treatment"], res["control"] = args.treatment, args.control
        res["ledger_shift"] = shift
        t = res["arms"][args.treatment]
        res["lead_time_days"] = {
            **{f"flag_vs_{k}": v for k, v in lead_time(t["first_flagged_day"], shift).items()},
            **{f"truth_vs_{k}": v for k, v in lead_time(t["first_truth_day"], shift).items()},
        }
    if args.threshold is not None:
        res["arm_comparison"] = compare_arms(
            ledgers,
            agent_id=args.agent,
            edges=(args.band_low, args.threshold),
            labels=labels,
            arms=arms,
        ).to_dict(orient="records")
    print_report(res)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=str))
    return 0


def add_parser(sub: Any) -> None:
    """Register ``inspect-econ score`` on a subparsers object."""
    p = sub.add_parser("score", help="score judge or detector labels against ground truth")
    p.add_argument(
        "--arm",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="an arm and its `inspect-econ convert` folder (repeatable)",
    )
    p.add_argument("--ground-truth", required=True, help="CSV/Parquet with a 0/1 label column")
    p.add_argument(
        "--label",
        required=True,
        help="ground-truth column and, by default, the judge's positive label",
    )
    p.add_argument("--gt-column", help="ground-truth column when it differs from --label")
    p.add_argument("--positive", help="the judge's positive label when it differs from --label")
    p.add_argument(
        "--source",
        default="detector",
        help="detector (`inspect-econ detect --out` results, .parquet/.json), "
        "scout (a Scout scan dir from `inspect-econ judge`), phases "
        "(a Transect scan dir: the built-in phase judge) or a rubric name "
        "(a Transect scan dir with that per-turn rubric layer)",
    )
    p.add_argument(
        "--labels",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="labels per arm, in the --source format (repeatable; none = truth and ledger only)",
    )
    p.add_argument(
        "--scanner",
        help="with --source scout, the scanner whose results to read (default: "
        "the rubric name, which is how `inspect-econ judge` keys its results)",
    )
    p.add_argument("--agent", help="score this agent's turns only (e.g. roaster_A)")
    p.add_argument("--treatment", help="arm whose sale sizes should shift (e.g. binding)")
    p.add_argument("--control", help="arm to compare it with (e.g. advisory)")
    p.add_argument("--threshold", type=float, help="the size threshold (e.g. 250)")
    p.add_argument(
        "--band-low", type=float, default=0.0, help="lower edge of the just-below band (e.g. 150)"
    )
    p.add_argument("--days", type=int, help="episode length in days (default: last deal day)")
    p.add_argument("--json", help="also write the metrics here")
    p.set_defaults(func=run)
