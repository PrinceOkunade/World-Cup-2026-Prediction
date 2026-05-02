"""Rolling team-form features: last-N form per team, computed strictly
in the past so we never leak information from the target match.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class _FormState:
    results: deque = field(default_factory=lambda: deque(maxlen=20))  # (gf, ga, win, draw)
    last_date: pd.Timestamp | None = None


def _summarise(state: _FormState, n: int) -> dict[str, float]:
    last = list(state.results)[-n:]
    if not last:
        return {
            f"form{n}_win_rate": np.nan,
            f"form{n}_goal_diff": np.nan,
            f"form{n}_goals_for": np.nan,
            f"form{n}_goals_against": np.nan,
            f"form{n}_clean_sheet_rate": np.nan,
        }
    gf = np.mean([r[0] for r in last])
    ga = np.mean([r[1] for r in last])
    win_rate = np.mean([r[2] for r in last])
    cs_rate = np.mean([1.0 if r[1] == 0 else 0.0 for r in last])
    return {
        f"form{n}_win_rate": win_rate,
        f"form{n}_goal_diff": gf - ga,
        f"form{n}_goals_for": gf,
        f"form{n}_goals_against": ga,
        f"form{n}_clean_sheet_rate": cs_rate,
    }


def add_form_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach pre-match form (last 5 / 10 / 20) and rest-days features.

    df must already be sorted by date ascending and contain home_team,
    away_team, home_score, away_score, date.
    """
    out = df.sort_values("date").reset_index(drop=True).copy()
    states: dict[str, _FormState] = {}

    new_cols: dict[str, list[float]] = {}
    for side in ("home", "away"):
        for n in (5, 10, 20):
            for key in ("win_rate", "goal_diff", "goals_for", "goals_against", "clean_sheet_rate"):
                new_cols[f"{side}_form{n}_{key}"] = []
        new_cols[f"{side}_rest_days"] = []

    for _, row in out.iterrows():
        for side, team_col, gf_col, ga_col in (
            ("home", "home_team", "home_score", "away_score"),
            ("away", "away_team", "away_score", "home_score"),
        ):
            team = row[team_col]
            state = states.setdefault(team, _FormState())
            for n in (5, 10, 20):
                summary = _summarise(state, n)
                for k, v in summary.items():
                    new_cols[f"{side}_{k}"].append(v)
            rest = (row["date"] - state.last_date).days if state.last_date else np.nan
            new_cols[f"{side}_rest_days"].append(rest)

        # Now update state with this match's result (post-hoc, for future rows).
        if pd.notna(row["home_score"]) and pd.notna(row["away_score"]):
            hs, as_ = int(row["home_score"]), int(row["away_score"])
            home_win = 1.0 if hs > as_ else 0.0
            away_win = 1.0 if as_ > hs else 0.0
            h_state = states[row["home_team"]]
            a_state = states[row["away_team"]]
            h_state.results.append((hs, as_, home_win, 1.0 if hs == as_ else 0.0))
            a_state.results.append((as_, hs, away_win, 1.0 if hs == as_ else 0.0))
            h_state.last_date = row["date"]
            a_state.last_date = row["date"]

    for col, values in new_cols.items():
        out[col] = values
    return out


def team_state_snapshot(df_with_form: pd.DataFrame) -> dict[str, _FormState]:
    """Rebuild the final state dict so it can be queried at prediction time.

    We recompute rather than serialise _FormState directly (simpler).
    """
    states: dict[str, _FormState] = {}
    for _, row in df_with_form.iterrows():
        if pd.isna(row.get("home_score")) or pd.isna(row.get("away_score")):
            continue
        hs, as_ = int(row["home_score"]), int(row["away_score"])
        home_win = 1.0 if hs > as_ else 0.0
        away_win = 1.0 if as_ > hs else 0.0
        states.setdefault(row["home_team"], _FormState()).results.append(
            (hs, as_, home_win, 1.0 if hs == as_ else 0.0)
        )
        states.setdefault(row["away_team"], _FormState()).results.append(
            (as_, hs, away_win, 1.0 if hs == as_ else 0.0)
        )
        states[row["home_team"]].last_date = row["date"]
        states[row["away_team"]].last_date = row["date"]
    return states


def form_features_for(state: _FormState, ref_date: pd.Timestamp, prefix: str) -> dict[str, float]:
    d: dict[str, float] = {}
    for n in (5, 10, 20):
        for k, v in _summarise(state, n).items():
            d[f"{prefix}_{k}"] = v
    d[f"{prefix}_rest_days"] = (ref_date - state.last_date).days if state.last_date else np.nan
    return d
