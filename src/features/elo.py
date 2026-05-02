"""Rolling Elo ratings for international football.

Starts every team at 1500 in 1872, updates after every match using the
World Football Elo Ratings K-factor scheme (K depends on match
importance and margin of victory). For prediction-time features, the
Elo rating is read as-of the match date (strictly before the match).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import tournament_weight

INITIAL_ELO = 1500.0
HOME_FIELD_ADJ = 60.0  # Elo bonus for non-neutral home team

# Base K varies by tournament (World Football Elo style)
BASE_K = {
    "fifa world cup": 60,
    "fifa world cup qualification": 40,
    "uefa euro": 50,
    "uefa euro qualification": 35,
    "copa america": 50,
    "african cup of nations": 45,
    "afc asian cup": 40,
    "gold cup": 35,
    "confederations cup": 45,
    "uefa nations league": 35,
    "concacaf nations league": 30,
    "friendly": 20,
}


def _k_factor(tournament: str, goal_diff: int) -> float:
    base = BASE_K.get((tournament or "").strip().lower(), 25)
    # Goal-diff multiplier (World Football Elo formula)
    g = abs(goal_diff)
    if g <= 1:
        mult = 1.0
    elif g == 2:
        mult = 1.5
    else:
        mult = (11 + g) / 8.0
    return base * mult


def _expected(r_home: float, r_away: float, neutral: bool) -> float:
    diff = (r_home + (0 if neutral else HOME_FIELD_ADJ)) - r_away
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def compute_elo_series(results: pd.DataFrame) -> pd.DataFrame:
    """Attach pre-match Elo ratings for home/away to each historical match.

    Returns a dataframe with the same rows plus columns:
      home_elo_pre, away_elo_pre, home_elo_post, away_elo_post.
    Matches are processed in chronological order, so `*_pre` is the
    rating before this match (usable as a feature).
    """
    df = results.sort_values("date").reset_index(drop=True).copy()
    ratings: dict[str, float] = {}

    home_pre = np.empty(len(df))
    away_pre = np.empty(len(df))
    home_post = np.empty(len(df))
    away_post = np.empty(len(df))

    home_scores = df["home_score"].to_numpy()
    away_scores = df["away_score"].to_numpy()
    homes = df["home_team"].to_numpy()
    aways = df["away_team"].to_numpy()
    neutrals = df["neutral"].fillna(False).astype(bool).to_numpy()
    tournaments = df["tournament"].fillna("").to_numpy()

    for i in range(len(df)):
        h, a = homes[i], aways[i]
        hs, as_ = home_scores[i], away_scores[i]
        if pd.isna(hs) or pd.isna(as_):
            home_pre[i] = away_pre[i] = home_post[i] = away_post[i] = np.nan
            continue
        hs, as_ = int(hs), int(as_)
        rh = ratings.get(h, INITIAL_ELO)
        ra = ratings.get(a, INITIAL_ELO)
        home_pre[i], away_pre[i] = rh, ra

        exp_h = _expected(rh, ra, bool(neutrals[i]))
        if hs > as_:
            score_h = 1.0
        elif hs < as_:
            score_h = 0.0
        else:
            score_h = 0.5
        k = _k_factor(tournaments[i], hs - as_)
        delta = k * (score_h - exp_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta
        home_post[i], away_post[i] = ratings[h], ratings[a]

    df["home_elo_pre"] = home_pre
    df["away_elo_pre"] = away_pre
    df["home_elo_post"] = home_post
    df["away_elo_post"] = away_post
    return df


def current_ratings(results_with_elo: pd.DataFrame) -> dict[str, float]:
    """Return each team's latest post-match Elo rating."""
    df = results_with_elo.dropna(subset=["home_elo_post", "away_elo_post"])
    latest_home = df.groupby("home_team")["home_elo_post"].last()
    latest_away = df.groupby("away_team")["away_elo_post"].last()
    latest_home_date = df.groupby("home_team")["date"].last()
    latest_away_date = df.groupby("away_team")["date"].last()

    teams = set(latest_home.index) | set(latest_away.index)
    out: dict[str, float] = {}
    for t in teams:
        dh = latest_home_date.get(t, pd.Timestamp.min)
        da = latest_away_date.get(t, pd.Timestamp.min)
        out[t] = latest_home[t] if dh >= da else latest_away[t]
    return out
