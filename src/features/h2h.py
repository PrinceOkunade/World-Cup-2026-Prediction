"""Head-to-head aggregates over the last N meetings between two teams."""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd


def _key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def add_h2h_features(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Attach per-team H2H win/draw/loss rate and goal diff over the
    last `window` meetings, strictly before the current match.
    """
    out = df.sort_values("date").reset_index(drop=True).copy()
    history: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=window))

    h_wins, h_draws, h_losses, h_gd = [], [], [], []
    for _, row in out.iterrows():
        k = _key(row["home_team"], row["away_team"])
        records = list(history[k])
        # Records are (team_a, team_b, score_a, score_b) where team_a < team_b
        if records:
            home_wins = draws = losses = 0
            gd_sum = 0
            for t_a, t_b, s_a, s_b in records:
                # Normalize to the "home" team of the current match
                if row["home_team"] == t_a:
                    sh, sa = s_a, s_b
                else:
                    sh, sa = s_b, s_a
                gd_sum += sh - sa
                if sh > sa:
                    home_wins += 1
                elif sh < sa:
                    losses += 1
                else:
                    draws += 1
            total = home_wins + draws + losses
            h_wins.append(home_wins / total)
            h_draws.append(draws / total)
            h_losses.append(losses / total)
            h_gd.append(gd_sum / total)
        else:
            h_wins.append(np.nan); h_draws.append(np.nan); h_losses.append(np.nan); h_gd.append(np.nan)

        if pd.notna(row.get("home_score")) and pd.notna(row.get("away_score")):
            t_a, t_b = k
            if row["home_team"] == t_a:
                s_a, s_b = row["home_score"], row["away_score"]
            else:
                s_a, s_b = row["away_score"], row["home_score"]
            history[k].append((t_a, t_b, int(s_a), int(s_b)))

    out["h2h_home_win_rate"] = h_wins
    out["h2h_draw_rate"] = h_draws
    out["h2h_home_loss_rate"] = h_losses
    out["h2h_home_goal_diff"] = h_gd
    return out


def h2h_snapshot(df: pd.DataFrame, window: int = 10) -> dict[tuple[str, str], list]:
    """Return the final H2H history dict for use at prediction time."""
    history: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=window))
    for _, row in df.sort_values("date").iterrows():
        if pd.isna(row.get("home_score")) or pd.isna(row.get("away_score")):
            continue
        k = _key(row["home_team"], row["away_team"])
        t_a, t_b = k
        if row["home_team"] == t_a:
            s_a, s_b = int(row["home_score"]), int(row["away_score"])
        else:
            s_a, s_b = int(row["away_score"]), int(row["home_score"])
        history[k].append((t_a, t_b, s_a, s_b))
    return {k: list(v) for k, v in history.items()}


def h2h_features_for(history: dict[tuple[str, str], list], home: str, away: str) -> dict[str, float]:
    k = _key(home, away)
    records = history.get(k, [])
    if not records:
        return {
            "h2h_home_win_rate": np.nan,
            "h2h_draw_rate": np.nan,
            "h2h_home_loss_rate": np.nan,
            "h2h_home_goal_diff": np.nan,
        }
    home_wins = draws = losses = 0
    gd_sum = 0
    for t_a, t_b, s_a, s_b in records:
        sh, sa = (s_a, s_b) if home == t_a else (s_b, s_a)
        gd_sum += sh - sa
        if sh > sa:
            home_wins += 1
        elif sh < sa:
            losses += 1
        else:
            draws += 1
    total = home_wins + draws + losses
    return {
        "h2h_home_win_rate": home_wins / total,
        "h2h_draw_rate": draws / total,
        "h2h_home_loss_rate": losses / total,
        "h2h_home_goal_diff": gd_sum / total,
    }
