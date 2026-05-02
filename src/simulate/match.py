"""Per-match feature construction and sampling for the 2026 sim.

Given the trained outcome + goals models, we need to produce, for any
pair of 2026 teams and a venue, a feature vector that matches what the
models saw during training. The state snapshots (form, h2h, elo,
rankings, squads) are captured once up-front and reused for every
simulated match.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    CONFEDERATION,
    HOST_NATIONS,
    normalize_team,
    tournament_weight,
)
from src.features.build import FEATURE_COLUMNS
from src.features.elo import current_ratings
from src.features.form import form_features_for, team_state_snapshot
from src.features.h2h import h2h_features_for, h2h_snapshot


@dataclass
class WorldState:
    elo: dict[str, float]
    form: dict[str, object]
    h2h: dict[tuple[str, str], list]
    rankings: dict[str, tuple[float, float]]  # team -> (rank, points)
    squads: dict[str, dict]
    awards: dict[str, dict]
    continental: dict[str, dict]
    ref_date: pd.Timestamp


def build_world_state(
    results_with_elo: pd.DataFrame,
    rankings: pd.DataFrame,
    squads: pd.DataFrame,
    awards: pd.DataFrame,
    continental: pd.DataFrame,
    ref_date: pd.Timestamp,
) -> WorldState:
    elo = current_ratings(results_with_elo)
    form = team_state_snapshot(results_with_elo)
    h2h = h2h_snapshot(results_with_elo)
    rank_dict = {
        r["team"]: (float(r["rank"]), float(r["points"]) if pd.notna(r.get("points")) else np.nan)
        for _, r in rankings.iterrows()
    }
    squad_dict: dict[str, dict] = {
        r["team"]: {
            "total_market_value_m_eur": float(r["total_market_value_m_eur"]),
            "avg_player_value_m_eur": float(r["avg_player_value_m_eur"]),
            "avg_age": float(r["avg_age"]),
            "top5_league_count": float(r["top5_league_count"]),
            "prior_wc_appearances": float(r["prior_wc_appearances"]),
            "prior_wc_knockout_wins": float(r["prior_wc_knockout_wins"]),
        }
        for _, r in squads.iterrows()
    }
    awards_dict: dict[str, dict] = {
        r["team"]: {
            "player_award_score": float(r["player_award_score"]),
            "star_player_count": float(r["star_player_count"]),
        }
        for _, r in awards.iterrows()
    }
    cont_dict: dict[str, dict] = {
        r["team"]: {
            "continental_avg_stage": float(r["continental_avg_stage"]),
            "continental_best_stage": float(r["continental_best_stage"]),
            "continental_win_ratio": float(r["continental_win_ratio"]),
            "continental_titles": float(r["continental_titles"]),
        }
        for _, r in continental.iterrows()
    }
    return WorldState(
        elo=elo, form=form, h2h=h2h, rankings=rank_dict,
        squads=squad_dict, awards=awards_dict, continental=cont_dict, ref_date=ref_date,
    )


def _rank(team: str, state: WorldState) -> tuple[float, float]:
    return state.rankings.get(team, (100.0, 1100.0))


def _squad(team: str, state: WorldState) -> dict:
    default = {
        "total_market_value_m_eur": 60.0,
        "avg_player_value_m_eur": 2.3,
        "avg_age": 27.2,
        "top5_league_count": 2.0,
        "prior_wc_appearances": 2.0,
        "prior_wc_knockout_wins": 0.0,
    }
    return state.squads.get(team, default)


def _awards(team: str, state: WorldState) -> dict:
    return state.awards.get(team, {"player_award_score": 0.0, "star_player_count": 0.0})


def _continental(team: str, state: WorldState) -> dict:
    return state.continental.get(team, {
        "continental_avg_stage": 1.0,
        "continental_best_stage": 1.0,
        "continental_win_ratio": 0.3,
        "continental_titles": 0.0,
    })


def build_features(
    home: str,
    away: str,
    host_country: str,
    neutral: bool,
    state: WorldState,
) -> np.ndarray:
    """Return a (1, F) feature vector aligned with FEATURE_COLUMNS."""
    home = normalize_team(home)
    away = normalize_team(away)

    row: dict[str, float] = {}
    # Elo
    eh = state.elo.get(home, 1500.0)
    ea = state.elo.get(away, 1500.0)
    row["home_elo_pre"] = eh
    row["away_elo_pre"] = ea
    row["diff_elo_pre"] = eh - ea

    # FIFA rank / points
    rh, ph_pts = _rank(home, state)
    ra, pa_pts = _rank(away, state)
    row["home_fifa_rank"] = rh
    row["away_fifa_rank"] = ra
    row["diff_fifa_rank"] = ra - rh  # positive => home has better (lower) rank
    row["home_fifa_points"] = ph_pts
    row["away_fifa_points"] = pa_pts
    row["diff_fifa_points"] = ph_pts - pa_pts

    # Squad
    sh = _squad(home, state)
    sa = _squad(away, state)
    for key, alias in [
        ("total_market_value_m_eur", "squad_mv"),
        ("avg_player_value_m_eur", "avg_player_mv"),
        ("avg_age", "avg_age"),
        ("top5_league_count", "top5_count"),
        ("prior_wc_appearances", "prior_wc"),
        ("prior_wc_knockout_wins", "prior_wc_ko"),
    ]:
        row[f"home_{alias}"] = sh[key]
        row[f"away_{alias}"] = sa[key]
        row[f"diff_{alias}"] = sh[key] - sa[key]

    # Player awards (Ballon d'Or + FIFA Best composite)
    aw_h = _awards(home, state)
    aw_a = _awards(away, state)
    for key, alias in [
        ("player_award_score", "player_award_score"),
        ("star_player_count", "star_players"),
    ]:
        row[f"home_{alias}"] = aw_h[key]
        row[f"away_{alias}"] = aw_a[key]
        row[f"diff_{alias}"] = aw_h[key] - aw_a[key]

    # Continental performance
    ch = _continental(home, state)
    ca = _continental(away, state)
    for key, alias in [
        ("continental_avg_stage", "cont_avg_stage"),
        ("continental_best_stage", "cont_best_stage"),
        ("continental_win_ratio", "cont_win_ratio"),
        ("continental_titles", "cont_titles"),
    ]:
        row[f"home_{alias}"] = ch[key]
        row[f"away_{alias}"] = ca[key]
        row[f"diff_{alias}"] = ch[key] - ca[key]

    # Host-country venue
    row["home_is_host"] = 1 if host_country == home else 0
    row["away_is_host"] = 1 if host_country == away else 0
    # Model-trained `neutral` flag: 1 if neither team is at home
    row["neutral"] = 1 if (row["home_is_host"] == 0 and row["away_is_host"] == 0) else 0
    # same_confed
    row["same_confed"] = 1 if CONFEDERATION.get(home) == CONFEDERATION.get(away) else 0

    # Form features (snapshot)
    from src.features.form import _FormState  # noqa: WPS450
    hs = state.form.get(home, _FormState())
    as_ = state.form.get(away, _FormState())
    row.update(form_features_for(hs, state.ref_date, prefix="home"))
    row.update(form_features_for(as_, state.ref_date, prefix="away"))
    for n in (5, 10, 20):
        for key in ("win_rate", "goal_diff", "goals_for", "goals_against", "clean_sheet_rate"):
            row[f"diff_form{n}_{key}"] = row[f"home_form{n}_{key}"] - row[f"away_form{n}_{key}"]

    # H2H
    row.update(h2h_features_for(state.h2h, home, away))

    # Assemble in the trained order; fill any missing with 0 (e.g. NaN form for never-seen team).
    vec = np.array([row.get(c, 0.0) for c in FEATURE_COLUMNS], dtype=float)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec.reshape(1, -1)
