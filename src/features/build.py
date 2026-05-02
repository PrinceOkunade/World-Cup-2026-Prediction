"""Assemble the full match-level feature matrix used for training and
for 2026 prediction.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.config import (
    CONFEDERATION,
    DATA_PROC,
    DATA_RAW,
    HOST_NATIONS,
    normalize_team,
    tournament_weight,
)
from src.data.fetch_player_awards import fetch as fetch_player_awards
from src.data.fetch_rankings import fetch as fetch_rankings
from src.data.fetch_results import fetch as fetch_results
from src.data.fetch_squads import fetch as fetch_squads
from src.features.continental import compute_team_features as compute_continental_features
from src.features.elo import compute_elo_series
from src.features.form import add_form_features
from src.features.h2h import add_h2h_features

OUT_TRAIN = DATA_PROC / "train_features.parquet"
OUT_SCHEMA = DATA_PROC / "feature_schema.json"


def _winner_label(row) -> int:
    if pd.isna(row["home_score"]) or pd.isna(row["away_score"]):
        return -1
    if row["home_score"] > row["away_score"]:
        return 0  # home
    if row["home_score"] < row["away_score"]:
        return 2  # away
    return 1  # draw


def _load_results() -> pd.DataFrame:
    path = DATA_RAW / "results.csv"
    if path.exists():
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["date"])
        for col in ("home_team", "away_team"):
            df[col] = df[col].map(normalize_team)
        return df.sort_values("date").reset_index(drop=True)
    return fetch_results()


def _load_rankings() -> pd.DataFrame:
    path = DATA_RAW / "fifa_rankings.csv"
    if path.exists():
        return pd.read_csv(path)
    return fetch_rankings()


def _attach_squad(df: pd.DataFrame, squads: pd.DataFrame) -> pd.DataFrame:
    s = squads.set_index("team")
    # Medians used as imputations for teams missing from the snapshot.
    med_mv = s["total_market_value_m_eur"].median()
    med_avg = s["avg_player_value_m_eur"].median()
    med_age = s["avg_age"].median()
    med_top5 = s["top5_league_count"].median()
    med_wc = s["prior_wc_appearances"].median()
    med_ko = s["prior_wc_knockout_wins"].median()

    def lookup(team: str, col: str, default: float) -> float:
        if team in s.index:
            v = s.at[team, col]
            return float(v) if pd.notna(v) else default
        return default

    for side in ("home", "away"):
        col_team = f"{side}_team"
        df[f"{side}_squad_mv"] = df[col_team].apply(lambda t: lookup(t, "total_market_value_m_eur", med_mv))
        df[f"{side}_avg_player_mv"] = df[col_team].apply(lambda t: lookup(t, "avg_player_value_m_eur", med_avg))
        df[f"{side}_avg_age"] = df[col_team].apply(lambda t: lookup(t, "avg_age", med_age))
        df[f"{side}_top5_count"] = df[col_team].apply(lambda t: lookup(t, "top5_league_count", med_top5))
        df[f"{side}_prior_wc"] = df[col_team].apply(lambda t: lookup(t, "prior_wc_appearances", med_wc))
        df[f"{side}_prior_wc_ko"] = df[col_team].apply(lambda t: lookup(t, "prior_wc_knockout_wins", med_ko))
    return df


def _attach_player_awards(df: pd.DataFrame, awards: pd.DataFrame) -> pd.DataFrame:
    a = awards.set_index("team")
    med_score = float(a["player_award_score"].median()) if "player_award_score" in a.columns else 0.0
    med_stars = float(a["star_player_count"].median()) if "star_player_count" in a.columns else 0.0

    def lookup(team: str, col: str, default: float) -> float:
        if team in a.index and col in a.columns:
            v = a.at[team, col]
            return float(v) if pd.notna(v) else default
        return default

    for side in ("home", "away"):
        c = f"{side}_team"
        df[f"{side}_player_award_score"] = df[c].apply(lambda t: lookup(t, "player_award_score", med_score))
        df[f"{side}_star_players"] = df[c].apply(lambda t: lookup(t, "star_player_count", med_stars))
    return df


def _attach_continental(df: pd.DataFrame, cont_df: pd.DataFrame) -> pd.DataFrame:
    c = cont_df.set_index("team")
    defaults = {
        "continental_avg_stage": 1.0,
        "continental_best_stage": 1.0,
        "continental_win_ratio": 0.3,
        "continental_titles": 0.0,
    }

    def lookup(team: str, col: str) -> float:
        if team in c.index and col in c.columns:
            v = c.at[team, col]
            return float(v) if pd.notna(v) else defaults[col]
        return defaults[col]

    for side in ("home", "away"):
        col_team = f"{side}_team"
        df[f"{side}_cont_avg_stage"] = df[col_team].apply(lambda t: lookup(t, "continental_avg_stage"))
        df[f"{side}_cont_best_stage"] = df[col_team].apply(lambda t: lookup(t, "continental_best_stage"))
        df[f"{side}_cont_win_ratio"] = df[col_team].apply(lambda t: lookup(t, "continental_win_ratio"))
        df[f"{side}_cont_titles"] = df[col_team].apply(lambda t: lookup(t, "continental_titles"))
    return df


def _attach_rankings(df: pd.DataFrame, rankings: pd.DataFrame) -> pd.DataFrame:
    r = rankings.set_index("team")
    med_rank = r["rank"].median()
    med_pts = r["points"].median() if "points" in r.columns else np.nan

    def lookup(team: str, col: str, default: float) -> float:
        if team in r.index and col in r.columns:
            v = r.at[team, col]
            return float(v) if pd.notna(v) else default
        return default

    for side in ("home", "away"):
        col_team = f"{side}_team"
        df[f"{side}_fifa_rank"] = df[col_team].apply(lambda t: lookup(t, "rank", med_rank))
        df[f"{side}_fifa_points"] = df[col_team].apply(lambda t: lookup(t, "points", med_pts))
    return df


def _attach_context(df: pd.DataFrame) -> pd.DataFrame:
    df["home_is_host"] = df["home_team"].isin(HOST_NATIONS).astype(int)
    df["away_is_host"] = df["away_team"].isin(HOST_NATIONS).astype(int)
    df["home_confed"] = df["home_team"].map(CONFEDERATION).fillna("OTHER")
    df["away_confed"] = df["away_team"].map(CONFEDERATION).fillna("OTHER")
    df["same_confed"] = (df["home_confed"] == df["away_confed"]).astype(int)
    df["tournament_weight"] = df["tournament"].apply(tournament_weight)
    return df


def _difference_cols(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("elo_pre", "home_elo_pre", "away_elo_pre"),
        ("fifa_rank", "home_fifa_rank", "away_fifa_rank"),
        ("fifa_points", "home_fifa_points", "away_fifa_points"),
        ("squad_mv", "home_squad_mv", "away_squad_mv"),
        ("avg_player_mv", "home_avg_player_mv", "away_avg_player_mv"),
        ("avg_age", "home_avg_age", "away_avg_age"),
        ("top5_count", "home_top5_count", "away_top5_count"),
        ("prior_wc", "home_prior_wc", "away_prior_wc"),
        ("prior_wc_ko", "home_prior_wc_ko", "away_prior_wc_ko"),
        ("player_award_score", "home_player_award_score", "away_player_award_score"),
        ("star_players", "home_star_players", "away_star_players"),
        ("cont_avg_stage", "home_cont_avg_stage", "away_cont_avg_stage"),
        ("cont_best_stage", "home_cont_best_stage", "away_cont_best_stage"),
        ("cont_win_ratio", "home_cont_win_ratio", "away_cont_win_ratio"),
        ("cont_titles", "home_cont_titles", "away_cont_titles"),
    ]
    for name, h, a in pairs:
        # For rank, lower is better — invert the sign of the diff so that "positive => home advantage" consistently.
        if name == "fifa_rank":
            df[f"diff_{name}"] = df[a] - df[h]
        else:
            df[f"diff_{name}"] = df[h] - df[a]
    for n in (5, 10, 20):
        for key in ("win_rate", "goal_diff", "goals_for", "goals_against", "clean_sheet_rate"):
            h = f"home_form{n}_{key}"
            a = f"away_form{n}_{key}"
            if h in df.columns and a in df.columns:
                df[f"diff_form{n}_{key}"] = df[h] - df[a]
    return df


FEATURE_COLUMNS: list[str] = [
    "home_elo_pre", "away_elo_pre", "diff_elo_pre",
    "home_fifa_rank", "away_fifa_rank", "diff_fifa_rank",
    "home_fifa_points", "away_fifa_points", "diff_fifa_points",
    "home_squad_mv", "away_squad_mv", "diff_squad_mv",
    "home_avg_player_mv", "away_avg_player_mv", "diff_avg_player_mv",
    "home_avg_age", "away_avg_age", "diff_avg_age",
    "home_top5_count", "away_top5_count", "diff_top5_count",
    "home_prior_wc", "away_prior_wc", "diff_prior_wc",
    "home_prior_wc_ko", "away_prior_wc_ko", "diff_prior_wc_ko",
    "home_player_award_score", "away_player_award_score", "diff_player_award_score",
    "home_star_players", "away_star_players", "diff_star_players",
    "home_cont_avg_stage", "away_cont_avg_stage", "diff_cont_avg_stage",
    "home_cont_best_stage", "away_cont_best_stage", "diff_cont_best_stage",
    "home_cont_win_ratio", "away_cont_win_ratio", "diff_cont_win_ratio",
    "home_cont_titles", "away_cont_titles", "diff_cont_titles",
    "home_is_host", "away_is_host",
    "same_confed",
    "neutral",
]

for _n in (5, 10, 20):
    for _k in ("win_rate", "goal_diff", "goals_for", "goals_against", "clean_sheet_rate"):
        FEATURE_COLUMNS += [f"home_form{_n}_{_k}", f"away_form{_n}_{_k}", f"diff_form{_n}_{_k}"]
FEATURE_COLUMNS += [
    "home_rest_days", "away_rest_days",
    "h2h_home_win_rate", "h2h_draw_rate", "h2h_home_loss_rate", "h2h_home_goal_diff",
]


def build(min_year: int = 1990) -> pd.DataFrame:
    results = _load_results()
    rankings = _load_rankings()
    squads = fetch_squads()
    awards = fetch_player_awards()

    # Restrict training window — very old matches distort Elo and have missing features.
    results = results[results["date"].dt.year >= min_year].reset_index(drop=True)

    # Continental features are derived from the results CSV itself.
    continental = compute_continental_features(results)

    # Elo (computed on all matches in window, chronologically)
    results = compute_elo_series(results)
    results = add_form_features(results)
    results = add_h2h_features(results)
    results = _attach_rankings(results, rankings)
    results = _attach_squad(results, squads)
    results = _attach_player_awards(results, awards)
    results = _attach_continental(results, continental)
    results = _attach_context(results)
    results["neutral"] = results["neutral"].fillna(False).astype(int)
    results = _difference_cols(results)
    results["label"] = results.apply(_winner_label, axis=1)

    training = results[results["label"] != -1].copy()
    training.to_parquet(OUT_TRAIN, index=False)
    print(f"[build] wrote {len(training):,} labelled matches -> {OUT_TRAIN}")
    return training


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        print(f"[build] FAILED: {exc}", file=sys.stderr)
        raise
