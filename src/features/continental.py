"""Per-team continental-competition performance features.

For each team we compute, over the last ~8 years:
  - continental_tournaments_played: count of editions entered
  - continental_avg_stage: mean depth reached (1=group, 2=R16, 3=QF, 4=SF, 5=F, 6=Win)
  - continental_best_stage: deepest run
  - continental_matches_won_ratio: wins / matches played across these tournaments

The tournament names come from the `tournament` column of the
international results CSV. We infer "stage reached" from the
tournament rounds a team actually played in (group / knockout).

This is derived purely from `results.csv`, so it is always fresh and
self-consistent with the training data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CONTINENTAL_TOURNAMENTS = {
    "UEFA Euro",
    "Copa América",
    "Copa America",
    "African Cup of Nations",
    "AFC Asian Cup",
    "Gold Cup",
    "CONCACAF Championship",
    "OFC Nations Cup",
    "Oceania Nations Cup",
}

# Stage tier per inferred tournament outcome.
# We use the *total* matches a team played in an edition to infer depth:
#   3 matches => group stage only          (tier 1)
#   4 matches => reached R16               (tier 2)
#   5 matches => reached QF                (tier 3)
#   6 matches => reached SF                (tier 4)
#   7 matches => reached Final             (tier 5)
#   7 matches with a won final => Champion (tier 6)
# This is a simple heuristic that matches the real bracket depth of
# Euros/AFCON/Copa/AFC Asian Cup/Gold Cup.


def _stage_from_match_count(n_matches: int, won_final: bool) -> int:
    if n_matches <= 3:
        return 1
    if n_matches == 4:
        return 2
    if n_matches == 5:
        return 3
    if n_matches == 6:
        return 4
    if n_matches >= 7:
        return 6 if won_final else 5
    return 1


def _won_match(team: str, row: pd.Series) -> bool:
    if pd.isna(row["home_score"]) or pd.isna(row["away_score"]):
        return False
    if row["home_team"] == team:
        return row["home_score"] > row["away_score"]
    return row["away_score"] > row["home_score"]


def _team_matches_in_edition(df: pd.DataFrame, team: str) -> pd.DataFrame:
    return df[(df["home_team"] == team) | (df["away_team"] == team)]


def compute_team_features(results: pd.DataFrame, since_year: int = 2016) -> pd.DataFrame:
    """Compute per-team continental-competition summary stats using all
    editions of continental tournaments since `since_year`.
    """
    df = results.copy()
    df = df[df["date"].dt.year >= since_year]
    df = df[df["tournament"].isin(CONTINENTAL_TOURNAMENTS)]
    # Tag each match with an "edition" = (tournament, year) so we can
    # aggregate per team per edition.
    df = df.assign(year=df["date"].dt.year, edition=df["tournament"] + "-" + df["date"].dt.year.astype(str))

    per_team: dict[str, list[dict]] = {}
    for (edition, tourn), sub in df.groupby(["edition", "tournament"]):
        teams_in_edition = set(sub["home_team"]).union(sub["away_team"])
        # Determine the final of this edition — latest match in edition
        sub_sorted = sub.sort_values("date")
        last_match = sub_sorted.iloc[-1]
        # Heuristic: finalists are the two teams in the last match
        finalists = {last_match["home_team"], last_match["away_team"]}
        if last_match["home_score"] > last_match["away_score"]:
            winner = last_match["home_team"]
        elif last_match["home_score"] < last_match["away_score"]:
            winner = last_match["away_team"]
        else:
            winner = None  # rare — e.g. abandoned/penalty shootouts (scores equal in CSV)

        for team in teams_in_edition:
            tm = _team_matches_in_edition(sub, team)
            n_matches = len(tm)
            won_final = team == winner
            stage = _stage_from_match_count(n_matches, won_final)
            wins = sum(_won_match(team, r) for _, r in tm.iterrows())
            per_team.setdefault(team, []).append({
                "edition": edition, "tournament": tourn, "matches": n_matches,
                "wins": wins, "stage": stage,
                "in_final": int(team in finalists),
                "champion": int(won_final),
            })

    rows = []
    for team, editions in per_team.items():
        dfe = pd.DataFrame(editions)
        rows.append({
            "team": team,
            "continental_editions": len(dfe),
            "continental_avg_stage": float(dfe["stage"].mean()),
            "continental_best_stage": int(dfe["stage"].max()),
            "continental_win_ratio": float(dfe["wins"].sum() / max(dfe["matches"].sum(), 1)),
            "continental_finals": int(dfe["in_final"].sum()),
            "continental_titles": int(dfe["champion"].sum()),
        })
    return pd.DataFrame(rows)


def to_lookup(df: pd.DataFrame) -> dict[str, dict]:
    return df.set_index("team").to_dict(orient="index")
