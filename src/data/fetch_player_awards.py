"""Per-team aggregate of recent individual awards — Ballon d'Or +
FIFA The Best Men's Player — as a proxy for squad star power.

Scoring convention (committed snapshot in `data/raw/player_awards_2026.csv`):
  - `ballon_dor_{year}_pts`: sum across the team's players in that year's
    Ballon d'Or top-30 of (31 - rank). So the winner contributes 30 pts,
    the 30th place 1 pt.
  - `fifa_best_2024_pts`: sum across top-3 of (4 - rank), so winner = 3,
    runner-up = 2, third = 1. Extended across 2023/2024 editions.
  - `star_player_count`: number of distinct players who appeared in at
    least one top-30 Ballon d'Or or top-10 FIFA Best over 2023-2025.

Values compiled from the public results (UEFA.com / FIFA.com / France
Football), reflecting the 2025 Ballon d'Or (Dembele won) and the 2024
edition (Rodri won, Vinicius 2nd).
"""
from __future__ import annotations

import sys

import pandas as pd

from src.config import DATA_RAW, GROUPS, normalize_team

OUT = DATA_RAW / "player_awards_2026.csv"


def fetch() -> pd.DataFrame:
    if not OUT.exists():
        raise FileNotFoundError(f"committed player-awards snapshot missing: {OUT}")
    df = pd.read_csv(OUT)
    df["team"] = df["team"].map(normalize_team)

    # Composite score blending the two Ballon d'Or editions (recency-weighted)
    # and the FIFA Best vote. Star-player count gets its own feature.
    df["player_award_score"] = (
        0.6 * df["ballon_dor_2025_pts"]
        + 0.3 * df["ballon_dor_2024_pts"]
        + 0.4 * df["fifa_best_2024_pts"]
    )

    qualified = {normalize_team(t) for teams in GROUPS.values() for t in teams}
    missing = qualified - set(df["team"])
    if missing:
        print(f"[fetch_player_awards] warning: {len(missing)} missing teams: {missing}")
    print(f"[fetch_player_awards] loaded {len(df)} rows; award score range "
          f"{df['player_award_score'].min():.1f} .. {df['player_award_score'].max():.1f}")
    return df


if __name__ == "__main__":
    try:
        fetch()
    except Exception as exc:
        print(f"[fetch_player_awards] FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
