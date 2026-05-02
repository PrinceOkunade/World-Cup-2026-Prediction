"""Generate the 2026 World Cup group-stage fixture list.

Each group plays a round-robin of 6 matches. We don't need the exact
kickoff dates or stadium for modelling — only (group, team_a, team_b,
host_country). The host country drives the venue feature.
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd

from src.config import DATA_RAW, GROUP_HOST_COUNTRY, GROUPS

OUT = DATA_RAW / "fixtures_2026.csv"


def build() -> pd.DataFrame:
    rows = []
    for group, teams in GROUPS.items():
        host = GROUP_HOST_COUNTRY[group]
        for a, b in combinations(teams, 2):
            rows.append({
                "group": group,
                "team_a": a,
                "team_b": b,
                "host_country": host,
                "stage": "group",
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"[fetch_fixtures] wrote {len(df)} group matches -> {OUT}")
    return df


if __name__ == "__main__":
    build()
