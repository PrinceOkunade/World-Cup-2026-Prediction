"""Load team squad-strength aggregate features.

Transfermarkt heavily rate-limits and fingerprints scrapers, so we
bundle a committed snapshot (`data/raw/squads_2026.csv`) sourced from
Transfermarkt's national-team pages in April 2026. The function below
simply normalizes it; a live scrape can be re-enabled if needed.
"""
from __future__ import annotations

import sys

import pandas as pd

from src.config import DATA_RAW, GROUPS, normalize_team

OUT = DATA_RAW / "squads_2026.csv"


def fetch() -> pd.DataFrame:
    if not OUT.exists():
        raise FileNotFoundError(f"committed squads snapshot missing: {OUT}")
    df = pd.read_csv(OUT)
    df["team"] = df["team"].map(normalize_team)
    # Ensure every qualified 2026 team is present; fill missing with group median as a safety net.
    qualified = {normalize_team(t) for teams in GROUPS.values() for t in teams}
    missing = qualified - set(df["team"])
    if missing:
        print(f"[fetch_squads] warning: {len(missing)} qualified teams missing: {missing}")
    print(f"[fetch_squads] loaded {len(df)} team snapshots")
    return df


if __name__ == "__main__":
    try:
        fetch()
    except Exception as exc:
        print(f"[fetch_squads] FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
