"""Fetch historical international match results.

Primary source: https://github.com/martj42/international_results
(raw CSV, daily updated, covers 1872 to present).
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import DATA_RAW, normalize_team

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
GOALSCORERS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv"
SHOOTOUTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"

OUT_RESULTS = DATA_RAW / "results.csv"
OUT_SHOOTOUTS = DATA_RAW / "shootouts.csv"


def _download(url: str, dest: Path) -> None:
    print(f"[fetch_results] downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "wc2026-model/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
        f.write(resp.read())


def fetch() -> pd.DataFrame:
    """Download and return the normalised international results dataframe."""
    _download(RESULTS_URL, OUT_RESULTS)
    try:
        _download(SHOOTOUTS_URL, OUT_SHOOTOUTS)
    except Exception as exc:  # shootouts CSV is optional
        print(f"[fetch_results] warning: shootouts download failed: {exc}")

    df = pd.read_csv(OUT_RESULTS)
    df["date"] = pd.to_datetime(df["date"])
    for col in ("home_team", "away_team"):
        df[col] = df[col].map(normalize_team)
    df = df.sort_values("date").reset_index(drop=True)
    print(f"[fetch_results] {len(df):,} matches, {df['date'].min().date()} .. {df['date'].max().date()}")
    return df


if __name__ == "__main__":
    try:
        fetch()
    except Exception as exc:
        print(f"[fetch_results] FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
