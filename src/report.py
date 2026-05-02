"""Post-simulation reporting helpers."""
from __future__ import annotations

import pandas as pd

from src.config import REPORTS_DIR


def pretty_table(df: pd.DataFrame, top: int = 10) -> str:
    cols = ["team", "p_group_top2", "p_r16", "p_qf", "p_sf", "p_final", "p_champion"]
    return df[cols].head(top).to_string(
        index=False,
        formatters={c: (lambda v: f"{v:6.3f}") for c in cols if c != "team"},
    )


def semifinal_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("p_sf", ascending=False).head(4)[["team", "p_sf", "p_final", "p_champion"]]


def load_latest() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "probabilities.csv")
